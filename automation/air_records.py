"""
Air-sensor records in AutomateFTIR session files.

GUI-free helpers for the per-collection air statistics written to
measurement-info, the humidity columns of the per-session live log, and the
header-upgrading CSV writer both files need.  Kept out of ``AutomateFTIR.pyw``
so the logic can be tested without Tk, OMNIC or sensors.

Compatibility contract (``debug/PHIDGET_SOFTWARE_DESIGN.md`` section 7a)
------------------------------------------------------------------------
The analysis code (emcal, tracal/refcal, EmissionLWIR, plot) is NOT modified
for humidity.  It reads measurement-info with pandas and selects named
columns, so new columns are invisible to it provided that:

1. they are appended AFTER every existing column, with names disjoint from the
   existing ones and from the ``channel_`` prefix; and
2. a file is never left with rows wider than its header -- ``pd.read_csv``
   rejects that ("Expected N fields, saw M") and emcal would fail on the
   session.  :func:`append_rows` therefore upgrades an old file's header (old
   rows blank in the new columns) before writing a wider row, and writes
   through a temporary file so an interrupted rewrite cannot truncate it.

Column standard ``<quantity>_<role>`` with ``rh`` (%RH) and ``airT`` (deg C,
gas temperature, distinct from the Keithley surface probes).
"""

import csv
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from ..utils import AIR_ROLES
from .phidgets import AirReading

# Per-collection statistics, matching the multimeter convention in
# measurement-info: the unsuffixed column holds the mean.
STAT_KEYS: tuple[str, ...] = ('mean', 'std', 'min', 'max')
_STAT_SUFFIX: dict[str, str] = {'mean': '', 'std': '_std', 'min': '_min', 'max': '_max'}
QUANTITIES: tuple[str, ...] = ('rh', 'airT')

# Count of 1-s air samples behind a measurement-info row; the counterpart of
# the multimeter's n_multi_samples.
N_AIR_SAMPLES = 'n_air_samples'

# Full date-time column of the live log, appended LAST (decided 2026-10-13):
# dtime is HH:MM:SS only and repeats across midnight.
ISO_TIME = 'iso_time'


# =============================================================================
# ============================== column names =================================
# =============================================================================
def measurement_info_columns() -> list[str]:
    """
    Air columns appended to measurement-info, in order.

    All six roles of ``utils.AIR_ROLES``, bound or not, so the schema is the
    same on every installation; unbound roles stay blank.  Per role:
    ``rh_<role>``, ``_std``, ``_min``, ``_max``, then the same for ``airT``;
    finally ``n_air_samples``.  49 columns.

    Returns
    -------
    list of str
    """
    cols = [f'{q}_{role}{_STAT_SUFFIX[k]}'
            for role in AIR_ROLES for q in QUANTITIES for k in STAT_KEYS]
    return cols + [N_AIR_SAMPLES]


def live_log_air_columns() -> list[str]:
    """
    Air columns of the live log: ``rh_<role>``, ``airT_<role>`` per role.

    Instantaneous snapshots (no statistics); ``iso_time`` follows them as the
    file's last column.

    Returns
    -------
    list of str
    """
    return [f'{q}_{role}' for role in AIR_ROLES for q in QUANTITIES]


# =============================================================================
# ========================= per-collection statistics =========================
# =============================================================================
def compute_air_stats(samples: list[dict[str, AirReading]]
                      ) -> tuple[dict[str, dict[str, dict]], int]:
    """
    Reduce 1-s air samples taken during one collection to statistics.

    Parameters
    ----------
    samples : list of dict of str -> AirReading
        One ``PhidgetController.read()`` result per second of the collection.

    Returns
    -------
    stats : dict
        ``{role: {'rh': {mean, std, min, max, n}, 'airT': {...}}}`` for every
        role seen.  NaN readings (detached / stale) are excluded; a quantity
        with no valid sample has blank ('') statistics and n = 0.  ``std``
        uses ddof = 1 and is 0.0 for a single sample, as for the multimeter.
    n_samples : int
        The largest per-quantity count -- the ``n_air_samples`` value.
    """
    values: dict[str, dict[str, list[float]]] = {}
    for sample in samples:
        for role, r in sample.items():
            per_role = values.setdefault(role, {q: [] for q in QUANTITIES})
            per_role['rh'].append(r.rh_pct)
            per_role['airT'].append(r.air_temp_c)

    stats: dict[str, dict[str, dict]] = {}
    n_max = 0
    for role, per_role in values.items():
        stats[role] = {}
        for q, vals in per_role.items():
            arr = np.asarray(vals, dtype=float)
            valid = arr[~np.isnan(arr)]
            n = int(valid.size)
            n_max = max(n_max, n)
            if n == 0:
                stats[role][q] = {'mean': '', 'std': '', 'min': '', 'max': '', 'n': 0}
                continue
            stats[role][q] = {
                'mean': float(valid.mean()),
                'std':  float(valid.std(ddof=1)) if n > 1 else 0.0,
                'min':  float(valid.min()),
                'max':  float(valid.max()),
                'n':    n,
            }
    return stats, n_max


def air_stats_row(stats: dict[str, dict[str, dict]], n_samples: int) -> dict[str, str]:
    """
    Measurement-info cells for *stats*, formatted like the multimeter's.

    Parameters
    ----------
    stats : dict
        From :func:`compute_air_stats` (may be empty).
    n_samples : int
        From :func:`compute_air_stats`.

    Returns
    -------
    dict of str -> str
        One entry per column of :func:`measurement_info_columns`; '' where no
        value exists.
    """
    row = {c: '' for c in measurement_info_columns()}
    for role, per_role in stats.items():
        for q, s in per_role.items():
            for k in STAT_KEYS:
                v = s.get(k, '')
                if isinstance(v, float) and not math.isnan(v):
                    row[f'{q}_{role}{_STAT_SUFFIX[k]}'] = f'{v:.4f}'
    row[N_AIR_SAMPLES] = str(n_samples) if stats else ''
    return row


def parse_air_stats(row: dict) -> dict[str, dict[str, dict]]:
    """
    Air statistics from a measurement-info row (``csv.DictReader``).

    Rows written before air monitoring existed have no air columns and give
    an empty dict.

    Parameters
    ----------
    row : dict

    Returns
    -------
    dict
        Same shape as :func:`compute_air_stats` (without ``n``), only for
        roles with at least one value.
    """
    stats: dict[str, dict[str, dict]] = {}
    for role in AIR_ROLES:
        per_role: dict[str, dict] = {}
        for q in QUANTITIES:
            s = {}
            for k in STAT_KEYS:
                raw = (row.get(f'{q}_{role}{_STAT_SUFFIX[k]}') or '').strip()
                try:
                    s[k] = float(raw)
                except ValueError:
                    s[k] = ''
            if any(isinstance(v, float) for v in s.values()):
                per_role[q] = s
        if per_role:
            stats[role] = per_role
    return stats


# =============================================================================
# ================================ live log ===================================
# =============================================================================
def air_snapshot_cells(readings: dict[str, AirReading] | None) -> dict[str, str]:
    """
    Live-log cells for one instantaneous air snapshot.

    Parameters
    ----------
    readings : dict of str -> AirReading, or None
        ``PhidgetController.read()``; None gives all-blank cells.

    Returns
    -------
    dict of str -> str
        One entry per column of :func:`live_log_air_columns`; NaN -> ''.
    """
    cells = {c: '' for c in live_log_air_columns()}
    for role, r in (readings or {}).items():
        for q, v in (('rh', r.rh_pct), ('airT', r.air_temp_c)):
            key = f'{q}_{role}'
            if key in cells and not math.isnan(v):
                cells[key] = f'{v:.2f}'
    return cells


def iso_time(ts: datetime) -> str:
    """Live-log ``iso_time`` cell: local time with UTC offset, whole seconds."""
    return ts.astimezone().isoformat(timespec='seconds')


# =============================================================================
# ===================== header-upgrading CSV append ===========================
# =============================================================================
def read_header(path: Path) -> list[str] | None:
    """First row of *path*, or None if the file is missing or empty."""
    try:
        with open(path, 'r', newline='') as fh:
            return next(csv.reader(fh), None)
    except FileNotFoundError:
        return None


def upgrade_header(path: Path, wanted: list[str]) -> list[str]:
    """
    Ensure *path*'s header contains every column of *wanted*.

    Missing columns are appended after the existing ones -- existing columns
    never move -- and every existing row is padded with blanks.  The file is
    rewritten through a temporary file in the same folder and swapped in with
    ``os.replace``, so an interruption leaves either the old or the new file,
    never a truncated one.

    Parameters
    ----------
    path : Path
        Existing CSV file with a header row.
    wanted : list of str
        Columns that must be present.

    Returns
    -------
    list of str
        The file's header after the upgrade (unchanged if nothing was
        missing).
    """
    with open(path, 'r', newline='') as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        rows = list(reader)
    missing = [c for c in wanted if c not in header]
    if not missing:
        return header
    new_header = header + missing
    # Short rows (blank trailing cells written by an older version) are padded
    # to the old width first, so values stay aligned under their columns.
    padded = [r + [''] * (len(new_header) - len(r)) for r in rows]
    _replace_file(path, new_header, padded)
    return new_header


def rewrite_rows(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    """
    Replace the whole content of *path* with *header* and *rows*.

    Used when a row is overwritten in place (re-collection of a sample).
    Written through a temporary file and ``os.replace``, like
    :func:`upgrade_header`.

    Parameters
    ----------
    path : Path
    header : list of str
        Column order; must contain every key of every row.
    rows : list of dict of str -> str
    """
    _replace_file(path, header, [[r.get(c, '') for c in header] for r in rows])


def _replace_file(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write *header* + *rows* to a temp file beside *path*, then swap it in."""
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', newline='') as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def append_rows(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    """
    Append *rows* to a CSV, creating it or upgrading its header as needed.

    Parameters
    ----------
    path : Path
        Target file.
    rows : list of dict of str -> str
        Cells by column name.  Columns of the file not present in a row are
        written blank.
    columns : list of str
        This writer's full column list, in order: used as the header of a new
        file, and appended (missing ones only) to an existing file's header.

    Raises
    ------
    ValueError
        If a row has a key outside *columns* -- a programming error that would
        otherwise write a cell nobody can name.
    """
    for r in rows:
        extra = set(r) - set(columns)
        if extra:
            raise ValueError(f"Row keys not in the column list: {sorted(extra)}")
    header = read_header(path)
    if header is None:
        header = list(columns)
        with open(path, 'w', newline='') as fh:
            csv.writer(fh).writerow(header)
    elif any(c not in header for c in columns):
        header = upgrade_header(path, columns)
    with open(path, 'a', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=header, restval='', extrasaction='raise')
        writer.writerows(rows)
