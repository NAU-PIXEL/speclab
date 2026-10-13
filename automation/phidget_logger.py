"""
Long-term background logger for the Phidget air sensors.

Runs unattended (Task Scheduler, as SYSTEM, at startup, no window) and writes
one summary row per interval -- per role: mean, min and max of RH and air
temperature, and the number of valid 1-s samples -- to daily CSV files in
``phidgets.longterm.directory``.  The max column is what keeps a ~1-min door
event visible in a 1-min file.

Reads the sensors through :mod:`speclab.automation.phidgets`, the same driver
AutomateFTIR uses, so both see the sensors through the Phidget Network Server
at the one configured ``data_interval_ms``.

File format
-----------
``phidget_longterm_YYYYMMDD.csv``, ``#``-prefixed header lines (read with
``pandas.read_csv(path, comment='#')``), then::

    iso_time, rh_<role>, rh_<role>_min, rh_<role>_max,
              airT_<role>, airT_<role>_min, airT_<role>_max, n_<role>, ...

for each bound role in ``utils.AIR_ROLES`` order.  ``iso_time`` is the START
of the interval, local time with UTC offset; intervals are aligned to the
clock (every 60 s row covers hh:mm:00-hh:mm:59).  Values are raw, uncorrected.

- No row for an interval: the logger was not running.
- ``n_<role>`` = 0 (values blank): running, but that sensor delivered nothing.
- A partial first or last interval has a smaller ``n``.

If the role -> unit/port mapping changes, a new file is started (``_b``,
``_c`` ...) rather than mixing mappings under one header.

``iso_time`` is unique and increasing within a file.  A clean stop writes the
partial interval in progress; a process killed by Task Scheduler loses it.  A
restart within an interval already written skips its own first, partial
interval rather than write a second row with the same timestamp.

Usage
-----
    pythonw -m speclab.automation.phidget_logger
    python  -m speclab.automation.phidget_logger --directory <tmp> --interval 10 --duration 120

Exits immediately (code 0) when the ``phidgets`` config section is absent or
``enabled: false`` -- that is how the logger is switched off.
"""

import argparse
import logging
import logging.handlers
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import __version__
from ..utils import AIR_ROLES
from .settings import load_instrument_config, InstrumentConfigError
from .phidgets import PhidgetController, controller_from_config

# Seconds between sensor reads.  The driver caches values, so a read is cheap;
# 1 s gives 60 samples per minute while staying far below the 250 ms device
# rate, so samples are not repeats of one another in a quiet minute.
_SAMPLE_PERIOD_S = 1.0

# Retry cadence when the library or server is not usable yet (e.g. at boot).
_RECONNECT_S = 60.0

_STATUS_LOG = 'phidget_logger.log'


# =============================================================================
# ============================== interval stats ===============================
# =============================================================================
class _IntervalAccumulator:
    """
    Collect 1-s samples for one interval and reduce them to one CSV row.

    A sample counts for a role only when BOTH RH and temperature are valid,
    so ``n`` means the same thing for every column of that role.
    """

    def __init__(self, roles: list[str]) -> None:
        self._roles = roles
        self._rh: dict[str, list[float]] = {r: [] for r in roles}
        self._t: dict[str, list[float]] = {r: [] for r in roles}

    def add(self, readings: dict) -> None:
        for role in self._roles:
            r = readings.get(role)
            if r is None or math.isnan(r.rh_pct) or math.isnan(r.air_temp_c):
                continue
            self._rh[role].append(r.rh_pct)
            self._t[role].append(r.air_temp_c)

    def has_samples(self) -> bool:
        return any(self._rh[r] for r in self._roles)

    def row(self, start: datetime) -> list[str]:
        out = [start.isoformat(timespec='seconds')]
        for role in self._roles:
            rh = np.asarray(self._rh[role])
            t = np.asarray(self._t[role])
            if rh.size == 0:
                out += [''] * 6 + ['0']
                continue
            out += [f'{rh.mean():.3f}', f'{rh.min():.2f}', f'{rh.max():.2f}',
                    f'{t.mean():.3f}', f'{t.min():.2f}', f'{t.max():.2f}',
                    str(rh.size)]
        return out


def columns(roles: list[str]) -> list[str]:
    """
    CSV column names for the bound *roles*.

    Parameters
    ----------
    roles : list of str
        Bound roles, in ``utils.AIR_ROLES`` order.

    Returns
    -------
    list of str
    """
    cols = ['iso_time']
    for role in roles:
        cols += [f'rh_{role}', f'rh_{role}_min', f'rh_{role}_max',
                 f'airT_{role}', f'airT_{role}_min', f'airT_{role}_max',
                 f'n_{role}']
    return cols


# =============================================================================
# ================================ daily files ================================
# =============================================================================
class _DailyWriter:
    """
    Append rows to the day's file, opening a new one at midnight or when the
    sensor mapping no longer matches the file's header.

    Timestamps are kept unique and increasing: a row whose interval start is
    not later than the file's last row is skipped.  That happens when the
    logger restarts within the interval it last wrote (the restart's first,
    partial interval is dropped) or if the clock is set back.
    """

    def __init__(self, directory: Path, roles: list[str], header_lines: list[str],
                 mapping_line: str) -> None:
        self._dir = directory
        self._roles = roles
        self._header_lines = header_lines
        self._mapping_line = mapping_line
        self._path: Path | None = None
        self._day: str | None = None
        self._last: datetime | None = None

    @property
    def path(self) -> Path | None:
        return self._path

    def write(self, start: datetime, row: list[str]) -> None:
        day = start.strftime('%Y%m%d')
        if day != self._day:
            self._path = self._select_file(day)
            self._day = day
            self._last = _last_timestamp(self._path)
        if self._last is not None and start <= self._last:
            logging.info("Skipping interval %s: not after the last row in %s (%s)",
                         start.isoformat(timespec='seconds'), self._path.name,
                         self._last.isoformat(timespec='seconds'))
            return
        with open(self._path, 'a', encoding='utf-8', newline='') as fh:
            fh.write(','.join(row) + '\n')
        self._last = start

    def _select_file(self, day: str) -> Path:
        """Today's file whose mapping matches; a new suffixed file otherwise."""
        for suffix in [''] + [f'_{c}' for c in 'bcdefghijklmnopqrstuvwxyz']:
            path = self._dir / f'phidget_longterm_{day}{suffix}.csv'
            if not path.exists():
                self._create(path)
                return path
            if self._mapping_matches(path):
                logging.info("Appending to %s", path.name)
                return path
        raise RuntimeError(f"More than 26 mapping changes on {day} in {self._dir}")

    def _mapping_matches(self, path: Path) -> bool:
        try:
            with open(path, encoding='utf-8') as fh:
                for line in fh:
                    if not line.startswith('#'):
                        return False
                    if line.rstrip('\n') == self._mapping_line:
                        return True
        except OSError as exc:
            logging.warning("Could not read %s (%s); starting a new file", path, exc)
        return False

    def _create(self, path: Path) -> None:
        with open(path, 'w', encoding='utf-8', newline='') as fh:
            for line in self._header_lines:
                fh.write(line + '\n')
            fh.write(','.join(columns(self._roles)) + '\n')
        logging.info("Started %s", path.name)


def _last_timestamp(path: Path) -> datetime | None:
    """
    Interval start of the last data row in *path*, or None if there is none.

    Reads only the file's tail: a day at 60 s is ~400 KB, and this runs once
    per file selection.
    """
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 8192))
            tail = fh.read().decode('utf-8', errors='replace')
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        first = line.split(',', 1)[0].strip()
        if not first or first.startswith('#') or first == 'iso_time':
            continue
        try:
            return datetime.fromisoformat(first)
        except ValueError:
            continue    # torn last line from a killed process; look further back
    return None


def _header(section: dict, roles: list[str], interval_s: float) -> tuple[list[str], str]:
    """Header comment lines and the mapping line used to match files."""
    hubs = section['hubs']
    mapping = '; '.join(
        f"{role}={section['sensors'][role]['unit']}@"
        f"{hubs[section['sensors'][role]['hub']]['serial']}:{section['sensors'][role]['port']}"
        for role in roles)
    mapping_line = f'# mapping: {mapping}'
    lines = [
        '# speclab Phidget long-term air log',
        f'# software: speclab {__version__} (automation/phidget_logger.py)',
        f'# summary_interval_s: {interval_s:g}; sample_period_s: {_SAMPLE_PERIOD_S:g}; '
        f"data_interval_ms: {section['data_interval_ms']}; stale_after_s: {section['stale_after_s']}",
        mapping_line,
        '# iso_time = START of interval (local, with UTC offset). Per role: mean, min, max of',
        '# rh (%RH) and airT (deg C), n = valid 1-s samples. RAW, UNCORRECTED values.',
        '# n = 0 -> sensor gave no data; missing interval -> logger not running.',
    ]
    return lines, mapping_line


# =============================================================================
# ================================== main loop ================================
# =============================================================================
def run(section: dict, directory: Path, interval_s: float,
        duration_s: float | None = None) -> None:
    """
    Log until killed (or for *duration_s*, for testing).

    Parameters
    ----------
    section : dict
        Validated, enabled ``phidgets`` config section.
    directory : Path
        Output directory (created if missing).
    interval_s : float
        Summary interval, seconds.
    duration_s : float or None
        Stop after this long; None = run forever.
    """
    roles = [r for r in AIR_ROLES if r in section['sensors']]
    header_lines, mapping_line = _header(section, roles, interval_s)
    writer = _DailyWriter(directory, roles, header_lines, mapping_line)

    controller: PhidgetController = controller_from_config(section)
    next_connect = 0.0
    t_stop = None if duration_s is None else time.monotonic() + duration_s

    bucket: int | None = None
    acc = _IntervalAccumulator(roles)
    next_sample = time.monotonic()

    while t_stop is None or time.monotonic() < t_stop:
        now_mono = time.monotonic()
        if not controller.connected and now_mono >= next_connect:
            if not controller.connect():
                logging.warning("Not connected (%s); retrying in %.0f s",
                                controller.unavailable_reason, _RECONNECT_S)
                next_connect = now_mono + _RECONNECT_S

        # Buckets come from the wall clock so intervals align to hh:mm:00;
        # the sampling cadence comes from the monotonic clock.
        epoch = time.time()
        b = int(epoch // interval_s)
        if bucket is None:
            bucket = b
        elif b != bucket:
            start = datetime.fromtimestamp(bucket * interval_s).astimezone()
            try:
                writer.write(start, acc.row(start))
            except OSError as exc:
                logging.error("✗ Could not write %s: %s", writer.path, exc)
            bucket, acc = b, _IntervalAccumulator(roles)

        controller.log_events()
        acc.add(controller.read() if controller.connected else {})

        next_sample += _SAMPLE_PERIOD_S
        delay = next_sample - time.monotonic()
        if delay < -_SAMPLE_PERIOD_S:
            # Fell behind (e.g. the PC was suspended): resynchronise rather
            # than burst-sample to catch up.
            next_sample = time.monotonic() + _SAMPLE_PERIOD_S
            delay = _SAMPLE_PERIOD_S
        time.sleep(max(0.0, delay))

    # Clean stop: keep the partial interval rather than discard it.  (A kill
    # from Task Scheduler never reaches here; that loses at most one interval.)
    if bucket is not None and acc.has_samples():
        start = datetime.fromtimestamp(bucket * interval_s).astimezone()
        try:
            writer.write(start, acc.row(start))
        except OSError as exc:
            logging.error("✗ Could not write %s: %s", writer.path, exc)
    controller.disconnect()


def _setup_logging(directory: Path, console: bool) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s  %(levelname)-7s %(message)s', '%Y-%m-%d %H:%M:%S')
    fh = logging.handlers.RotatingFileHandler(
        directory / _STATUS_LOG, maxBytes=1_000_000, backupCount=5, encoding='utf-8')
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if console:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.  Returns the process exit code."""
    ap = argparse.ArgumentParser(description="speclab Phidget long-term air logger")
    ap.add_argument('--config', type=Path, default=None,
                    help='instrument config file (default: package instrument_config.yaml)')
    ap.add_argument('--directory', type=Path, default=None,
                    help='override phidgets.longterm.directory (testing)')
    ap.add_argument('--interval', type=float, default=None,
                    help='override phidgets.longterm.summary_interval_s (testing)')
    ap.add_argument('--duration', type=float, default=None,
                    help='stop after this many seconds (testing); default: run forever')
    args = ap.parse_args(argv)

    # pythonw has no console: sys.stdout is None there.
    console = sys.stdout is not None

    try:
        if args.config is not None and not args.config.exists():
            raise InstrumentConfigError(f"{args.config}: no such file")
        cfg, first_run = load_instrument_config(args.config)
    except InstrumentConfigError as exc:
        # No directory to log into yet; stderr is all there is.
        print(f"phidget_logger: configuration error: {exc}", file=sys.stderr)
        return 2
    if first_run:
        print("phidget_logger: instrument_config.yaml was just created from the "
              "template; configure it first", file=sys.stderr)
        return 2

    section = cfg.get('phidgets')
    if not section or not section.get('enabled'):
        print("phidget_logger: phidgets section absent or disabled; nothing to do")
        return 0

    directory = args.directory or section['longterm']['directory']
    interval_s = args.interval or float(section['longterm']['summary_interval_s'])
    directory.mkdir(parents=True, exist_ok=True)
    _setup_logging(directory, console)
    logging.info("Phidget long-term logger starting: speclab %s, interval %g s, -> %s",
                 __version__, interval_s, directory)
    try:
        run(section, directory, interval_s, args.duration)
    except Exception:
        logging.exception("✗ Logger crashed")
        return 1
    logging.info("Phidget long-term logger stopped")
    return 0


if __name__ == '__main__':
    sys.exit(main())
