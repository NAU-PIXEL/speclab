"""
Baseline drift logger for Phidget HUM1001 humidity/temperature sensors.

Records every attached sensor to a CSV (in the current directory unless
``--out`` is given) and prints a summary on
exit, including the pairwise offset matrix needed to separate genuine spatial
gradients from unit-to-unit bias.

Intended runs
-------------
1. **Co-location** — all units together on the bench for ~1 h.  Any spread in
   the readings is instrumental, because the units share one environment.  The
   resulting offset matrix is the reference for every later measurement.

2. **Purged enclosure** — the same units in a volume known to be dry.  This
   establishes the dry-end behaviour, and specifically whether a unit *pegs*
   at exactly 0.0000 %RH (no information below its zero offset) or continues
   to resolve small excursions.

Usage
-----
    python tools/phidgets/phidget_baseline.py --duration 3600 --label "bench co-location"
    python tools/phidgets/phidget_baseline.py --duration 3600 --label "enclosure purged"

Ctrl-C stops early and still writes the summary; rows are flushed as they are
written, so an interrupted run keeps everything recorded up to that point.

Reads through the Phidget Network Server by default, alongside the long-term
logger and AutomateFTIR, at the fleet-wide DataInterval (never changed from
here); ``--local --data-interval MS`` only with the server stopped.  See
phidget_discover.py.

Sensor identity
---------------
VINT devices do not carry their own serial number -- ``getDeviceSerialNumber``
returns the *hub's* serial, and ``getDeviceID`` is a device-type constant.  A
unit is therefore identified solely by ``(hub serial, hub port)``.  Physically
label the sensors and keep each on its own port, or the offset matrix from run
1 will not apply to run 2.
"""

import argparse
import csv
import logging
import math
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from Phidget22.PhidgetException import PhidgetException

# The tools live together in tools/phidgets/, which is sys.path[0] when this file is run
# directly, so the discovery machinery is reused rather than duplicated.
from phidget_discover import (add_connection_args, connect, enumerate_channels,
                              no_channels_hint, open_channel)
from phidget_label import load_map, _DEFAULT_MAP

_HUMIDITY_CLASS    = 'PhidgetHumiditySensor'
_TEMPERATURE_CLASS = 'PhidgetTemperatureSensor'

# A reading older than this is reported as NaN rather than as a stale value.
# Generous relative to the sampling interval: the point is to catch a detached
# or wedged sensor over an hour, not to police jitter.
_STALE_FACTOR = 5.0
_STALE_FLOOR_S = 10.0


# Windows consoles default to a legacy code page; force UTF-8 so the status
# symbols below cannot raise UnicodeEncodeError partway through a long run.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8')
    except (AttributeError, OSError):
        pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-7s %(message)s',
    datefmt='%H:%M:%S',
)


# =============================================================================
# ========================= psychrometric conversions =========================
# =============================================================================
# Magnus/Sonntag coefficients over liquid water, WMO-recommended form.
# Valid roughly -45 to +60 C, which covers every location in this system.
_MAGNUS_A = 6.112      # hPa
_MAGNUS_B = 17.62      # dimensionless
_MAGNUS_C = 243.12     # degrees C

# Water vapour gas constant, J/(kg K); the 1e5 folds hPa->Pa and kg->g.
_RV = 461.5


def saturation_vapour_pressure_hpa(temp_c: float) -> float:
    """
    Saturation vapour pressure over liquid water.

    Parameters
    ----------
    temp_c : float
        Air temperature, degrees C.

    Returns
    -------
    float
        Saturation vapour pressure, hPa.  NaN if *temp_c* is NaN.
    """
    if math.isnan(temp_c):
        return float('nan')
    return _MAGNUS_A * math.exp(_MAGNUS_B * temp_c / (_MAGNUS_C + temp_c))


def dewpoint_c(rh_pct: float, temp_c: float) -> float:
    """
    Dewpoint temperature from relative humidity and air temperature.

    Parameters
    ----------
    rh_pct : float
        Relative humidity, percent.
    temp_c : float
        Air temperature, degrees C.

    Returns
    -------
    float
        Dewpoint, degrees C.  NaN when *rh_pct* is zero or negative.

    Notes
    -----
    The Magnus inversion takes ``ln(RH/100)``, which diverges at RH = 0.  A
    HUM1001 in a purged volume can and does report exactly 0.0000 %RH -- the
    driver clamps at its ``MinHumidity`` of 0 -- so this case is expected
    rather than exceptional, and returns NaN instead of raising.
    """
    if math.isnan(rh_pct) or math.isnan(temp_c) or rh_pct <= 0.0:
        return float('nan')
    gamma = math.log(rh_pct / 100.0) + _MAGNUS_B * temp_c / (_MAGNUS_C + temp_c)
    return _MAGNUS_C * gamma / (_MAGNUS_B - gamma)


def absolute_humidity_gm3(rh_pct: float, temp_c: float) -> float:
    """
    Absolute humidity (water vapour mass per unit volume).

    Parameters
    ----------
    rh_pct : float
        Relative humidity, percent.
    temp_c : float
        Air temperature, degrees C.

    Returns
    -------
    float
        Absolute humidity, g/m^3.  Zero when *rh_pct* is zero; NaN if either
        input is NaN.

    Notes
    -----
    Unlike :func:`dewpoint_c` this is well behaved at RH = 0, but it is also
    near-linear in RH at fixed temperature and so adds no sensitivity at the
    dry end.  Its value is comparing locations at *different* temperatures.
    """
    if math.isnan(rh_pct) or math.isnan(temp_c):
        return float('nan')
    e_hpa = (rh_pct / 100.0) * saturation_vapour_pressure_hpa(temp_c)
    return 1e5 * e_hpa / (_RV * (temp_c + 273.15))


# =============================================================================
# ================================ sensor unit ================================
# =============================================================================
@dataclass
class SensorUnit:
    """
    One physical HUM1001, holding its paired humidity and temperature channels.

    Attributes
    ----------
    key : str
        Short identifier used for CSV column suffixes.  Prefers the device
        label (durable, stored in the unit's own flash, survives re-porting);
        falls back to ``'p<port>'`` when the unit is unlabelled.
    serial : int
        Hub serial number -- shared by every VINT device on that hub, so it
        identifies the hub, never the sensor.
    hub_port : int
        VINT port index.  Recorded alongside the label so a run can still be
        traced back to a physical cable, but it is not the identity.
    sku : str
        Device SKU, e.g. ``'HUM1001'``.
    label : str
        Device label read from flash; empty when the unit is unlabelled.
    """

    key:      str
    serial:   int
    hub_port: int
    sku:      str
    label:    str = ''
    _rh_ch:   object | None = field(default=None, repr=False)
    _t_ch:    object | None = field(default=None, repr=False)
    _last_rh_event: float   = field(default=0.0, repr=False)
    _last_t_event:  float   = field(default=0.0, repr=False)

    def attach_handlers(self) -> None:
        """
        Register change handlers used purely as a liveness heartbeat.

        Values themselves are taken from the getters, which return the driver's
        cached sample and cost roughly a microsecond.  The handlers exist only
        to timestamp the last arrival, so a channel that is attached but no
        longer producing data can be distinguished from one that is simply
        reporting an unchanging value.
        """
        def _rh_handler(_ch, _value) -> None:
            self._last_rh_event = time.monotonic()

        def _t_handler(_ch, _value) -> None:
            self._last_t_event = time.monotonic()

        if self._rh_ch is not None:
            self._rh_ch.setOnHumidityChangeHandler(_rh_handler)
            # Trigger 0 fires every DataInterval regardless of change, which is
            # what makes the heartbeat meaningful in a stable environment.
            # Through the server this is a shared device setting too; 0 is the
            # value automation/phidgets.py applies, so nothing changes.
            self._rh_ch.setHumidityChangeTrigger(0.0)
            self._last_rh_event = time.monotonic()
        if self._t_ch is not None:
            self._t_ch.setOnTemperatureChangeHandler(_t_handler)
            self._t_ch.setTemperatureChangeTrigger(0.0)
            self._last_t_event = time.monotonic()

    def sample(self, stale_after_s: float) -> dict[str, float]:
        """
        Read the current values and derive the psychrometric quantities.

        Parameters
        ----------
        stale_after_s : float
            Age beyond which a reading is reported as NaN.

        Returns
        -------
        dict
            Keys ``rh``, ``airT``, ``absH``, ``dewpt``, ``age``.  Any channel
            that is detached, erroring, or stale yields NaN rather than raising,
            so a single failed sensor cannot end an overnight run.
        """
        now = time.monotonic()
        nan = float('nan')

        rh = nan
        if self._rh_ch is not None and (now - self._last_rh_event) <= stale_after_s:
            try:
                rh = self._rh_ch.getHumidity()
            except PhidgetException:
                rh = nan

        airt = nan
        if self._t_ch is not None and (now - self._last_t_event) <= stale_after_s:
            try:
                airt = self._t_ch.getTemperature()
            except PhidgetException:
                airt = nan

        age = now - min(self._last_rh_event, self._last_t_event)
        return {
            'rh':    rh,
            'airT':  airt,
            'absH':  absolute_humidity_gm3(rh, airt),
            'dewpt': dewpoint_c(rh, airt),
            'age':   age,
        }

    def close(self) -> None:
        """Close both channels, ignoring errors from an already-detached unit."""
        for ch in (self._rh_ch, self._t_ch):
            if ch is not None:
                try:
                    ch.close()
                except PhidgetException:
                    pass


def build_units(entries: list[dict], data_interval_ms: int | None,
                port_map: dict[int, str] | None = None) -> list[SensorUnit]:
    """
    Group enumerated channels into physical units and open them.

    Parameters
    ----------
    entries : list of dict
        Output of :func:`phidget_discover.enumerate_channels`.
    data_interval_ms : int or None
        Sampling interval to set (local mode only); None keeps the device's.
    port_map : dict or None, optional
        Hub port -> physical unit label, from ``phidget_label.py``.  Columns
        are keyed by this when available; ports absent from the map fall back
        to ``p<port>``, which is not durable across re-cabling.

    Returns
    -------
    list of SensorUnit
        One entry per ``(serial, hub_port)`` that exposed at least one sensor
        channel, sorted by port.  Units whose channels all failed to open are
        omitted, with the failure logged.
    """
    grouped: dict[tuple[int, int], list[dict]] = {}
    for e in entries:
        if e['class_name'] in (_HUMIDITY_CLASS, _TEMPERATURE_CLASS):
            grouped.setdefault((e['serial'], e['hub_port']), []).append(e)

    units: list[SensorUnit] = []
    for (serial, port), chans in sorted(grouped.items()):
        label = (port_map or {}).get(port, '')
        # Column suffixes must be CSV- and identifier-safe.
        safe = re.sub(r'[^A-Za-z0-9_.-]', '_', label)
        unit = SensorUnit(key=safe or f'p{port}', serial=serial, hub_port=port,
                          sku=chans[0]['sku'], label=label)
        for e in chans:
            try:
                ch = open_channel(e, data_interval_ms)
            except PhidgetException as exc:
                logging.error("✗ port %d %s: %s", port, e['class_name'], exc.details)
                continue
            if e['class_name'] == _HUMIDITY_CLASS:
                unit._rh_ch = ch
            else:
                unit._t_ch = ch

        if unit._rh_ch is None and unit._t_ch is None:
            continue
        unit.attach_handlers()
        interval = (unit._rh_ch or unit._t_ch).getDataInterval()
        ident = unit.label or '(UNLABELLED — identity is the port only)'
        logging.info("✓ %-10s %s  hub %d port %d  %s  (interval %d ms)",
                     unit.key, unit.sku, serial, port, ident, interval)
        units.append(unit)

    return units


# =============================================================================
# ================================= logging ===================================
# =============================================================================
def run(units: list[SensorUnit], duration_s: float, interval_s: float,
        out_path: Path, label: str, status_every_s: float = 60.0) -> np.ndarray:
    """
    Sample every unit on a fixed cadence and stream rows to CSV.

    Parameters
    ----------
    units : list of SensorUnit
        Opened units to log.
    duration_s : float
        Total run length.
    interval_s : float
        Sampling cadence.  The loop uses an absolute deadline per row so the
        cadence does not drift over a long run.
    out_path : Path
        CSV destination.
    label : str
        Free-text note recorded in the file header, e.g. which run this is.
    status_every_s : float, optional
        Console status cadence.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_rows, n_units, 2)`` holding RH and air temperature,
        used for the summary.  Rows recorded before an early interrupt are
        included.
    """
    stale_after = max(_STALE_FLOOR_S, _STALE_FACTOR * interval_s)
    fields = ['iso_time', 'elapsed_s']
    for u in units:
        fields += [f'rh_{u.key}', f'airT_{u.key}',
                   f'absH_{u.key}', f'dewpt_{u.key}', f'age_{u.key}']

    collected: list[list[float]] = []
    t0 = time.monotonic()
    next_row = t0
    next_status = t0 + status_every_s
    t_end = t0 + duration_s

    with out_path.open('w', newline='', encoding='utf-8') as fh:
        fh.write(f"# phidget_baseline.py\n")
        fh.write(f"# label: {label}\n")
        fh.write(f"# started: {datetime.now().isoformat(timespec='seconds')}\n")
        fh.write(f"# duration_s: {duration_s}  interval_s: {interval_s}\n")
        for u in units:
            fh.write(f"# unit {u.key}: {u.sku} mapped_label={u.label or '(none)'} "
                     f"hub_serial={u.serial} hub_port={u.hub_port}\n")
        fh.write("# NOTE: VINT devices have no serial of their own -- hub_serial is\n")
        fh.write("#       the HUB's, shared by every unit on it. Flash labels are\n")
        fh.write("#       not writable on this hardware (EPHIDGET_UNEXPECTED, 20),\n")
        fh.write("#       so the unit names above are OPERATOR-ASSERTED via the\n")
        fh.write("#       port map and are only as good as the physical marking\n")
        fh.write("#       on each sensor. They are NOT hardware-verified.\n")
        if any(not u.label for u in units):
            fh.write("# WARNING: unmapped unit(s) -- those columns are keyed by PORT\n")
            fh.write("#          and will not survive a cable move.\n")

        writer = csv.writer(fh)
        writer.writerow(fields)

        try:
            while time.monotonic() < t_end:
                now = time.monotonic()
                if now < next_row:
                    time.sleep(min(next_row - now, 0.25))
                    continue
                next_row += interval_s

                elapsed = time.monotonic() - t0
                row: list = [datetime.now().isoformat(timespec='milliseconds'),
                             f'{elapsed:.3f}']
                pair: list[float] = []
                for u in units:
                    s = u.sample(stale_after)
                    # Full precision in the file; the summary does the rounding.
                    row += [repr(s['rh']), repr(s['airT']), repr(s['absH']),
                            repr(s['dewpt']), f"{s['age']:.2f}"]
                    pair += [s['rh'], s['airT']]
                writer.writerow(row)
                fh.flush()   # an interrupted overnight run keeps its data
                collected.append(pair)

                if time.monotonic() >= next_status:
                    next_status += status_every_s
                    cells = ' | '.join(
                        f"{u.key} {pair[2 * i]:6.2f}%RH {pair[2 * i + 1]:5.2f}C"
                        for i, u in enumerate(units))
                    remain = max(0.0, t_end - time.monotonic())
                    logging.info("t+%5.0fs (%4.0fs left)  %s", elapsed, remain, cells)

        except KeyboardInterrupt:
            logging.warning("Interrupted — closing channels and summarising.")

    arr = np.asarray(collected, dtype=float)
    if arr.size:
        arr = arr.reshape(len(collected), len(units), 2)
    return arr


# =============================================================================
# ================================= summary ===================================
# =============================================================================
def summarise(units: list[SensorUnit], data: np.ndarray) -> None:
    """
    Print per-unit statistics and the pairwise offset matrices.

    Parameters
    ----------
    units : list of SensorUnit
        Units in the same order as the second axis of *data*.
    data : np.ndarray
        Shape ``(n_rows, n_units, 2)``; last axis is (RH %, air temperature C).

    Notes
    -----
    The offset matrices are the point of the co-location run: entry ``[i, j]``
    is ``mean_i - mean_j``.  With every unit in one environment those numbers
    are instrumental bias, and subtracting them afterwards is what makes a
    3 %RH difference between two mounted sensors interpretable as a real
    gradient rather than as unit-to-unit spread.
    """
    if data.size == 0:
        logging.warning("No rows recorded; nothing to summarise.")
        return

    keys = [u.key for u in units]
    rh, airt = data[:, :, 0], data[:, :, 1]

    print(f"\n{'':-^78}")
    print(f"Samples: {data.shape[0]}    Units: {len(units)}")
    print(f"{'':-^78}")
    print(f"{'unit':<6} {'n':>6} {'RH mean':>9} {'RH sd':>8} {'RH min':>8} "
          f"{'RH max':>8} {'T mean':>8} {'T sd':>7}")
    for i, k in enumerate(keys):
        col_rh, col_t = rh[:, i], airt[:, i]
        n = int(np.count_nonzero(~np.isnan(col_rh)))
        print(f"{k:<6} {n:>6} {np.nanmean(col_rh):>9.3f} {np.nanstd(col_rh):>8.4f} "
              f"{np.nanmin(col_rh):>8.3f} {np.nanmax(col_rh):>8.3f} "
              f"{np.nanmean(col_t):>8.3f} {np.nanstd(col_t):>7.4f}")

    # Dry-end diagnosis.  A unit reporting exactly 0.0 for every sample is
    # clamped at MinHumidity and carries no information below its zero offset;
    # by value alone that is indistinguishable from a dead channel.
    pegged = [k for i, k in enumerate(keys)
              if np.all(np.nan_to_num(rh[:, i], nan=-1.0) == 0.0)]
    near_floor = [k for i, k in enumerate(keys)
                  if k not in pegged and np.nanmean(rh[:, i]) < 1.0]
    if pegged:
        print(f"\n  ** PEGGED at 0.0000 %RH (no dry-end information): "
              f"{', '.join(pegged)}")
    if near_floor:
        print(f"\n  near floor (<1 %RH) but still resolving: {', '.join(near_floor)}")

    # Pairwise offsets, vectorised: means[:, None] - means[None, :].
    for name, block, unit_str in (('RH', rh, '%RH'), ('air T', airt, 'C')):
        means = np.nanmean(block, axis=0)
        offsets = means[:, None] - means[None, :]
        print(f"\n  Pairwise {name} offset [row - col], {unit_str}:")
        print('       ' + ' '.join(f'{k:>8}' for k in keys))
        for i, k in enumerate(keys):
            print(f"  {k:<5}" + ' '.join(f'{offsets[i, j]:>8.3f}'
                                         for j in range(len(keys))))

    spread_rh = float(np.nanmax(np.nanmean(rh, axis=0)) -
                      np.nanmin(np.nanmean(rh, axis=0)))
    spread_t = float(np.nanmax(np.nanmean(airt, axis=0)) -
                     np.nanmin(np.nanmean(airt, axis=0)))
    print(f"\n  Max spread across units:  {spread_rh:.3f} %RH   {spread_t:.3f} C")
    print(f"  HUM1001 spec: +/-2 %RH, +/-1 C; spread beyond that warrants a "
          f"second look.\n")


# =============================================================================
# ================================== main =====================================
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--duration', type=float, default=3600.0, metavar='SECONDS',
                    help='run length (default 3600 = 1 h)')
    ap.add_argument('--interval', type=float, default=1.0, metavar='SECONDS',
                    help='logging cadence (default 1.0)')
    ap.add_argument('--data-interval', type=int, default=None, metavar='MS',
                    help='Phidget DataInterval to set per channel, --local only '
                         '(default: leave the device setting)')
    ap.add_argument('--label', type=str, default='unlabelled',
                    help='note recorded in the CSV header, e.g. "bench co-location"')
    ap.add_argument('--out', type=Path, default=None,
                    help='CSV path (default ./phidget_baseline_<stamp>.csv in the current '
                         'directory; keep campaign data out of the repository)')
    ap.add_argument('--settle', type=float, default=2.0, metavar='SECONDS',
                    help='enumeration settle time (default 2)')
    ap.add_argument('--status-every', type=float, default=60.0, metavar='SECONDS',
                    help='console status cadence (default 60)')
    ap.add_argument('--map', type=Path, default=_DEFAULT_MAP,
                    help='port -> unit map from phidget_label.py')
    add_connection_args(ap)
    args = ap.parse_args()
    remote = connect(args)
    if remote and args.data_interval is not None:
        ap.error("--data-interval needs --local: through the server DataInterval "
                 "is shared by every client (set phidgets.data_interval_ms)")

    port_map = load_map(args.map)
    if not port_map:
        logging.warning("No port map at %s - columns will be keyed by PORT, "
                        "which does not survive re-cabling.", args.map)
        logging.warning("Run: python tools/phidgets/phidget_label.py --guided")

    entries = enumerate_channels(args.settle, remote)
    units = build_units(entries, args.data_interval, port_map)
    if not units:
        logging.error("✗ No humidity/temperature units found. %s",
                      no_channels_hint(remote, args.server))
        sys.exit(1)

    out = args.out or (Path.cwd() /
                       f"phidget_baseline_{datetime.now():%Y%m%d_%H%M%S}.csv")
    logging.info("Logging %d unit(s) for %.0f s -> %s",
                 len(units), args.duration, out.name)

    try:
        data = run(units, args.duration, args.interval, out, args.label,
                   args.status_every)
    finally:
        for u in units:
            u.close()

    summarise(units, data)
    logging.info("Wrote %s", out)


if __name__ == '__main__':
    main()
