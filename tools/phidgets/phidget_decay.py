"""
Estimate where each humidity sensor is heading during a purge-down.

Fits every unit's RH trace with a single exponential approach to a floor:

    RH(t) = floor + A * exp(-t / tau)

and reports ``floor`` and ``tau`` per sensor.  The question it answers is the
one a purge-down raises before it has finished: is a sensor that still reads
3-5 %RH simply slow and heading to zero, or is it going to settle well above
zero?  The floor can be estimated from the approach long before the approach
completes -- but only if the data constrain it, which the checks below test.

Reliability checks
------------------
A floor fitted to a short window is easy to over-trust, so three things are
reported alongside it:

* **Half-window floor** -- the fit repeated on the second half only.  If the
  model describes the data, both halves should agree.  If the floor keeps
  moving as later data arrive, the estimate is not yet trustworthy.  This is
  the most honest check here.
* **tau vs window** -- a time constant much longer than the recording means
  the curve has barely bent, so floor and amplitude trade off against each
  other and the floor is effectively unconstrained.
* **Residual RMS vs bench noise** -- residuals well above the 0.04-0.08 %RH
  noise measured in the bench co-location run mean one exponential does not
  describe the curve (e.g. purge dynamics and sensor lag acting on different
  timescales), and the floor inherits that model error.

The reported +/- sigma comes from the fit covariance and is **optimistic**:
1 Hz samples from a sensor with a ~10 s response are strongly autocorrelated,
so the effective number of independent points is far below the row count.
Trust the half-window comparison over the sigma.

Usage
-----
    python tools/phidgets/phidget_decay.py             # newest baseline CSV here
    python tools/phidgets/phidget_decay.py <csv> --skip 60 --plot

Safe to run while the logger is still writing: an incomplete final row is
dropped.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8')
    except (AttributeError, OSError):
        pass

# Bench co-location noise envelope (2026-09-15; docs/air_monitoring.md,
# calibration campaign).
_BENCH_NOISE_MAX = 0.08          # %RH, noisiest unit

# Verdict thresholds, %RH.  Judgement calls, printed with the results.
_NEAR_ZERO = 0.5                 # floor below this: heading to ~0
_HIGH = 1.5                      # floor above this: settling high
_UNSTABLE = 0.5                  # full vs half-window floors differ by more

# Lowest floor the fit may choose.  Slightly negative so a true zero floor is
# not forced by the bound, but not so far that a nearly linear trace can run
# off to an impossible -5 %RH (the driver clamps at 0).  A fit that lands on
# this bound is reported as unconstrained rather than as a floor.
_FLOOR_MIN = -0.5

# Slope window.  60 s was too short: +/-0.1 %RH sample jitter dominated it and
# reported falling traces as rising.
_SLOPE_WINDOW_S = 180.0

# Fraction of fitted samples reading exactly 0.000 above which a unit is treated
# as pegged at the driver's MinHumidity clamp.  A clipped trace is flat at zero
# whatever the true humidity, so an exponential fit to it would report a
# convincing floor of ~0 that means nothing.  Such units are not fitted.
_PEGGED_FRACTION = 0.5


def load_partial(path: Path) -> tuple[list[str], np.ndarray, np.ndarray,
                                      np.ndarray]:
    """
    Read a baseline CSV that may still be being written.

    Parameters
    ----------
    path : Path
        CSV from ``phidget_baseline.py``.

    Returns
    -------
    keys : list of str
        Unit labels in column order.
    elapsed : np.ndarray
        Elapsed seconds, shape (n,).
    rh : np.ndarray
        Relative humidity, shape (n, n_units).
    air_t : np.ndarray
        Air temperature, shape (n, n_units).
    """
    lines = [ln for ln in path.read_text(encoding='utf-8').splitlines()
             if not ln.startswith('#')]
    header = next(csv.reader([lines[0]]))
    keys = [m.group(1) for m in (re.fullmatch(r'rh_(.+)', f) for f in header) if m]
    n_fields = len(header)

    rows = []
    for fields in csv.reader(lines[1:]):
        if len(fields) != n_fields:
            continue            # final row mid-write
        try:
            rows.append(dict(zip(header, fields)))
        except ValueError:
            continue
    elapsed = np.array([float(r['elapsed_s']) for r in rows])
    rh = np.array([[float(r[f'rh_{k}']) for k in keys] for r in rows])
    air_t = np.array([[float(r[f'airT_{k}']) for k in keys] for r in rows])
    return keys, elapsed, rh, air_t


def _model(t: np.ndarray, floor: float, amp: float, tau: float) -> np.ndarray:
    return floor + amp * np.exp(-t / tau)


def fit_decay(t: np.ndarray, y: np.ndarray) -> dict:
    """
    Fit ``floor + A exp(-t/tau)`` to one trace.

    Parameters
    ----------
    t : np.ndarray
        Seconds from the start of the fitted window, shape (n,).
    y : np.ndarray
        RH values, shape (n,).

    Returns
    -------
    dict
        ``floor``, ``amp``, ``tau`` and their sigmas, ``rms`` residual, and
        ``ok`` (False if the optimiser failed), and ``at_bound`` (True if the
        floor landed on ``_FLOOR_MIN``, i.e. the data did not constrain it).
    """
    good = ~np.isnan(y)
    t, y = t[good], y[good]
    out = {'ok': False, 'floor': np.nan, 'amp': np.nan, 'tau': np.nan,
           'floor_sd': np.nan, 'tau_sd': np.nan, 'rms': np.nan,
           'at_bound': False}
    if len(t) < 30:
        return out

    span = t[-1] - t[0]
    floor0 = max(0.0, y[-1] - 0.5 * (y[0] - y[-1]))
    p0 = (floor0, max(y[0] - floor0, 1e-3), span / 2)
    bounds = ([_FLOOR_MIN, 0.0, 1.0], [float(y.max()), np.inf, 1e6])
    try:
        popt, pcov = curve_fit(_model, t, y, p0=p0, bounds=bounds, maxfev=20000)
    except (RuntimeError, ValueError):
        return out

    sd = np.sqrt(np.diag(pcov))
    out.update(ok=True, floor=popt[0], amp=popt[1], tau=popt[2],
               at_bound=bool(popt[0] <= _FLOOR_MIN + 1e-3),
               floor_sd=sd[0], tau_sd=sd[2],
               rms=float(np.sqrt(np.mean((y - _model(t, *popt)) ** 2))))
    return out


def verdict(full: dict, half: dict, window_s: float) -> str:
    """Classify one sensor's fit, most serious caveat first."""
    if not full['ok']:
        return 'fit failed'
    if full['at_bound'] or full['tau'] > 2 * window_s:
        return 'too early: curve barely bent, floor unconstrained'
    if full['tau'] > window_s / 3:
        caveat = f" (window covers only {window_s / full['tau']:.1f} τ)"
    else:
        caveat = ''
    if half['ok'] and (half['at_bound']
                       or abs(full['floor'] - half['floor']) > _UNSTABLE):
        return 'unstable: floor still moving as data arrive'
    suffix = caveat + (' (model misfit)' if full['rms'] > 3 * _BENCH_NOISE_MAX
                       else '')
    f = full['floor']
    if f < _NEAR_ZERO:
        return f'near zero, ~{f:.2f} %RH' + suffix
    if f > _HIGH:
        return f'settling HIGH, ~{f:.1f} %RH' + suffix
    return f'low but non-zero, ~{f:.1f} %RH' + suffix


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', type=Path, nargs='?', default=None,
                    help='baseline CSV (default: newest phidget_baseline_*.csv in the '
                         'current directory)')
    ap.add_argument('--skip', type=float, default=0.0, metavar='SECONDS',
                    help='ignore the first SECONDS (e.g. a disturbance at start)')
    ap.add_argument('--plot', action='store_true',
                    help='write a PNG of data and fits next to the CSV')
    args = ap.parse_args()

    candidates = list(Path.cwd().glob('phidget_baseline_*.csv'))
    if args.csv is None and not candidates:
        raise SystemExit(f"No phidget_baseline_*.csv in {Path.cwd()}; pass the CSV path")
    path = args.csv or max(candidates, key=lambda p: p.stat().st_mtime)
    keys, elapsed, rh, air_t = load_partial(path)
    keep = elapsed >= args.skip
    elapsed, rh, air_t = elapsed[keep], rh[keep], air_t[keep]
    t = elapsed - elapsed[0]
    window = t[-1]
    half = t >= window / 2

    print(f"\n{path.name}: {len(t)} rows, {window / 60:.1f} min fitted"
          f"{f' (first {args.skip:.0f} s skipped)' if args.skip else ''}")
    t_span = np.nanmax(air_t, axis=0) - np.nanmin(air_t, axis=0)
    print(f"Air temperature change over window: "
          f"{np.nanmin(t_span):.2f}-{np.nanmax(t_span):.2f} C across units\n")

    hdr = (f"{'unit':<8}{'now':>7}{'slope':>9}{'floor':>8}{'±σ':>7}"
           f"{'τ min':>8}{'½-win':>8}{'rms':>7}  verdict")
    print(hdr)
    print(f"{'':<8}{'%RH':>7}{'/min,3m':>9}{'%RH':>8}{'':>7}{'':>8}"
          f"{'floor':>8}{'%RH':>7}")
    print('-' * 92)

    fits = {}
    tail = t >= window - _SLOPE_WINDOW_S
    for j, k in enumerate(keys):
        y = rh[:, j]
        zero = y == 0.0
        if zero.mean() > _PEGGED_FRACTION:
            first = t[np.argmax(zero)] / 60
            fits[k] = {'ok': False}
            print(f"{k:<8}{0.0:>7.2f}{'':>9}{'--':>8}{'':>7}{'--':>8}{'--':>8}"
                  f"{'':>7}  PEGGED at 0.000 ({zero.mean() * 100:.0f}% of rows, "
                  f"from {first:.1f} min): true value <= 0, floor not measurable")
            continue
        full = fit_decay(t, y)
        hf = fit_decay(t[half] - t[half][0], y[half])
        fits[k] = full
        slope = np.polyfit(t[tail] / 60, y[tail], 1)[0]
        now = np.nanmean(y[t >= window - 30])     # 30 s mean, not one noisy sample
        if full['ok'] and not hf['ok']:
            # Second half flat: nothing left to fit.  The plateau IS the floor.
            plateau = np.nanmean(y[half])
            print(f"{k:<8}{now:>7.2f}{slope:>9.3f}{plateau:>8.2f}{'':>7}"
                  f"{full['tau'] / 60:>8.1f}{'flat':>8}{full['rms']:>7.3f}  "
                  f"SETTLED: flat since mid-window, ~{plateau:.2f} %RH")
            continue
        print(f"{k:<8}{now:>7.2f}{slope:>9.3f}{full['floor']:>8.2f}"
              f"{full['floor_sd']:>7.2f}{full['tau'] / 60:>8.1f}"
              f"{hf['floor']:>8.2f}{full['rms']:>7.3f}  "
              f"{verdict(full, hf, window)}")

    print(f"\nVerdicts: floor < {_NEAR_ZERO} -> ~0; > {_HIGH} -> high; "
          f"half-window floor differing by > {_UNSTABLE} -> unstable; "
          f"τ > 2x window or floor on the {_FLOOR_MIN} bound -> too early.")
    print("σ is optimistic (autocorrelated 1 Hz samples) - trust the ½-window "
          "column more.")
    print("Bench co-location offsets (at ~59 %RH) were within ±0.3 %RH; offsets "
          "near 0 %RH need not match them.\n")

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 6))
        for j, k in enumerate(keys):
            line, = ax.plot(t / 60, rh[:, j], lw=0.8, label=k)
            f = fits[k]
            if f['ok']:
                if f['at_bound']:
                    continue            # unconstrained: don't draw a fake curve
                tt = np.linspace(0, min(max(window, 3 * f['tau']), 4 * window), 400)
                ax.plot(tt / 60, _model(tt, f['floor'], f['amp'], f['tau']),
                        '--', color=line.get_color(), lw=1)
                ax.axhline(f['floor'], color=line.get_color(), lw=0.5, ls=':')
        ax.axvline(window / 60, color='k', lw=0.5)
        ax.set_xlabel('minutes'); ax.set_ylabel('%RH')
        ax.set_title('Purge-down: data (solid), fit extrapolation (dashed), '
                     'floor (dotted)')
        ax.grid(alpha=0.3); ax.legend(ncol=3)
        out = path.with_name(path.stem + '_decay.png')
        fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
        print(f"Plot: {out}")


if __name__ == '__main__':
    main()
