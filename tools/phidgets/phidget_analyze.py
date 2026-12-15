"""
Quantitative characterization of HUM1001 units from a baseline CSV.

Answers four questions about a co-located run:

1. **Which units perform best?**  Short-term noise, with the shared environment
   removed.
2. **Do deltas exist between units?**  The mean offset of each unit from the
   ensemble.
3. **Are those deltas stable?**  Whether an offset measured today still applies
   tomorrow -- which decides whether bias correction is even possible.
4. **Does each unit drift?**  Slope of a unit's own error over the run.

Method: common-mode rejection
-----------------------------
Co-located units share one environment, so the room's real variation appears
identically in every channel.  Subtracting the **ensemble median** at each
timestamp removes it and leaves each unit's own error:

    residual_i(t) = value_i(t) - median_j(value_j(t))

Everything below is computed on residuals, not raw values.  Without this step
a drifting room would masquerade as six drifting sensors.  The median rather
than the mean keeps one badly-behaved unit from contaminating the reference.

Two timescales are reported separately, because they mean different things:

* **Noise** -- sample-to-sample scatter of the residual.  Averaging beats it.
* **Stability** -- spread of block-mean offsets across the run.  Averaging does
  *not* beat it, and it is what limits a bias correction's useful lifetime.

Usage
-----
    python tools/phidgets/phidget_analyze.py phidget_baseline_<stamp>.csv
    python tools/phidgets/phidget_analyze.py <csv> --blocks 12 --plot
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8')
    except (AttributeError, OSError):
        pass


# =============================================================================
# ================================== loading ==================================
# =============================================================================
def load_run(path: Path) -> tuple[list[str], np.ndarray, np.ndarray,
                                  np.ndarray, list[str]]:
    """
    Read a ``phidget_baseline.py`` CSV.

    Parameters
    ----------
    path : Path
        CSV written by the baseline logger.

    Returns
    -------
    keys : list of str
        Unit identifiers, in column order.
    elapsed_s : np.ndarray
        Elapsed seconds, shape (n_samples,).
    rh : np.ndarray
        Relative humidity, shape (n_samples, n_units).
    air_t : np.ndarray
        Air temperature, shape (n_samples, n_units).
    meta : list of str
        The ``#`` header lines, preserved so the run's identity and label
        travel with the analysis.
    """
    text = path.read_text(encoding='utf-8').splitlines()
    meta = [ln for ln in text if ln.startswith('#')]
    body = [ln for ln in text if not ln.startswith('#')]

    reader = csv.DictReader(body)
    rows = list(reader)
    if not rows:
        raise SystemExit(f"No data rows in {path}")

    keys = [m.group(1) for m in
            (re.fullmatch(r'rh_(.+)', f) for f in reader.fieldnames or []) if m]
    if not keys:
        raise SystemExit(f"No rh_* columns found in {path}")

    n = len(rows)
    elapsed = np.empty(n, dtype=float)
    rh = np.empty((n, len(keys)), dtype=float)
    air_t = np.empty((n, len(keys)), dtype=float)

    for i, row in enumerate(rows):
        elapsed[i] = float(row['elapsed_s'])
        for j, k in enumerate(keys):
            rh[i, j] = float(row[f'rh_{k}'])
            air_t[i, j] = float(row[f'airT_{k}'])

    return keys, elapsed, rh, air_t, meta


# =============================================================================
# ================================= analysis ==================================
# =============================================================================
def residuals(block: np.ndarray) -> np.ndarray:
    """
    Remove the common-mode signal shared by co-located units.

    Parameters
    ----------
    block : np.ndarray
        Measurements, shape (n_samples, n_units).

    Returns
    -------
    np.ndarray
        Each unit minus a **leave-one-out** ensemble median, same shape.  What
        remains is that unit's deviation from the consensus of the others.

    Notes
    -----
    The reference for unit *i* excludes unit *i*.  A plain all-units median
    would let each unit contribute to its own reference, and with an even
    number of units the two middle ones define the median outright -- their
    residuals then come out as exact mirror images (+d/2, -d/2) with identical
    apparent noise, which is an artefact of the estimator rather than a
    property of the sensors.  Leave-one-out removes the self-reference.
    """
    n_units = block.shape[1]
    if n_units < 3:
        # With two units the "consensus" is the other unit; the residuals are
        # then just +/- the difference and say nothing about which is at fault.
        return block - np.nanmedian(block, axis=1, keepdims=True)
    out = np.empty_like(block)
    for j in range(n_units):
        others = np.delete(block, j, axis=1)
        out[:, j] = block[:, j] - np.nanmedian(others, axis=1)
    return out


def drift_per_hour(elapsed_s: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """
    Least-squares slope of each unit's residual against time.

    Parameters
    ----------
    elapsed_s : np.ndarray
        Elapsed seconds, shape (n_samples,).
    resid : np.ndarray
        Common-mode-removed residuals, shape (n_samples, n_units).

    Returns
    -------
    np.ndarray
        Slope per unit in units-per-hour, shape (n_units,).

    Notes
    -----
    Because the reference is the ensemble median, these slopes are *relative*:
    they sum to roughly zero and cannot detect all six units drifting together.
    A common drift of the whole population needs an external reference, which
    is what the handheld probe cross-check is for.
    """
    hours = elapsed_s / 3600.0
    n_units = resid.shape[1]
    slopes = np.full(n_units, np.nan)
    for j in range(n_units):
        good = ~np.isnan(resid[:, j])
        if good.sum() >= 2:
            slopes[j] = np.polyfit(hours[good], resid[good, j], 1)[0]
    return slopes


def block_offsets(resid: np.ndarray, n_blocks: int) -> np.ndarray:
    """
    Mean residual within each of *n_blocks* contiguous time blocks.

    Parameters
    ----------
    resid : np.ndarray
        Residuals, shape (n_samples, n_units).
    n_blocks : int
        Number of equal-length blocks.

    Returns
    -------
    np.ndarray
        Shape (n_blocks, n_units).  The spread down each column is the
        stability figure: how much a unit's offset moves on block timescales,
        which sample averaging cannot reduce.
    """
    n = resid.shape[0]
    edges = np.linspace(0, n, n_blocks + 1, dtype=int)
    return np.stack([np.nanmean(resid[a:b], axis=0)
                     for a, b in zip(edges[:-1], edges[1:])])


def report(keys: list[str], elapsed: np.ndarray, block: np.ndarray,
           name: str, unit: str, n_blocks: int) -> None:
    """
    Print the full characterization for one measured quantity.

    Parameters
    ----------
    keys : list of str
        Unit identifiers.
    elapsed : np.ndarray
        Elapsed seconds.
    block : np.ndarray
        Measurements, shape (n_samples, n_units).
    name : str
        Quantity name for headings, e.g. ``'RELATIVE HUMIDITY'``.
    unit : str
        Unit string for headings, e.g. ``'%RH'``.
    n_blocks : int
        Block count for the stability figure.
    """
    resid = residuals(block)
    offset = np.nanmean(resid, axis=0)
    noise = np.nanstd(resid, axis=0)
    slope = drift_per_hour(elapsed, resid)
    blocks = block_offsets(resid, n_blocks)
    stability = np.nanstd(blocks, axis=0)
    span = np.nanmax(blocks, axis=0) - np.nanmin(blocks, axis=0)

    hours = (elapsed[-1] - elapsed[0]) / 3600.0
    print(f"\n{'':=^86}")
    print(f"{name}  ({unit})   —   {block.shape[0]} samples over {hours:.2f} h, "
          f"{n_blocks} blocks")
    print(f"{'':=^86}")
    print("Common-mode (ensemble median) removed: every figure is the unit's OWN error.\n")
    print(f"{'unit':<12}{'offset':>10}{'noise σ':>11}{'drift/h':>10}"
          f"{'stability':>11}{'blk span':>10}")
    print(f"{'':<12}{'(mean)':>10}{'(sample)':>11}{'(slope)':>10}"
          f"{'(σ blocks)':>11}{'(max-min)':>10}")
    print('-' * 86)

    order = np.argsort(noise)
    for j in order:
        print(f"{keys[j]:<12}{offset[j]:>10.4f}{noise[j]:>11.4f}{slope[j]:>10.4f}"
              f"{stability[j]:>11.4f}{span[j]:>10.4f}")

    print(f"\n  Ranked by short-term noise (best first). Interpretation:")
    print(f"    offset    — this unit reads high/low vs the ensemble. Correctable"
          f" IF stable.")
    print(f"    noise     — sample scatter. Averaging reduces it as 1/sqrt(N).")
    print(f"    drift/h   — slope of the unit's error. Relative to the ensemble,"
          f" so it")
    print(f"                cannot see all units drifting together.")
    print(f"    stability — how far the offset wanders between blocks. Averaging"
          f" does NOT")
    print(f"                reduce this; it is the floor on any bias correction.")

    worst = int(np.nanargmax(stability))
    best = int(np.nanargmin(noise))
    print(f"\n  Quietest unit: {keys[best]} (σ {noise[best]:.4f} {unit})")
    print(f"  Least stable offset: {keys[worst]} "
          f"(wanders {span[worst]:.4f} {unit} across blocks)")

    ratio = np.nanmedian(stability) / max(np.nanmedian(noise), 1e-12)
    if ratio < 1.0:
        print(f"\n  → Offsets are stable relative to noise (median stability is "
              f"{ratio:.2f}× median noise).")
        print(f"    A bias correction measured now should hold. Worth applying.")
    else:
        print(f"\n  → Offsets wander MORE than the sample noise (median stability "
              f"is {ratio:.2f}× median noise).")
        print(f"    A one-time bias correction will go stale; re-baseline "
              f"periodically, or treat")
        print(f"    inter-unit differences below ~{np.nanmax(span):.2f} {unit} as "
              f"uninformative.")

    # Full pairwise delta matrix: what you actually apply when comparing two
    # mounted sensors.  [i, j] = mean(unit_i - unit_j).
    means = np.nanmean(block, axis=0)
    print(f"\n  Pairwise delta [row - col], {unit}:")
    print('       ' + ' '.join(f'{k:>10}' for k in keys))
    for i, k in enumerate(keys):
        print(f"  {k:<5}" + ' '.join(f'{means[i] - means[j]:>10.4f}'
                                     for j in range(len(keys))))


def make_plot(keys: list[str], elapsed: np.ndarray, rh: np.ndarray,
              air_t: np.ndarray, out_path: Path) -> None:
    """
    Plot raw traces and common-mode-removed residuals.

    Parameters
    ----------
    keys : list of str
        Unit identifiers.
    elapsed : np.ndarray
        Elapsed seconds.
    rh, air_t : np.ndarray
        Measurements, shape (n_samples, n_units).
    out_path : Path
        PNG destination.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    minutes = elapsed / 60.0
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)

    for j, k in enumerate(keys):
        axes[0, 0].plot(minutes, rh[:, j], lw=0.8, label=k)
        axes[1, 0].plot(minutes, residuals(rh)[:, j], lw=0.8, label=k)
        axes[0, 1].plot(minutes, air_t[:, j], lw=0.8, label=k)
        axes[1, 1].plot(minutes, residuals(air_t)[:, j], lw=0.8, label=k)

    axes[0, 0].set_title('Raw RH (shared environment + unit error)')
    axes[0, 0].set_ylabel('%RH')
    axes[1, 0].set_title('RH residual (unit error only)')
    axes[1, 0].set_ylabel('%RH')
    axes[0, 1].set_title('Raw air temperature')
    axes[0, 1].set_ylabel('°C')
    axes[1, 1].set_title('Air temperature residual')
    axes[1, 1].set_ylabel('°C')
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    for ax in axes[1, :]:
        ax.set_xlabel('minutes')
    axes[0, 0].legend(ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"\n  Plot written: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', type=Path, help='baseline CSV to analyse')
    ap.add_argument('--blocks', type=int, default=10,
                    help='blocks for the stability figure (default 10)')
    ap.add_argument('--plot', action='store_true',
                    help='also write a PNG of traces and residuals')
    args = ap.parse_args()

    keys, elapsed, rh, air_t, meta = load_run(args.csv)

    print(f"\nRun: {args.csv.name}")
    for ln in meta:
        print('  ' + ln.lstrip('# '))

    if len(keys) < 3:
        print(f"\n  ** Only {len(keys)} unit(s). Common-mode rejection via the "
              f"ensemble median\n     needs at least 3 to be meaningful; with 2 "
              f"the 'residual' is just half\n     the difference and cannot say "
              f"which unit is at fault.")

    n_blocks = max(2, min(args.blocks, rh.shape[0] // 10))
    report(keys, elapsed, rh, 'RELATIVE HUMIDITY', '%RH', n_blocks)
    report(keys, elapsed, air_t, 'AIR TEMPERATURE', '°C', n_blocks)

    if args.plot:
        make_plot(keys, elapsed, rh, air_t,
                  args.csv.with_suffix('.png'))
    print()


if __name__ == '__main__':
    main()
