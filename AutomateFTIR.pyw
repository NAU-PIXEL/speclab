#!/usr/bin/env python3
"""
AutomateFTIR — GUI for automated FTIR spectroscopy data collection.

Supports three measurement modes:
  • Emission     — heated-sample emission with dual blackbody calibration
  • Transmission — sample transmittance relative to a background spectrum
  • Reflectance  — diffuse/specular reflectance relative to a background spectrum

Layout
------
Top     : mode selector | OMNIC parameter file | collection buttons | save folder
Main    : matplotlib spectral display (wavenumber bottom / wavelength top)
          | right panel with live multimeter readings

Hardware
--------
Spectrometer : Thermo Nicolet FTIR controlled via OMNIC DDE interface (Windows).
Multimeter   : Keithley 2701 via PyVISA over TCP/IP (TCPIP::…::SOCKET).
               PRT resistance and thermocouple monitoring, Emission mode only.

Multimeter polling
------------------
Every reading closes one relay per channel in ``_PANEL_ORDER``, so these rates
are chosen to limit mechanical wear on the multiplexer card rather than to
maximise temporal resolution.  The intervals are configurable in
``instrument_config.yaml``; shipped defaults are given below.

  Idle (Emission)    ``multimeter.poll_interval_s``         default 300 s
  During collection  ``multimeter.measurement_interval_s``  default  30 s, plus
                                                            one pre- and one
                                                            post-collection
                                                            bracket reading
  Transmission /     no polling — multimeter readings were never logged
  Reflectance        outside Emission mode
  On demand          Refresh button; Collect BB also takes its own sweep so
                     the Warm/Hot auto-selection never acts on a stale
                     temperature

A collection shorter than the measurement interval still yields the two
bracket readings.  All
channels are read on every sweep: a hot sample changes the chamber wall and
door temperatures on measurement timescales, so the housekeeping channels are
not decimated relative to the PRTs.
"""

# Standard library
import csv
import logging
import logging.handlers
import subprocess
import threading
import time

# Numerics
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Callable

# GUI
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Matplotlib
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt

# Hardware — Windows only.  The instrument drivers themselves live in
# speclab.automation; pyvisa is still imported here for the exception types
# referenced by the GUI's error handling.
import pyvisa

# ---------------------------------------------------------------------------
# Package bootstrap — allow running directly as a script
# ---------------------------------------------------------------------------
if __package__ is None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = 'speclab'

from .plot import _add_top_axis
from .utils import (readOMNIC, normalize, r2t_nau, c2k, _set_window_size,
                    CHANNEL_LABELS as _CHANNEL_LABELS,
                    AIR_ROLES as _AIR_ROLES, AIR_ROLE_LABELS as _AIR_ROLE_LABELS)
from .functions import emcal, tracal, refcal, MissingTempsError
from .automation.settings import (load_instrument_config,
                                  update_instrument_config,
                                  purge_gate_config,
                                  PURGE_GATE_ROLE_KEYS,
                                  InstrumentConfigError)
from .automation.multimeter import (MultimeterController,
                                    CHANNEL_MODES as _CHANNEL_MODES,
                                    CHANNEL_UNITS as _CHANNEL_UNITS)
from .automation.spectrometer import (SpectrometerController,
                                      OMNIC_SERVER_NAME, OMNIC_TOPIC_NAME)
# Never fails at import: missing Phidget22 / phidget22.dll is reported by
# PhidgetController.connect() instead, so the GUI runs without the sensors.
from .automation.phidgets import PhidgetController, controller_from_config
from .automation import air_records as _air_rec
from . import __version__

# ---------------------------------------------------------------------------
# Matplotlib style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.size':             11,
    'lines.linewidth':       1.0,
    'xtick.direction':       'in',
    'xtick.top':             True,
    'xtick.labelsize':       11,
    'ytick.direction':       'in',
    'ytick.right':           True,
    'ytick.labelsize':       11,
    'axes.grid':             True,
    'axes.axisbelow':        True,
    'axes.labelsize':        12,
    'axes.titlesize':        12,
    'grid.linestyle':        '--',
    'axes.formatter.limits': (-4, 4),
    'errorbar.capsize':      2,
})

# Suppress PyVISA's serial-interface registration warnings (PySerial not
# installed; TCP/IP is the only transport used here).
logging.getLogger('pyvisa').setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Color schemes
# ---------------------------------------------------------------------------

def _lighten_colors(colors: list, factor: float = 0.5) -> list:
    import colorsys
    out = []
    for r, g, b, a in colors:
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        l2 = l + (1.0 - l) * factor
        r2, g2, b2 = colorsys.hls_to_rgb(h, l2, s)
        out.append((r2, g2, b2, a))
    return out

_tab20_dark  = [plt.cm.tab20(i) for i in range(0, 20, 2)]
_tab20_light = [plt.cm.tab20(i) for i in range(1, 20, 2)]
_dark2       = [(*c, 1.0) for c in plt.cm.Dark2.colors]

_COLOR_SCHEMES: dict[str, list] = {
    'Standard': _tab20_dark + _tab20_light,            # 20 — tab20 dark+light hues
    'Dark':     _dark2 + _lighten_colors(_dark2),      # 16 — high-contrast Dark2
}

try:
    import cmcrameri as _cmcrameri
    for _cmc_name in ['batlowS', 'hawaiiS', 'lipariS', 'tokyoS']:
        try:
            _COLOR_SCHEMES[_cmc_name] = list(getattr(_cmcrameri.cm, _cmc_name).colors)
        except AttributeError:
            pass
except ImportError:
    pass

_COLOR_SCHEME_DEFAULT = 'Dark'

# Fixed colors for blackbody spectra (not drawn from the sample color cycle).
_BB_HOT_COLOR  = 'red'
_BB_WARM_COLOR = 'blue'

# Vibrant color cycler for T/R background and blank spectra.
# Drawn from matplotlib's Set1 (9 highly saturated hues), distinct from the
# sample cyclers so backgrounds and blanks are instantly recognisable.
_VIBRANT_BKG_COLORS = [plt.cm.Set1(i) for i in range(9)]

# ---------------------------------------------------------------------------
# Instrument configuration
#
# Site-specific and operational settings load from instrument_config.yaml; see
# automation/settings.py for the schema and the rationale for keeping the live
# file untracked.  Values are unpacked into module globals so that every
# existing reference below continues to work unchanged.
# ---------------------------------------------------------------------------

try:
    _CFG, _CONFIG_FIRST_RUN = load_instrument_config()
except InstrumentConfigError as _exc:
    # This file runs as .pyw, which suppresses the console: an uncaught
    # traceback here would leave the user staring at nothing.  Surface the
    # message in a dialog before re-raising.
    _err_root = tk.Tk()
    _err_root.withdraw()
    messagebox.showerror('AutomateFTIR — configuration error', str(_exc))
    _err_root.destroy()
    raise

MULTIMETER_ADDRESS        = _CFG['multimeter']['address']
MM_POLL_INTERVAL_S        = _CFG['multimeter']['poll_interval_s']
MM_MEASUREMENT_INTERVAL_S = _CFG['multimeter']['measurement_interval_s']

OMNIC_PARAM_DIR             = _CFG['omnic']['param_dir']
OMNIC_EXE                   = _CFG['omnic']['exe']
OMNIC_AUTOCONNECT_POLL_MS   = _CFG['omnic']['autoconnect_poll_ms']
OMNIC_AUTOCONNECT_TIMEOUT_S = _CFG['omnic']['autoconnect_timeout_s']
COLLECT_MAX_RETRIES         = _CFG['omnic']['collect_max_retries']
COLLECT_RETRY_DELAY_S       = _CFG['omnic']['collect_retry_delay_s']

DEFAULT_DATA_DIR = _CFG['data']['default_dir']
PURGE_DELAY_S    = _CFG['collection']['purge_delay_s']

_BB_TEMP_WARM_MIN_C = _CFG['blackbody']['warm_min_c']
_BB_TEMP_HOT_MIN_C  = _CFG['blackbody']['hot_min_c']

# Per-mode OMNIC experiment parameter file defaults and keyword filters.
# Stored together in the config so a renamed .exp file cannot update one
# without the other.
_MODE_EXP_DEFAULTS: dict[str, str] = {
    mode: entry['file'] for mode, entry in _CFG['omnic']['experiments'].items()
}
_MODE_EXP_KEYWORDS: dict[str, list[str]] = {
    mode: list(entry['keywords'])
    for mode, entry in _CFG['omnic']['experiments'].items()
}

# Legacy alias — only ever the fallback in _MODE_EXP_DEFAULTS.get(mode, ...),
# so it is derived rather than configured separately.
DEFAULT_EXP_FILENAME = _MODE_EXP_DEFAULTS['Emission']

# ---------------------------------------------------------------------------
# Multimeter panel layout
#
# Display concerns only, so they stay here rather than moving to
# automation/multimeter.py with the channel map they are derived from.
# ---------------------------------------------------------------------------

# Display order: ascending channels.
_PANEL_ORDER: list[int] = sorted(_CHANNEL_MODES)

# Channel after which a visual separator is inserted in the multimeter panel:
# the last resistance channel, i.e. the resistance/temperature boundary.
_PANEL_SEPARATOR_AFTER: int = max(
    ch for ch, mode in _CHANNEL_MODES.items() if mode == 'FRES'
)

# ---------------------------------------------------------------------------
# Air-sensor (Phidget) panel
#
# The panel exists only when instrument_config.yaml has a `phidgets` section;
# without it the GUI is unchanged.  Readings are the driver's cached values,
# so a 1 s refresh costs nothing and involves no worker thread.
# ---------------------------------------------------------------------------
_AIR_REFRESH_MS = 1000
# The long-term log freshness check stats the log directory; no need to do it
# every second.
_AIR_LOG_CHECK_EVERY = 5          # refresh ticks
# The long-term log is "stale" once its newest file is older than this many
# summary intervals (one interval is the normal worst case between writes).
_AIR_LOG_STALE_INTERVALS = 2.5
# Shown above the readings until calibration exists (decision of 2026-09-16).
_AIR_CAUTION = 'CAUTION: raw, uncorrected readings'
# Air-only rows in the per-session live log (option B, decided 2026-10-13).
_LIVE_LOG_AIR_IDLE_S       = 60
_LIVE_LOG_AIR_COLLECTION_S = 10
# Wait-for-dry: a reading counts as 0.00 if it displays as 0.00 (HUM1001
# clips at 0, so dry air reads exactly 0.000).  Roles shown in the wait
# dialog for information only (not gating), per mode: Emission -- the
# enclosure corner sensor lifts with door openings while the beam path stays
# dry; Reflectance -- the accessories keep the sample compartment lid ajar,
# so HUM-04 is off the accessory-purged beam path (both 2026-12-14).
_DRY_RH_PCT      = 0.005
_GATE_INFO_ROLES: dict[str, tuple[str, ...]] = {
    'Emission':    ('enclosure',),
    'Reflectance': ('sample_compartment',),
}


# ---------------------------------------------------------------------------
# Indicator light widget
# ---------------------------------------------------------------------------

class IndicatorLight(tk.Canvas):
    """
    Small circular LED-style connection indicator.

    States
    ------
    'ok'    : green  — instrument connected and responding
    'error' : red    — connection lost or error
    'idle'  : gray   — not yet connected (default)
    """

    _COLORS: dict[str, str] = {
        'ok':    '#22bb44',
        'error': '#cc3333',
        'idle':  '#999999',
    }

    def __init__(self, parent: tk.Misc, size: int = 14, **kwargs) -> None:
        super().__init__(parent, width=size, height=size,
                         highlightthickness=0, **kwargs)
        r = size // 2 - 1
        c = size // 2
        self._oval = self.create_oval(
            c - r, c - r, c + r, c + r,
            fill=self._COLORS['idle'], outline='',
        )

    def set_state(self, state: str) -> None:
        """
        Update the indicator colour.

        Parameters
        ----------
        state : str
            One of ``'ok'``, ``'error'``, or ``'idle'``.
        """
        self.itemconfig(self._oval,
                        fill=self._COLORS.get(state, self._COLORS['idle']))


# ---------------------------------------------------------------------------
# EmcalOptionsDialog
# ---------------------------------------------------------------------------

class EmcalOptionsDialog(tk.Toplevel):
    """Modal popup collecting emcal() keyword arguments."""

    def __init__(self, master: tk.Misc, defaults: dict) -> None:
        super().__init__(master)
        self.title('emcal() Options')
        self.resizable(False, False)
        self.grab_set()
        self.transient(master)
        self.result: dict | None = None
        self._vars: dict[str, tk.Variable] = {}
        self._build(defaults)
        self.wait_window(self)

    def _build(self, d: dict) -> None:
        frm = ttk.Frame(self, padding=14)
        frm.pack(fill=tk.BOTH, expand=True)

        rows = [
            ('lab',              'Lab',                          'combo', ['nau', 'asu', 'swri', 'spectrometer']),
            ('method',           'Method',                       'combo', ['nem', 'alpha', 'hullfit_linear', 'hullfit', 'graybody']),
            ('max_emiss',        'Max emissivity (not graybody)', 'float', None),
            ('bb_emiss',         'BB emissivity',                'float', None),
            ('n_bb',             'N BB (hullfit)',               'int',   None),
            ('temp_halfwidth',   'Temp half-width K (hullfit)',  'float', None),
            ('violation_weight', 'Violation weight (hullfit)',   'float', None),
            ('violation_tol',    'Violation tol (hullfit)',      'float', None),
            ('escalation_factor','Escalation factor (hullfit)',  'float', None),
            ('max_escalations',  'Max escalations (hullfit)',    'int',   None),
            ('temp_spread',      'Temp drift ΔT K (nem/alpha/graybody)', 'str', None),
            ('noise_free',       'Noise-free IRF',               'bool',  None),
            ('apply_dehyd',      'Apply dehyd',                  'bool',  None),
        ]
        for row, (key, label, kind, opts) in enumerate(rows):
            ttk.Label(frm, text=f'{label}:').grid(
                row=row, column=0, sticky=tk.W, padx=(0, 10), pady=3)
            val = d.get(key)
            if kind == 'bool':
                var = tk.BooleanVar(value=bool(val))
                ttk.Checkbutton(frm, variable=var).grid(row=row, column=1, sticky=tk.W)
            elif kind == 'combo':
                var = tk.StringVar(value=str(val))
                ttk.Combobox(frm, textvariable=var, values=opts,
                             state='readonly', width=18).grid(row=row, column=1, sticky=tk.W)
            else:
                if key == 'temp_spread' and isinstance(val, (tuple, list)):
                    val = f'{val[0]:g}, {val[1]:g}'
                var = tk.StringVar(value=str(val))
                ttk.Entry(frm, textvariable=var, width=12).grid(row=row, column=1, sticky=tk.W)
            self._vars[key] = var

        ttk.Label(frm, text="ΔT: one value fixes the drift; 'min, max' fits it (graybody only)",
                  foreground='gray').grid(row=len(rows), column=0, columnspan=2,
                                          sticky=tk.W, pady=(0, 3))
        rows = rows + [None]   # the hint occupies one grid row

        wn_lo, wn_hi = d.get('wn_range', (500.0, 1700.0))
        ttk.Label(frm, text='Wn range (cm⁻¹):').grid(
            row=len(rows), column=0, sticky=tk.W, padx=(0, 10), pady=3)
        rng_frm = ttk.Frame(frm)
        rng_frm.grid(row=len(rows), column=1, sticky=tk.W)
        var_wn_lo = tk.StringVar(value=str(int(wn_lo)))
        var_wn_hi = tk.StringVar(value=str(int(wn_hi)))
        ttk.Entry(rng_frm, textvariable=var_wn_lo, width=7).pack(side=tk.LEFT)
        ttk.Label(rng_frm, text=' – ').pack(side=tk.LEFT)
        ttk.Entry(rng_frm, textvariable=var_wn_hi, width=7).pack(side=tk.LEFT)
        self._vars['wn_lo'] = var_wn_lo
        self._vars['wn_hi'] = var_wn_hi

        bf = ttk.Frame(frm)
        bf.grid(row=len(rows) + 1, column=0, columnspan=2, pady=(12, 0))
        ttk.Button(bf, text='Run',    command=self._ok).pack(side=tk.LEFT, padx=4)
        ttk.Button(bf, text='Cancel', command=self.destroy).pack(side=tk.LEFT, padx=4)

    @staticmethod
    def _parse_temp_spread(text: str, method: str) -> float | tuple[float, float]:
        """Parse the drift field: '' or one value → float; 'min, max' → tuple."""
        # Ref: EmissionLWIR.py::EmcalOptionsDialog._parse_temp_spread (keep in sync)
        parts = [p for p in text.replace(';', ',').split(',') if p.strip()]
        if not parts:
            return 0.0
        if len(parts) == 1:
            spread: float | tuple[float, float] = float(parts[0])
            if spread < 0:
                raise ValueError('Temp drift ΔT must be ≥ 0 K.')
        elif len(parts) == 2:
            lo, hi = float(parts[0]), float(parts[1])
            if lo < 0 or hi <= lo:
                raise ValueError("Temp drift bounds must be 'min, max' with 0 ≤ min < max.")
            if method != 'graybody':
                raise ValueError("A drift range 'min, max' needs method 'graybody'; "
                                 f"use a single value for '{method}'.")
            spread = (lo, hi)
        else:
            raise ValueError("Temp drift ΔT: enter one value or 'min, max'.")
        if method in ('hullfit', 'hullfit_linear') and spread != 0.0:
            raise ValueError(f"Temp drift is not supported for '{method}' "
                             '(use Temp half-width instead).')
        return spread

    def _ok(self) -> None:
        try:
            method = self._vars['method'].get()
            self.result = {
                'lab':               self._vars['lab'].get(),
                'method':            method,
                'max_emiss':         float(self._vars['max_emiss'].get()),
                'bb_emiss':          float(self._vars['bb_emiss'].get()),
                'n_bb':              int(self._vars['n_bb'].get()),
                'temp_halfwidth':    float(self._vars['temp_halfwidth'].get()),
                'violation_weight':  float(self._vars['violation_weight'].get()),
                'violation_tol':     float(self._vars['violation_tol'].get()),
                'escalation_factor': float(self._vars['escalation_factor'].get()),
                'max_escalations':   int(self._vars['max_escalations'].get()),
                'noise_free':        bool(self._vars['noise_free'].get()),
                'apply_dehyd':       bool(self._vars['apply_dehyd'].get()),
                'wn_range':          (float(self._vars['wn_lo'].get()),
                                      float(self._vars['wn_hi'].get())),
                'temp_spread':       self._parse_temp_spread(
                                         self._vars['temp_spread'].get(), method),
            }
            self.destroy()
        except ValueError as exc:
            messagebox.showerror('Invalid input', str(exc), parent=self)


# ---------------------------------------------------------------------------
# ExperimentParamsDialog
# ---------------------------------------------------------------------------

class ExperimentParamsDialog(tk.Toplevel):
    """Read-only display of the current OMNIC experiment parameters."""

    _LABELS: list[tuple[str, str]] = [
        ('exp_file',      'Parameter file'),
        ('resolution',    'Resolution (cm⁻¹)'),
        ('num_scans',     'Number of scans'),
        ('apodization',   'Apodization'),
        ('zero_fill',     'Zero fill'),
        ('high_cutoff',   'High cutoff (cm⁻¹)'),
        ('low_cutoff',    'Low cutoff (cm⁻¹)'),
        ('gain',          'Gain'),
        ('beamsplitter',  'Beamsplitter'),
        ('velocity',      'Velocity'),
    ]

    def __init__(self, master: tk.Misc, params: dict) -> None:
        super().__init__(master)
        self.title('Experiment Parameters')
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()
        frm = ttk.Frame(self, padding=14)
        frm.pack(fill=tk.BOTH, expand=True)
        for row, (key, label) in enumerate(self._LABELS):
            ttk.Label(frm, text=f'{label}:', anchor=tk.W).grid(
                row=row, column=0, sticky=tk.W, padx=(0, 16), pady=2)
            ttk.Label(frm, text=params.get(key, '—'), anchor=tk.W,
                      font=('TkFixedFont', 10)).grid(
                row=row, column=1, sticky=tk.W, pady=2)
        ttk.Button(frm, text='Close', command=self.destroy).grid(
            row=len(self._LABELS), column=0, columnspan=2, pady=(12, 0))


def _apply_config(cfg: dict) -> None:
    """
    Re-point the module globals at a freshly saved configuration.

    Only the values the settings dialog can edit are refreshed; timing and
    policy values are read once at import because changing them mid-session
    would leave running poll threads on stale intervals.

    Parameters
    ----------
    cfg : dict
        Newly loaded configuration.
    """
    global _CFG, MULTIMETER_ADDRESS, OMNIC_PARAM_DIR, OMNIC_EXE, DEFAULT_DATA_DIR
    _CFG               = cfg
    MULTIMETER_ADDRESS = cfg['multimeter']['address']
    OMNIC_PARAM_DIR    = cfg['omnic']['param_dir']
    OMNIC_EXE          = cfg['omnic']['exe']
    DEFAULT_DATA_DIR   = cfg['data']['default_dir']


class InstrumentConfigDialog(tk.Toplevel):
    """
    Editor for the machine-specific entries in ``instrument_config.yaml``.

    Scope is deliberately narrow: the multimeter address and the three
    filesystem paths.  Timing and policy values (poll intervals, retry counts,
    blackbody thresholds) stay hand-edited in the YAML, where the comment
    explaining *why* each value is what it is sits directly above it.  The
    relay-wear budget on ``poll_interval_s`` is exactly the kind of value that
    fails silently when someone shortens it because the display feels sluggish,
    so it is not offered as a spinbox.

    Parameters
    ----------
    master : tk.Misc
        Parent window.
    cfg : dict
        Currently loaded configuration, used to pre-fill the fields.
    first_run : bool, optional
        True when the file was just seeded from the template, which adds an
        explanatory header.

    Attributes
    ----------
    saved : bool
        True if the user saved; the caller reconnects the multimeter when so.
    """

    # (section, key, label, browse kind — '' for none, 'dir' or 'file')
    _FIELDS: list[tuple[str, str, str, str]] = [
        ('multimeter', 'address',     'Multimeter address',  ''),
        ('omnic',      'param_dir',   'OMNIC parameter dir', 'dir'),
        ('omnic',      'exe',         'OMNIC executable',    'file'),
        ('data',       'default_dir', 'Default data folder', 'dir'),
    ]

    def __init__(self, master: tk.Misc, cfg: dict,
                 first_run: bool = False) -> None:
        super().__init__(master)
        self.title('Instrument Configuration')
        self.resizable(False, False)
        self.transient(master)
        self.saved       = False
        self._first_run  = first_run
        self._testing    = False
        self._vars: dict[tuple[str, str], tk.StringVar]        = {}
        self._status: dict[tuple[str, str], tk.StringVar]      = {}
        self._status_lbl: dict[tuple[str, str], ttk.Label]     = {}
        self._build(cfg, first_run)
        self.grab_set()

    def _build(self, cfg: dict, first_run: bool) -> None:
        frm = ttk.Frame(self, padding=14)
        frm.pack(fill=tk.BOTH, expand=True)

        row = 0
        if first_run:
            ttk.Label(
                frm,
                text=('No instrument configuration was found, so a template has '
                      'been created.\nFill in the values for this machine, then '
                      'press Test to check them.'),
                anchor=tk.W, justify=tk.LEFT,
            ).grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=(0, 10))
            row += 1

        for sec, key, label, kind in self._FIELDS:
            ttk.Label(frm, text=f'{label}:', anchor=tk.W).grid(
                row=row, column=0, sticky=tk.W, padx=(0, 8), pady=3)

            var = tk.StringVar(value=str(cfg[sec][key]))
            self._vars[(sec, key)] = var
            ttk.Entry(frm, textvariable=var, width=54).grid(
                row=row, column=1, sticky=tk.EW, pady=3)

            if kind:
                ttk.Button(
                    frm, text='Browse…', width=9,
                    command=lambda v=var, k=kind: self._browse(v, k),
                ).grid(row=row, column=2, padx=(6, 0), pady=3)

            svar = tk.StringVar(value='')
            self._status[(sec, key)] = svar
            lbl = ttk.Label(frm, textvariable=svar, anchor=tk.W,
                            foreground='gray', width=34)
            lbl.grid(row=row, column=3, sticky=tk.W, padx=(8, 0), pady=3)
            self._status_lbl[(sec, key)] = lbl
            row += 1

        ttk.Label(
            frm,
            text=('Timing, retry and blackbody settings are edited directly in '
                  'instrument_config.yaml,\nwhere the notes explaining each '
                  'value live.'),
            anchor=tk.W, justify=tk.LEFT, foreground='gray',
        ).grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=(10, 0))
        row += 1

        btns = ttk.Frame(frm)
        btns.grid(row=row, column=0, columnspan=4, sticky=tk.E, pady=(14, 0))
        self._test_btn = ttk.Button(btns, text='Test', width=10,
                                    command=self._on_test)
        self._test_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text='Save', width=10,
                   command=self._on_save).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text='Cancel', width=10,
                   command=self._on_cancel).pack(side=tk.LEFT)

    def _browse(self, var: tk.StringVar, kind: str) -> None:
        """Open a folder or file picker seeded with the field's current value."""
        current = Path(var.get().strip())
        if kind == 'dir':
            start = current if current.is_dir() else current.parent
            chosen = filedialog.askdirectory(
                parent=self, initialdir=str(start) if start.exists() else None)
        else:
            start = current.parent
            chosen = filedialog.askopenfilename(
                parent=self,
                initialdir=str(start) if start.exists() else None,
                filetypes=[('Executable', '*.exe'), ('All files', '*.*')])
        if chosen:
            var.set(str(Path(chosen)))

    # ── Connection test ─────────────────────────────────────────────────────

    def _on_test(self) -> None:
        """Probe the entered values off the UI thread so a bad address cannot hang."""
        if self._testing:
            return
        self._testing = True
        self._test_btn.config(state=tk.DISABLED)
        for (sec, key), svar in self._status.items():
            svar.set('testing…')
            self._status_lbl[(sec, key)].config(foreground='gray')
        values = {k: v.get().strip() for k, v in self._vars.items()}
        threading.Thread(target=self._test_worker, args=(values,),
                         daemon=True).start()

    def _test_worker(self, values: dict[tuple[str, str], str]) -> None:
        """
        Run the probes in a worker thread and marshal results back to the UI.

        The multimeter is probed with a real VISA open plus an ``*IDN?`` query,
        which distinguishes "something answered on that address" from "the
        Keithley answered".  Paths are checked on disk.

        OMNIC's DDE link is deliberately not probed: opening a second
        conversation while the app holds one could disturb an in-progress
        collection.  The indicator light already reports that connection.
        """
        results: dict[tuple[str, str], tuple[bool, str]] = {}

        addr = values[('multimeter', 'address')]
        try:
            res = pyvisa.ResourceManager().open_resource(addr)
            try:
                res.read_termination = '\n'
                res.timeout = 3000
                try:
                    idn = res.query('*IDN?').strip()
                    detail = idn[:44] if idn else 'connected'
                except Exception:
                    detail = 'connected (no *IDN? reply)'
            finally:
                res.close()
            results[('multimeter', 'address')] = (True, detail)
        except Exception as exc:
            results[('multimeter', 'address')] = (False, str(exc)[:44])

        for sec, key, _label, kind in self._FIELDS:
            if not kind:
                continue
            p  = Path(values[(sec, key)])
            ok = p.is_dir() if kind == 'dir' else p.is_file()
            results[(sec, key)] = (ok, 'found' if ok else 'not found')

        self.after(0, self._test_done, results)

    def _test_done(self, results: dict[tuple[str, str], tuple[bool, str]]) -> None:
        """Render probe results back into the per-field status labels."""
        for target, (ok, detail) in results.items():
            self._status[target].set(f'{"✓" if ok else "✗"} {detail}')
            self._status_lbl[target].config(
                foreground='dark green' if ok else 'red')
        self._testing = False
        self._test_btn.config(state=tk.NORMAL)

    # ── Save / cancel ───────────────────────────────────────────────────────

    def _on_save(self) -> None:
        """Write the fields back to the YAML, then refresh the module globals."""
        values = {k: v.get().strip() for k, v in self._vars.items()}
        try:
            update_instrument_config(values)
            cfg, _ = load_instrument_config()
        except InstrumentConfigError as exc:
            messagebox.showerror('Configuration not saved', str(exc), parent=self)
            return
        _apply_config(cfg)
        self.saved = True
        logging.info("Instrument configuration updated")
        self.destroy()

    def _on_cancel(self) -> None:
        """Close without saving."""
        if self._first_run:
            # Deliberate: Transmission and Reflectance never touch the
            # multimeter, so a placeholder address must not block startup.
            logging.warning(
                "Instrument configuration left at template defaults — "
                "multimeter will not connect until it is set")
        self.destroy()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _scan_exp_files(mode: str) -> list[str]:
    """
    Return filenames of OMNIC ``.exp`` files matching *mode* from
    ``OMNIC_PARAM_DIR``.

    Keyword matching is case-insensitive.  Falls back to the mode-specific
    default filename if the directory is absent or yields no matches.

    Parameters
    ----------
    mode : str
        One of ``'Emission'``, ``'Transmission'``, ``'Reflectance'``.

    Returns
    -------
    list of str
        Sorted list of ``.exp`` filenames (not full paths).
    """
    keywords = _MODE_EXP_KEYWORDS.get(mode, ['emission'])
    default  = _MODE_EXP_DEFAULTS.get(mode, DEFAULT_EXP_FILENAME)
    if OMNIC_PARAM_DIR.exists():
        matches = sorted(
            p.name for p in OMNIC_PARAM_DIR.glob('*.exp')
            if any(kw in p.name.lower() for kw in keywords)
        )
        if matches:
            return matches
    return [default]


# ---------------------------------------------------------------------------
# Purge equilibration countdown dialog (T/R modes)
# ---------------------------------------------------------------------------

class _BBTempsDialog(tk.Toplevel):
    """Modal popup for manually entering BB temperatures when resistance data
    is unavailable (multimeter was not connected during BB collection).

    Each field accepts either a temperature in °C (single float) or a
    resistance pair ``"ch1 ch2"`` or ``"ch1, ch2"`` (converted via r2t_nau).

    Attributes
    ----------
    result : tuple[float, float] | None
        ``(bb_warm_K, bb_hot_K)`` on confirmation, ``None`` if cancelled.
    """

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.title('Blackbody Temperatures')
        self.resizable(False, False)
        self.grab_set()
        self.transient(master)
        self.result: 'tuple[float, float] | None' = None
        self._build()
        self.wait_window(self)

    @staticmethod
    def _parse(raw: str, field: str) -> float:
        """Parse ``raw`` as °C (single value) or resistance pair → Kelvin."""
        parts = raw.replace(',', ' ').split()
        if len(parts) == 1:
            return c2k(float(parts[0]))
        elif len(parts) == 2:
            return r2t_nau(float(parts[0]), float(parts[1]))
        raise ValueError(
            f"{field}: expected a temperature in °C or a resistance pair (ch1 ch2)")

    def _build(self) -> None:
        frm = ttk.Frame(self, padding=16)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            frm,
            text='BB temperature data is missing from the measurement log.\n'
                 'The multimeter was likely not connected during BB collection.\n\n'
                 'Enter the blackbody temperatures manually.',
            foreground='#c05000',
            justify=tk.LEFT,
            wraplength=360,
        ).grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 6))

        ttk.Label(
            frm,
            text='Enter a temperature in °C or a resistance pair as "ch1 ch2".',
            foreground='#666666',
            justify=tk.LEFT,
            wraplength=360,
        ).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0, 10))

        ttk.Label(frm, text='BB Warm:').grid(
            row=2, column=0, sticky=tk.W, padx=(0, 10), pady=4)
        self._warm_var = tk.StringVar()
        ttk.Entry(frm, textvariable=self._warm_var, width=20).grid(
            row=2, column=1, sticky=tk.W)

        ttk.Label(frm, text='BB Hot:').grid(
            row=3, column=0, sticky=tk.W, padx=(0, 10), pady=4)
        self._hot_var = tk.StringVar()
        ttk.Entry(frm, textvariable=self._hot_var, width=20).grid(
            row=3, column=1, sticky=tk.W)

        bf = ttk.Frame(frm)
        bf.grid(row=4, column=0, columnspan=2, pady=(14, 0))
        ttk.Button(bf, text='OK',     command=self._ok).pack(side=tk.LEFT, padx=6)
        ttk.Button(bf, text='Cancel', command=self.destroy).pack(side=tk.LEFT, padx=6)

        self.bind('<Return>', lambda _e: self._ok())
        self.bind('<Escape>', lambda _e: self.destroy())

    def _ok(self) -> None:
        try:
            warm_k = self._parse(self._warm_var.get().strip(), 'BB Warm')
            hot_k  = self._parse(self._hot_var.get().strip(),  'BB Hot')
            self.result = (warm_k, hot_k)
            self.destroy()
        except ValueError as exc:
            messagebox.showerror('Invalid input', str(exc), parent=self)


# ---------------------------------------------------------------------------

class _BBCollectDialog(tk.Toplevel):
    """Modal confirmation dialog for Collect BB.

    Displays the current estimated BB temperature, auto-selects BB Warm or
    BB Hot based on the reading, and lets the user override the choice or
    select the generic auto-numbered option.

    Parameters
    ----------
    master : tk.Misc
        Parent widget.
    bb_type_var : tk.StringVar
        Shared variable holding ``'bbwarm'``, ``'bbhot'``, or
        ``'bbgeneric'``.  The dialog reads *and writes* this var so the
        last manual choice persists across calls; the auto-selection only
        overrides it when a clear temperature signal is available.
    bb_temp_var : tk.StringVar
        Live-updated StringVar with the formatted BB temperature (e.g.
        ``'342.15'`` or ``'—'``).  Bound to the display label so any
        live-poll update during the dialog is reflected.

    Attributes
    ----------
    result : str | None
        ``'bbwarm'`` / ``'bbhot'`` / ``'bbgeneric'`` on confirmation,
        ``None`` if cancelled.
    """

    def __init__(
        self,
        master: tk.Misc,
        bb_type_var: tk.StringVar,
        bb_temp_var: tk.StringVar,
    ) -> None:
        super().__init__(master)
        self.title('Blackbody Collection')
        self.resizable(False, False)
        self.grab_set()
        self.transient(master)
        self.result: 'str | None' = None

        self._bb_type_var = bb_type_var

        # ── Auto-select based on current temperature ─────────────────────
        try:
            temp_c = float(bb_temp_var.get())
            if temp_c >= _BB_TEMP_HOT_MIN_C:
                bb_type_var.set('bbhot')
            elif temp_c >= _BB_TEMP_WARM_MIN_C:
                bb_type_var.set('bbwarm')
            # below threshold: leave selection unchanged (BB not at temperature)
        except (ValueError, TypeError):
            pass   # '—' or 'err' — leave unchanged

        frm = ttk.Frame(self, padding=20)
        frm.pack(fill=tk.BOTH, expand=True)

        # ── Temperature display ──────────────────────────────────────────
        ttk.Label(frm, text='Current BB temperature estimate:').grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 4))

        temp_frm = ttk.Frame(frm)
        temp_frm.grid(row=1, column=0, columnspan=2, pady=(0, 16))
        ttk.Label(
            temp_frm,
            textvariable=bb_temp_var,
            font=('TkDefaultFont', 22, 'bold'),
            anchor=tk.E,
            width=8,
        ).pack(side=tk.LEFT)
        ttk.Label(
            temp_frm,
            text=' °C',
            font=('TkDefaultFont', 16),
            anchor=tk.W,
        ).pack(side=tk.LEFT)

        # ── BB type selector ─────────────────────────────────────────────
        ttk.Label(frm, text='Blackbody type:').grid(
            row=2, column=0, columnspan=2, sticky=tk.W, pady=(0, 6))
        ttk.Radiobutton(
            frm, text='BB Warm  (bbwarm)',
            variable=self._bb_type_var, value='bbwarm',
        ).grid(row=3, column=0, columnspan=2, sticky=tk.W, padx=(8, 0))
        ttk.Radiobutton(
            frm, text='BB Hot  (bbhot)',
            variable=self._bb_type_var, value='bbhot',
        ).grid(row=4, column=0, columnspan=2, sticky=tk.W, padx=(8, 0))
        ttk.Radiobutton(
            frm, text='BB (generic)',
            variable=self._bb_type_var, value='bbgeneric',
        ).grid(row=5, column=0, columnspan=2, sticky=tk.W, padx=(8, 0))
        ttk.Label(
            frm,
            text='Auto-numbered: bb001, bb002, …  (not used by emcal)',
            foreground='#888888',
            font=('TkDefaultFont', 9),
        ).grid(row=6, column=0, columnspan=2, sticky=tk.W, padx=(28, 0),
               pady=(0, 4))

        # ── Action buttons ───────────────────────────────────────────────
        bf = ttk.Frame(frm)
        bf.grid(row=7, column=0, columnspan=2, pady=(16, 0))
        ttk.Button(bf, text='Collect', command=self._on_collect).pack(
            side=tk.LEFT, padx=8)
        ttk.Button(bf, text='Cancel', command=self.destroy).pack(
            side=tk.LEFT, padx=8)

        self.bind('<Return>', lambda _e: self._on_collect())
        self.bind('<Escape>', lambda _e: self.destroy())

        self.wait_window(self)

    def _on_collect(self) -> None:
        self.result = self._bb_type_var.get()
        self.destroy()


# ---------------------------------------------------------------------------

class _PurgeWaitDialog(tk.Toplevel):
    """Dismissible wait shown before a collection: purge timer and/or dry air.

    Two independent conditions, either of which may be absent:

    * a minimum-wait countdown (the "Purge delay" setting), and
    * a humidity gate: every gating sensor has read 0.00 %RH continuously for
      the hold time ("Wait for dry").

    Auto-proceeds when every condition that is present is met.  If the gate's
    sensors become unavailable (library, server or a stale sensor) the gate is
    dropped and only the timer applies -- the behaviour without Phidgets.
    "Proceed Now" (or closing the window) proceeds at any time.

    Parameters
    ----------
    parent : tk.Misc
        The main application window (used for centering and ``transient``).
    message : str
        Explanation shown at the top.
    delay_s : int
        Minimum wait in seconds; 0 for no timer.
    gate_status : callable or None
        Returns the current gate state, as
        :meth:`AutomateFTIR._dry_gate_status`; ``None`` for no humidity gate.
        Called once a second.
    info_roles : sequence of str
        Roles shown under the gating sensors for information only.
    hold_s : float
        Hold time, for the per-sensor progress text.
    on_proceed : callable
        Called on the main thread exactly once with the outcome: ``'ready'``
        (all conditions met), ``'manual'`` (Proceed Now or window closed).
    """

    _GREEN = '#2e7d32'
    _AMBER = '#b36b00'
    _GREY  = '#777777'

    def __init__(
        self,
        parent: tk.Misc,
        message: str,
        delay_s: int,
        gate_status: 'Callable[[], dict] | None',
        info_roles: 'tuple[str, ...] | list[str]',
        hold_s: float,
        on_proceed: 'Callable[[str], None]',
    ) -> None:
        super().__init__(parent)
        self.title('Purge Equilibration')
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self._remaining   = max(0, int(delay_s))
        self._has_timer   = self._remaining > 0
        self._gate_status = gate_status
        self._hold_s      = hold_s
        self._on_proceed  = on_proceed
        self._done        = False        # guard: fire callback exactly once

        # ── Layout ────────────────────────────────────────────────────────────
        outer = ttk.Frame(self, padding=20)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(outer, text=message, justify=tk.CENTER, anchor=tk.CENTER
                  ).pack(pady=(0, 12))

        self._timer_var = tk.StringVar(value=self._fmt(self._remaining))
        if self._has_timer:
            ttk.Label(outer, textvariable=self._timer_var,
                      font=('TkDefaultFont', 28, 'bold'), anchor=tk.CENTER,
                      ).pack(pady=(0, 10))

        # Humidity rows: role | RH | state.  Values filled by _tick.
        self._rows: dict[str, tuple[tk.StringVar, tk.StringVar, ttk.Label]] = {}
        if gate_status is not None:
            status = gate_status()
            grid = ttk.Frame(outer)
            grid.pack(pady=(0, 10))
            ttk.Label(grid, text='%RH', foreground=self._GREY).grid(
                row=0, column=1, sticky=tk.E, padx=(8, 0))
            for i, role in enumerate(list(status['roles']) + list(info_roles), start=1):
                info = role not in status['roles']
                ttk.Label(grid, text=_AIR_ROLE_LABELS.get(role, role) + ('  (info)' if info else ''),
                          foreground=self._GREY if info else '').grid(
                    row=i, column=0, sticky=tk.W)
                rh_var, st_var = tk.StringVar(value='—'), tk.StringVar(value='')
                ttk.Label(grid, textvariable=rh_var, width=7, anchor=tk.E,
                          font=('TkDefaultFont', 16 if not info else 11, 'bold' if not info else '')
                          ).grid(row=i, column=1, sticky=tk.E, padx=(8, 8))
                st_lbl = ttk.Label(grid, textvariable=st_var, width=22, anchor=tk.W)
                st_lbl.grid(row=i, column=2, sticky=tk.W)
                self._rows[role] = (rh_var, st_var, st_lbl)

        self._state_var = tk.StringVar(value='')
        ttk.Label(outer, textvariable=self._state_var, anchor=tk.CENTER,
                  foreground=self._GREY).pack(pady=(0, 10))

        ttk.Button(outer, text='Proceed Now',
                   command=lambda: self._proceed('manual')).pack()

        # Window-close (×) also proceeds rather than aborting the collection.
        self.protocol('WM_DELETE_WINDOW', lambda: self._proceed('manual'))

        # Centre over parent.
        self.update_idletasks()
        px = parent.winfo_x() + (parent.winfo_width()  - self.winfo_width())  // 2
        py = parent.winfo_y() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f'+{px}+{py}')

        self._tick()

    @staticmethod
    def _fmt(seconds: int) -> str:
        return f'{seconds // 60:01d}:{seconds % 60:02d}'

    def _show_gate(self) -> tuple[bool, bool]:
        """Refresh the humidity rows; return (gate usable, gate met)."""
        if self._gate_status is None:
            return False, True
        st = self._gate_status()
        for role, (rh_var, st_var, st_lbl) in self._rows.items():
            rh = st['rh'].get(role, float('nan'))
            rh_var.set('—' if np.isnan(rh) else f'{rh:.2f}')
            if role not in st['roles']:
                st_var.set('')
                continue
            dry_for = st['dry_for'].get(role)
            if np.isnan(rh):
                st_var.set('unavailable')
                st_lbl.config(foreground=self._GREY)
            elif dry_for is None:
                st_var.set('not dry')
                st_lbl.config(foreground=self._AMBER)
            elif dry_for >= self._hold_s:
                st_var.set('dry ✓')
                st_lbl.config(foreground=self._GREEN)
            else:
                st_var.set(f'0.00 for {int(dry_for)} / {self._hold_s:g} s')
                st_lbl.config(foreground=self._AMBER)
        return st['available'], st['met']

    def _tick(self) -> None:
        if self._done:
            return
        self._timer_var.set(self._fmt(self._remaining))
        usable, met = self._show_gate()
        timer_done = self._remaining <= 0
        if self._gate_status is not None and not usable:
            self._state_var.set('Humidity sensors unavailable — timer only')
        elif not timer_done and self._gate_status is not None and not met:
            self._state_var.set('Waiting for timer and dry air')
        elif not timer_done:
            self._state_var.set('Waiting for timer')
        elif not met:
            self._state_var.set('Waiting for dry air')
        if timer_done and (met or not usable):
            self._proceed('ready')
            return
        if self._remaining > 0:
            self._remaining -= 1
        self.after(1000, self._tick)

    def _proceed(self, outcome: str) -> None:
        if self._done:
            return
        self._done = True
        self.grab_release()
        self.destroy()
        self._on_proceed(outcome)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# GUI log handler
# ---------------------------------------------------------------------------

class _GuiLogHandler(logging.Handler):
    """Routes log records to a ``tk.Text`` widget with colour-coded levels.

    Thread-safe: ``emit()`` may be called from background threads; all widget
    mutations are scheduled on the Tk main thread via ``widget.after()``.
    """

    _LEVEL_TAG: dict[int, str] = {
        logging.DEBUG:    'debug',
        logging.INFO:     'info',
        logging.WARNING:  'warning',
        logging.ERROR:    'error',
        logging.CRITICAL: 'error',
    }

    def __init__(self, text_widget: tk.Text) -> None:
        super().__init__()
        self._text = text_widget

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tag = self._LEVEL_TAG.get(record.levelno, 'info')
            self._text.after(0, self._append, msg, tag)
        except Exception:
            self.handleError(record)

    def _append(self, msg: str, tag: str) -> None:
        """Main-thread callback: insert one line and scroll to the bottom."""
        try:
            self._text.config(state='normal')
            self._text.insert(tk.END, msg + '\n', tag)
            self._text.see(tk.END)
            self._text.config(state='disabled')
        except tk.TclError:
            pass   # widget already destroyed — ignore


# Main window
# ---------------------------------------------------------------------------

class AutomateFTIR(tk.Tk):
    """
    Top-level application window for multi-mode FTIR data collection.

    Attributes
    ----------
    _ax : matplotlib.axes.Axes
        Primary spectral display axes (wavenumber, reversed).
    _secax : matplotlib.axes.Axes or None
        Secondary wavelength axis attached to the top of *_ax*.
    _save_fdir : Path or None
        Destination folder for saved spectra and log CSV.  None until chosen.
    _mode_var : tk.StringVar
        Active measurement mode: ``'Emission'``, ``'Transmission'``, or
        ``'Reflectance'``.
    _progress_var : tk.DoubleVar
        Drives the progress bar (range 0–100).
    _status_var : tk.StringVar
        Short status message shown next to the progress bar.
    _plot_mode_var : tk.StringVar
        Spectral display mode: ``'stacked'`` or ``'single'``.
    _scale_mode_var : tk.StringVar
        Y-axis scaling: ``'common'`` (shared limits) or ``'normalized'``.
    _mm_mode_var : tk.StringVar
        Multimeter display mode: ``'live'`` or ``'sample'``.
    _channel_vars : dict[int, tk.StringVar]
        Live-updated display values for each multimeter channel.
    _mm : MultimeterController
        Keithley 2701 connection manager.
    _spec : SpectrometerController
        OMNIC DDE connection manager.
    _spectra_data : dict[str, dict]
        In-memory store of collected spectra keyed by sample name.
    _bkg_spectrum : dict or None
        Background spectrum for Transmission / Reflectance processing.
    _spectrum_count : int
        Running row counter for the measurement log CSV.
    _collection_active : bool
        Prevents concurrent collection runs.
    _active_collection_mode : str
        Mode that was active when the current collection was started.
    """

    def __init__(self) -> None:
        super().__init__()
        self.title(f'AutomateFTIR v{__version__}')
        _set_window_size(self, fullscreen=True, min_w=1000, min_h=640)
        self._sw = self.winfo_screenwidth()

        # ── Save directory ────────────────────────────────────────────────
        self._save_fdir: Path | None = None
        self._save_fdir_var          = tk.StringVar(
            value='(select folder to enable collection)')

        # ── Mode ──────────────────────────────────────────────────────────
        self._mode_var = tk.StringVar(value='Emission')

        # ── Background spectrum (Transmission / Reflectance modes) ────────
        self._bkg_spectrum: dict | None = None

        # ── OMNIC experiment parameter file ───────────────────────────────
        self._exp_files = _scan_exp_files('Emission')
        _default = (DEFAULT_EXP_FILENAME
                    if DEFAULT_EXP_FILENAME in self._exp_files
                    else self._exp_files[0])
        self._exp_file_var = tk.StringVar(value=_default)

        # ── Control state ─────────────────────────────────────────────────
        self._progress_var           = tk.DoubleVar(value=0.0)
        self._status_var             = tk.StringVar(value='Ready')
        self._collection_active          = False
        self._collection_overwrite       = False
        self._active_collection_mode     = 'Emission'
        self._active_collection_is_blank = False
        self._active_collection_is_bkg   = False
        self._coll_start_time: 'datetime | None' = None   # set when DDE command succeeds
        self._spectrum_count             = 0
        self._last_mode                  = 'Emission'   # for mode-change revert on cancel

        # ── Plot controls ─────────────────────────────────────────────────
        self._plot_mode_var       = tk.StringVar(value='stacked')
        self._scale_mode_var      = tk.StringVar(value='common')
        self._display_var         = tk.StringVar(value='sbm')
        self._color_scheme_var    = tk.StringVar(value=_COLOR_SCHEME_DEFAULT)
        self._plot_colors: list   = list(_COLOR_SCHEMES[_COLOR_SCHEME_DEFAULT])

        # ── Experiment parameter cache ────────────────────────────────────
        self._exp_params: dict = {}

        # ── emcal state ───────────────────────────────────────────────────
        self._emcal_opts: dict = dict(
            lab='nau', method='nem', max_emiss=1.0, bb_emiss=0.995,
            n_bb=2, temp_halfwidth=50.0, violation_weight=5.0, violation_tol=0.0,
            escalation_factor=4.0, max_escalations=4,
            noise_free=True, apply_dehyd=False,
            wn_range=(500.0, 1700.0),
            temp_spread=0.0,
        )
        # Pre-collection wait, one set of settings per mode; the toolbar
        # controls are rebound to the current mode by _refresh_buttons.
        # Defaults keep the previous behaviour: T/R timer on, Emission none.
        self._purge_settings: dict[str, dict[str, tk.Variable]] = {
            mode: {'enabled': tk.BooleanVar(value=mode != 'Emission'),
                   'delay':   tk.IntVar(value=PURGE_DELAY_S),
                   'dry':     tk.BooleanVar(value=True)}
            for mode in ('Emission', 'Transmission', 'Reflectance')
        }
        self._bb_type_var      = tk.StringVar(value='bbwarm')   # 'bbwarm' | 'bbhot'
        self._emcal_result:    dict | None = None
        self._tracal_result: dict | None = None
        self._refcal_result:  dict | None = None

        # ── Multimeter display ────────────────────────────────────────────
        self._mm_mode_var    = tk.StringVar(value='live')
        self._live_readings: dict[int, float] = {}   # last live-poll snapshot
        # Wall-clock time the snapshot above was taken, so the "Last updated"
        # label can be restored with it rather than left showing a stale time.
        self._live_readings_time: datetime | None = None
        # Monotonic time of the last successful all-channel sweep from ANY path
        # (live poll, Refresh, collection sample).  Read by the poll thread to
        # keep automatic sweeps at least MM_POLL_INTERVAL_S apart across thread
        # restarts.  A plain float, not a Tk variable, because it is read from
        # a worker thread -- same reasoning as _last_mode.
        self._mm_last_sweep_mono: float | None = None
        self._channel_vars: dict[int, tk.StringVar] = {
            ch: tk.StringVar(value='—') for ch in _PANEL_ORDER
        }
        self._bb_temp_var         = tk.StringVar(value='—')
        self._mm_last_updated_var = tk.StringVar(value='—')

        # ── Measurement-mode MM sampling ──────────────────────────────────
        self._mm_measurement_samples:    dict[int, list[float]] = {}
        self._mm_measurement_timestamps: list[datetime]         = []
        # Air snapshot taken with each multimeter sample, for its live-log row.
        self._mm_measurement_air: list[dict | None]             = []
        self._stop_mm_measurement  = threading.Event()
        self._mm_sample_thread: threading.Thread | None = None

        # ── Hardware controllers ──────────────────────────────────────────
        self._mm   = MultimeterController(MULTIMETER_ADDRESS)
        self._spec = SpectrometerController(OMNIC_SERVER_NAME, OMNIC_TOPIC_NAME)

        # ── Air sensors (Phidget HUM1001, optional) ───────────────────────
        # Section absent -> no panel, no controller.  Present but disabled ->
        # panel saying so, no controller.  Read once at startup: the settings
        # dialog does not edit this section.
        self._air_cfg: dict | None = _CFG.get('phidgets')
        self._air: PhidgetController | None = controller_from_config(self._air_cfg)
        self._air_roles: list[str] = (
            [r for r in _AIR_ROLES if r in self._air_cfg['sensors']]
            if self._air_cfg else [])
        self._air_rh_vars: dict[str, tk.StringVar] = {
            r: tk.StringVar(value='—') for r in self._air_roles}
        self._air_t_vars: dict[str, tk.StringVar] = {
            r: tk.StringVar(value='—') for r in self._air_roles}
        self._air_mode_var          = tk.StringVar(value='live')   # 'live' | 'sample'
        self._air_last_updated_var  = tk.StringVar(value='—')
        self._air_status_var        = tk.StringVar(value='—')
        self._air_log_var           = tk.StringVar(value='—')
        self._air_tick_count        = 0
        # Wait-for-dry: resolved settings (None without an enabled phidgets
        # section), the latest readings, and per role the monotonic time its
        # current unbroken run of 0.00 %RH began (None = not at 0.00 now).
        self._purge_gate: dict | None = purge_gate_config(self._air_cfg)
        self._air_latest: dict = {}
        self._air_dry_since: dict[str, float | None] = {r: None for r in self._air_roles}
        # 1-s air snapshots taken by _air_tick between the CollectSample
        # command being accepted and OMNIC reporting 100 % -- the same window
        # as start_dtime / end_dtime in measurement-info.  Main thread only.
        self._air_collecting = False
        self._air_coll_samples: list[tuple[datetime, dict]] = []
        # Live-log state (main thread only): an idle air row held one tick so
        # a multimeter sweep in the same second can supersede it; air rows
        # buffered during a collection; the (name, is_bb) of that collection;
        # the last second written, to keep timestamps unique.
        self._livelog_pending: tuple[datetime, dict] | None = None
        self._livelog_buffer: list[tuple[datetime, dict]] = []
        self._livelog_coll: tuple[str, str] | None = None
        self._livelog_last_sec: datetime | None = None
        self._livelog_air_mono = float('-inf')

        # ── Spectra in-memory store ───────────────────────────────────────
        self._spectra_data: dict[str, dict] = {}

        # ── Live poll thread ──────────────────────────────────────────────
        self._poll_thread: threading.Thread | None = None
        self._stop_poll                            = threading.Event()

        # Guard against a second Collect BB click while the pre-dialog
        # multimeter sweep is still in flight.
        self._bb_dialog_pending: bool = False

        # ── OMNIC auto-connect polling state ─────────────────────────────
        self._spec_polling:    bool  = False
        self._spec_poll_start: float = 0.0

        self.protocol('WM_DELETE_WINDOW', self._on_close)
        self._build_ui()
        self._refresh_buttons()

        # ── Logging setup ─────────────────────────────────────────────────
        logging.getLogger().setLevel(logging.DEBUG)

        # GUI panel — INFO and above, human-readable timestamp only.
        _gui_fmt = logging.Formatter(
            '%(asctime)s  [%(levelname)-7s]  %(message)s',
            datefmt='%H:%M:%S',
        )
        self._log_handler = _GuiLogHandler(self._log_text)
        self._log_handler.setFormatter(_gui_fmt)
        self._log_handler.setLevel(logging.INFO)
        logging.getLogger().addHandler(self._log_handler)

        # Rotating file log — DEBUG and above, full timestamps and module info.
        self._log_path = Path(__file__).resolve().parent / 'AutomateFTIR.log'
        _file_fmt = logging.Formatter(
            '%(asctime)s  [%(levelname)-8s]  %(module)s.%(funcName)s  %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
        )
        self._file_log_handler = logging.handlers.RotatingFileHandler(
            self._log_path,
            maxBytes=2 * 1024 * 1024,   # 2 MB per file
            backupCount=3,
            encoding='utf-8',
        )
        self._file_log_handler.setFormatter(_file_fmt)
        self._file_log_handler.setLevel(logging.DEBUG)
        logging.getLogger().addHandler(self._file_log_handler)

        # Write a session-start banner directly to the file (bypasses formatter
        # so it appears as a clean separator regardless of log level filtering).
        _session_start = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self._file_log_handler.stream.write(
            f'\n{"─" * 72}\n'
            f'  Session started: {_session_start}  |  AutomateFTIR {__version__}\n'
            f'{"─" * 72}\n'
        )
        self._file_log_handler.stream.flush()

        logging.info("AutomateFTIR %s started — log: %s", __version__, self._log_path)

        # Configure (if needed) then auto-connect, once the window is visible.
        self.after(600, self._startup)

    # -----------------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------------

    def _build_ui(self) -> None:
        self._build_menubar()
        self._build_top_frame()
        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=6, pady=(2, 0))
        self._build_main_frame()

    def _build_menubar(self) -> None:
        """Attach the window menu bar."""
        menubar = tk.Menu(self)

        settings = tk.Menu(menubar, tearoff=0)
        settings.add_command(label='Instrument configuration…',
                             command=self._on_instrument_config)
        settings.add_separator()
        settings.add_command(label='Experiment parameters…',
                             command=self._on_show_params)
        menubar.add_cascade(label='Settings', menu=settings)

        helpmenu = tk.Menu(menubar, tearoff=0)
        helpmenu.add_command(label='About…', command=self._on_about)
        menubar.add_cascade(label='Help', menu=helpmenu)

        self.config(menu=menubar)

    def _on_about(self) -> None:
        """Show version and the paths this session is using."""
        messagebox.showinfo(
            'About AutomateFTIR',
            f'AutomateFTIR {__version__}\n\n'
            f'Multimeter: {MULTIMETER_ADDRESS}\n'
            f'OMNIC params: {OMNIC_PARAM_DIR}\n'
            f'Data folder: {DEFAULT_DATA_DIR}\n\n'
            f'Log: {self._log_path}',
            parent=self)

    def _on_instrument_config(self, first_run: bool = False) -> None:
        """
        Open the instrument settings dialog and apply the result.

        Re-points and reconnects the multimeter on save, so an address change
        takes effect without restarting.  ``connect`` closes any open session
        first, making the re-point safe even while connected.
        """
        dlg = InstrumentConfigDialog(self, _CFG, first_run=first_run)
        self.wait_window(dlg)
        if not dlg.saved:
            return
        self._mm.address = MULTIMETER_ADDRESS
        self._connect_multimeter()

    # ── Top frame ───────────────────────────────────────────────────────────

    def _build_top_frame(self) -> None:
        top = ttk.Frame(self, padding=(8, 6, 8, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        # ── Row 0: mode selector | OMNIC params | bench align ──────────────
        mode_row = ttk.Frame(top)
        mode_row.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(mode_row, text='Mode:').pack(side=tk.LEFT, padx=(0, 6))
        for mode in ('Emission', 'Transmission', 'Reflectance'):
            ttk.Radiobutton(
                mode_row, text=mode, variable=self._mode_var,
                value=mode, command=self._on_mode_change,
            ).pack(side=tk.LEFT, padx=(0, 4))

        ttk.Separator(mode_row, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=10, pady=2)

        ttk.Label(mode_row, text='OMNIC Params:').pack(side=tk.LEFT, padx=(0, 4))
        self._cb_exp = ttk.Combobox(
            mode_row,
            textvariable=self._exp_file_var,
            values=self._exp_files,
            state='readonly',
            width=36,
        )
        self._cb_exp.pack(side=tk.LEFT, padx=(0, 4))
        self._cb_exp.bind('<<ComboboxSelected>>', self._on_exp_file_change)
        self._btn_load_params = ttk.Button(
            mode_row, text='Load', command=self._spec_auto_load_params,
            state='disabled')
        self._btn_load_params.pack(side=tk.LEFT, padx=(0, 4))
        self._btn_show_params = ttk.Button(
            mode_row, text='Show Params', command=self._on_show_params,
            state='disabled')
        self._btn_show_params.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Separator(mode_row, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=4, pady=2)

        self._btn_bench_align = ttk.Button(
            mode_row, text='Bench Align', command=self._on_bench_align)
        self._btn_bench_align.pack(side=tk.LEFT, padx=(4, 0))

        # Pre-collection wait: minimum timer and (with air sensors) Wait for
        # dry.  Shown in every mode; _refresh_buttons binds the controls to
        # the current mode group's settings.
        tr = self._purge_settings['Transmission']
        self._purge_frame = ttk.Frame(mode_row)
        ttk.Separator(self._purge_frame, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=(10, 4), pady=2)
        self._purge_check = ttk.Checkbutton(
            self._purge_frame,
            text='Purge delay:',
            variable=tr['enabled'],
            command=self._on_purge_toggle,
        )
        self._purge_check.pack(side=tk.LEFT)
        self._purge_spinbox = ttk.Spinbox(
            self._purge_frame,
            textvariable=tr['delay'],
            from_=0, to=300, increment=5, width=4,
        )
        self._purge_spinbox.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Label(self._purge_frame, text='s').pack(side=tk.LEFT)
        self._dry_check: ttk.Checkbutton | None = None
        if self._purge_gate is not None:
            self._dry_check = ttk.Checkbutton(
                self._purge_frame,
                text='Wait for dry',
                variable=tr['dry'],
            )
            self._dry_check.pack(side=tk.LEFT, padx=(10, 0))
        # Not packed initially; _refresh_buttons packs this frame.

        # ── Row 1: collection | name | processing | save folder ────────────
        btn_row = ttk.Frame(top)
        btn_row.pack(side=tk.TOP, fill=tk.X, pady=(4, 0))

        # Collection buttons — order managed entirely by _refresh_buttons().
        self._btn_collect_bb = ttk.Button(
            btn_row, text='Collect BB', command=self._on_collect_bb)
        self._btn_collect_bkg = ttk.Button(
            btn_row, text='Collect Bkg', command=self._on_collect_bkg)
        self._btn_collect_blank = ttk.Button(
            btn_row, text='Collect Blank', command=self._on_collect_blank)
        self._btn_collect_sample = ttk.Button(
            btn_row, text='Collect Sample', command=self._on_collect_sample)

        # Name entry — packed by _refresh_buttons() immediately after Collect Sample.
        self._name_label = ttk.Label(btn_row, text='Name:')
        self._sample_name_entry = ttk.Entry(btn_row, width=22)

        # Separator between name entry and processing buttons.
        self._coll_proc_sep = ttk.Separator(btn_row, orient=tk.VERTICAL)

        # Processing buttons — one visible at a time, inside a sub-frame so
        # pack_forget/pack order stays predictable.
        self._proc_frame = ttk.Frame(btn_row)

        self._btn_emcal = ttk.Button(
            self._proc_frame, text='emcal()', command=self._on_emcal,
            state='disabled')

        self._btn_tracal = ttk.Button(
            self._proc_frame, text='tracal()', command=self._on_tracal,
            state='disabled')

        self._btn_refcal = ttk.Button(
            self._proc_frame, text='refcal()', command=self._on_refcal,
            state='disabled')

        # Right side — save folder (packed RIGHT, rightmost first)
        ttk.Button(
            btn_row, text='Browse…', command=self._on_browse_folder,
        ).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(
            btn_row, text='Load…', command=self._on_load_session,
        ).pack(side=tk.RIGHT, padx=(0, 2))
        ttk.Entry(
            btn_row,
            textvariable=self._save_fdir_var,
            state='readonly',
        ).pack(side=tk.RIGHT, padx=(0, 4), expand=True, fill=tk.X)
        ttk.Label(btn_row, text='Save to:').pack(side=tk.RIGHT, padx=(4, 4))
        ttk.Separator(btn_row, orient=tk.VERTICAL).pack(
            side=tk.RIGHT, fill=tk.Y, padx=8, pady=2)

        # ── Row 2: status | progress | connect buttons + indicator lights ──
        info_row = ttk.Frame(top)
        info_row.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))

        ttk.Label(info_row, text='Status:').pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(
            info_row,
            textvariable=self._status_var,
            foreground='gray',
            anchor=tk.W,
        ).pack(side=tk.LEFT, padx=(0, 4), expand=True, fill=tk.X)

        # Right side — indicator lights with Connect buttons (rightmost first)
        self._light_multimeter = IndicatorLight(info_row)
        self._light_multimeter.pack(side=tk.RIGHT)
        ttk.Label(info_row, text='Multimeter:').pack(side=tk.RIGHT, padx=(4, 2))
        ttk.Button(
            info_row, text='Connect', width=8,
            command=self._connect_multimeter,
        ).pack(side=tk.RIGHT, padx=(0, 4))

        ttk.Separator(info_row, orient=tk.VERTICAL).pack(
            side=tk.RIGHT, fill=tk.Y, padx=8, pady=2)

        self._light_spectrometer = IndicatorLight(info_row)
        self._light_spectrometer.pack(side=tk.RIGHT)
        ttk.Label(info_row, text='Spectrometer:').pack(side=tk.RIGHT, padx=(4, 2))
        ttk.Button(
            info_row, text='Connect', width=8,
            command=self._connect_spectrometer,
        ).pack(side=tk.RIGHT, padx=(0, 4))

        ttk.Separator(info_row, orient=tk.VERTICAL).pack(
            side=tk.RIGHT, fill=tk.Y, padx=8, pady=2)

        # Progress bar and scan counter — just left of the connect buttons
        self._scan_label = ttk.Label(info_row, text='', width=26, anchor=tk.W)
        self._scan_label.pack(side=tk.RIGHT)

        self._progress_bar = ttk.Progressbar(
            info_row,
            variable=self._progress_var,
            mode='determinate',
            maximum=100,
            length=750,
        )
        self._progress_bar.pack(side=tk.RIGHT, padx=(8, 4))

    # ── Main area ────────────────────────────────────────────────────────────

    def _build_main_frame(self) -> None:
        main = ttk.Frame(self, padding=(6, 4))
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        paned = ttk.PanedWindow(main, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        self._build_plot_panel(paned)
        self._build_right_panel(paned)

    def _build_plot_panel(self, parent: ttk.PanedWindow) -> None:
        plot_frame = ttk.Frame(parent)
        parent.add(plot_frame, weight=4)

        # ── Nav bar: display mode + scale mode ────────────────────────────
        nav = ttk.Frame(plot_frame)
        nav.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 2))

        ttk.Radiobutton(
            nav, text='Stacked', variable=self._plot_mode_var,
            value='stacked', command=self._refresh_plot,
        ).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Radiobutton(
            nav, text='Single', variable=self._plot_mode_var,
            value='single', command=self._refresh_plot,
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(nav, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        ttk.Radiobutton(
            nav, text='Common scale', variable=self._scale_mode_var,
            value='common', command=self._refresh_plot,
        ).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Radiobutton(
            nav, text='Normalized', variable=self._scale_mode_var,
            value='normalized', command=self._refresh_plot,
        ).pack(side=tk.LEFT)

        ttk.Separator(nav, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=8, pady=2)

        self._sbm_rb = ttk.Radiobutton(
            nav, text='Single Beam', variable=self._display_var,
            value='sbm', command=self._refresh_plot,
        )
        self._sbm_rb.pack(side=tk.LEFT, padx=(0, 2))

        # ── Emission display mode buttons (Radiance, Emissivity) ───────────
        self._radiance_rb = ttk.Radiobutton(
            nav, text='Radiance', variable=self._display_var,
            value='radiance', command=self._refresh_plot, state='disabled',
        )
        self._emissivity_rb = ttk.Radiobutton(
            nav, text='Emissivity', variable=self._display_var,
            value='emissivity', command=self._refresh_plot, state='disabled',
        )
        # Initially packed (Emission is the default mode).
        self._radiance_rb.pack(side=tk.LEFT, padx=(0, 2))
        self._emissivity_rb.pack(side=tk.LEFT, padx=(0, 2))

        # ── T/R display mode buttons (hidden until mode switches) ──────────
        # Transmission: Transmittance | Absorbance | Optical Depth
        self._transmittance_rb = ttk.Radiobutton(
            nav, text='Transmittance', variable=self._display_var,
            value='transmittance', command=self._refresh_plot, state='disabled',
        )
        self._absorbance_rb = ttk.Radiobutton(
            nav, text='Absorbance', variable=self._display_var,
            value='absorbance', command=self._refresh_plot, state='disabled',
        )
        self._od_rb = ttk.Radiobutton(
            nav, text='Opt. Depth', variable=self._display_var,
            value='od', command=self._refresh_plot, state='disabled',
        )
        # Reflectance
        self._reflectance_rb = ttk.Radiobutton(
            nav, text='Reflectance', variable=self._display_var,
            value='reflectance', command=self._refresh_plot, state='disabled',
        )
        # Kirchhoff complement (1 − E/T/R) — shared across all modes;
        # label text is updated by _refresh_buttons before packing.
        self._kirchhoff_rb = ttk.Radiobutton(
            nav, text='1−E (Kirchhoff)', variable=self._display_var,
            value='kirchhoff', command=self._refresh_plot, state='disabled',
        )
        # All start hidden; _refresh_buttons packs the right ones.

        # Color scheme selector (right side of nav bar)
        cb_scheme = ttk.Combobox(
            nav,
            textvariable=self._color_scheme_var,
            values=list(_COLOR_SCHEMES.keys()),
            state='readonly',
            width=10,
        )
        cb_scheme.pack(side=tk.RIGHT, padx=(0, 4))
        cb_scheme.bind('<<ComboboxSelected>>', self._on_color_scheme_change)
        ttk.Label(nav, text='Color Scheme:').pack(side=tk.RIGHT, padx=(0, 2))

        # ── Matplotlib canvas + toolbar (expanding inner frame) ───────────
        canvas_frame = ttk.Frame(plot_frame)
        canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._fig = Figure(figsize=(10, 5), dpi=100)
        self._ax  = self._fig.add_subplot(111)
        self._fig.subplots_adjust(top=0.87, bottom=0.10, left=0.08, right=0.97)

        self._ax.set_xlabel('Wavenumber (cm⁻\xb9)')
        self._ax.set_ylabel('Single Beam')
        self._ax.set_xlim(2000, 200)

        self._canvas = FigureCanvasTkAgg(self._fig, master=canvas_frame)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self._canvas, canvas_frame)

        self._secax = _add_top_axis(self._ax)
        self._canvas.draw()

        # ── Log panel ─────────────────────────────────────────────────────
        log_lf = ttk.LabelFrame(plot_frame, text='Log', padding=(4, 2))
        log_lf.pack(side=tk.TOP, fill=tk.X, padx=4, pady=(4, 4))

        log_scroll = ttk.Scrollbar(log_lf, orient=tk.VERTICAL)
        self._log_text = tk.Text(
            log_lf,
            height=8,
            state='disabled',
            font=('TkFixedFont', 9),
            yscrollcommand=log_scroll.set,
            wrap=tk.WORD,
        )
        log_scroll.config(command=self._log_text.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._log_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Colour tags — applied per log level.
        self._log_text.tag_config('debug',   foreground='#999999')
        self._log_text.tag_config('info',    foreground='#555555')
        self._log_text.tag_config('warning', foreground='#bb7700')
        self._log_text.tag_config('error',   foreground='#cc2200')

    # ── Right panel ──────────────────────────────────────────────────────────

    def _build_right_panel(self, parent: ttk.PanedWindow) -> None:
        right = ttk.Frame(parent, width=int(self._sw * 0.20))
        right.pack_propagate(False)
        parent.add(right, weight=0)

        # ── Collected spectra listbox ──────────────────────────────────────
        spec_lf = ttk.LabelFrame(right, text='Collected Spectra', padding=4)
        spec_lf.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=2, pady=(2, 4))

        lb_frame = ttk.Frame(spec_lf)
        lb_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        sb = ttk.Scrollbar(lb_frame, orient=tk.VERTICAL)
        self._spectra_lb = tk.Listbox(
            lb_frame,
            yscrollcommand=sb.set,
            selectmode=tk.SINGLE,
            exportselection=False,
            font=('TkFixedFont', 11),
            activestyle='dotbox',
        )
        sb.config(command=self._spectra_lb.yview)
        self._spectra_lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._spectra_lb.bind('<<ListboxSelect>>', self._on_spectra_select)

        btn_spec_row = ttk.Frame(spec_lf)
        btn_spec_row.pack(side=tk.TOP, fill=tk.X, pady=(4, 0))
        ttk.Button(
            btn_spec_row, text='Delete Single',
            command=self._on_delete_spectrum,
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            btn_spec_row, text='Delete All',
            command=self._on_delete_all_spectra,
        ).pack(side=tk.LEFT)

        # ── Instrument readings ────────────────────────────────────────────
        # Without a `phidgets` config section the multimeter panel stands
        # alone, exactly as before.  With one, the multimeter and the air
        # monitor share the space as two tabs, each with Live / Sample modes.
        if self._air_cfg is None:
            self._build_multimeter_panel(right)
            return
        nb = ttk.Notebook(right)
        nb.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(0, 2))
        mm_tab  = ttk.Frame(nb, padding=(10, 6))
        air_tab = ttk.Frame(nb, padding=(10, 6))
        nb.add(mm_tab,  text='Multimeter')
        nb.add(air_tab, text='Air monitor')
        self._build_multimeter_panel(mm_tab, framed=False)
        self._build_air_panel(air_tab)

    def _build_air_panel(self, air_frame: tk.Widget) -> None:
        """
        Humidity / air-temperature readings, one row per bound role.

        Live mode shows the driver's latest values (1 s refresh); Sample mode
        shows the per-collection means stored with the spectrum selected in
        the list, mirroring the multimeter panel.
        """
        # Columns: location | RH value | %RH | T value | °C
        air_frame.columnconfigure(0, weight=0)
        air_frame.columnconfigure(1, weight=1)
        air_frame.columnconfigure(3, weight=1)

        ctrl_row = ttk.Frame(air_frame)
        ctrl_row.grid(row=0, column=0, columnspan=5, sticky=tk.EW, pady=(0, 2))
        ttk.Radiobutton(
            ctrl_row, text='Live', variable=self._air_mode_var, value='live',
            command=self._on_air_mode_change,
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Radiobutton(
            ctrl_row, text='Sample', variable=self._air_mode_var, value='sample',
            command=self._on_air_mode_change,
        ).pack(side=tk.LEFT)

        ttk.Label(
            air_frame, text=_AIR_CAUTION, anchor=tk.W, foreground='#b36b00',
            font=('TkDefaultFont', 9, 'bold'),
        ).grid(row=1, column=0, columnspan=5, sticky=tk.W, pady=(2, 4))

        grid_row = 2
        if not self._air_cfg.get('enabled'):
            ttk.Label(
                air_frame, text='Disabled in instrument_config.yaml',
                anchor=tk.W, foreground='gray',
            ).grid(row=grid_row, column=0, columnspan=5, sticky=tk.W)
            return

        for role in self._air_roles:
            ttk.Label(air_frame, text=f'{_AIR_ROLE_LABELS[role]}:', anchor=tk.W).grid(
                row=grid_row, column=0, sticky=tk.W, padx=(0, 4), pady=1)
            ttk.Label(air_frame, textvariable=self._air_rh_vars[role], anchor=tk.E,
                      font=('TkFixedFont', 11)).grid(
                row=grid_row, column=1, sticky=tk.EW, padx=(0, 2), pady=1)
            ttk.Label(air_frame, text='%RH', anchor=tk.W, foreground='gray').grid(
                row=grid_row, column=2, sticky=tk.W, padx=(0, 6), pady=1)
            ttk.Label(air_frame, textvariable=self._air_t_vars[role], anchor=tk.E,
                      font=('TkFixedFont', 11)).grid(
                row=grid_row, column=3, sticky=tk.EW, padx=(0, 2), pady=1)
            ttk.Label(air_frame, text='°C', anchor=tk.W, foreground='gray').grid(
                row=grid_row, column=4, sticky=tk.W, pady=1)
            grid_row += 1

        ttk.Separator(air_frame, orient=tk.HORIZONTAL).grid(
            row=grid_row, column=0, columnspan=5, sticky=tk.EW, pady=(6, 2))
        grid_row += 1
        for label, var in (('Last updated:', self._air_last_updated_var),
                           ('Sensors:', self._air_status_var),
                           ('Long-term log:', self._air_log_var)):
            ttk.Label(air_frame, text=label, anchor=tk.W, foreground='gray',
                      font=('TkDefaultFont', 9)).grid(
                row=grid_row, column=0, sticky=tk.W, padx=(0, 4), pady=1)
            lbl = ttk.Label(air_frame, textvariable=var, anchor=tk.E,
                            foreground='gray', font=('TkFixedFont', 9))
            lbl.grid(row=grid_row, column=1, columnspan=4, sticky=tk.EW, pady=1)
            if var is self._air_log_var:
                self._air_log_lbl = lbl
            grid_row += 1

    def _build_multimeter_panel(self, parent: tk.Widget, framed: bool = True) -> None:
        """
        Build the multimeter readout.

        Parameters
        ----------
        parent : tk.Widget
            Container.
        framed : bool, optional
            True (default): a titled 'Multimeter' frame packed into *parent*,
            the stand-alone layout.  False: grid directly into *parent*, which
            is then a notebook tab that already carries the title.
        """
        if framed:
            mm_frame = ttk.LabelFrame(parent, text='Multimeter', padding=(10, 6))
            mm_frame.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(0, 2))
        else:
            mm_frame = parent
        # Column 0: channel labels (fixed); column 1: values (expands to fill
        # available width); column 2: units (fixed).
        mm_frame.columnconfigure(0, weight=0)
        mm_frame.columnconfigure(1, weight=1)
        mm_frame.columnconfigure(2, weight=0)

        # ── Mode controls ──────────────────────────────────────────────────
        ctrl_row = ttk.Frame(mm_frame)
        ctrl_row.grid(row=0, column=0, columnspan=3, sticky=tk.EW, pady=(0, 2))

        ttk.Radiobutton(
            ctrl_row, text='Live', variable=self._mm_mode_var, value='live',
            command=self._on_mm_mode_change,
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Radiobutton(
            ctrl_row, text='Sample', variable=self._mm_mode_var,
            value='sample', command=self._on_mm_mode_change,
        ).pack(side=tk.LEFT, padx=(0, 10))
        self._btn_refresh = ttk.Button(
            ctrl_row, text='Refresh', command=self._on_refresh, width=9)
        self._btn_refresh.pack(side=tk.RIGHT, padx=(4, 0))

        ttk.Separator(mm_frame, orient=tk.HORIZONTAL).grid(
            row=1, column=0, columnspan=3, sticky=tk.EW, pady=(4, 6))

        grid_row = 2
        for ch in _PANEL_ORDER:
            ttk.Label(mm_frame, text=f'{ch}: {_CHANNEL_LABELS[ch]}:', anchor=tk.W).grid(
                row=grid_row, column=0, sticky=tk.W, padx=(0, 4), pady=2)
            ttk.Label(
                mm_frame,
                textvariable=self._channel_vars[ch],
                anchor=tk.E,
                font=('TkFixedFont', 11),
            ).grid(row=grid_row, column=1, sticky=tk.EW, padx=(0, 4), pady=2)
            ttk.Label(
                mm_frame,
                text=_CHANNEL_UNITS[ch],
                anchor=tk.W,
                foreground='gray',
            ).grid(row=grid_row, column=2, sticky=tk.W, pady=2)
            grid_row += 1

            if ch == _PANEL_SEPARATOR_AFTER:
                ttk.Label(
                    mm_frame, text='BB temp (est.):', anchor=tk.W, foreground='gray',
                ).grid(row=grid_row, column=0, sticky=tk.W, padx=(0, 4), pady=(2, 2))
                ttk.Label(
                    mm_frame,
                    textvariable=self._bb_temp_var,
                    anchor=tk.E,
                    font=('TkFixedFont', 11),
                    foreground='gray',
                ).grid(row=grid_row, column=1, sticky=tk.EW, padx=(0, 4), pady=(2, 2))
                ttk.Label(
                    mm_frame, text='°C', anchor=tk.W, foreground='gray',
                ).grid(row=grid_row, column=2, sticky=tk.W, pady=(2, 2))
                grid_row += 1

                ttk.Separator(mm_frame, orient=tk.HORIZONTAL).grid(
                    row=grid_row, column=0, columnspan=3,
                    sticky=tk.EW, pady=(4, 4))
                grid_row += 1

        # ── Last-updated timestamp ─────────────────────────────────────────
        ttk.Separator(mm_frame, orient=tk.HORIZONTAL).grid(
            row=grid_row, column=0, columnspan=3, sticky=tk.EW, pady=(6, 2))
        grid_row += 1
        ttk.Label(
            mm_frame, text='Last updated:', anchor=tk.W,
            foreground='gray', font=('TkDefaultFont', 9),
        ).grid(row=grid_row, column=0, sticky=tk.W, padx=(0, 4), pady=(2, 2))
        ttk.Label(
            mm_frame, textvariable=self._mm_last_updated_var,
            anchor=tk.E, foreground='gray',
            font=('TkFixedFont', 9),
        ).grid(row=grid_row, column=1, columnspan=2, sticky=tk.EW, pady=(2, 2))

    # -----------------------------------------------------------------------
    # Connection management
    # -----------------------------------------------------------------------

    def _startup(self) -> None:
        """
        Run first-run configuration if needed, then auto-connect.

        The two steps are serialised deliberately.  The settings dialog is
        modal and runs a nested event loop, so scheduling auto-connect
        separately would let it fire while the dialog is still open — and try
        to reach the template's placeholder address.
        """
        if _CONFIG_FIRST_RUN:
            logging.info("No instrument configuration found — prompting")
            self._on_instrument_config(first_run=True)
        self._connect_air()
        self._auto_connect()

    # -----------------------------------------------------------------------
    # Air sensors (Phidget)
    # -----------------------------------------------------------------------

    def _connect_air(self) -> None:
        """
        Open the air-sensor channels and start the 1 s display refresh.

        Never blocks or raises: the driver opens channels without waiting for
        attachment, and reports a missing library or server as a status line.
        Independent of the multimeter and OMNIC -- humidity matters in every
        mode, so it is shown whatever else is connected.
        """
        if self._air is None:
            return
        if not self._air.connect():
            logging.warning("Air sensors: %s", self._air.unavailable_reason)
        self.after(_AIR_REFRESH_MS, self._air_tick)

    def _air_tick(self) -> None:
        """Main thread: refresh the air panel from the driver's cached values."""
        if self._air is None:
            return
        # Attach/detach events are queued by the driver's callbacks and logged
        # here, on the main thread (logging from the callback deadlocked Tk).
        self._air.log_events()
        readings = self._air.read()
        now = datetime.now()
        self._update_dry_tracking(readings)
        if self._air_collecting:
            self._air_coll_samples.append((now, readings))
        self._live_log_air_tick(now, readings)
        if self._air_mode_var.get() == 'live':
            any_fresh = False
            for role in self._air_roles:
                r = readings.get(role)
                rh = float('nan') if r is None else r.rh_pct
                t  = float('nan') if r is None else r.air_temp_c
                self._air_rh_vars[role].set('—' if np.isnan(rh) else f'{rh:.2f}')
                self._air_t_vars[role].set('—' if np.isnan(t) else f'{t:.2f}')
                any_fresh |= not (np.isnan(rh) and np.isnan(t))
            if any_fresh:
                self._air_last_updated_var.set(datetime.now().strftime('%H:%M:%S'))
        # The full reason for an unusable driver is logged by _connect_air; the
        # narrow panel only needs to say so.
        self._air_status_var.set(self._air.summary() if self._air.connected
                                 else 'unavailable (see log)')

        if self._air_tick_count % _AIR_LOG_CHECK_EVERY == 0:
            self._update_air_log_status()
        self._air_tick_count += 1
        self.after(_AIR_REFRESH_MS, self._air_tick)

    def _update_dry_tracking(self, readings: dict) -> None:
        """
        Track, per role, how long it has read 0.00 %RH without a break.

        Called by _air_tick once a second.  Any reading above 0.00, or none
        (unavailable / stale), ends the run; the hold restarts from zero.
        """
        self._air_latest = readings
        mono = time.monotonic()
        for role in self._air_roles:
            r = readings.get(role)
            dry = (r is not None and not np.isnan(r.rh_pct) and r.rh_pct < _DRY_RH_PCT)
            if not dry:
                self._air_dry_since[role] = None
            elif self._air_dry_since[role] is None:
                self._air_dry_since[role] = mono

    @staticmethod
    def _purge_group(mode: str) -> str:
        """Key of *mode* in ``_purge_settings`` (one settings group per mode)."""
        return mode

    def _purge_gate_roles(self, mode: str) -> list[str]:
        """Gating roles for *mode*; empty without air sensors."""
        if self._purge_gate is None:
            return []
        return list(self._purge_gate[PURGE_GATE_ROLE_KEYS[mode]])

    def _dry_gate_status(self, roles: list[str]) -> dict:
        """
        Current state of the humidity gate over *roles*.

        Returns
        -------
        dict
            ``roles`` (the gating roles), ``rh`` (role -> latest %RH, NaN if
            none, for every configured role), ``dry_for`` (gating role ->
            seconds at 0.00, or None), ``available`` (driver connected and
            every gating role has a current reading) and ``met`` (available
            and every gating role held 0.00 for the hold time).
        """
        mono = time.monotonic()
        rh = {r: (self._air_latest[r].rh_pct if r in self._air_latest else float('nan'))
              for r in self._air_roles}
        dry_for = {r: (None if self._air_dry_since.get(r) is None
                       else mono - self._air_dry_since[r]) for r in roles}
        available = (self._air is not None and self._air.connected
                     and all(not np.isnan(rh.get(r, float('nan'))) for r in roles))
        hold = self._purge_gate['hold_s'] if self._purge_gate else 0.0
        met = available and all(d is not None and d >= hold for d in dry_for.values())
        return {'roles': list(roles), 'rh': rh, 'dry_for': dry_for,
                'available': available, 'met': met}

    def _on_air_mode_change(self) -> None:
        """Switch the air tab between live values and the selected spectrum's stats."""
        if self._air_mode_var.get() == 'live':
            # Repopulated by the next tick (within 1 s); blank until then
            # rather than show the previous spectrum's values as if live.
            for role in self._air_roles:
                self._air_rh_vars[role].set('—')
                self._air_t_vars[role].set('—')
        else:
            self._display_selected_spectrum_air()

    def _display_selected_spectrum_air(self) -> None:
        """
        Show the per-collection air means stored with the selected spectrum.

        ``air_stats`` is ``{role: {'rh': {...}, 'airT': {...}}}`` with
        mean/std/min/max per quantity, filled at collection and on session
        load.  Spectra collected before air monitoring existed have none and
        show '—'.
        """
        name  = self._selected_spectrum_name()
        stats = self._spectra_data.get(name, {}).get('air_stats', {}) if name else {}
        for role in self._air_roles:
            for qty, var in (('rh', self._air_rh_vars[role]), ('airT', self._air_t_vars[role])):
                s = stats.get(role, {}).get(qty, {})
                mean = s.get('mean', '')
                var.set(f'{mean:.2f}' if isinstance(mean, float) and not np.isnan(mean) else '—')
        self._air_last_updated_var.set(name if (name and stats) else '—')

    def _update_air_log_status(self) -> None:
        """
        Show how long ago the background logger last wrote.

        The GUI is not the long-term monitor -- it runs only while open -- so
        this line is how an operator notices the logger has stopped.
        """
        longterm = self._air_cfg['longterm']
        interval = float(longterm['summary_interval_s'])
        try:
            files = list(Path(longterm['directory']).glob('phidget_longterm_*.csv'))
            newest = max((f.stat().st_mtime for f in files), default=None)
        except OSError:
            newest = None
        if newest is None:
            text, colour = 'no files found', 'red'
        else:
            age = time.time() - newest
            stale = age > _AIR_LOG_STALE_INTERVALS * interval
            text = (f'last write {age:.0f} s ago' if age < 120
                    else f'last write {age / 60:.0f} min ago')
            colour = 'red' if stale else 'dark green'
        self._air_log_var.set(text)
        self._air_log_lbl.config(foreground=colour)

    def _auto_connect(self) -> None:
        """Connect to the multimeter; connect to OMNIC if already open, else launch it."""
        self._connect_multimeter()
        # Try DDE first — if OMNIC is already running this succeeds immediately.
        logging.info("Attempting spectrometer connection via DDE…")
        if self._spec.connect():
            self._light_spectrometer.set_state('ok')
            logging.info("Spectrometer connected via DDE")
            self._spec_auto_load_params()
            return
        # OMNIC not yet open — launch it and start polling.
        try:
            subprocess.Popen([str(OMNIC_EXE)])
            logging.info("OMNIC launched: %s", OMNIC_EXE)
        except Exception as exc:
            logging.error("Failed to launch OMNIC: %s", exc)
            self._status_var.set(
                'Could not launch OMNIC — open it manually, then click Connect')
            return
        self._spec_polling    = True
        self._spec_poll_start = time.monotonic()
        self._status_var.set(
            f'OMNIC launching… waiting up to {OMNIC_AUTOCONNECT_TIMEOUT_S}s')
        self.after(OMNIC_AUTOCONNECT_POLL_MS, self._spec_poll_connect)

    def _spec_poll_connect(self) -> None:
        """Main thread: retry DDE connect every poll interval until ready or timed out."""
        if not self._spec_polling:
            return  # cancelled by a manual Connect click
        if self._spec.connect():
            self._spec_polling = False
            self._light_spectrometer.set_state('ok')
            logging.info("Spectrometer connected via DDE")
            self._spec_auto_load_params()
            return
        elapsed   = time.monotonic() - self._spec_poll_start
        remaining = int(OMNIC_AUTOCONNECT_TIMEOUT_S - elapsed)
        if remaining <= 0:
            self._spec_polling = False
            self._light_spectrometer.set_state('error')
            self._status_var.set(
                f'OMNIC did not respond in {OMNIC_AUTOCONNECT_TIMEOUT_S}s — '
                'check OMNIC then click Connect')
            logging.warning("OMNIC auto-connect timed out after %.0fs", elapsed)
            return
        self._status_var.set(f'Waiting for OMNIC… ({remaining}s remaining)')
        self.after(OMNIC_AUTOCONNECT_POLL_MS, self._spec_poll_connect)

    def _spec_auto_load_params(self) -> None:
        """Load the currently selected .exp file and query experiment parameters."""
        exp_file = self._exp_file_var.get()
        exp_path = str(OMNIC_PARAM_DIR / exp_file)
        try:
            self._spec.load_experiment(exp_path)
            self._status_var.set(f'Ready — parameters loaded: {exp_file}')
            logging.info("OMNIC parameters loaded: %s", exp_path)
        except Exception as exc:
            logging.error("Auto load params failed: %s", exc)
            self._status_var.set('Spectrometer connected — parameter load failed')
            return
        params = self._spec.query_exp_params()
        params['exp_file'] = exp_file
        self._exp_params = params
        self._btn_load_params.config(state='normal')
        self._btn_show_params.config(state='normal')

    def _connect_multimeter(self) -> None:
        """
        Try to connect to the Keithley; update the indicator light and,
        if in live mode, start the background polling thread.
        """
        self._status_var.set('Connecting to multimeter…')
        self.update_idletasks()
        if self._mm.connect():
            self._light_multimeter.set_state('ok')
            self._status_var.set('Multimeter connected')
            logging.info("Multimeter connected")
            # Immediate first read so the display is populated right away.
            threading.Thread(target=self._refresh_worker, daemon=True).start()
            if self._mm_mode_var.get() == 'live':
                self._start_live_poll()
        else:
            self._light_multimeter.set_state('error')
            self._status_var.set('Multimeter connection failed')
            logging.error("Multimeter connection failed")

    def _connect_spectrometer(self) -> None:
        """Try to connect to OMNIC via DDE; cancel any auto-connect polling first."""
        self._spec_polling = False  # stop the auto-connect loop if running
        self._status_var.set('Connecting to spectrometer…')
        self.update_idletasks()
        if self._spec.connect():
            self._light_spectrometer.set_state('ok')
            logging.info("Spectrometer connected via DDE")
            self._spec_auto_load_params()
        else:
            self._light_spectrometer.set_state('error')
            self._status_var.set('Spectrometer connection failed — is OMNIC open?')
            logging.error("Spectrometer connection failed — OMNIC not responding")

    # -----------------------------------------------------------------------
    # Live poll
    # -----------------------------------------------------------------------

    def _start_live_poll(self) -> None:
        """Launch the background multimeter polling thread if not already running.

        No-op outside Emission mode.  The multimeter is display-only in
        Transmission / Reflectance and ``_append_live_log`` discards those
        readings, so polling there would cycle the Keithley relays for data
        that is never used.  Gating here covers every caller.
        """
        if self._mode_var.get() != 'Emission':
            return
        # Retire any existing thread and hand the new one its own stop flag.
        # A previous thread is usually still mid-sleep here (collections are
        # shorter than MM_POLL_INTERVAL_S), and reviving it by clearing a
        # shared flag races with its own wake-up check.  Per-thread events
        # make the handover unambiguous: the retired thread sees its flag set
        # and exits at its next wake without touching the instrument.
        self._stop_poll.set()
        self._stop_poll = threading.Event()
        self._poll_thread = threading.Thread(
            target=self._live_poll_loop, args=(self._stop_poll,), daemon=True)
        self._poll_thread.start()

    def _stop_live_poll(self) -> None:
        """Signal the polling thread to exit at its next wake-up."""
        self._stop_poll.set()

    def _live_poll_loop(self, stop: threading.Event) -> None:
        """
        Background thread: read all channels every ``MM_POLL_INTERVAL_S``
        seconds and post the results to the Tk main thread via ``after``.

        Exits cleanly when *stop* is set, the mode leaves Emission, or the
        multimeter disconnects.  The mode check reads the plain ``_last_mode``
        attribute rather than ``_mode_var`` — Tk variables must not be touched
        from a worker thread — and backstops any mode switch that does not
        explicitly stop the thread.

        Parameters
        ----------
        stop : threading.Event
            This thread's own stop flag, assigned by :meth:`_start_live_poll`.
            Not read from ``self`` — the attribute is rebound on every restart.
        """
        # The first sweep waits only for what remains of the interval since the
        # last successful sweep.  The thread is restarted from five places
        # (connect, Live/Sample radio, experiment mode, session load, collection
        # abort), so waiting a full interval on every start left the display
        # blank for up to five minutes after connecting, while reading
        # immediately on every start would cycle the relays on each radio
        # click.  This way the first connect reads at once and automatic
        # sweeps are never closer together than MM_POLL_INTERVAL_S.
        last = self._mm_last_sweep_mono
        wait_s = (0.0 if last is None
                  else max(0.0, MM_POLL_INTERVAL_S - (time.monotonic() - last)))
        while not stop.wait(wait_s):
            wait_s = MM_POLL_INTERVAL_S
            if not self._mm.connected or self._last_mode != 'Emission':
                break
            readings = self._mm.read_all_channels(list(_PANEL_ORDER))
            if not self._mm.connected:
                # A VisaIOError inside read_channel called disconnect(); stop polling.
                self.after(0, lambda: self._light_multimeter.set_state('error'))
                self.after(0, lambda: self._status_var.set(
                    'Multimeter connection lost — click Connect to reconnect'))
                break
            nan_chs = [ch for ch, v in readings.items() if np.isnan(v)]
            if nan_chs:
                logging.warning("Live poll: NaN on channels %s (transient read error)", nan_chs)
                self.after(0, lambda chs=nan_chs: self._status_var.set(
                    f'MM read warning — no data on channel(s) {chs}'))
            self.after(0, lambda r=readings: self._on_live_reading(r))

    def _on_live_reading(self, readings: dict[int, float]) -> None:
        """Main thread: store live snapshot, update display, append to live log."""
        self._live_readings = readings
        self.update_all_channels(readings)
        self._append_live_log(readings)
        if any(not np.isnan(v) for v in readings.values()):
            now = datetime.now()
            self._live_readings_time = now
            self._mm_last_sweep_mono = time.monotonic()
            self._mm_last_updated_var.set(now.strftime('%H:%M:%S'))

    def _append_live_log(
        self,
        readings: dict[int, float],
        ts: datetime | None = None,
        sample_name: str = '',
        is_bb: str = '',
    ) -> None:
        """Append one timestamped multimeter row to the live log CSV.

        No-op in Transmission / Reflectance modes — multimeter data is not
        collected or logged outside Emission mode.  With air sensors the row
        also carries the air snapshot of the same moment (option B: one row
        per timestamp); a pending air-only row for the same second is
        superseded by it.
        """
        if self._save_fdir is None or self._mode_var.get() != 'Emission':
            return
        ts = ts or datetime.now()
        air = self._air.read() if self._air is not None else None
        if self._air_cfg is not None and self._livelog_coll is not None:
            # A live-poll sweep during the pre-collection wait: buffer it with
            # the collection's air rows, which are written when the collection
            # ends -- writing it now would put a later timestamp ahead of them
            # and the unique-timestamp rule would then drop them.
            name, bb = self._livelog_coll
            self._livelog_buffer.append(
                (ts, self._live_log_row(ts, readings, air, name, bb)))
            return
        row = self._live_log_row(ts, readings, air, sample_name, is_bb)
        pending, self._livelog_pending = self._livelog_pending, None
        if pending is not None and pending[0].replace(microsecond=0) != ts.replace(microsecond=0):
            self._live_log_write([pending])
        self._live_log_write([(ts, row)])

    # -- Live log: shared by multimeter and air rows -------------------------
    #
    # Format (decided 2026-10-13, "option B"): the multimeter columns exactly
    # as before, then -- only when air sensors are configured -- rh_<role>,
    # airT_<role> per role and iso_time LAST.  One row per second: a
    # multimeter sweep row carries the air snapshot of that moment; air-only
    # rows (10 s during a collection, 60 s otherwise) leave channel_* blank,
    # because the multimeter was not read then (never forward-filled).
    # Without a `phidgets` section the file is byte-identical to earlier
    # versions.

    def _live_log_columns(self) -> list[str]:
        """Live-log header for this configuration, in order."""
        cols = ['dtime', 'sample_name', 'is_bb'] + [f'channel_{ch}' for ch in _PANEL_ORDER]
        if self._air_cfg is not None:
            cols += _air_rec.live_log_air_columns() + [_air_rec.ISO_TIME]
        return cols

    def _live_log_row(
        self,
        ts: datetime,
        mm: dict[int, float] | None = None,
        air: dict | None = None,
        sample_name: str = '',
        is_bb: str = '',
    ) -> dict[str, str]:
        """
        One live-log row by column name.

        Multimeter values are written as ``str(value)`` -- what ``csv.writer``
        wrote before, ``'nan'`` included -- so multimeter rows are unchanged.
        """
        row = {'dtime': ts.strftime('%H:%M:%S'), 'sample_name': sample_name, 'is_bb': is_bb}
        if mm is not None:
            for ch in _PANEL_ORDER:
                row[f'channel_{ch}'] = str(mm.get(ch, ''))
        if self._air_cfg is not None:
            row.update(_air_rec.air_snapshot_cells(air))
            row[_air_rec.ISO_TIME] = _air_rec.iso_time(ts)
        return row

    def _live_log_write(self, rows: list[tuple[datetime, dict[str, str]]]) -> None:
        """
        Append *rows* (time-ordered ``(timestamp, row)``) to the live log.

        With air sensors configured, timestamps are kept unique per second:
        rows of one batch falling in the same second are merged (blank cells
        filled from the other row), and a row not after the last one written
        is dropped -- from the live log only; collection statistics are
        computed separately and are unaffected.
        """
        if self._save_fdir is None or not rows:
            return
        log_path = self._save_fdir / f'{self._save_fdir.name}-live-log.csv'
        try:
            self._save_fdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logging.warning("Could not ensure save folder for live log: %s", exc)
            return
        if self._air_cfg is None:
            out = [row for _ts, row in rows]          # behaviour as before
        else:
            merged: dict[datetime, dict[str, str]] = {}
            for ts, row in sorted(rows, key=lambda tr: tr[0]):
                sec = ts.replace(microsecond=0)
                if sec in merged:
                    for k, v in row.items():
                        if v and not merged[sec].get(k):
                            merged[sec][k] = v
                else:
                    merged[sec] = dict(row)
            out = []
            for sec, row in merged.items():
                if self._livelog_last_sec is not None and sec <= self._livelog_last_sec:
                    logging.debug("Live log: row at %s dropped (not after last row)", sec)
                    continue
                out.append(row)
                self._livelog_last_sec = sec
        try:
            _air_rec.append_rows(log_path, out, self._live_log_columns())
        except OSError as exc:
            logging.warning("Could not write live log %s: %s", log_path, exc)

    def _live_log_air_tick(self, now: datetime, readings: dict) -> None:
        """
        Called by _air_tick every second: emit air-only live-log rows.

        During a collection (from the Collect click to save or abort, so the
        T/R purge countdown is included) rows are buffered every
        ``_LIVE_LOG_AIR_COLLECTION_S`` and written merged with the multimeter
        samples at the end.  Otherwise a row is made every
        ``_LIVE_LOG_AIR_IDLE_S`` and held for one tick, so a multimeter sweep
        in the same second can supersede it.
        """
        self._live_log_flush_pending()
        if self._save_fdir is None:
            return
        mono = time.monotonic()
        if self._livelog_coll is not None:
            if mono - self._livelog_air_mono >= _LIVE_LOG_AIR_COLLECTION_S:
                name, is_bb = self._livelog_coll
                self._livelog_buffer.append(
                    (now, self._live_log_row(now, None, readings, name, is_bb)))
                self._livelog_air_mono = mono
        elif mono - self._livelog_air_mono >= _LIVE_LOG_AIR_IDLE_S:
            self._livelog_pending = (now, self._live_log_row(now, None, readings))
            self._livelog_air_mono = mono

    def _live_log_flush_pending(self) -> None:
        """Write the held idle air row now (before a folder change or exit)."""
        pending, self._livelog_pending = self._livelog_pending, None
        if pending is not None:
            self._live_log_write([pending])

    def _live_log_flush_collection(self, mm_rows: list[tuple[datetime, dict]]) -> None:
        """Write a collection's buffered air rows merged with its multimeter rows."""
        rows = mm_rows + self._livelog_buffer
        self._livelog_buffer = []
        self._livelog_coll = None
        self._live_log_write(sorted(rows, key=lambda tr: tr[0]))

    def _on_mm_mode_change(self) -> None:
        """Start or stop live polling when the Live / Sample radio changes."""
        if self._mm_mode_var.get() == 'live':
            if self._mm.connected:
                self._start_live_poll()
            # Restore the last live snapshot, or blank if none yet, together
            # with the time it was taken -- otherwise the label keeps whatever
            # time was last written, which may belong to a different reading.
            for ch in _PANEL_ORDER:
                v = self._live_readings.get(ch)
                self._channel_vars[ch].set('—' if v is None else f'{v:.2f}')
            t = self._live_readings_time
            self._mm_last_updated_var.set('—' if t is None else t.strftime('%H:%M:%S'))
        else:
            self._stop_live_poll()
            self._display_selected_spectrum_channels()

    def _display_selected_spectrum_channels(self) -> None:
        """Show mm_stats for the selected listbox spectrum in Sample mode, or '—'."""
        sel = self._spectra_lb.curselection()
        if not sel:
            for ch in _PANEL_ORDER:
                self._channel_vars[ch].set('—')
            self._bb_temp_var.set('—')
            return
        name    = self._spectra_lb.get(sel[0])
        entry   = self._spectra_data.get(name, {})
        is_bb   = entry.get('is_bb', False)
        mm_stats = entry.get('mm_stats', {})
        for ch in _PANEL_ORDER:
            if ch in {101, 102} and not is_bb:
                self._channel_vars[ch].set('—')
                continue
            s = mm_stats.get(ch)
            if s and s.get('mean', '') != '':
                std = s.get('std', 0.0)
                val = f"{s['mean']:.2f} ± {std:.2f}" if std else f"{s['mean']:.2f}"
                self._channel_vars[ch].set(val)
            else:
                self._channel_vars[ch].set('—')
        # BB temp: show computed value for BB spectra, blank for samples
        if is_bb:
            s101 = mm_stats.get(101, {})
            s102 = mm_stats.get(102, {})
            r1 = s101.get('mean', '')
            r2 = s102.get('mean', '')
            if isinstance(r1, float) and isinstance(r2, float):
                try:
                    self._bb_temp_var.set(f'{r2t_nau(r1, r2) - 273.15:.2f}')
                except Exception:
                    self._bb_temp_var.set('err')
            else:
                self._bb_temp_var.set('—')
        else:
            self._bb_temp_var.set('—')

    # -----------------------------------------------------------------------
    # Plot helpers
    # -----------------------------------------------------------------------

    def _redraw_plot(self) -> None:
        """
        Rebuild the axes from the current display mode and stored data.

        Single Beam mode plots from ``_spectra_data``; Radiance mode plots
        from ``_emcal_result``.  Both respect the stacked/single toggle and
        the normalized scale mode.  BB spectra use fixed colors outside the
        sample color cycle.
        """
        self._secax = None
        self._ax.cla()
        self._ax.set_prop_cycle(color=self._plot_colors)
        self._ax.set_xlabel('Wavenumber (cm⁻\xb9)')

        normalized = self._scale_mode_var.get() == 'normalized'
        display    = self._display_var.get()

        if display in ('radiance', 'emissivity') and self._emcal_result is not None:
            if display == 'radiance':
                self._redraw_radiance(normalized)
            else:
                self._redraw_emissivity(normalized)
        elif display in ('transmittance', 'absorbance', 'od', 'reflectance'):
            self._redraw_ratio(normalized, display)
        elif display == 'kirchhoff':
            self._redraw_kirchhoff(normalized)
        else:
            self._redraw_sbm(normalized)

        self._secax = _add_top_axis(self._ax)
        self._canvas.draw_idle()

    def _redraw_sbm(self, normalized: bool) -> None:
        """Draw single-beam spectra from ``_spectra_data``.

        Line style / color rules
        ------------------------
        * Emission BB spectra   : fixed ``_BB_HOT_COLOR`` / ``_BB_WARM_COLOR``,
                                  ``--`` (hot) or ``:`` (warm).
        * T/R background spectra: ``--``, vibrant cycler (``_VIBRANT_BKG_COLORS``).
        * T/R blank spectra     : ``:``,  vibrant cycler.
        * Sample spectra        : solid,  standard color cycle (prop_cycle).
        """
        self._ax.set_ylabel('Single Beam (normalized)' if normalized else 'Single Beam')

        if not self._spectra_data:
            self._ax.set_xlim(2000, 200)
            return

        names_to_plot = self._names_for_current_mode(list(self._spectra_data))
        all_wn = np.concatenate([self._spectra_data[n]['wn'] for n in names_to_plot])
        self._ax.set_xlim(all_wn.max(), all_wn.min())

        vibrant  = _VIBRANT_BKG_COLORS
        vib_idx  = 0   # shared counter across bkg and blank entries

        for n in names_to_plot:
            entry      = self._spectra_data[n]
            data       = normalize(entry['data']) if normalized else entry['data']
            is_bb      = entry.get('is_bb',    False)
            is_bkg     = entry.get('is_bkg',   False)
            is_blank   = entry.get('is_blank', False)

            if is_bb:
                # Emission blackbody: fixed hot/warm colours
                name_lower = n.lower()
                color = _BB_HOT_COLOR if 'hot' in name_lower else _BB_WARM_COLOR
                ls    = '--'          if 'hot' in name_lower else ':'
                self._ax.plot(entry['wn'], data, label=n, color=color, ls=ls, lw=1.2)
            elif is_bkg:
                # T/R background reference: vibrant cycler, dashed
                color = vibrant[vib_idx % len(vibrant)]
                vib_idx += 1
                self._ax.plot(entry['wn'], data, label=n, color=color, ls='--', lw=1.2)
            elif is_blank:
                # T/R blank: vibrant cycler, dotted
                color = vibrant[vib_idx % len(vibrant)]
                vib_idx += 1
                self._ax.plot(entry['wn'], data, label=n, color=color, ls=':', lw=1.5)
            else:
                # Regular sample: solid line, drawn from the standard prop_cycle
                self._ax.plot(entry['wn'], data, label=n)

        self._ax.legend(fontsize=9, loc='upper left')

    def _redraw_radiance(self, normalized: bool) -> None:
        """Draw calibrated radiance spectra from ``_emcal_result``."""
        r   = self._emcal_result
        wn  = r.get('xaxis', np.array([]))
        rad = r.get('rad', {})

        if wn.size:
            self._ax.set_xlim(wn.max(), wn.min())
        self._ax.set_ylabel('Radiance (normalized)' if normalized
                            else 'Radiance (mW m⁻² sr⁻¹ cm)')

        all_sample_names = r.get('label', [])
        names_to_plot = self._names_for_current_mode(all_sample_names)

        for n in names_to_plot:
            if n not in rad:
                continue
            data = normalize(rad[n]) if normalized else rad[n]
            self._ax.plot(wn, data, label=n)

        # BB reference spectra from the result
        for key, color, ls, label in (
            ('bbh', _BB_HOT_COLOR,  '--', 'BB hot'),
            ('bbc', _BB_WARM_COLOR, ':',  'BB warm'),
        ):
            if key in rad:
                data = normalize(rad[key]) if normalized else rad[key]
                self._ax.plot(wn, data, color=color, ls=ls, lw=1.2, label=label)

        self._ax.legend(fontsize=9, loc='upper left')

    def _redraw_emissivity(self, normalized: bool) -> None:
        """Draw calibrated emissivity spectra from ``_emcal_result``."""
        r     = self._emcal_result
        wn    = r.get('xaxis', np.array([]))
        emiss = r.get('emiss', {})

        if wn.size:
            self._ax.set_xlim(wn.max(), wn.min())
        self._ax.set_ylabel('Emissivity (normalized)' if normalized else 'Emissivity')

        all_sample_names = r.get('label', [])
        names_to_plot = self._names_for_current_mode(all_sample_names)

        for n in names_to_plot:
            if n not in emiss:
                continue
            data = normalize(emiss[n]) if normalized else emiss[n]
            self._ax.plot(wn, data, label=n)

        self._ax.legend(fontsize=9, loc='upper left')

    def _redraw_ratio(self, normalized: bool, quantity: str) -> None:
        """
        Draw transmittance, reflectance, absorbance, or optical depth from
        the pre-computed ``_transmit_result`` or ``_reflect_result`` dict.

        All arithmetic is performed by :func:`transmit` / :func:`reflect`;
        this method only reads the stored arrays and plots them.

        Parameters
        ----------
        quantity : str
            One of ``'transmittance'``, ``'reflectance'``, ``'absorbance'``,
            ``'od'``.
        """
        _YLABEL = {
            'transmittance': 'Transmittance',
            'reflectance':   'Reflectance',
            'absorbance':    'Absorbance (−log₁₀ T)',
            'od':            'Optical Depth (−ln T)',
        }
        ylabel = _YLABEL.get(quantity, quantity)
        self._ax.set_ylabel(ylabel + ' (normalized)' if normalized else ylabel)

        # Route to the correct pre-computed result and output key.
        if quantity in ('transmittance', 'absorbance', 'od'):
            result   = self._tracal_result
            data_key = {'transmittance': 'tra', 'absorbance': 'abs', 'od': 'od'}[quantity]
        else:  # 'reflectance'
            result   = self._refcal_result
            data_key = 'ref'

        if result is None:
            self._ax.set_xlim(2000, 200)
            return

        wn      = result.get('wn', np.array([]))
        spectra = result.get(data_key, {})
        labels  = result.get('header', {}).get('sample_labels', [])

        if wn.size:
            self._ax.set_xlim(wn.max(), wn.min())

        names_to_plot = self._names_for_current_mode(labels)

        for name in names_to_plot:
            if name not in spectra:
                continue
            data = normalize(spectra[name]) if normalized else spectra[name]
            self._ax.plot(wn, data, label=name)

        self._ax.legend(fontsize=9, loc='upper left')

    def _redraw_kirchhoff(self, normalized: bool) -> None:
        """
        Draw the Kirchhoff complement (1 minus the primary quantity) for the
        current mode from the pre-computed result dict.

        * Emission     → 1 − Emissivity  (from ``_emcal_result['emiss']``)
        * Transmission → 1 − Transmittance  (from ``_transmit_result['tra']``)
        * Reflectance  → 1 − Reflectance  (from ``_reflect_result['ref']``)

        Parameters
        ----------
        normalized : bool
            When True, each spectrum is normalised to its peak before plotting.
        """
        mode = self._mode_var.get()
        if mode == 'Emission':
            r = self._emcal_result
            if r is None:
                return
            wn      = r.get('xaxis', np.array([]))
            spectra = r.get('emiss', {})
            labels  = r.get('label', [])
            ylabel  = '1−Emissivity (Kirchhoff)'
        elif mode == 'Transmission':
            r = self._tracal_result
            if r is None:
                return
            wn      = r.get('wn', np.array([]))
            spectra = r.get('tra', {})
            labels  = r.get('header', {}).get('sample_labels', [])
            ylabel  = '1−Transmittance (Kirchhoff)'
        else:  # Reflectance
            r = self._refcal_result
            if r is None:
                return
            wn      = r.get('wn', np.array([]))
            spectra = r.get('ref', {})
            labels  = r.get('header', {}).get('sample_labels', [])
            ylabel  = '1−Reflectance (Kirchhoff)'

        if wn.size:
            self._ax.set_xlim(wn.max(), wn.min())
        self._ax.set_ylabel(ylabel + ' (normalized)' if normalized else ylabel)

        names_to_plot = self._names_for_current_mode(labels)
        for name in names_to_plot:
            if name not in spectra:
                continue
            data = 1.0 - spectra[name]
            if normalized:
                data = normalize(data)
            self._ax.plot(wn, data, label=name)

        self._ax.legend(fontsize=9, loc='upper left')

    def _names_for_current_mode(self, all_names: list[str]) -> list[str]:
        """Return the subset of *all_names* to plot given stacked/single mode."""
        if self._plot_mode_var.get() == 'stacked':
            return all_names
        sel = self._spectra_lb.curselection()
        if sel:
            chosen = self._spectra_lb.get(sel[0])
            if chosen in all_names:
                return [chosen]
        return [all_names[-1]] if all_names else []

    def _refresh_plot(self) -> None:
        """Rebuild the plot from stored spectra (called on mode/scale toggle)."""
        self._redraw_plot()

    def _add_spectrum_to_display(
        self,
        spectrum: dict,
        name: str,
        mm_stats: dict | None = None,
        is_bb: bool = False,
        air_stats: dict | None = None,
    ) -> None:
        """
        Store a spectrum (with optional mm_stats) and update the listbox and plot.

        If *name* already exists in the store (e.g. a re-collect), the stored
        data is updated without adding a duplicate listbox entry.

        Parameters
        ----------
        spectrum : dict
            ``{'wn': np.ndarray, 'data': np.ndarray}``.
        name : str
            Sample name used as the listbox label and legend entry.
        mm_stats : dict or None
            Per-channel statistics dict from :meth:`_compute_mm_stats`.
        is_bb : bool
            True if this spectrum is a blackbody measurement.
        air_stats : dict or None
            Per-role air statistics from ``air_records.compute_air_stats``.
        """
        if name not in self._spectra_data:
            self._spectra_lb.insert(tk.END, name)
            self._spectra_lb.selection_clear(0, tk.END)
            self._spectra_lb.selection_set(tk.END)
        self._spectra_data[name] = {
            **spectrum,
            'mm_stats': mm_stats or {},
            'air_stats': air_stats or {},
            'is_bb':    is_bb,
            'is_bkg':   self._active_collection_is_bkg,
            'is_blank': self._active_collection_is_blank,
            'mode':     self._active_collection_mode,
        }
        # A T/R background collection stores the spectrum for transmit()/reflect().
        if self._active_collection_is_bkg:
            self._bkg_spectrum = spectrum
        self._check_processing_buttons()
        self._redraw_plot()
        if self._mm_mode_var.get() == 'sample':
            self._display_selected_spectrum_channels()
        if self._air_cfg is not None and self._air_mode_var.get() == 'sample':
            self._display_selected_spectrum_air()

    def _on_color_scheme_change(self, _event=None) -> None:
        """Update the sample color cycle and redraw."""
        self._plot_colors = list(_COLOR_SCHEMES[self._color_scheme_var.get()])
        self._redraw_plot()

    # -----------------------------------------------------------------------
    # emcal
    # -----------------------------------------------------------------------

    _BB_HOT_TERMS  = {'bbhot', 'bbh', 'hotbb'}
    _BB_WARM_TERMS = {'bbcold', 'bbc', 'coldbb', 'bbwarm', 'bbw', 'warmbb'}

    @property
    def _has_sample_spectra(self) -> bool:
        """True if at least one non-BB, non-background, non-blank spectrum is in memory."""
        return any(
            not e.get('is_bb') and not e.get('is_bkg') and not e.get('is_blank')
            for e in self._spectra_data.values()
        )

    def _check_processing_buttons(self) -> None:
        """Enable the appropriate processing button for the current mode."""
        mode = self._mode_var.get()
        if mode == 'Emission':
            if self._save_fdir is None:
                self._btn_emcal.config(state='disabled')
                return
            bb_names = [n.lower() for n, e in self._spectra_data.items()
                        if e.get('is_bb')]
            has_hot  = any(any(t in n for t in self._BB_HOT_TERMS)  for n in bb_names)
            has_warm = any(any(t in n for t in self._BB_WARM_TERMS) for n in bb_names)
            self._btn_emcal.config(
                state='normal' if (has_hot and has_warm) else 'disabled')
            # Kirchhoff RB: enabled after emcal has produced a result.
            self._kirchhoff_rb.config(
                state='normal' if self._emcal_result is not None else 'disabled')
        elif mode == 'Transmission':
            # Process button: requires a background AND at least one sample.
            can_process = self._bkg_spectrum is not None and self._has_sample_spectra
            self._btn_tracal.config(state='normal' if can_process else 'disabled')
            # Display RBs: enabled only after transmit() has produced a result.
            dsp_state = 'normal' if self._tracal_result is not None else 'disabled'
            self._transmittance_rb.config(state=dsp_state)
            self._absorbance_rb.config(state=dsp_state)
            self._od_rb.config(state=dsp_state)
            self._kirchhoff_rb.config(state=dsp_state)
        elif mode == 'Reflectance':
            # Process button: requires a background AND at least one sample.
            can_process = self._bkg_spectrum is not None and self._has_sample_spectra
            self._btn_refcal.config(state='normal' if can_process else 'disabled')
            # Display RBs: enabled only after reflect() has produced a result.
            dsp_state = 'normal' if self._refcal_result is not None else 'disabled'
            self._reflectance_rb.config(state=dsp_state)
            self._kirchhoff_rb.config(state=dsp_state)

    def _on_emcal(self) -> None:
        """Open the options dialog, then run emcal() in a background thread."""
        if self._save_fdir is None:
            return
        dlg = EmcalOptionsDialog(self, self._emcal_opts)
        if dlg.result is None:
            return
        self._emcal_opts.update(dlg.result)
        logging.info(
            "emcal() started — method=%s, lab=%s, wn_range=%s",
            self._emcal_opts.get('method'),
            self._emcal_opts.get('lab'),
            self._emcal_opts.get('wn_range'),
        )
        self._btn_emcal.config(state='disabled')
        self._status_var.set('Running emcal()…')
        threading.Thread(
            target=self._run_emcal,
            args=(str(self._save_fdir), dict(self._emcal_opts)),
            daemon=True,
        ).start()

    def _run_emcal(self, fdir: str, opts: dict) -> None:
        """Background: call emcal() and post the result to the main thread."""

        def _bb_provider() -> tuple[float, float]:
            """Show _BBTempsDialog on the main thread; block until user responds."""
            holder: list = [None]
            event  = threading.Event()

            def _show() -> None:
                dlg = _BBTempsDialog(self)
                holder[0] = dlg.result
                event.set()

            self.after(0, _show)
            event.wait()
            if holder[0] is None:
                raise MissingTempsError("BB temperature entry cancelled.")
            return holder[0]

        try:
            result = emcal(
                fdir,
                method              = opts['method'],
                lab                 = opts['lab'],
                max_emiss           = opts['max_emiss'],
                bb_emiss            = opts['bb_emiss'],
                n_bb                = opts['n_bb'],
                temp_halfwidth      = opts['temp_halfwidth'],
                violation_weight    = opts['violation_weight'],
                violation_tol       = opts['violation_tol'],
                escalation_factor   = opts['escalation_factor'],
                max_escalations     = opts['max_escalations'],
                noise_free          = opts['noise_free'],
                apply_dehyd         = opts['apply_dehyd'],
                wn_range            = opts['wn_range'],
                temp_spread         = opts.get('temp_spread', 0.0),
                save                = True,
                ow                  = True,
                on_missing_bb_temps = _bb_provider,
            )
            self.after(0, lambda r=result: self._on_emcal_result(r))
        except MissingTempsError as exc:
            msg = str(exc)
            self.after(0, lambda m=msg: self._status_var.set(f'emcal() aborted: {m}'))
        except Exception as exc:
            msg = str(exc)
            self.after(0, lambda m=msg: (
                messagebox.showerror('emcal() failed', m),
                self._status_var.set('emcal() failed — see log'),
            ))
            logging.exception("emcal() failed")
        finally:
            self.after(0, self._check_processing_buttons)

    def _on_emcal_result(self, result: dict) -> None:
        """Main thread: store emcal result, enable Radiance/Emissivity, switch to Emissivity."""
        self._emcal_result = result
        self._radiance_rb.config(state='normal')
        self._emissivity_rb.config(state='normal')
        self._kirchhoff_rb.config(state='normal')
        n = len(result.get('label', []))
        self._status_var.set(f'emcal() complete — {n} sample(s)')
        logging.info("emcal() complete — %d samples", n)
        self._display_var.set('emissivity')
        self._redraw_plot()

    # -----------------------------------------------------------------------
    # Multimeter helpers
    # -----------------------------------------------------------------------

    def update_channel(self, channel: int, value: float | None) -> None:
        """
        Update the displayed reading for one multimeter channel.

        Parameters
        ----------
        channel : int
            Channel number (101–107).
        value : float or None
            Measured value; pass None or NaN to reset the field to '—'.
        """
        if channel not in self._channel_vars:
            return
        blank = value is None or (isinstance(value, float) and np.isnan(value))
        self._channel_vars[channel].set('—' if blank else f'{value:.2f}')

    def update_all_channels(self, readings: dict) -> None:
        """
        Bulk-update all multimeter channel displays.

        Parameters
        ----------
        readings : dict[int, float]
            Mapping of channel number → measured value.
        """
        for ch, val in readings.items():
            self.update_channel(ch, val)
        if 101 in readings or 102 in readings:
            self._update_bb_temp()

    def _update_bb_temp(self) -> None:
        """Recompute and display the estimated BB target temperature from channels 101 & 102."""
        r1 = self._live_readings.get(101)
        r2 = self._live_readings.get(102)
        if r1 is None or r2 is None:
            self._bb_temp_var.set('—')
            return
        try:
            temp_c = r2t_nau(r1, r2) - 273.15
            self._bb_temp_var.set(f'{temp_c:.2f}')
        except Exception:
            self._bb_temp_var.set('err')

    # -----------------------------------------------------------------------
    # Progress helpers
    # -----------------------------------------------------------------------

    def set_progress(
        self, value: float, status: str = '', n_scans: 'int | None' = None
    ) -> None:
        """
        Update the progress bar, scan counter, and optional status message.

        Parameters
        ----------
        value : float
            Completion percentage, 0–100.
        status : str
            Short status string; unchanged if empty.
        n_scans : int or None
            Number of scans completed so far.  When supplied, the label
            shows ``"n / total scans"`` using the target from
            ``_exp_params['num_scans']``; when ``None`` the label is cleared.
        """
        self._progress_var.set(value)
        if n_scans is not None:
            try:
                total = int(self._exp_params.get('num_scans', 0))
            except (ValueError, TypeError):
                total = 0
            scans_str = f'{n_scans} / {total}' if total > 0 else str(n_scans)
            self._scan_label.config(text=f'{scans_str} scans  ({value:.0f} %)')
        else:
            self._scan_label.config(text='')
        if status:
            self._status_var.set(status)

    # -----------------------------------------------------------------------
    # Folder management
    # -----------------------------------------------------------------------

    def _has_session_data(self) -> bool:
        """Return True if any spectra or processed results are held in memory."""
        return bool(self._spectra_data) or any(
            r is not None
            for r in (self._emcal_result, self._tracal_result, self._refcal_result)
        )

    def _clear_session_data(self) -> None:
        """Wipe all in-memory spectra and processed results and reset the plot."""
        self._spectra_data.clear()
        self._spectra_lb.delete(0, tk.END)
        self._bkg_spectrum    = None
        self._emcal_result    = None
        self._tracal_result = None
        self._refcal_result  = None
        self._display_var.set('sbm')
        self._redraw_plot()
        self._check_processing_buttons()

    # -----------------------------------------------------------------------
    # Load session
    # -----------------------------------------------------------------------

    def _on_load_session(self) -> None:
        """Button handler: pick a folder and reload spectra from it."""
        if self._collection_active:
            messagebox.showwarning('Busy', 'A collection is in progress.')
            return
        if self._has_session_data():
            n    = len(self._spectra_data)
            noun = 'spectrum' if n == 1 else 'spectra'
            if not messagebox.askyesno(
                'Load session?',
                f'You have {n} {noun} in memory.\n\n'
                'Loading a session will clear the current data.\n\nProceed?',
                icon='warning',
                default='no',
            ):
                return
        _init = self._save_fdir or Path.home()
        chosen = filedialog.askdirectory(
            title='Select session folder to load',
            initialdir=str(_init),
        )
        if not chosen:
            return
        self._load_session_from_folder(Path(chosen))

    def _load_session_from_folder(self, folder: Path) -> None:
        """Main thread: read measurement-info CSV, switch mode, launch loader thread.

        Sets the save folder and spectrum counter unconditionally so that new
        collections after loading append to the existing data correctly.

        Parameters
        ----------
        folder : Path
            Session folder chosen by the user.
        """
        self._live_log_flush_pending()    # belongs to the previous folder
        self._save_fdir = folder
        self._save_fdir_var.set(str(folder))
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logging.warning("Could not create session folder: %s", exc)

        csv_path = folder / f'{folder.name}-measurement-info.csv'
        if not csv_path.exists():
            # No measurement-info — treat as a plain Browse (no spectra to load).
            self._spectrum_count = 0
            self._clear_session_data()
            self._refresh_buttons()
            self._check_processing_buttons()
            self._status_var.set('Folder set — no measurement-info found, starting fresh')
            logging.info("Load: no measurement-info in %s — starting fresh", folder)
            return

        # Read all rows from measurement-info.
        try:
            with open(csv_path, 'r', newline='') as fh:
                rows = list(csv.DictReader(fh))
        except Exception as exc:
            messagebox.showerror(
                'Load failed',
                f'Could not read measurement-info:\n{exc}')
            logging.error("Load: could not read %s: %s", csv_path, exc)
            return

        if not rows:
            self._spectrum_count = 0
            self._clear_session_data()
            self._refresh_buttons()
            self._status_var.set('Folder set — measurement-info is empty')
            logging.info("Load: measurement-info empty in %s", folder)
            return

        # ── Determine mode from first row and switch silently ───────────────
        mode = rows[0].get('mode', self._mode_var.get()) or self._mode_var.get()
        if mode != self._mode_var.get():
            self._mode_var.set(mode)
            self._last_mode = mode
            self._exp_files = _scan_exp_files(mode)
            default = _MODE_EXP_DEFAULTS.get(mode, DEFAULT_EXP_FILENAME)
            self._exp_file_var.set(
                default if default in self._exp_files else self._exp_files[0])
            self._cb_exp.config(values=self._exp_files)
            # This path switches mode without going through _on_mode_change,
            # so apply the same Emission-only live-poll gating here.
            if mode == 'Emission':
                if self._mm.connected and self._mm_mode_var.get() == 'live':
                    self._start_live_poll()
            else:
                self._stop_live_poll()

        # ── Set spectrum counter so new spectra don't reuse existing numbers ─
        try:
            nums = [int(r['spectrum_number']) for r in rows
                    if r.get('spectrum_number', '').strip().lstrip('-').isdigit()]
            self._spectrum_count = (max(nums) + 1) if nums else len(rows)
        except Exception:
            self._spectrum_count = len(rows)

        # ── Clear in-memory state before loading ────────────────────────────
        self._clear_session_data()
        self._refresh_buttons()

        n = len(rows)
        self._status_var.set(f'Loading {n} spectrum/spectra…')
        logging.info("Load: starting — %d rows in %s", n, csv_path)

        threading.Thread(
            target=self._load_session_worker,
            args=(folder, rows),
            daemon=True,
        ).start()

    def _parse_mm_stats_from_row(self, row: dict) -> dict[int, dict]:
        """Reconstruct per-channel mm_stats from a measurement-info CSV row.

        Returns a dict in the same format produced by ``_compute_mm_stats``:
        ``{ch: {'mean': float, 'std': float, 'min': float, 'max': float, 'n': int}}``.
        Missing or blank values are stored as empty string, matching the
        convention used for non-Emission rows.

        Parameters
        ----------
        row : dict
            One row from csv.DictReader over the measurement-info CSV.

        Returns
        -------
        dict[int, dict]
        """
        stats: dict[int, dict] = {}
        for ch in _PANEL_ORDER:
            mean_raw = row.get(f'channel_{ch}', '').strip()
            std_raw  = row.get(f'channel_{ch}_std', '').strip()
            min_raw  = row.get(f'channel_{ch}_min', '').strip()
            max_raw  = row.get(f'channel_{ch}_max', '').strip()

            def _f(s: str) -> 'float | str':
                try:
                    return float(s)
                except (ValueError, TypeError):
                    return ''

            mean = _f(mean_raw)
            std  = _f(std_raw)
            mn   = _f(min_raw)
            mx   = _f(max_raw)
            n    = 1 if isinstance(mean, float) else 0
            stats[ch] = {
                'mean': mean,
                'std':  std  if isinstance(std, float)  else 0.0,
                'min':  mn   if isinstance(mn,  float)  else '',
                'max':  mx   if isinstance(mx,  float)  else '',
                'n':    n,
            }
        return stats

    def _load_session_worker(self, folder: Path, rows: list[dict]) -> None:
        """Background thread: read each spectrum CSV and collect results.

        Posts a single batch callback to the main thread when done so the
        listbox and plot are updated in one pass.

        Parameters
        ----------
        folder : Path
            Session folder (contains the ``.CSV`` spectrum files).
        rows : list of dict
            Rows from the measurement-info CSV, in order.
        """
        # (name, spectrum, mm_stats, is_bb, is_bkg, is_blank, mode, air_stats)
        loaded:   list[tuple] = []
        n_missing = 0

        for row in rows:
            name = row.get('sample_name', '').strip()
            if not name:
                continue
            csv_file = folder / f'{name}.CSV'
            if not csv_file.exists():
                logging.warning("Load: spectrum file not found, skipping: %s", csv_file)
                n_missing += 1
                continue
            try:
                spectrum = readOMNIC(str(csv_file))
                mm_stats = self._parse_mm_stats_from_row(row)
                is_bb    = bool(int(row.get('is_bb',    '0') or '0'))
                is_bkg   = bool(int(row.get('is_bkg',   '0') or '0'))
                is_blank = bool(int(row.get('is_blank', '0') or '0'))
                mode     = row.get('mode', self._mode_var.get()) or self._mode_var.get()
                # Empty for rows written before air monitoring existed.
                air_stats = _air_rec.parse_air_stats(row)
                loaded.append((name, spectrum, mm_stats, is_bb, is_bkg, is_blank, mode,
                               air_stats))
            except Exception as exc:
                logging.error("Load: failed to read %s: %s", csv_file, exc)
                n_missing += 1

        self.after(
            0,
            lambda l=loaded, nm=n_missing: self._on_load_batch(l, nm),
        )

    def _on_load_batch(
        self,
        loaded: 'list[tuple]',
        n_missing: int,
    ) -> None:
        """Main thread: insert all loaded spectra, redraw once, report result.

        Parameters
        ----------
        loaded : list of tuple
            Each element: ``(name, spectrum, mm_stats, is_bb, is_bkg, is_blank,
            mode, air_stats)``.
        n_missing : int
            Number of spectrum files that were absent from the folder.
        """
        for name, spectrum, mm_stats, is_bb, is_bkg, is_blank, mode, air_stats in loaded:
            if name not in self._spectra_data:
                self._spectra_lb.insert(tk.END, name)
            self._spectra_data[name] = {
                **spectrum,
                'mm_stats': mm_stats,
                'air_stats': air_stats,
                'is_bb':    is_bb,
                'is_bkg':   is_bkg,
                'is_blank': is_blank,
                'mode':     mode,
            }
            # Restore the background reference used by tracal() / refcal().
            # Only the last bkg row is kept (matching normal collection behaviour).
            if is_bkg:
                self._bkg_spectrum = spectrum

        n_loaded = len(loaded)
        self._check_processing_buttons()
        self._refresh_buttons()
        self._redraw_plot()

        if n_missing:
            msg = (f'Loaded {n_loaded} spectrum/spectra; '
                   f'{n_missing} file(s) not found and skipped.')
            messagebox.showwarning('Load incomplete', msg)
        status = (f'Session loaded — {n_loaded} spectrum/spectra'
                  + (f' ({n_missing} missing)' if n_missing else ''))
        self._status_var.set(status)
        logging.info("Load complete — %d loaded, %d missing", n_loaded, n_missing)

    def _on_browse_folder(self) -> None:
        """Open a directory chooser, update the save path, and init the spectrum count."""
        if self._has_session_data():
            n = len(self._spectra_data)
            noun = 'spectrum' if n == 1 else 'spectra'
            if not messagebox.askyesno(
                'Change folder?',
                f'You have {n} {noun} in memory.\n\n'
                'Switching to a new folder will clear all spectra and '
                'processed results.\n\nProceed?',
                icon='warning',
                default='no',
            ):
                return
        # Open the dialog at the last-used folder if available, otherwise the
        # user's home directory.  Avoid opening directly into the Nextcloud data
        # folder as its filesystem filter driver can make the dialog very slow
        # to render; the user can navigate there manually if needed.
        _init = self._save_fdir or Path.home()
        chosen = filedialog.askdirectory(
            title='Select save folder',
            initialdir=str(_init),
        )
        if not chosen:
            return
        self._live_log_flush_pending()    # belongs to the previous folder
        self._save_fdir = Path(chosen)
        self._save_fdir_var.set(str(self._save_fdir))
        logging.info("Save folder set: %s", self._save_fdir)

        # Ensure the directory exists on disk — the Nextcloud client can move or
        # delete a local folder between the time the user selects it in the dialog
        # and the time we first write to it (sync conflicts, remote deletion, etc.).
        try:
            self._save_fdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logging.warning("Could not create save folder: %s", exc)

        # If a measurement log already exists in this folder, resume its count.
        csv_path = self._save_fdir / f'{self._save_fdir.name}-measurement-info.csv'
        if csv_path.exists():
            try:
                with open(csv_path, 'r') as fh:
                    # Subtract 1 for the header row; floor at 0.
                    self._spectrum_count = max(0, sum(1 for _ in fh) - 1)
                logging.info("Resuming session; spectrum count: %d",
                             self._spectrum_count)
            except Exception as exc:
                logging.warning("Could not read existing CSV count: %s", exc)
                self._spectrum_count = 0
        else:
            self._spectrum_count = 0

        # ── Reset in-memory state for the new folder ─────────────────────────
        self._clear_session_data()
        self._status_var.set('Ready')

        self._refresh_buttons()
        self._check_processing_buttons()

    def _refresh_buttons(self) -> None:
        """Enable/disable collection buttons and show the correct mode-specific widgets."""
        mode  = self._mode_var.get()
        state = 'normal' if self._save_fdir is not None else 'disabled'

        self._btn_collect_sample.config(state=state)

        # ── Repack the entire left side unconditionally to guarantee order ──
        # All collection buttons, the name entry, the separator, and the
        # processing sub-frame are always unpacked then repacked so that a
        # mode switch never leaves the name entry stranded to the left.
        for w in (self._btn_collect_bb, self._btn_collect_bkg,
                  self._btn_collect_blank, self._btn_collect_sample,
                  self._name_label, self._sample_name_entry,
                  self._coll_proc_sep, self._proc_frame):
            w.pack_forget()

        if mode == 'Emission':
            self._btn_collect_bb.pack(side=tk.LEFT, padx=(0, 4))
            self._btn_collect_bb.config(state=state)
        else:
            self._btn_collect_bkg.pack(side=tk.LEFT, padx=(0, 4))
            self._btn_collect_blank.pack(side=tk.LEFT, padx=(0, 4))
            self._btn_collect_bkg.config(state=state)
            self._btn_collect_blank.config(state=state)

        self._btn_collect_sample.pack(side=tk.LEFT, padx=(0, 4))
        self._name_label.pack(side=tk.LEFT, padx=(6, 2))
        self._sample_name_entry.pack(side=tk.LEFT, padx=(0, 4))
        self._coll_proc_sep.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)
        self._proc_frame.pack(side=tk.LEFT, padx=(0, 4))

        # Pre-collection wait controls, bound to this mode group's settings.
        self._purge_frame.pack_forget()
        self._purge_frame.pack(side=tk.LEFT, padx=(4, 0))
        group = self._purge_settings[self._purge_group(mode)]
        self._purge_check.config(variable=group['enabled'])
        self._purge_spinbox.config(textvariable=group['delay'])
        self._on_purge_toggle()
        if self._dry_check is not None:
            roles = self._purge_gate_roles(mode)
            self._dry_check.config(variable=group['dry'],
                                   state='normal' if roles else 'disabled')

        # Switch processing button — one visible at a time inside _proc_frame.
        for btn, target_mode in (
            (self._btn_emcal,    'Emission'),
            (self._btn_tracal, 'Transmission'),
            (self._btn_refcal,  'Reflectance'),
        ):
            if mode == target_mode:
                if not btn.winfo_ismapped():
                    btn.pack(side=tk.LEFT)
            else:
                btn.pack_forget()

        # ── Display mode radiobuttons: show only those for the current mode ─
        # Update Kirchhoff label to match the active mode's primary quantity.
        if mode == 'Emission':
            self._kirchhoff_rb.config(text='1−E (Kirchhoff)')
            _visible_dsp = (self._radiance_rb, self._emissivity_rb, self._kirchhoff_rb)
        elif mode == 'Transmission':
            self._kirchhoff_rb.config(text='1−T (Kirchhoff)')
            _visible_dsp = (self._transmittance_rb, self._absorbance_rb,
                            self._od_rb, self._kirchhoff_rb)
        else:
            self._kirchhoff_rb.config(text='1−R (Kirchhoff)')
            _visible_dsp = (self._reflectance_rb, self._kirchhoff_rb)

        # Unique set of all possible RBs for hide-before-show.
        _all_dsp = (self._radiance_rb, self._emissivity_rb,
                    self._transmittance_rb, self._absorbance_rb, self._od_rb,
                    self._reflectance_rb, self._kirchhoff_rb)

        for rb in _all_dsp:
            rb.pack_forget()
        prev = self._sbm_rb
        for rb in _visible_dsp:
            rb.pack(side=tk.LEFT, padx=(0, 2), after=prev)
            prev = rb

        self._check_processing_buttons()

    # -----------------------------------------------------------------------
    # Mode switching
    # -----------------------------------------------------------------------

    def _on_mode_change(self) -> None:
        """
        Fired when the mode radiobutton changes.

        Warns the user if spectra or results are in memory (they will be
        cleared), reverts the selection if cancelled.  On confirmation,
        clears session data, updates the OMNIC experiment file list,
        auto-loads the new experiment if connected, and refreshes buttons.
        """
        mode = self._mode_var.get()
        if mode == self._last_mode:
            return   # spurious fire — nothing actually changed

        if self._has_session_data():
            n = len(self._spectra_data)
            noun = 'spectrum' if n == 1 else 'spectra'
            if not messagebox.askyesno(
                'Switch mode?',
                f'You have {n} {noun} in memory.\n\n'
                f'Switching from {self._last_mode} to {mode} mode will clear '
                'all spectra and processed results.\n\nProceed?',
                icon='warning',
                default='no',
            ):
                logging.info(
                    "Mode switch to %s cancelled (%d %s in memory)",
                    mode, n, noun)
                # Revert the radiobutton without re-triggering this handler.
                self._mode_var.set(self._last_mode)
                return

        logging.info("Mode switched: %s → %s", self._last_mode, mode)
        self._last_mode = mode
        self._clear_session_data()

        self._exp_files = _scan_exp_files(mode)
        default = _MODE_EXP_DEFAULTS.get(mode, DEFAULT_EXP_FILENAME)
        self._exp_file_var.set(
            default if default in self._exp_files else self._exp_files[0])
        self._cb_exp.config(values=self._exp_files)
        if self._spec.connected:
            self._spec_auto_load_params()

        # Live polling runs in Emission mode only (see _start_live_poll).
        if mode == 'Emission':
            if self._mm.connected and self._mm_mode_var.get() == 'live':
                self._start_live_poll()
        else:
            self._stop_live_poll()

        self._refresh_buttons()

    # -----------------------------------------------------------------------
    # OMNIC parameter loading
    # -----------------------------------------------------------------------

    def _on_exp_file_change(self, _event=None) -> None:
        """Auto-load the newly selected .exp file if the spectrometer is connected."""
        exp_file = self._exp_file_var.get()
        logging.info("Experiment file selected: %s", exp_file)
        if self._spec.connected:
            self._spec_auto_load_params()

    def _on_show_params(self) -> None:
        """Open the experiment parameters dialog."""
        ExperimentParamsDialog(self, self._exp_params)

    # -----------------------------------------------------------------------
    # Multimeter refresh (one-shot)
    # -----------------------------------------------------------------------

    def _on_refresh(self) -> None:
        """Trigger a one-shot multimeter read in a background thread."""
        if not self._mm.connected:
            messagebox.showwarning('Not connected', 'Multimeter is not connected.')
            return
        threading.Thread(target=self._refresh_worker, daemon=True).start()

    def _refresh_worker(self) -> None:
        """Background: read all channels; only update display when in Live mode."""
        try:
            readings = self._mm.read_all_channels(list(_PANEL_ORDER))
            self.after(0, lambda r=readings: self._on_refresh_result(r))
        except Exception as exc:
            logging.error("One-shot refresh failed: %s", exc)
            self.after(0, lambda msg=str(exc):
                       messagebox.showerror('Multimeter error', msg))

    def _on_refresh_result(self, readings: dict[int, float]) -> None:
        """
        Main thread: store live snapshot; only push to display in Live mode.

        The snapshot's timestamp is stored even in Sample mode, so that
        switching back to Live restores the values *and* the time they were
        taken (see :meth:`_on_mm_mode_change`).
        """
        self._live_readings = readings
        now = datetime.now()
        fresh = any(not np.isnan(v) for v in readings.values())
        if fresh:
            self._live_readings_time = now
            self._mm_last_sweep_mono = time.monotonic()
        if self._mm_mode_var.get() == 'live':
            self.update_all_channels(readings)
            if fresh:
                self._mm_last_updated_var.set(now.strftime('%H:%M:%S'))

    # -----------------------------------------------------------------------
    # Spectra list
    # -----------------------------------------------------------------------

    def _on_spectra_select(self, _event=None) -> None:
        """Plot the selected listbox spectrum and update Sample-mode MM display."""
        sel = self._spectra_lb.curselection()
        if not sel:
            return
        self._redraw_plot()
        if self._mm_mode_var.get() == 'sample':
            self._display_selected_spectrum_channels()
        if self._air_cfg is not None and self._air_mode_var.get() == 'sample':
            self._display_selected_spectrum_air()

    def _selected_spectrum_name(self) -> str | None:
        """Return the name of the currently selected listbox entry, or None."""
        sel = self._spectra_lb.curselection()
        return self._spectra_lb.get(sel[0]) if sel else None

    def _remove_spectrum_from_list(self, name: str) -> None:
        """Remove *name* from the in-memory store and the listbox, then redraw.

        Any processed result (emcal / transmit / reflect) that included this
        spectrum is cleared — it is now stale and must be re-run.
        """
        self._spectra_data.pop(name, None)
        items = list(self._spectra_lb.get(0, tk.END))
        if name in items:
            self._spectra_lb.delete(items.index(name))

        # Invalidate processed results that contained this spectrum.
        reset_display = False
        if self._emcal_result is not None:
            if name in self._emcal_result.get('label', []):
                self._emcal_result = None
                self._radiance_rb.config(state='disabled')
                self._emissivity_rb.config(state='disabled')
                self._kirchhoff_rb.config(state='disabled')
                reset_display = True
        if self._tracal_result is not None:
            if name in self._tracal_result.get('header', {}).get('sample_labels', []):
                self._tracal_result = None
                reset_display = True
        if self._refcal_result is not None:
            if name in self._refcal_result.get('header', {}).get('sample_labels', []):
                self._refcal_result = None
                reset_display = True
        if reset_display:
            self._display_var.set('sbm')

        self._check_processing_buttons()
        self._redraw_plot()

    def _on_delete_spectrum(self) -> None:
        """Delete the selected spectrum: remove from list, delete CSV, remove log row."""
        name = self._selected_spectrum_name()
        if name is None:
            return

        confirmed = messagebox.askyesno(
            'Confirm Delete',
            f'Permanently delete "{name}"?\n\n'
            'This will:\n'
            f'  • Remove it from the plot\n'
            f'  • Delete {name}.CSV from the save folder\n'
            f'  • Remove its row from the measurement-info CSV\n\n'
            'This cannot be undone.',
            icon='warning',
        )
        if not confirmed:
            return

        logging.info("Deleting spectrum: %s", name)
        errors: list[str] = []

        # Delete the spectrum CSV file.
        if self._save_fdir is not None:
            csv_file = self._save_fdir / f'{name}.CSV'
            try:
                if csv_file.exists():
                    csv_file.unlink()
                    logging.info("Deleted spectrum file: %s", csv_file)
                else:
                    logging.warning("Spectrum file not found, skipping delete: %s", csv_file)
            except Exception as exc:
                errors.append(f'Could not delete {csv_file.name}: {exc}')
                logging.error("Failed to delete %s: %s", csv_file, exc)

            # Remove the row from measurement-info CSV.
            info_path = self._save_fdir / f'{self._save_fdir.name}-measurement-info.csv'
            if info_path.exists():
                try:
                    with open(info_path, 'r', newline='') as fh:
                        reader = csv.DictReader(fh)
                        fieldnames = reader.fieldnames or []
                        rows = [r for r in reader if r.get('sample_name') != name]
                    with open(info_path, 'w', newline='') as fh:
                        writer = csv.DictWriter(fh, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
                    logging.info("Removed '%s' from measurement-info", name)
                except Exception as exc:
                    errors.append(f'Could not update measurement-info: {exc}')
                    logging.error("Failed to update measurement-info: %s", exc)

        self._remove_spectrum_from_list(name)

        if errors:
            messagebox.showwarning(
                'Delete incomplete',
                'Spectrum removed from list, but:\n\n' + '\n'.join(errors),
            )

    def _on_delete_all_spectra(self) -> None:
        """Delete all collected spectra: clear list, delete CSV files, remove log rows."""
        n = len(self._spectra_data)
        if n == 0:
            return
        noun = 'spectrum' if n == 1 else 'spectra'
        if not messagebox.askyesno(
            'Confirm Delete All',
            f'Permanently delete all {n} {noun}?\n\n'
            'This will:\n'
            f'  • Delete {n} CSV file(s) from the save folder\n'
            '  • Remove their rows from the measurement-info CSV\n'
            '  • Clear all spectra from the plot\n\n'
            'This cannot be undone.',
            icon='warning',
            default='no',
        ):
            return

        names   = list(self._spectra_data.keys())
        logging.info("Deleting all spectra — %d item(s): %s", len(names), names)
        errors: list[str] = []

        if self._save_fdir is not None:
            # Delete each spectrum CSV file.
            for name in names:
                csv_file = self._save_fdir / f'{name}.CSV'
                try:
                    if csv_file.exists():
                        csv_file.unlink()
                        logging.info("Deleted spectrum file: %s", csv_file)
                    else:
                        logging.warning("Spectrum file not found, skipping: %s", csv_file)
                except Exception as exc:
                    errors.append(f'Could not delete {csv_file.name}: {exc}')
                    logging.error("Failed to delete %s: %s", csv_file, exc)

            # Remove all their rows from measurement-info in one pass.
            info_path = self._save_fdir / f'{self._save_fdir.name}-measurement-info.csv'
            if info_path.exists():
                name_set = set(names)
                try:
                    with open(info_path, 'r', newline='') as fh:
                        reader    = csv.DictReader(fh)
                        fieldnames = reader.fieldnames or []
                        rows      = [r for r in reader
                                     if r.get('sample_name') not in name_set]
                    with open(info_path, 'w', newline='') as fh:
                        writer = csv.DictWriter(fh, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
                    logging.info("Removed %d spectra from measurement-info", len(names))
                except Exception as exc:
                    errors.append(f'Could not update measurement-info: {exc}')
                    logging.error("Failed to update measurement-info: %s", exc)

        self._clear_session_data()

        if errors:
            messagebox.showwarning(
                'Delete incomplete',
                'Spectra cleared from list, but:\n\n' + '\n'.join(errors),
            )

    # -----------------------------------------------------------------------
    # Collection
    # -----------------------------------------------------------------------

    def _on_collect_sample(self) -> None:
        """Validate the sample name field and start a sample collection."""
        name = self._sample_name_entry.get().strip()
        if not name:
            messagebox.showwarning(
                'No name', 'Enter a sample name in the Name field before collecting.')
            return
        self._run_collection(name, is_bb=False)

    def _on_collect_bb(self) -> None:
        """Take a fresh multimeter reading, then open the BB confirmation dialog.

        The dialog auto-selects BB Warm / BB Hot from the BB temperature
        estimate, which the background poll only refreshes every
        ``MM_POLL_INTERVAL_S`` seconds.  One on-demand sweep here keeps that
        decision current without raising the background poll rate.
        """
        if self._bb_dialog_pending:
            return   # a sweep is already in flight from a previous click
        if not self._mm.connected:
            self._open_bb_dialog()
            return
        self._bb_dialog_pending = True
        self._status_var.set('Reading multimeter…')
        threading.Thread(target=self._bb_pre_dialog_read, daemon=True).start()

    def _bb_pre_dialog_read(self) -> None:
        """Background: one-shot sweep, then open the dialog on the main thread.

        The three ``after`` callbacks run FIFO, so the reading is stored and
        the BB temperature recomputed before the dialog reads it.
        """
        try:
            readings = self._mm.read_all_channels(list(_PANEL_ORDER))
            self.after(0, lambda r=readings: self._on_refresh_result(r))
            # Force the live BB estimate even in Sample mode, where the panel
            # otherwise shows the selected spectrum's stored temperature.
            self.after(0, self._update_bb_temp)
        except Exception as exc:
            logging.warning("Pre-BB-dialog MM read failed: %s", exc)
        self.after(0, self._open_bb_dialog)

    def _open_bb_dialog(self) -> None:
        """Main thread: open the BB dialog; start collection only if confirmed."""
        self._bb_dialog_pending = False
        self._status_var.set('Ready')
        dlg = _BBCollectDialog(self, self._bb_type_var, self._bb_temp_var)
        # Restore the Sample-mode panel, which _update_bb_temp overwrote.
        if self._mm_mode_var.get() == 'sample':
            self._display_selected_spectrum_channels()
        if dlg.result is None:
            return   # user cancelled
        if dlg.result == 'bbgeneric':
            name = self._next_auto_name('bb')
        else:
            name = dlg.result   # 'bbwarm' or 'bbhot'
        self._run_collection(name, is_bb=True)

    def _next_auto_name(self, prefix: str) -> str:
        """Return the next unused ``prefix###`` name (e.g. ``bkg003``).

        Scans existing entries in :attr:`_spectra_data` for names that match
        ``<prefix><three-digit number>`` (case-insensitive) and returns the
        lowest unused candidate starting from ``001``.
        """
        p = prefix.lower()
        used: set[str] = set()
        for n in self._spectra_data:
            nl = n.lower()
            suffix = nl[len(p):]
            if nl.startswith(p) and len(suffix) == 3 and suffix.isdigit():
                used.add(nl)
        for i in range(1, 1000):
            candidate = f'{prefix}{i:03d}'
            if candidate.lower() not in used:
                return candidate
        return f'{prefix}999'   # extremely unlikely fallback

    def _on_collect_bkg(self) -> None:
        """Guard against accidental bkg collection, then auto-name and start."""
        name_text = self._sample_name_entry.get().strip()
        if name_text:
            if not messagebox.askyesno(
                'Collect Background?',
                f'A sample name ("{name_text}") is entered in the Name field.\n\n'
                'Are you sure you want to collect a Background — not a Sample?',
                icon='warning',
                default='no',
            ):
                return
        self._run_collection(self._next_auto_name('bkg'), is_bb=False, is_bkg=True)

    def _on_collect_blank(self) -> None:
        """Guard against accidental blank collection, then auto-name and start."""
        name_text = self._sample_name_entry.get().strip()
        if name_text:
            if not messagebox.askyesno(
                'Collect Blank?',
                f'A sample name ("{name_text}") is entered in the Name field.\n\n'
                'Are you sure you want to collect a Blank — not a Sample?',
                icon='warning',
                default='no',
            ):
                return
        self._run_collection(self._next_auto_name('blank'), is_bb=False, is_blank=True)

    def _warn_mm_disconnected(self, is_bb: bool) -> bool:
        """
        Show a warning dialog when the multimeter is not connected in Emission mode.

        Parameters
        ----------
        is_bb : bool
            True for a blackbody collection (stronger warning, default=no);
            False for a sample collection (softer warning, default=yes).

        Returns
        -------
        bool
            True if the user chose to proceed, False to abort the collection.
        """
        if is_bb:
            return messagebox.askyesno(
                'Multimeter not connected',
                'The multimeter is not connected.\n\n'
                'BB temperature will NOT be recorded. '
                'You will be prompted to enter temperatures manually '
                'when running emcal().\n\n'
                'Continue with BB collection anyway?',
                icon='warning',
                default='no',
            )
        return messagebox.askyesno(
            'Multimeter not connected',
            'The multimeter is not connected.\n\n'
            'Sample temperature will NOT be recorded for this spectrum.\n\n'
            'Continue with sample collection anyway?',
            icon='warning',
            default='yes',
        )

    def _run_collection(
        self, name: str, is_bb: bool, is_blank: bool = False, is_bkg: bool = False,
    ) -> None:
        """Gate-check then start the collection state machine."""
        if self._collection_active:
            messagebox.showwarning('Busy', 'A collection is already in progress.')
            return
        if self._save_fdir is None:
            messagebox.showerror(
                'No folder',
                'Select a save folder before collecting.\n'
                'Data cannot be collected without a destination.')
            return
        if not self._spec.connected:
            messagebox.showerror(
                'Not connected',
                'Spectrometer is not connected.\n'
                'Connect to OMNIC before collecting.')
            return
        # Warn if multimeter is disconnected in Emission mode.
        if self._mode_var.get() == 'Emission' and not self._mm.connected:
            if not self._warn_mm_disconnected(is_bb):
                return
        saved_where = self._name_saved_in_folder(name)
        if name in self._spectra_data or saved_where:
            where = ('' if name in self._spectra_data else
                     f'\n\nIt was saved earlier in this session folder ({saved_where}).')
            overwrite = messagebox.askyesno(
                'Duplicate name',
                f'A spectrum named "{name}" already exists.{where}\n\n'
                'Overwrite it (replaces the plot entry, the .CSV file, and '
                'the measurement-info row)?\n\n'
                'Choose "No" to cancel and enter a different name.',
                icon='warning',
                default='no',
            )
            if not overwrite:
                return
            logging.info("Overwriting existing spectrum: %s", name)
            self._collection_overwrite = True
        else:
            self._collection_overwrite = False
        mode = self._mode_var.get()
        kind = ('BB' if is_bb else 'blank' if is_blank else 'bkg' if is_bkg else 'sample')
        logging.info("Collection started: %s  [mode=%s, type=%s]", name, mode, kind)
        # Live log: from here until save/abort, air rows are buffered at the
        # collection cadence (the T/R purge countdown included) and written
        # merged with the multimeter samples at the end.
        if self._livelog_pending is not None:
            self._live_log_write([self._livelog_pending])
            self._livelog_pending = None
        self._livelog_coll      = (name, str(int(is_bb)))
        self._livelog_buffer    = []
        self._livelog_air_mono  = float('-inf')
        self._collection_active          = True
        self._active_collection_mode     = self._mode_var.get()
        self._active_collection_is_blank = is_blank
        self._active_collection_is_bkg   = is_bkg
        self._refresh_buttons()

        if self._active_collection_mode == 'Emission':
            # Optional wait (timer / dry air) first, while the live poll keeps
            # running; then the multimeter bracket and collection.
            self.after(0, lambda: self._coll_purge_delay(
                name, is_bb, lambda: self._coll_begin_emission(name, is_bb)))
        else:
            # Transmission / Reflectance: no MM sampling.
            # Show the purge countdown before starting the DDE command.
            self.after(0, lambda: self._coll_purge_delay(
                name, is_bb, lambda: self._coll_start_collect(name, is_bb)))

    def _name_saved_in_folder(self, name: str) -> str:
        """
        Where *name* is already saved in the current session folder, if anywhere.

        The in-memory check (``_spectra_data``) misses spectra saved before
        the GUI was restarted: resuming a folder only counts its rows.  This
        looks on disk -- the measurement-info ``sample_name`` column and the
        ``<name>.CSV`` file (case-insensitive on Windows, as OMNIC would
        overwrite it).

        Returns
        -------
        str
            e.g. ``'measurement-info row, bbhot.CSV'``; empty if not found or
            the folder cannot be read (the latter logged, never raised).
        """
        if self._save_fdir is None:
            return ''
        found = []
        info = self._save_fdir / f'{self._save_fdir.name}-measurement-info.csv'
        try:
            if info.exists():
                with open(info, 'r', newline='') as fh:
                    if any(r.get('sample_name') == name for r in csv.DictReader(fh)):
                        found.append('measurement-info row')
            spectrum = self._save_fdir / f'{name}.CSV'
            if spectrum.exists():
                found.append(spectrum.name)
        except OSError as exc:
            logging.warning("Duplicate-name check could not read %s: %s", self._save_fdir, exc)
        return ', '.join(found)

    def _coll_begin_emission(self, name: str, is_bb: bool) -> None:
        """Main thread: Emission after the pre-collection wait.

        Pauses the live poll (the measurement sampling thread takes over),
        resets the sample accumulators and starts the pre-collection
        multimeter read, which then starts the collection.
        """
        self._stop_live_poll()
        self._mm_measurement_samples    = {ch: [] for ch in _PANEL_ORDER}
        self._mm_measurement_timestamps = []
        self._mm_measurement_air        = []
        self._stop_mm_measurement.clear()
        self._status_var.set('Reading multimeter…')
        threading.Thread(
            target=self._coll_read_mm,
            args=(name, is_bb),
            daemon=True,
        ).start()

    # -- Step 1a: pre-collection wait: purge timer and/or dry air (main thread)

    def _on_purge_toggle(self) -> None:
        """Enable or disable the purge delay spinbox to match the checkbutton state."""
        group = self._purge_settings[self._purge_group(self._mode_var.get())]
        self._purge_spinbox.config(
            state='normal' if group['enabled'].get() else 'disabled')

    def _coll_purge_delay(
        self, name: str, is_bb: bool, then: 'Callable[[], None]',
    ) -> None:
        """Main thread: optional wait before a collection, then call *then*.

        Two conditions, set per mode group in the toolbar:

        * **Purge delay** -- a minimum countdown.  In T/R the shutters are
          always open (manual mode in the ``.exp`` file), so this purely lets
          residual H2O/CO2 clear after the sample compartment was opened.
        * **Wait for dry** (with air sensors) -- every gating sensor of the
          mode has read 0.00 %RH for ``phidgets.purge_gate.hold_s``.

        With neither, the collection starts at once.  With Wait for dry
        only, no dialog is shown if the sensors are already dry.  If the
        gating sensors are unavailable the wait falls back to the timer
        alone, as without air sensors.  Each wait is logged with how it ended
        and the gating readings at that moment.
        """
        mode   = self._active_collection_mode
        group  = self._purge_settings[self._purge_group(mode)]
        try:
            delay_s = int(group['delay'].get()) if group['enabled'].get() else 0
        except (tk.TclError, ValueError):
            logging.warning("Purge delay is not a whole number of seconds; no timer")
            delay_s = 0
        roles = self._purge_gate_roles(mode) if group['dry'].get() else []
        gate = (lambda: self._dry_gate_status(roles)) if roles else None

        if gate is not None and not gate()['available']:
            st = gate()
            missing = [r for r in roles if np.isnan(st['rh'].get(r, float('nan')))] or roles
            logging.warning(
                "Wait for dry: %s unavailable — %s", ', '.join(missing),
                'timer only' if delay_s > 0 else 'not waiting')
            gate = None
        if delay_s <= 0 and gate is None:
            then()
            return
        if delay_s <= 0 and gate()['met']:
            logging.info("Wait for dry: already dry (%s)", self._dry_gate_summary(roles))
            then()
            return

        info = ([r for r in _GATE_INFO_ROLES.get(mode, ())
                 if r in self._air_roles and r not in roles]
                if gate is not None else [])
        if mode == 'Emission':
            message = ('Waiting for dry air on the beam path\n'
                       'before starting the collection.')
        elif mode == 'Reflectance':
            message = ('Waiting for the accessory purge\n'
                       'before starting the collection.\n'
                       '(The sample compartment sensor is off the\n'
                       'accessory beam path: shown for information.)')
        else:
            message = ('Sample compartment opened.\n'
                       'Waiting for purge to equilibrate\n'
                       'before starting the collection.')
        self._status_var.set('Waiting for purge equilibration…' if gate is None
                             else 'Waiting for dry air…')
        logging.info("Pre-collection wait started: timer %s, wait for dry %s",
                     f'{delay_s} s' if delay_s > 0 else 'off',
                     'on (' + ', '.join(roles) + ')' if gate is not None else 'off')
        started = time.monotonic()

        def _done(outcome: str) -> None:
            waited = time.monotonic() - started
            how = 'Proceed Now' if outcome == 'manual' else (
                'dry' if gate is not None and gate()['available'] else 'timer')
            if gate is not None:
                logging.info("Pre-collection wait: %.0f s, ended by %s (%s)",
                             waited, how, self._dry_gate_summary(roles))
            else:
                logging.info("Pre-collection wait: %.0f s, ended by %s", waited, how)
            then()

        _PurgeWaitDialog(
            parent=self,
            message=message,
            delay_s=delay_s,
            gate_status=gate,
            info_roles=info,
            hold_s=self._purge_gate['hold_s'] if self._purge_gate else 0.0,
            on_proceed=_done,
        )

    def _dry_gate_summary(self, roles: list[str]) -> str:
        """'role 0.00 %RH (dry 23 s), ...' for the log."""
        st = self._dry_gate_status(roles)
        parts = []
        for r in roles:
            rh = st['rh'].get(r, float('nan'))
            d = st['dry_for'].get(r)
            parts.append(f"{r} {'—' if np.isnan(rh) else f'{rh:.2f}'} %RH"
                         + ('' if d is None else f' (0.00 for {d:.0f} s)'))
        return ', '.join(parts)

    # -- Step 1b: pre-collection MM read (background, Emission only) ----------

    def _coll_read_mm(self, name: str, is_bb: bool) -> None:
        """Background: take first (pre-collection bracket) reading, hand off to main."""
        if self._mm.connected:
            try:
                ts       = datetime.now()
                readings = self._mm.read_all_channels(list(_PANEL_ORDER))
                self.after(0, lambda r=readings, t=ts: self._on_measurement_sample(r, t))
            except Exception as exc:
                logging.warning("Pre-collection MM read failed: %s", exc)
                self.after(0, lambda: self._status_var.set(
                    '⚠ MM pre-collection read failed — temperature bracket missing'))
        self.after(0, lambda: self._coll_start_collect(name, is_bb))

    # -- Step 2: send CollectSample (main thread) ----------------------------

    def _coll_start_collect(self, name: str, is_bb: bool, attempt: int = 1) -> None:
        """Main thread: send CollectSample DDE command; retry on failure.

        Sends ``[CollectSample "name" Auto Polling]`` for all modes — no OMNIC
        prompts, no collection window.  T/R purge equilibration is handled
        before this step by :meth:`_coll_purge_delay`.
        """
        max_retries = COLLECT_MAX_RETRIES
        self._status_var.set(f'Collecting… (attempt {attempt}/{max_retries})')
        try:
            self._spec.start_collect(name)
            start_dtime = datetime.now()
            self._coll_start_time = start_dtime
            # Air statistics cover the collection itself, in every mode.
            self._air_coll_samples = []
            self._air_collecting = self._air is not None
            self.after(1000, self._elapsed_tick)
            # Start high-frequency measurement sampling only in Emission mode.
            if self._active_collection_mode == 'Emission':
                self._stop_mm_measurement.clear()
                self._mm_sample_thread = threading.Thread(
                    target=self._measurement_sample_loop, daemon=True)
                self._mm_sample_thread.start()
            self.after(2000, lambda: self._coll_poll(name, is_bb, start_dtime))
        except Exception as exc:
            if attempt < max_retries:
                logging.warning(
                    "CollectSample attempt %d/%d failed; retrying in %ds",
                    attempt, max_retries, COLLECT_RETRY_DELAY_S,
                )
                self.after(
                    COLLECT_RETRY_DELAY_S * 1000,
                    lambda: self._coll_start_collect(name, is_bb, attempt + 1),
                )
            else:
                logging.error(
                    "CollectSample failed after %d attempts: %s",
                    max_retries, exc,
                )
                messagebox.showerror('Collection failed', str(exc))
                self._coll_abort('Error')

    # -- Step 2b: elapsed-time ticker (main thread) --------------------------

    def _elapsed_tick(self) -> None:
        """Main thread: update the status bar with elapsed collection time.

        Reschedules itself every second while a collection is active.
        Stops automatically when _collection_active is cleared by _coll_abort.
        """
        if not self._collection_active or self._coll_start_time is None:
            return
        elapsed = int((datetime.now() - self._coll_start_time).total_seconds())
        m, s = divmod(elapsed, 60)
        self._status_var.set(f'Collecting…  {m}:{s:02d}')
        self.after(1000, self._elapsed_tick)

    # -- Step 3: poll OMNIC until complete (main thread) ---------------------

    # Maximum consecutive poll errors before aborting.  A small number of
    # transient NACKs can occur during the hardware shutter/purge sequence.
    _POLL_ERROR_TOLERANCE = 5

    def _coll_poll(
        self,
        name: str,
        is_bb: bool,
        start_dtime: datetime,
        poll_errors: int = 0,
    ) -> None:
        """Main thread: poll Collect Status every 2 s until pct == 100.

        Consecutive poll errors are tolerated up to ``_POLL_ERROR_TOLERANCE``
        before the collection is aborted.  Transient NACKs can occur while
        OMNIC runs its hardware shutter/purge sequence at the start of T/R
        collections.
        """
        try:
            n_scans, pct = self._spec.poll_collect_status()
            self.set_progress(float(pct), 'Collecting…', n_scans=n_scans)
            if pct == 100:
                end_dtime = datetime.now()
                self._coll_finish_dde(name, is_bb, start_dtime, end_dtime)
            else:
                self.after(2000,
                           lambda: self._coll_poll(name, is_bb, start_dtime))
        except Exception as exc:
            poll_errors += 1
            if poll_errors <= self._POLL_ERROR_TOLERANCE:
                logging.warning(
                    "Collect poll error %d/%d (may be transient): %s",
                    poll_errors, self._POLL_ERROR_TOLERANCE, exc,
                )
                self.after(
                    2000,
                    lambda e=poll_errors: self._coll_poll(
                        name, is_bb, start_dtime, poll_errors=e),
                )
            else:
                logging.error(
                    "Collect poll failed after %d consecutive errors: %s",
                    poll_errors, exc,
                )
                messagebox.showerror('Collection failed', str(exc))
                self._coll_abort('Error')

    # -- Step 4: DDE export (main thread) ------------------------------------

    def _coll_finish_dde(
        self,
        name: str,
        is_bb: bool,
        start_dtime: datetime,
        end_dtime: datetime,
    ) -> None:
        """Main thread: display and export spectrum, then kick off final MM read.

        ``[Display]`` is best-effort: in T/R modes OMNIC auto-displays the
        result spectrum the moment collection finishes, so the command may
        NACK.  We log the NACK as a warning and proceed to ``[Export]``.
        """
        self._air_collecting = False   # end_dtime reached: close the air window
        # [Display] — non-fatal; OMNIC may already have auto-displayed the result.
        try:
            self._spec.display()
        except Exception as exc:
            logging.warning("[Display] NACK after collection (non-fatal): %s", exc)

        # [Export] — fatal; we need the CSV file on disk.
        # Re-create the directory in case it disappeared (Nextcloud sync, etc.).
        try:
            self._save_fdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logging.warning("Could not ensure save folder exists: %s", exc)

        out_csv = str(self._save_fdir / f'{name}.CSV')
        try:
            self._spec.export_csv(out_csv)
            logging.info("Spectrum exported: %s", out_csv)
        except Exception as exc:
            logging.error("[Export] failed: %s", exc)
            messagebox.showerror('Collection failed', str(exc))
            self._coll_abort('Error')
            return

        threading.Thread(
            target=self._coll_final_mm,
            args=(name, is_bb, start_dtime, end_dtime, out_csv),
            daemon=True,
        ).start()

    # -- Step 5: post-collection MM read (background) ------------------------

    def _coll_final_mm(
        self,
        name: str,
        is_bb: bool,
        start_dtime: datetime,
        end_dtime: datetime,
        out_csv: str,
    ) -> None:
        """Background: stop sampling thread and take final MM reading (Emission only)."""
        if self._active_collection_mode == 'Emission':
            self._stop_mm_measurement.set()
            if self._mm.connected:
                try:
                    ts       = datetime.now()
                    readings = self._mm.read_all_channels(list(_PANEL_ORDER))
                    # Post the final sample BEFORE save_and_close so it's in stats.
                    self.after(0, lambda r=readings, t=ts:
                               self._on_measurement_sample(r, t))
                except Exception as exc:
                    logging.warning("Post-collection MM read failed: %s", exc)
                    self.after(0, lambda: self._status_var.set(
                        '⚠ MM post-collection read failed — temperature bracket missing'))
        self.after(
            0,
            lambda: self._coll_save_and_close(
                name, is_bb, start_dtime, end_dtime, out_csv),
        )

    # -- Step 6: compute stats, save CSV row, hide (main thread) -------------

    def _coll_save_and_close(
        self,
        name: str,
        is_bb: bool,
        start_dtime: datetime,
        end_dtime: datetime,
        out_csv: str,
    ) -> None:
        """Main thread: compute stats, hide in OMNIC, write log row, load plot."""
        mm_rows: list[tuple[datetime, dict]] = []
        if self._active_collection_mode == 'Emission':
            # All _on_measurement_sample after() callbacks have executed (FIFO queue),
            # so _mm_measurement_samples and timestamps are complete.
            # Flush every collection sample to the live log before computing stats.
            for i, ts in enumerate(self._mm_measurement_timestamps):
                sample = {
                    ch: self._mm_measurement_samples[ch][i]
                    for ch in _PANEL_ORDER
                    if i < len(self._mm_measurement_samples.get(ch, []))
                }
                air = (self._mm_measurement_air[i]
                       if i < len(self._mm_measurement_air) else None)
                mm_rows.append((ts, self._live_log_row(
                    ts, sample, air, sample_name=name, is_bb=str(int(is_bb)))))
            stats = self._compute_mm_stats()
        else:
            stats = {}
        # Multimeter rows (Emission) and the air rows buffered since the
        # Collect click, merged in time order -- in every mode.
        self._live_log_flush_collection(mm_rows)
        # Air statistics in every mode (empty when no sensors are configured).
        air_stats, n_air = _air_rec.compute_air_stats(
            [r for _ts, r in self._air_coll_samples])
        try:
            self._spec.hide_selected()
            self._save_measurement_row(name, is_bb, start_dtime, end_dtime, stats,
                                       air_stats, n_air)
            threading.Thread(
                target=self._coll_load_spectrum,
                args=(name, out_csv, stats, is_bb, air_stats),
                daemon=True,
            ).start()
        except Exception as exc:
            logging.error("Collection save failed: %s", exc)
            messagebox.showerror('Collection failed', str(exc))
            self._coll_abort('Error')

    # -- Step 7: load spectrum into plot (background) ------------------------

    def _coll_load_spectrum(self, name: str, out_csv: str, stats: dict, is_bb: bool = False,
                            air_stats: dict | None = None) -> None:
        """Background: read exported CSV and post spectrum + stats to main thread."""
        try:
            spectrum = readOMNIC(out_csv)
            self.after(0, lambda s=spectrum, n=name, st=stats, bb=is_bb, a=air_stats:
                       self._add_spectrum_to_display(s, n, st, bb, a))
        except Exception as exc:
            logging.error("readOMNIC failed for %s: %s", out_csv, exc)
        finally:
            self.after(0, lambda: self._coll_abort('Ready'))

    def _coll_abort(self, status: str) -> None:
        """Main thread: reset collection state, re-enable buttons, resume live poll."""
        logging.info("Collection ended — %s", status)
        self._coll_start_time = None   # stops the elapsed-time ticker
        self._air_collecting  = False
        if self._livelog_coll is not None:
            # Aborted before save: keep the air rows already buffered (the
            # multimeter samples of an aborted collection were never logged).
            self._live_log_flush_collection([])
        self.set_progress(0.0, status)
        self._collection_active = False
        self._refresh_buttons()
        # Live poll was paused only for Emission mode.
        if (self._active_collection_mode == 'Emission'
                and self._mm_mode_var.get() == 'live'
                and self._mm.connected):
            self._start_live_poll()

    # -- Measurement sampling helpers ----------------------------------------

    def _measurement_sample_loop(self) -> None:
        """Background: read all channels every MM_MEASUREMENT_INTERVAL_S during collection."""
        while not self._stop_mm_measurement.wait(MM_MEASUREMENT_INTERVAL_S):
            if not self._mm.connected:
                break
            ts       = datetime.now()
            readings = self._mm.read_all_channels(list(_PANEL_ORDER))
            if not self._mm.connected:
                break
            nan_chs = [ch for ch, v in readings.items() if np.isnan(v)]
            if nan_chs:
                logging.warning(
                    "Measurement sample: NaN on channels %s (transient read error)", nan_chs)
                self.after(0, lambda chs=nan_chs: self._status_var.set(
                    f'⚠ MM read warning — no data on channel(s) {chs}'))
            self.after(0, lambda r=readings, t=ts: self._on_measurement_sample(r, t))

    def _on_measurement_sample(
        self,
        readings: dict[int, float],
        ts: datetime | None = None,
    ) -> None:
        """Main thread: accumulate a measurement sample and refresh the display."""
        now = ts or datetime.now()
        self._mm_measurement_timestamps.append(now)
        self._mm_measurement_air.append(self._air.read() if self._air is not None else None)
        for ch, val in readings.items():
            if ch in self._mm_measurement_samples:
                self._mm_measurement_samples[ch].append(val)
        self.update_all_channels(readings)
        if any(not np.isnan(v) for v in readings.values()):
            # A collection sample is a real relay sweep, so it defers the next
            # automatic poll just like a live or Refresh reading does.
            self._mm_last_sweep_mono = time.monotonic()
            self._mm_last_updated_var.set(now.strftime('%H:%M:%S'))

    def _compute_mm_stats(self) -> dict[int, dict]:
        """Compute mean/std/min/max for each channel from accumulated samples.

        NaN values (from transient read failures) are excluded from all
        statistics; only valid readings contribute to mean, std, min, max, and
        the reported sample count ``n``.
        """
        stats: dict[int, dict] = {}
        for ch in _PANEL_ORDER:
            samples = self._mm_measurement_samples.get(ch, [])
            if samples:
                arr   = np.asarray(samples, dtype=float)
                valid = arr[~np.isnan(arr)]
                if len(valid) > 0:
                    stats[ch] = {
                        'mean': float(np.mean(valid)),
                        'std':  float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
                        'min':  float(np.min(valid)),
                        'max':  float(np.max(valid)),
                        'n':    len(valid),
                    }
            else:
                stats[ch] = {'mean': '', 'std': '', 'min': '', 'max': '', 'n': 0}
        return stats

    def _save_measurement_row(
        self,
        name: str,
        is_bb: bool,
        start_dtime: datetime,
        end_dtime: datetime,
        stats: dict[int, dict],
        air_stats: dict | None = None,
        n_air: int = 0,
    ) -> None:
        """
        Append one row to the session measurement log CSV.

        Legacy column names are preserved: ``channel_XXX`` holds the mean.
        New columns ``channel_XXX_std/min/max`` and timing fields are appended.

        With air sensors configured, the 49 air columns
        (``air_records.measurement_info_columns``) follow every existing
        column, in all modes.  A file written before they existed has its
        header upgraded first (old rows blank), because the analysis code reads
        this file with pandas, which rejects rows wider than the header.
        Without a ``phidgets`` config section the output is byte-identical to
        earlier versions.
        """
        if self._save_fdir is None:
            return

        try:
            self._save_fdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logging.warning("Could not ensure save folder for measurement log: %s", exc)

        csv_path = self._save_fdir / f'{self._save_fdir.name}-measurement-info.csv'

        mode      = self._active_collection_mode
        n_samples = max(
            (stats[ch]['n'] for ch in _PANEL_ORDER if stats.get(ch)), default=0)
        mid_dtime = start_dtime + (end_dtime - start_dtime) / 2

        _EXP_PARAM_KEYS = [
            'exp_file', 'resolution', 'num_scans', 'apodization',
            'zero_fill', 'high_cutoff', 'low_cutoff', 'gain',
            'beamsplitter', 'velocity',
        ]
        _HEADERS = [
            'spectrum_number', 'sample_name', 'mode', 'is_bb', 'is_bkg', 'is_blank',
            'dtime', 'start_dtime', 'end_dtime', 'n_multi_samples',
        ]
        _HEADERS += [f'exp_{k}' if not k.startswith('exp_') else k
                     for k in _EXP_PARAM_KEYS]
        for ch in [101, 102, 103, 104, 105, 106, 107]:
            _HEADERS += [
                f'channel_{ch}',
                f'channel_{ch}_std',
                f'channel_{ch}_min',
                f'channel_{ch}_max',
            ]

        _RESISTANCE_CHS = {101, 102}

        def _s(ch: int, key: str) -> str:
            # No MM data for T/R collections.
            if mode != 'Emission':
                return ''
            if ch in _RESISTANCE_CHS and not is_bb:
                return ''
            v = stats.get(ch, {}).get(key, '')
            return f'{v:.4f}' if isinstance(v, float) else ''

        fmt = '%H:%M:%S'
        row = [
            self._spectrum_count,
            name,
            mode,
            int(is_bb),
            int(self._active_collection_is_bkg),
            int(self._active_collection_is_blank),
            mid_dtime.strftime(fmt),
            start_dtime.strftime(fmt),
            end_dtime.strftime(fmt),
            n_samples,
        ]
        row += [self._exp_params.get(k, '') for k in _EXP_PARAM_KEYS]
        for ch in [101, 102, 103, 104, 105, 106, 107]:
            row += [_s(ch, 'mean'), _s(ch, 'std'), _s(ch, 'min'), _s(ch, 'max')]

        # Cells by column name; None -> '' as csv.writer would write it.
        columns = list(_HEADERS)
        record  = {h: ('' if v is None else str(v)) for h, v in zip(_HEADERS, row)}
        if self._air_cfg is not None:
            columns += _air_rec.measurement_info_columns()
            record.update(_air_rec.air_stats_row(air_stats or {}, n_air))

        if self._collection_overwrite and csv_path.exists():
            # Replace the existing row for this sample_name in-place.
            try:
                header = _air_rec.upgrade_header(csv_path, columns)
                with open(csv_path, 'r', newline='') as fh:
                    existing_rows = list(csv.DictReader(fh))
                replaced = False
                for r in existing_rows:
                    if r.get('sample_name') == name:
                        r.update(record)
                        replaced = True
                        break
                if replaced:
                    _air_rec.rewrite_rows(csv_path, header, existing_rows)
                    logging.info("Measurement row overwritten for '%s' → %s", name, csv_path)
                    return  # don't increment spectrum_count for an overwrite
            except Exception as exc:
                logging.error("Overwrite of measurement-info failed, appending instead: %s", exc)

        _air_rec.append_rows(csv_path, [record], columns)

        logging.info("Measurement row %d written → %s",
                     self._spectrum_count, csv_path)
        self._spectrum_count += 1

    # -----------------------------------------------------------------------
    # Transmission / Reflectance processing stubs
    # -----------------------------------------------------------------------

    def _on_tracal(self) -> None:
        """Save transmit() results to disk in a background thread."""
        if self._save_fdir is None:
            return
        logging.info("tracal() started — folder: %s", self._save_fdir)
        self._btn_tracal.config(state='disabled')
        self._status_var.set('Running tracal()…')
        threading.Thread(
            target=self._run_tracal,
            args=(str(self._save_fdir),),
            daemon=True,
        ).start()

    def _run_tracal(self, fdir: str) -> None:
        """Background: call transmit(save=True) and post result to main thread."""
        try:
            result = tracal(fdir, save=True, ow=True)
            self.after(0, lambda r=result: self._on_tracal_result(r))
        except Exception as exc:
            msg = str(exc)
            self.after(0, lambda m=msg: (
                messagebox.showerror('tracal() failed', m),
                self._status_var.set('tracal() failed — see log'),
            ))
            logging.exception("tracal() failed")
        finally:
            self.after(0, self._check_processing_buttons)

    def _on_tracal_result(self, result: dict) -> None:
        """Main thread: store result, enable display RBs, switch to Transmittance view."""
        self._tracal_result = result
        n = len(result.get('header', {}).get('sample_labels', []))
        self._status_var.set(f'tracal() complete — {n} sample(s) saved')
        logging.info("tracal() complete — %d samples", n)
        self._check_processing_buttons()   # enables the Transmittance/Abs/OD RBs
        self._display_var.set('transmittance')
        self._redraw_plot()

    def _on_refcal(self) -> None:
        """Save reflect() results to disk in a background thread."""
        if self._save_fdir is None:
            return
        logging.info("refcal() started — folder: %s", self._save_fdir)
        self._btn_refcal.config(state='disabled')
        self._status_var.set('Running refcal()…')
        threading.Thread(
            target=self._run_refcal,
            args=(str(self._save_fdir),),
            daemon=True,
        ).start()

    def _run_refcal(self, fdir: str) -> None:
        """Background: call reflect(save=True) and post result to main thread."""
        try:
            result = refcal(fdir, save=True, ow=True)
            self.after(0, lambda r=result: self._on_refcal_result(r))
        except Exception as exc:
            msg = str(exc)
            self.after(0, lambda m=msg: (
                messagebox.showerror('refcal() failed', m),
                self._status_var.set('refcal() failed — see log'),
            ))
            logging.exception("refcal() failed")
        finally:
            self.after(0, self._check_processing_buttons)

    def _on_refcal_result(self, result: dict) -> None:
        """Main thread: store result, enable display RB, switch to Reflectance view."""
        self._refcal_result = result
        n = len(result.get('header', {}).get('sample_labels', []))
        self._status_var.set(f'refcal() complete — {n} sample(s) saved')
        logging.info("refcal() complete — %d samples", n)
        self._check_processing_buttons()   # enables the Reflectance RB
        self._display_var.set('reflectance')
        self._redraw_plot()

    # -----------------------------------------------------------------------
    # Window close
    # -----------------------------------------------------------------------

    def _on_close(self) -> None:
        """Confirm exit, then clean up matplotlib figures and destroy the window."""
        if not messagebox.askyesno(
            'Exit AutomateFTIR',
            'Are you sure you want to exit?\n\nMake sure all data has been saved.',
            icon='warning',
        ):
            return
        self._stop_live_poll()
        self._live_log_flush_pending()
        self._mm.disconnect()
        self._spec.disconnect()
        if self._air is not None:
            self._air.disconnect()
            self._air = None    # stops _air_tick at its next run
        logging.getLogger().removeHandler(self._log_handler)
        logging.getLogger().removeHandler(self._file_log_handler)
        self._file_log_handler.close()
        plt.close('all')
        self.destroy()

    # -----------------------------------------------------------------------
    # Bench align
    # -----------------------------------------------------------------------

    def _on_bench_align(self) -> None:
        """Gate-check then send the bench-align DDE command on the main thread."""
        if not self._spec.connected:
            messagebox.showwarning(
                'Not connected', 'Spectrometer is not connected.')
            return
        if self._collection_active:
            messagebox.showwarning('Busy', 'A collection is already in progress.')
            return
        self._status_var.set('Starting bench alignment…')
        # Schedule the DDE exec to fire inside the messagebox event loop so the
        # dialog appears immediately rather than after the blocking Exec returns.
        self.after(100, self._fire_bench_align)
        messagebox.showinfo(
            'Bench Alignment Running',
            'OMNIC is performing the bench alignment.\n\n'
            'Wait for the alignment to finish, then close the OMNIC dialog.\n\n'
            'Click OK only after the OMNIC dialog is closed.')
        # The bench-align NACK leaves the DDE conversation in a broken state.
        # Disconnect and use the same poll loop as startup — OMNIC may need
        # several seconds to become responsive again after alignment.
        self._spec.disconnect()
        self._light_spectrometer.set_state('idle')
        self._spec_polling    = True
        self._spec_poll_start = time.monotonic()
        self._status_var.set('Reconnecting to OMNIC after alignment…')
        self.after(OMNIC_AUTOCONNECT_POLL_MS, self._spec_poll_connect)

    def _fire_bench_align(self) -> None:
        """Send the bench-align DDE command; NACK is expected and ignored."""
        try:
            self._spec.bench_align()
        except Exception as exc:
            logging.debug("Bench align NACK (expected): %s", exc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    app = AutomateFTIR()
    app.mainloop()


if __name__ == '__main__':
    main()
