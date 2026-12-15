"""
Shared fixtures: a headless AutomateFTIR on a fake clock.

Ported from debug/validation_scripts/sim_purge.py.  The real GUI class is
built, withdrawn, and driven without ``mainloop``: a fake clock supplies
``datetime.now()`` and ``time.monotonic()`` to the GUI module, and every Tk
``after`` callback goes into a time-ordered queue that :meth:`GuiSim.run_until`
executes, so a 60 s wait runs in milliseconds.  Air sensors, multimeter and
OMNIC are fakes.

Isolation from the machine
--------------------------
* The GUI module loads ``instrument_config.yaml`` at import.  It is imported
  with the loader pointed at a temporary copy of the tracked example, so the
  live config is neither read nor (if absent) created.  Each test then sets
  the module's ``_CFG`` to the example with or without the ``phidgets``
  section.
* The rotating file log is redirected to the test's temporary folder: tests
  never write to the real ``AutomateFTIR.log``.
* Startup (OMNIC / multimeter / sensor connection) is never run: the
  ``after`` queue is cleared once the window is built.
* Threads: the pre-collection multimeter read (``_coll_read_mm``) runs
  synchronously, so its hand-off is ordered on the fake clock; the
  per-collection multimeter sampling loop is not started.  Any other thread
  target fails the test, so a new one cannot slip in unnoticed.

Tests using these fixtures are skipped when Tk cannot open a display.  No
Tk probe is made before the import: creating and destroying a Tk before the
GUI module is imported was seen to make the next Tk() fail.
"""
import copy
import heapq
import importlib.machinery
import importlib.util
import itertools
import logging
import shutil
import sys
import threading
import types
from datetime import datetime as _datetime, timedelta
from pathlib import Path

import pytest

import speclab
from speclab.automation import settings as _settings
from speclab.automation.phidgets import AirReading

_PKG = Path(speclab.__file__).parent
_EXAMPLE = _PKG / 'instrument_config.example.yaml'
_GUI_PATH = _PKG / 'AutomateFTIR.pyw'
_GUI_NAME = 'speclab.AutomateFTIR'


@pytest.fixture(scope='session')
def gui(tmp_path_factory):
    """The AutomateFTIR module, imported against a copy of the example config."""
    pytest.importorskip('tkinter')
    if _GUI_NAME in sys.modules:
        return sys.modules[_GUI_NAME]
    cfg_path = tmp_path_factory.mktemp('config') / 'instrument_config.yaml'
    shutil.copyfile(_EXAMPLE, cfg_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_settings, '_LIVE_PATH', cfg_path)
        loader = importlib.machinery.SourceFileLoader(_GUI_NAME, str(_GUI_PATH))
        spec = importlib.util.spec_from_file_location(_GUI_NAME, _GUI_PATH, loader=loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[_GUI_NAME] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[_GUI_NAME]
            raise
    assert not module._CONFIG_FIRST_RUN
    return module


@pytest.fixture(scope='session')
def example_cfg(tmp_path_factory) -> dict:
    """The tracked example, loaded and validated (phidgets section included)."""
    path = tmp_path_factory.mktemp('example') / 'instrument_config.yaml'
    shutil.copyfile(_EXAMPLE, path)
    cfg, _ = _settings.load_instrument_config(path)
    return cfg


# =============================================================================
# ================================== fakes ====================================
# =============================================================================
class FakeClock:
    """Seconds since the simulation start, and the wall time they map to."""

    t0 = _datetime(2026, 12, 14, 16, 0, 0, 200000)

    def __init__(self) -> None:
        self.s = 0.0

    def now(self) -> _datetime:
        return self.t0 + timedelta(seconds=self.s)


class FakeAir:
    """Air sensors whose %RH per role is a function of simulation time."""

    connected = True

    def __init__(self, clock: FakeClock, roles) -> None:
        self._clock = clock
        self._roles = roles
        self.rh_fn: dict = {}               # role -> f(t) -> %RH; default 0.00

    def read(self) -> dict:
        t = self._clock.s
        return {r: AirReading(r, 'U', self.rh_fn.get(r, lambda _t: 0.0)(t), 22.0, 0.1, True)
                for r in self._roles}

    def log_events(self) -> None:
        pass

    def summary(self) -> str:
        return 'fake'

    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        pass


class FakeMM:
    connected = True

    def read_all_channels(self, channels) -> dict:
        return {ch: 20.0 for ch in channels}

    def disconnect(self) -> None:
        pass


class FakeSpec:
    connected = True

    def __init__(self, clock: FakeClock) -> None:
        self._clock = clock
        self.started_at: float | None = None
        self.started_names: list[str] = []

    def start_collect(self, name: str) -> None:
        self.started_at = self._clock.s
        self.started_names.append(name)

    def poll_collect_status(self):
        return 0, 0                         # never completes within a test

    def hide_selected(self) -> None:
        pass

    def disconnect(self) -> None:
        pass


class _SimThread:
    """Stand-in for threading.Thread inside the GUI module (see module doc)."""

    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None,
                 daemon=None) -> None:
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self) -> None:
        name = getattr(self._target, '__name__', repr(self._target))
        if name == '_coll_read_mm':
            self._target(*self._args, **self._kwargs)
        elif name == '_measurement_sample_loop':
            pass
        else:
            raise AssertionError(f"GuiSim: unexpected thread target {name}")

    def join(self, timeout=None) -> None:
        pass

    def is_alive(self) -> bool:
        return False


# =============================================================================
# ================================= harness ===================================
# =============================================================================
class GuiSim:
    """A built AutomateFTIR window plus the fake clock and scheduler driving it."""

    def __init__(self, gui, app, clock: FakeClock, queue: list, air: FakeAir | None,
                 spec: FakeSpec, session: Path) -> None:
        self.gui, self.app, self.clock, self.queue = gui, app, clock, queue
        self.air, self.spec, self.session = air, spec, session

    def run_until(self, t_end: float) -> None:
        """Run every scheduled callback due up to *t_end*, advancing the clock."""
        while self.queue and self.queue[0][0] <= t_end:
            t, _, fn = heapq.heappop(self.queue)
            self.clock.s = max(self.clock.s, t)
            fn()
        self.clock.s = max(self.clock.s, t_end)

    def setup(self, mode: str, timer: bool, delay: int, dry: bool) -> None:
        """Select *mode* and set its purge-timer / wait-for-dry controls."""
        app = self.app
        app._mode_var.set(mode)
        app._last_mode = mode
        app._refresh_buttons()
        group = app._purge_settings[app._purge_group(mode)]
        group['enabled'].set(timer)
        group['delay'].set(delay)
        group['dry'].set(dry)
        if self.air is not None and not getattr(self, '_air_ticking', False):
            app._air_tick()                 # 1 s air tick on the fake scheduler
            self._air_ticking = True

    def collect(self, at: float, name: str = 'S1', is_bb: bool = False) -> None:
        """Click Collect at simulation time *at*."""
        self.run_until(at)
        self.app._run_collection(name, is_bb)
        self.run_until(self.clock.s + 0.01)

    def dialogs(self) -> list:
        return [w for w in self.app.winfo_children()
                if isinstance(w, self.gui._PurgeWaitDialog)]

    def dialog(self):
        found = self.dialogs()
        assert len(found) == 1, f"expected one wait dialog, found {len(found)}"
        return found[0]

    def rows(self) -> dict[str, tuple[str, str]]:
        """Wait dialog humidity rows: role -> (RH text, state text)."""
        return {role: (v[0].get(), v[1].get()) for role, v in self.dialog()._rows.items()}


@pytest.fixture
def make_sim(gui, example_cfg, monkeypatch, tmp_path, request):
    """Factory: ``make_sim(air=True, mutate=None)`` builds a fresh headless GUI.

    *mutate*, if given, is called with the config dict before the window is
    built (e.g. to change ``phidgets.purge_gate``).
    """
    built: list = []

    def _make(air: bool = True, mutate=None) -> GuiSim:
        clock = FakeClock()
        queue: list = []
        seq = itertools.count()

        class FakeDateTime(_datetime):
            @classmethod
            def now(cls, tz=None):
                return clock.now() if tz is None else clock.now().astimezone(tz)

        def fake_after(widget, ms, func=None, *args):
            if func is None:
                return None
            heapq.heappush(queue, (clock.s + ms / 1000.0, next(seq), lambda: func(*args)))
            return f'after#{next(seq)}'

        thread_proxy = types.SimpleNamespace(**vars(threading))
        thread_proxy.Thread = _SimThread

        cfg = copy.deepcopy(example_cfg)
        if not air:
            cfg.pop('phidgets')
        if mutate is not None:
            mutate(cfg)
        monkeypatch.setattr(gui, '_CFG', cfg)
        monkeypatch.setattr(gui, 'datetime', FakeDateTime)
        monkeypatch.setattr(gui, 'time', types.SimpleNamespace(
            monotonic=lambda: clock.s, time=lambda: clock.now().timestamp(),
            sleep=lambda s: None))
        monkeypatch.setattr(gui, 'threading', thread_proxy)
        monkeypatch.setattr(gui.tk.Misc, 'after', fake_after)
        monkeypatch.setattr(gui.tk.Misc, 'grab_set', lambda self: None)
        monkeypatch.setattr(gui.tk.Misc, 'grab_release', lambda self: None)
        real_rfh = gui.logging.handlers.RotatingFileHandler
        log_file = tmp_path / 'AutomateFTIR-test.log'
        monkeypatch.setattr(gui.logging.handlers, 'RotatingFileHandler',
                            lambda path, **kw: real_rfh(log_file, **kw))
        root_level = logging.getLogger().level

        # pytest's file-descriptor capture makes Tcl's reads of its own
        # library scripts (init.tcl, tk.tcl) fail at random on Windows
        # ("couldn't read file ...: No error"), so capture is suspended while
        # the interpreter is created.  Seen with Python 3.14 / Tcl 8.6.
        capman = request.config.pluginmanager.getplugin('capturemanager')
        try:
            with capman.global_and_fixture_disabled():
                app = gui.AutomateFTIR()
        except gui.tk.TclError as exc:
            if 'display' in str(exc).lower():         # headless Linux
                pytest.skip(f"Tk cannot open a display: {exc}")
            raise
        app.withdraw()
        assert Path(app._file_log_handler.baseFilename) == log_file
        queue.clear()                       # drop _startup: no real connections

        fake_air = None
        if air:
            fake_air = FakeAir(clock, gui._AIR_ROLES)
            app._air = fake_air
        spec = FakeSpec(clock)
        app._spec, app._mm = spec, FakeMM()
        app._start_live_poll = lambda: None
        session = tmp_path / 'sim-session'
        session.mkdir(exist_ok=True)
        app._save_fdir = session
        built.append((app, root_level))
        return GuiSim(gui, app, clock, queue, fake_air, spec, session)

    yield _make

    root = logging.getLogger()
    for app, level in built:
        for handler in (app._log_handler, app._file_log_handler):
            root.removeHandler(handler)
        app._file_log_handler.close()
        app.destroy()
        root.setLevel(level)
