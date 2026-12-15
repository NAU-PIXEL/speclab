"""
Unit tests for ``speclab.automation.phidgets``: the PhidgetController's
connect / read / stale logic, its library callbacks, and server registration.

The Phidget22 classes the module uses are replaced by fakes that record the
calls made on them and let a test fire the attach / detach / value / error
callbacks the controller registers, so the real callbacks and ``read`` run
against a fake monotonic clock.  Behaviour against the live sensors was
validated in debug/validation_scripts/check_driver.py (13 Oct 2026): remote
open via the network server, DataInterval applied on every attach, a sensor
unplugged reads NaN at once while the others continue, and the server
registration survives one of two controllers disconnecting.
"""
import logging
import math
import types

import pytest

from speclab.automation import phidgets as P


# =============================================================================
# ================================== fakes ====================================
# =============================================================================
class FakePhidgetException(Exception):
    def __init__(self, details: str) -> None:
        super().__init__(details)
        self.details = details


class FakeNet:
    added: list = []
    removed: list = []
    fail_add: str = ''

    @classmethod
    def addServer(cls, name, address, port, password, flags):
        if cls.fail_add:
            raise FakePhidgetException(cls.fail_add)
        cls.added.append((name, address, port))

    @classmethod
    def removeServer(cls, name):
        cls.removed.append(name)


class FakePhidget:
    error: Exception | None = None

    @classmethod
    def getLibraryVersion(cls):
        if cls.error is not None:
            raise cls.error
        return 'Phidget22 - fake'


class FakeChannel:
    """Records configuration; holds the handlers the controller installs."""
    opened: list = []
    fail_open_ports: set = set()
    min_interval, max_interval = 100, 60000
    fail_settings: str = ''

    def __init__(self) -> None:
        self.calls: dict = {}
        self.handlers: dict = {}
        self.closed = False
        self.data_interval = None
        self.change_trigger = None

    def __getattr__(self, name):
        # Every set* call not defined below is recorded, e.g. setHubPort(3).
        if name.startswith('set'):
            def record(*args):
                self.calls[name] = args
            return record
        raise AttributeError(name)

    def setOnAttachHandler(self, f): self.handlers['attach'] = f
    def setOnDetachHandler(self, f): self.handlers['detach'] = f
    def setOnErrorHandler(self, f): self.handlers['error'] = f

    def getMinDataInterval(self): return self.min_interval
    def getMaxDataInterval(self): return self.max_interval

    def setDataInterval(self, ms):
        if FakeChannel.fail_settings:
            raise FakePhidgetException(FakeChannel.fail_settings)
        self.data_interval = ms

    def open(self):
        if self.calls['setHubPort'][0] in FakeChannel.fail_open_ports:
            raise FakePhidgetException('open refused')
        FakeChannel.opened.append(self)

    def close(self):
        self.closed = True

    # ---- test helpers: fire the library callbacks -------------------------
    def attach(self): self.handlers['attach'](self)
    def detach(self): self.handlers['detach'](self)
    def value(self, v): self.handlers['value'](self, v)
    def error(self, code, text): self.handlers['error'](self, code, text)


class FakeHumiditySensor(FakeChannel):
    def setOnHumidityChangeHandler(self, f): self.handlers['value'] = f
    def setHumidityChangeTrigger(self, v): self.change_trigger = v


class FakeTemperatureSensor(FakeChannel):
    def setOnTemperatureChangeHandler(self, f): self.handlers['value'] = f
    def setTemperatureChangeTrigger(self, v): self.change_trigger = v


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch) -> Clock:
    """Fake Phidget22 library and monotonic clock; fresh server refcount."""
    c = Clock()
    monkeypatch.setattr(P, '_IMPORT_ERROR', '')
    monkeypatch.setattr(P, 'Net', FakeNet, raising=False)
    monkeypatch.setattr(P, 'Phidget', FakePhidget, raising=False)
    monkeypatch.setattr(P, 'PhidgetException', FakePhidgetException, raising=False)
    monkeypatch.setattr(P, 'HumiditySensor', FakeHumiditySensor, raising=False)
    monkeypatch.setattr(P, 'TemperatureSensor', FakeTemperatureSensor, raising=False)
    monkeypatch.setattr(P, 'time', types.SimpleNamespace(monotonic=c))
    monkeypatch.setattr(P, '_server_users', 0)
    monkeypatch.setattr(P, '_server_target', None)
    FakeNet.added, FakeNet.removed, FakeNet.fail_add = [], [], ''
    FakePhidget.error = None
    FakeChannel.opened, FakeChannel.fail_open_ports, FakeChannel.fail_settings = [], set(), ''
    return c


SPECS = [P.SensorSpec('room', 781882, 5, 'HUM-06'),
         P.SensorSpec('chamber', 781882, 0, 'HUM-01'),
         P.SensorSpec('spectrometer', 781882, 4, 'HUM-05')]


def make(**kw) -> P.PhidgetController:
    args = dict(sensors=SPECS, server_address='127.0.0.1', server_port=5661,
                data_interval_ms=250, stale_after_s=10.0)
    args.update(kw)
    return P.PhidgetController(**args)


def channels(c: P.PhidgetController, role: str) -> tuple[FakeChannel, FakeChannel]:
    rh, tc = c._channels[role]
    return rh.handle, tc.handle


def live(c: P.PhidgetController, role: str, rh: float, t: float) -> None:
    """Attach both channels of *role* and deliver one value each."""
    h_rh, h_t = channels(c, role)
    h_rh.attach(); h_t.attach()
    h_rh.value(rh); h_t.value(t)


# =============================================================================
# ============================== construction =================================
# =============================================================================
class TestConstruction:
    def test_empty_rejected(self):
        with pytest.raises(ValueError, match='at least one SensorSpec'):
            make(sensors=[])

    def test_duplicate_role_rejected(self):
        with pytest.raises(ValueError, match='Duplicate roles'):
            make(sensors=[SPECS[0], P.SensorSpec('room', 781882, 1, 'HUM-02')])

    def test_duplicate_port_rejected(self):
        with pytest.raises(ValueError, match='Duplicate hub/port'):
            make(sensors=[SPECS[0], P.SensorSpec('mirror', 781882, 5, 'HUM-02')])

    def test_same_port_on_other_hub_allowed(self):
        make(sensors=[SPECS[0], P.SensorSpec('mirror', 999, 5, 'HUM-02')])

    def test_initial_state(self, clock):
        c = make()
        assert not c.connected
        assert c.roles == ['room', 'chamber', 'spectrometer']
        assert c.summary() == 'Air sensors not connected'


# =============================================================================
# ================================= connect ===================================
# =============================================================================
class TestConnect:
    def test_opens_two_remote_channels_per_role(self, clock):
        c = make()
        assert c.connect() is True
        assert c.connected and c.unavailable_reason == ''
        assert len(FakeChannel.opened) == 6
        h_rh, h_t = channels(c, 'room')
        assert isinstance(h_rh, FakeHumiditySensor) and isinstance(h_t, FakeTemperatureSensor)
        for h in (h_rh, h_t):
            assert h.calls['setDeviceSerialNumber'] == (781882,)
            assert h.calls['setHubPort'] == (5,)
            assert h.calls['setIsHubPortDevice'] == (False,)
            assert h.calls['setChannel'] == (0,)
            assert h.calls['setIsRemote'] == (True,)
            # Pinning the server name left every channel unattached (2026-10-13).
            assert 'setServerName' not in h.calls

    def test_registers_server_once(self, clock):
        make().connect()
        assert FakeNet.added == [(P._SERVER_NAME, '127.0.0.1', 5661)]

    def test_does_not_wait_for_attachment(self, clock):
        c = make()
        assert c.connect() is True
        r = c.read()['room']
        assert not r.attached and math.isnan(r.rh_pct) and r.age_s == math.inf

    def test_library_missing(self, clock, monkeypatch, caplog):
        monkeypatch.setattr(P, '_IMPORT_ERROR', 'Phidget22 Python package not installed (x)')
        c = make()
        with caplog.at_level(logging.WARNING):
            assert c.connect() is False
        assert c.unavailable_reason.startswith('Phidget22 Python package not installed')
        assert not c.connected and FakeNet.added == []
        assert c.summary() == c.unavailable_reason

    def test_native_library_missing(self, clock):
        FakePhidget.error = OSError('phidget22.dll not found')
        c = make()
        assert c.connect() is False
        assert 'native library could not be loaded' in c.unavailable_reason
        assert P.phidgets_available() == (False, c.unavailable_reason)

    def test_available(self, clock):
        assert P.phidgets_available() == (True, '')

    def test_server_registration_failure(self, clock):
        FakeNet.fail_add = 'server unreachable'
        c = make()
        assert c.connect() is False
        assert 'Could not register Phidget server 127.0.0.1:5661 (server unreachable)' \
            == c.unavailable_reason
        assert P._server_users == 0

    def test_one_failed_open_costs_one_role(self, clock):
        FakeChannel.fail_open_ports = {0}
        c = make()
        assert c.connect() is True
        assert set(c._channels) == {'room', 'spectrometer'}
        r = c.read()
        assert list(r) == ['room', 'chamber', 'spectrometer']
        assert not r['chamber'].attached and math.isnan(r['chamber'].rh_pct)
        assert r['chamber'].age_s == math.inf and r['chamber'].unit == 'HUM-01'

    def test_all_opens_fail(self, clock):
        FakeChannel.fail_open_ports = {0, 4, 5}
        c = make()
        assert c.connect() is False
        assert c.unavailable_reason == 'No air-sensor channel could be opened'

    def test_reconnect_closes_previous_channels(self, clock):
        c = make()
        c.connect()
        first = list(FakeChannel.opened)
        c.connect()
        assert all(h.closed for h in first)
        assert P._server_users == 1


# =============================================================================
# ========================= read: values and staleness ========================
# =============================================================================
class TestRead:
    def test_fresh_values(self, clock):
        c = make()
        c.connect()
        live(c, 'room', 12.5, 21.25)
        clock.t += 0.3
        r = c.read()['room']
        assert (r.role, r.unit, r.rh_pct, r.air_temp_c) == ('room', 'HUM-06', 12.5, 21.25)
        assert r.age_s == pytest.approx(0.3)
        assert r.attached

    def test_zero_rh_is_a_reading(self, clock):
        c = make()
        c.connect()
        live(c, 'spectrometer', 0.0, 22.0)
        assert c.read()['spectrometer'].rh_pct == 0.0

    def test_stale_after_threshold(self, clock):
        c = make(stale_after_s=10.0)
        c.connect()
        live(c, 'room', 12.5, 21.0)
        clock.t += 10.0
        assert c.read()['room'].rh_pct == 12.5           # age == threshold: still fresh
        clock.t += 0.01
        r = c.read()['room']
        assert math.isnan(r.rh_pct) and math.isnan(r.air_temp_c)
        assert r.age_s == pytest.approx(10.01)
        assert r.attached                                 # stale, not detached

    def test_attached_but_silent(self, clock):
        # Attached, but the value callback never fires: no number, ever.
        c = make()
        c.connect()
        h_rh, h_t = channels(c, 'room')
        h_rh.attach(); h_t.attach()
        r = c.read()['room']
        assert r.attached
        assert math.isnan(r.rh_pct) and math.isnan(r.air_temp_c)
        assert r.age_s == math.inf

    def test_attached_then_silent_goes_stale(self, clock):
        c = make(stale_after_s=2.0)
        c.connect()
        live(c, 'room', 30.0, 20.0)
        for _ in range(3):                                # the sensor goes quiet
            clock.t += 1.0
        r = c.read()['room']
        assert r.attached and math.isnan(r.rh_pct)

    def test_fresh_again_after_new_value(self, clock):
        c = make(stale_after_s=2.0)
        c.connect()
        live(c, 'room', 30.0, 20.0)
        clock.t += 5.0
        assert math.isnan(c.read()['room'].rh_pct)
        h_rh, h_t = channels(c, 'room')
        h_rh.value(31.0); h_t.value(20.5)
        assert c.read()['room'].rh_pct == 31.0

    def test_detach_is_nan_at_once(self, clock):
        c = make()
        c.connect()
        live(c, 'room', 12.5, 21.0)
        live(c, 'chamber', 0.0, 25.0)
        h_rh, h_t = channels(c, 'room')
        h_rh.detach(); h_t.detach()
        r = c.read()
        assert not r['room'].attached and math.isnan(r['room'].rh_pct)
        assert r['chamber'].rh_pct == 0.0                 # others unaffected

    def test_reattach_resumes(self, clock):
        c = make()
        c.connect()
        live(c, 'room', 12.5, 21.0)
        h_rh, h_t = channels(c, 'room')
        h_rh.detach(); h_t.detach()
        live(c, 'room', 13.0, 21.0)
        assert c.read()['room'].rh_pct == 13.0

    def test_quantities_independent(self, clock):
        c = make(stale_after_s=5.0)
        c.connect()
        h_rh, h_t = channels(c, 'room')
        h_rh.attach(); h_t.attach()
        h_t.value(21.0)
        clock.t += 4.0
        h_rh.value(40.0)
        clock.t += 2.0                                    # T is now 6 s old, RH 2 s
        r = c.read()['room']
        assert r.rh_pct == 40.0 and math.isnan(r.air_temp_c)
        assert r.age_s == pytest.approx(6.0)              # the older of the two

    def test_half_attached_role(self, clock):
        c = make()
        c.connect()
        h_rh, h_t = channels(c, 'room')
        h_rh.attach(); h_rh.value(10.0)
        r = c.read()['room']
        assert not r.attached
        assert r.rh_pct == 10.0 and math.isnan(r.air_temp_c)

    def test_read_after_disconnect(self, clock):
        c = make()
        c.connect()
        live(c, 'room', 12.5, 21.0)
        c.disconnect()
        r = c.read()['room']
        assert not r.attached and math.isnan(r.rh_pct)


# =============================================================================
# ================================ callbacks ==================================
# =============================================================================
class TestCallbacks:
    @pytest.mark.parametrize('requested, applied', [(250, 250), (50, 100), (10 ** 6, 60000)])
    def test_data_interval_clamped_on_attach(self, clock, requested, applied):
        c = make(data_interval_ms=requested)
        c.connect()
        h_rh, h_t = channels(c, 'room')
        assert h_rh.data_interval is None                 # not at open: on attach
        h_rh.attach(); h_t.attach()
        assert (h_rh.data_interval, h_t.data_interval) == (applied, applied)
        assert (h_rh.change_trigger, h_t.change_trigger) == (0.0, 0.0)

    def test_settings_reapplied_on_every_attach(self, clock):
        c = make()
        c.connect()
        h_rh, _ = channels(c, 'room')
        h_rh.attach()
        h_rh.data_interval = None
        h_rh.detach(); h_rh.attach()
        assert h_rh.data_interval == 250

    def test_callbacks_never_log(self, clock, caplog):
        c = make()
        c.connect()
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            h_rh, h_t = channels(c, 'room')
            h_rh.attach(); h_rh.value(1.0); h_rh.error(4, 'saturation'); h_rh.detach()
        assert caplog.records == []

    def test_log_events_drains_queue_in_order(self, clock, caplog):
        c = make()
        c.connect()
        h_rh, _ = channels(c, 'room')
        h_rh.attach(); h_rh.error(4, 'saturation'); h_rh.detach()
        caplog.clear()
        with caplog.at_level(logging.INFO):
            c.log_events()
        msgs = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert msgs == [
            (logging.INFO, '✓ air sensor room RH (HUM-06, port 5) attached'),
            (logging.WARNING, 'Air sensor room RH (HUM-06, port 5) error 4: saturation'),
            (logging.WARNING, '✗ air sensor room RH (HUM-06, port 5) detached'),
        ]
        caplog.clear()
        with caplog.at_level(logging.INFO):
            c.log_events()
        assert caplog.records == []

    def test_settings_failure_queued_and_still_attached(self, clock, caplog):
        FakeChannel.fail_settings = 'not supported'
        c = make()
        c.connect()
        h_rh, h_t = channels(c, 'room')
        h_rh.attach(); h_t.attach()
        h_rh.value(5.0); h_t.value(20.0)
        assert c.read()['room'].attached
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            c.log_events()
        assert any('settings not applied: not supported' in r.getMessage()
                   for r in caplog.records)

    def test_event_queue_bounded(self, clock):
        c = make()
        c.connect()
        h_rh, _ = channels(c, 'room')
        for _ in range(1500):
            h_rh.detach()
        assert len(c._events) == 1000


# =============================================================================
# ======================== disconnect and server refcount =====================
# =============================================================================
class TestDisconnect:
    def test_closes_and_unregisters(self, clock):
        c = make()
        c.connect()
        handles = list(FakeChannel.opened)
        c.disconnect()
        assert all(h.closed for h in handles)
        assert not c.connected
        assert FakeNet.removed == [P._SERVER_NAME]
        assert P._server_users == 0

    def test_repeatable(self, clock):
        c = make()
        c.connect()
        c.disconnect()
        c.disconnect()
        assert FakeNet.removed == [P._SERVER_NAME]

    def test_before_connect(self, clock):
        make().disconnect()
        assert FakeNet.removed == []

    def test_shared_server_survives_one_disconnect(self, clock):
        a, b = make(), make()
        a.connect(); b.connect()
        assert len(FakeNet.added) == 1 and P._server_users == 2
        a.disconnect()
        assert FakeNet.removed == [] and P._server_users == 1
        b.disconnect()
        assert FakeNet.removed == [P._SERVER_NAME] and P._server_users == 0

    def test_second_controller_other_server_refused(self, clock):
        a, b = make(), make(server_port=5662)
        assert a.connect() is True
        assert b.connect() is False
        assert 'already registered' in b.unavailable_reason
        assert P._server_users == 1


# =============================================================================
# ================================= summary ===================================
# =============================================================================
def test_summary_counts_live_roles(clock):
    c = make()
    c.connect()
    assert c.summary() == '0/3 air sensors live'
    live(c, 'room', 1.0, 20.0)
    live(c, 'chamber', 0.0, 20.0)
    assert c.summary() == '2/3 air sensors live'
    h_rh, h_t = channels(c, 'chamber')
    h_t.detach()                                          # one quantity missing: not live
    assert c.summary() == '1/3 air sensors live'


# =============================================================================
# ========================== controller_from_config ===========================
# =============================================================================
SECTION = {
    'enabled': True,
    'server': {'address': '127.0.0.1', 'port': 5661},
    'data_interval_ms': 250,
    'stale_after_s': 10,
    'hubs': {'main': {'serial': 781882}, 'second': {'serial': 12345}},
    'sensors': {
        'room': {'hub': 'main', 'port': 5, 'unit': 'HUM-06'},
        'mirror': {'hub': 'second', 'port': 1, 'unit': 'HUM-02'},
    },
}


class TestFromConfig:
    @pytest.mark.parametrize('section', [None, {}, dict(SECTION, enabled=False)])
    def test_off(self, section):
        assert P.controller_from_config(section) is None

    def test_binding(self):
        c = P.controller_from_config(SECTION)
        assert c.roles == ['room', 'mirror']
        assert c._sensors['mirror'] == P.SensorSpec('mirror', 12345, 1, 'HUM-02')
        assert (c._server_address, c._server_port) == ('127.0.0.1', 5661)
        assert c._data_interval_ms == 250
        assert c._stale_after_s == 10.0 and isinstance(c._stale_after_s, float)
        assert not c.connected
