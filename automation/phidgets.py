"""
Phidget HUM1001 air humidity / temperature driver for speclab.

One driver for every consumer -- the long-term background logger and
AutomateFTIR -- so the rules found when the Phidget Network Server was tested
(2026-10-13; ``docs/air_monitoring.md`` section 2) are enforced in one place:

1. Every channel is opened REMOTE, through the local network server, which
   owns the USB hub.  A direct (local) USB open while the server is serving is
   refused with "device in use", and vice versa, so mixing the two is
   first-come-wins.
2. ``DataInterval`` is a property of the *device*, shared by every client of
   the server, and the last writer wins.  Each consumer therefore applies the
   one fleet-wide value from the instrument config -- never its own -- and
   reduces the stream itself (logger: per-minute summaries; GUI: display and
   per-collection statistics).

Naming follows the other controllers: the class is named for the box it
drives (``PhidgetController``), the data for the domain (``AirReading``).

Optional dependency
-------------------
Importing this module never fails for lack of hardware: the ``Phidget22``
package may be missing, or present without its native ``phidget22.dll``
(which it only loads on first use).  :func:`phidgets_available` reports
which, and :meth:`PhidgetController.connect` returns False instead of raising,
so AutomateFTIR runs exactly as before on a machine without the sensors.

Scope
-----
Acquisition side only (see ``automation/__init__.py``).  The analysis side
reads the stored ``rh_<role>`` / ``airT_<role>`` columns and never imports
this module.
"""

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

try:
    from Phidget22.Net import Net
    from Phidget22.Phidget import Phidget
    from Phidget22.PhidgetException import PhidgetException
    from Phidget22.Devices.HumiditySensor import HumiditySensor
    from Phidget22.Devices.TemperatureSensor import TemperatureSensor
    _IMPORT_ERROR: str = ''
except ImportError as _exc:
    _IMPORT_ERROR = f"Phidget22 Python package not installed ({_exc})"


# Name under which this process registers the server with the Phidget
# library (a local alias; it is not what channels match against).
_SERVER_NAME = 'speclab-local'

_NAN = float('nan')

# The server registration is process-wide in the Phidget library, so it is
# reference-counted: one controller disconnecting must not unregister the
# server from under another (e.g. a GUI reconnect while a test probe runs).
_server_lock = threading.Lock()
_server_users = 0
_server_target: tuple[str, int] | None = None


def _acquire_server(address: str, port: int) -> None:
    """Register the local server on first use; raise PhidgetException on failure."""
    global _server_users, _server_target
    with _server_lock:
        if _server_users == 0:
            Net.addServer(_SERVER_NAME, address, port, '', 0)
            _server_target = (address, port)
        elif _server_target != (address, port):
            raise ValueError(
                f"Phidget server already registered as {_server_target}; a second "
                f"controller in this process asked for {(address, port)}")
        _server_users += 1


def _release_server() -> None:
    """Unregister the local server when its last user disconnects."""
    global _server_users, _server_target
    with _server_lock:
        if _server_users == 0:
            return
        _server_users -= 1
        if _server_users == 0:
            try:
                Net.removeServer(_SERVER_NAME)
            except PhidgetException:
                pass    # already gone; nothing to release
            _server_target = None


# =============================================================================
# ================================ data types =================================
# =============================================================================
@dataclass(frozen=True)
class SensorSpec:
    """
    Where one air sensor is plugged in, and which physical unit it is.

    Parameters
    ----------
    role : str
        Location, one of ``utils.AIR_ROLES`` (validated by the config loader).
    hub_serial : int
        Serial number of the VINT hub.  VINT sensors have no serial of their
        own, so hub serial + port is the sensor's only address.
    port : int
        Hub port, 0-5.
    unit : str
        Operator-assigned mark on the physical sensor (e.g. ``'HUM-02'``).
        Calibration follows the unit, not the role.
    """
    role: str
    hub_serial: int
    port: int
    unit: str


@dataclass(frozen=True)
class AirReading:
    """
    Latest humidity and air temperature at one location.

    RH and temperature come off the same die through the same cable and
    attach, detach and go stale together, hence one type for both.

    Attributes
    ----------
    role : str
        Location (``utils.AIR_ROLES``).
    unit : str
        Physical unit bound to the role.
    rh_pct : float
        Relative humidity, %RH, raw and uncorrected.  NaN when detached or
        stale.  Exactly 0.0 is a real reading: every HUM1001 clips at 0 once
        dry (driver ``MinHumidity`` = 0).
    air_temp_c : float
        Air (gas) temperature, deg C.  NaN when detached or stale.
    age_s : float
        Seconds since the older of the two channels last delivered data;
        ``inf`` if nothing has arrived since the channel was opened.
    attached : bool
        Both channels currently attached.
    """
    role: str
    unit: str
    rh_pct: float
    air_temp_c: float
    age_s: float
    attached: bool


# =============================================================================
# =========================== library availability ============================
# =============================================================================
def phidgets_available() -> tuple[bool, str]:
    """
    Check that the Phidget22 package and its native library can be used.

    The package loads ``phidget22.dll`` lazily, on the first API call, so an
    import succeeding proves nothing; this makes one harmless call.

    Returns
    -------
    available : bool
        True if channels can be created.
    reason : str
        Why not, when unavailable; empty otherwise.
    """
    if _IMPORT_ERROR:
        return False, _IMPORT_ERROR
    try:
        Phidget.getLibraryVersion()
    except OSError as exc:
        return False, f"Phidget22 native library could not be loaded ({exc})"
    except PhidgetException as exc:
        return False, f"Phidget22 library error ({exc.details})"
    return True, ''


# =============================================================================
# ============================ PhidgetController ==============================
# =============================================================================
class _Channel:
    """
    Latest value and bookkeeping for one open Phidget channel.

    Written by Phidget library callbacks on the library's own thread, read by
    :meth:`PhidgetController.read` -- always under the controller's lock.
    """

    __slots__ = ('handle', 'value', 'last_event', 'attached')

    def __init__(self, handle) -> None:
        self.handle = handle
        self.value: float = _NAN
        self.last_event: float | None = None     # time.monotonic()
        self.attached: bool = False


class PhidgetController:
    """
    Reads HUM1001 air sensors through the local Phidget Network Server.

    Channels are opened without waiting for attachment: the library keeps
    every open channel looking for its device and re-attaches automatically
    after a sensor, hub or server drop (observed 2026-10-11 with the hub
    unplugged for 3 min).  ``connect`` therefore succeeds whether or not the
    hardware is present right now, and :meth:`read` reports per-role state.

    One controller per process
    --------------------------
    The Phidget library refuses a second open of the same channel within one
    process ("Detected multiple opens targetting the same channel"); the
    second controller attaches only once the first closes (tested
    2026-10-13).  Separate processes -- the logger and the GUI -- share the
    sensors through the server without restriction.

    Thread safety
    -------------
    Value updates arrive on the Phidget library's thread; :meth:`read` may be
    called from any thread.  Both take ``_lock``.  ``read`` does no I/O -- it
    returns cached values -- so it is cheap enough for a 1 s GUI timer.

    **Library callbacks never log and never block.**  Attach, detach and error
    events are queued and written to the log by the consumer, on its own
    thread, via :meth:`log_events`.  Logging from the callback deadlocked the
    GUI (2026-10-13): the GUI log handler marshals to the Tk main thread and
    waits for it, while the main thread was itself waiting on the logging
    handler lock the callback held -- and the library's thread was stuck.

    Parameters
    ----------
    sensors : list of SensorSpec
        Roles to open.  Must be non-empty, roles and (hub, port) unique.
    server_address : str
        Network server host, normally ``'127.0.0.1'``.
    server_port : int
        Network server port, normally 5661.
    data_interval_ms : int
        Fleet-wide sampling interval applied to every channel on attach
        (clamped to the device's limits).  Must be the same value in every
        consumer: the device setting is shared and the last writer wins.
    stale_after_s : float
        A value older than this is reported as NaN.

    Raises
    ------
    ValueError
        If *sensors* is empty or contains duplicate roles or ports.
    """

    def __init__(
        self,
        sensors: list[SensorSpec],
        server_address: str,
        server_port: int,
        data_interval_ms: int,
        stale_after_s: float,
    ) -> None:
        if not sensors:
            raise ValueError("PhidgetController needs at least one SensorSpec")
        roles = [s.role for s in sensors]
        if len(set(roles)) != len(roles):
            raise ValueError(f"Duplicate roles in sensor list: {roles}")
        addresses = [(s.hub_serial, s.port) for s in sensors]
        if len(set(addresses)) != len(addresses):
            raise ValueError(f"Duplicate hub/port in sensor list: {addresses}")

        self._sensors: dict[str, SensorSpec] = {s.role: s for s in sensors}
        self._server_address = server_address
        self._server_port = server_port
        self._data_interval_ms = data_interval_ms
        self._stale_after_s = stale_after_s

        self._lock = threading.Lock()
        # role -> (humidity channel, temperature channel)
        self._channels: dict[str, tuple[_Channel, _Channel]] = {}
        # (logging level, message) from library callbacks, drained by
        # log_events() on the consumer's thread.  Bounded so a flapping
        # cable cannot grow it without limit if nobody drains it.
        self._events: deque[tuple[int, str]] = deque(maxlen=1000)
        self._server_added = False
        self._unavailable_reason = ''

    # ----------------------------------------------------------------- state
    @property
    def connected(self) -> bool:
        """True while channels are open (attached or still looking)."""
        return bool(self._channels)

    @property
    def roles(self) -> list[str]:
        """Bound roles, in the order given to the constructor."""
        return list(self._sensors)

    @property
    def unavailable_reason(self) -> str:
        """Why the last :meth:`connect` failed; empty if it succeeded."""
        return self._unavailable_reason

    # ------------------------------------------------------------ lifecycle
    def connect(self) -> bool:
        """
        Register the server and open every channel.

        Does not wait for attachment.  Failure to open one channel is logged
        and costs only that role; the others still open.

        Returns
        -------
        bool
            True if the library is usable and at least one channel opened.
            False -- never an exception -- if Phidget22 or its native library
            is missing, or no channel could be opened; the reason is in
            :attr:`unavailable_reason`.
        """
        self.disconnect()
        ok, reason = phidgets_available()
        if not ok:
            self._unavailable_reason = reason
            logging.warning("Air sensors unavailable: %s", reason)
            return False

        try:
            _acquire_server(self._server_address, self._server_port)
            self._server_added = True
        except (PhidgetException, ValueError) as exc:
            detail = exc.details if isinstance(exc, PhidgetException) else str(exc)
            self._unavailable_reason = (
                f"Could not register Phidget server {self._server_address}:"
                f"{self._server_port} ({detail})")
            logging.error("✗ %s", self._unavailable_reason)
            return False

        opened: dict[str, tuple[_Channel, _Channel]] = {}
        for role, spec in self._sensors.items():
            try:
                rh = self._open(HumiditySensor(), spec)
                tc = self._open(TemperatureSensor(), spec)
            except PhidgetException as exc:
                logging.error("✗ air sensor %s (%s, hub %d port %d): open failed: %s",
                              role, spec.unit, spec.hub_serial, spec.port, exc.details)
                continue
            opened[role] = (rh, tc)

        with self._lock:
            self._channels = opened
        if not opened:
            self._unavailable_reason = "No air-sensor channel could be opened"
            return False
        self._unavailable_reason = ''
        logging.info("Air sensors: %d role(s) opened via %s:%d, %d ms interval",
                     len(opened), self._server_address, self._server_port,
                     self._data_interval_ms)
        return True

    def disconnect(self) -> None:
        """Close every channel and unregister the server.  Safe to repeat."""
        with self._lock:
            channels, self._channels = self._channels, {}
        for pair in channels.values():
            for ch in pair:
                try:
                    ch.handle.close()
                except PhidgetException:
                    pass    # already gone; nothing to release
        if self._server_added:
            _release_server()
            self._server_added = False

    # ------------------------------------------------------------- reading
    def read(self) -> dict[str, AirReading]:
        """
        Latest reading for every bound role.

        Returns
        -------
        dict of str -> AirReading
            One entry per bound role, in constructor order, including roles
            whose channels failed to open (reported detached, NaN).  Values
            older than ``stale_after_s`` are NaN, never a stale number.
        """
        now = time.monotonic()
        out: dict[str, AirReading] = {}
        with self._lock:
            for role, spec in self._sensors.items():
                pair = self._channels.get(role)
                if pair is None:
                    out[role] = AirReading(role, spec.unit, _NAN, _NAN, math.inf, False)
                    continue
                rh, tc = pair
                ages = [math.inf if c.last_event is None else now - c.last_event
                        for c in pair]
                fresh = [c.attached and age <= self._stale_after_s
                         for c, age in zip(pair, ages)]
                out[role] = AirReading(
                    role=role,
                    unit=spec.unit,
                    rh_pct=rh.value if fresh[0] else _NAN,
                    air_temp_c=tc.value if fresh[1] else _NAN,
                    age_s=max(ages),
                    attached=rh.attached and tc.attached,
                )
        return out

    def log_events(self) -> None:
        """
        Write queued attach / detach / error events to the log.

        Call regularly from the consumer's own thread (GUI timer, logger
        loop) -- never from a Phidget callback.  Cheap when the queue is empty.
        """
        with self._lock:
            events = list(self._events)
            self._events.clear()
        for level, message in events:
            logging.log(level, message)

    def summary(self) -> str:
        """One-line status for display, e.g. ``'6/6 air sensors live'``."""
        if not self._channels:
            return self._unavailable_reason or "Air sensors not connected"
        readings = self.read()
        live = sum(1 for r in readings.values()
                   if not (math.isnan(r.rh_pct) or math.isnan(r.air_temp_c)))
        return f"{live}/{len(readings)} air sensors live"

    # ------------------------------------------------------------ internals
    def _open(self, handle, spec: SensorSpec) -> _Channel:
        """Configure addressing and callbacks on *handle*, then open it."""
        ch = _Channel(handle)
        role = spec.role
        handle.setDeviceSerialNumber(spec.hub_serial)
        handle.setHubPort(spec.port)
        handle.setIsHubPortDevice(False)
        handle.setChannel(0)
        # Remote only, i.e. through the registered server.  Not pinned with
        # setServerName: that matches the server's own published name (the
        # host name), not the alias given to Net.addServer, and pinning to the
        # alias left every channel unattached (tested 2026-10-13).
        handle.setIsRemote(True)

        is_rh = isinstance(handle, HumiditySensor)
        kind = 'RH' if is_rh else 'T'
        where = f"{role} {kind} ({spec.unit}, port {spec.port})"

        # Callbacks run on the Phidget library's thread: they only touch
        # channel state and the event queue, under _lock, and never log.
        def on_attach(h) -> None:
            # Settings do not survive a detach, so they are applied on every
            # attach, not once at open.
            problem = ''
            try:
                lo, hi = h.getMinDataInterval(), h.getMaxDataInterval()
                h.setDataInterval(max(lo, min(hi, self._data_interval_ms)))
                # 0 = an event every interval even when the value is unchanged,
                # so event age is a heartbeat and a clipped 0.000 stays fresh.
                if is_rh:
                    h.setHumidityChangeTrigger(0.0)
                else:
                    h.setTemperatureChangeTrigger(0.0)
            except PhidgetException as exc:
                problem = exc.details
            with self._lock:
                ch.attached = True
                self._events.append((logging.INFO, f"✓ air sensor {where} attached"))
                if problem:
                    self._events.append((logging.WARNING,
                                         f"Air sensor {where}: settings not applied: {problem}"))

        def on_detach(_h) -> None:
            with self._lock:
                ch.attached = False
                self._events.append((logging.WARNING, f"✗ air sensor {where} detached"))

        def on_value(_h, value: float) -> None:
            with self._lock:
                ch.value = value
                ch.last_event = time.monotonic()

        def on_error(_h, code, description) -> None:
            with self._lock:
                self._events.append((logging.WARNING,
                                     f"Air sensor {where} error {code}: {description}"))

        handle.setOnAttachHandler(on_attach)
        handle.setOnDetachHandler(on_detach)
        handle.setOnErrorHandler(on_error)
        if is_rh:
            handle.setOnHumidityChangeHandler(on_value)
        else:
            handle.setOnTemperatureChangeHandler(on_value)
        handle.open()
        return ch


# =============================================================================
# ============================== config binding ===============================
# =============================================================================
def controller_from_config(section: dict | None) -> PhidgetController | None:
    """
    Build a controller from the validated ``phidgets`` config section.

    Parameters
    ----------
    section : dict or None
        ``cfg.get('phidgets')`` from :func:`automation.settings.load_instrument_config`
        (already validated).

    Returns
    -------
    PhidgetController or None
        None when the section is absent or ``enabled`` is false -- humidity
        features off.  Not yet connected.
    """
    if not section or not section.get('enabled'):
        return None
    hubs = section['hubs']
    specs = [
        SensorSpec(role=role, hub_serial=int(hubs[s['hub']]['serial']),
                   port=int(s['port']), unit=str(s['unit']))
        for role, s in section['sensors'].items()
    ]
    return PhidgetController(
        sensors=specs,
        server_address=section['server']['address'],
        server_port=int(section['server']['port']),
        data_interval_ms=int(section['data_interval_ms']),
        stale_after_s=float(section['stale_after_s']),
    )
