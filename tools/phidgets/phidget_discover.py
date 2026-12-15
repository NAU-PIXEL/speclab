"""
Phidget discovery and live-stream probe — standalone, no AutomateFTIR imports.

Step 1 of the humidity-logging capability: prove we can talk to the VINT hub
and its attached sensors from Python before designing anything around them.

Two modes:

    python tools/phidgets/phidget_discover.py
        Enumerate every attached Phidget channel and print its full address
        (serial / hub port / channel / class).  This is the information that
        will later be pinned into ``instrument_config.yaml``.

    python tools/phidgets/phidget_discover.py --stream 30
        Enumerate, then open every HumiditySensor and TemperatureSensor found
        and print a timestamped reading table for 30 seconds.

Connection
----------
By default every channel is opened REMOTE, through the Phidget22 Network
Server (``--server``, default 127.0.0.1:5661), which owns the USB hub and
shares the sensors with the long-term logger and AutomateFTIR.  A direct USB
open is refused with "device in use" while the server is serving, so
``--local`` is only for a machine where the server is stopped or not yet set
up.

Through the server, DataInterval is a property of the *device*, shared by
every client, and the last writer wins (tested 2026-10-13).  Remote runs
therefore never set it: they report the fleet-wide value configured in
``instrument_config.yaml`` (``phidgets.data_interval_ms``).  ``--interval``
is accepted only with ``--local``.

Requires the Phidget22 driver (installed with the Phidget Control Panel) and
``pip install phidget22``.
"""

import argparse
import threading
import time
from datetime import datetime

from Phidget22.Net import Net
from Phidget22.Phidget import Phidget
from Phidget22.PhidgetException import PhidgetException
from Phidget22.Devices.Manager import Manager
from Phidget22.Devices.HumiditySensor import HumiditySensor
from Phidget22.Devices.TemperatureSensor import TemperatureSensor

# Channel classes this project cares about.  Anything else found on the hub is
# listed by the enumerator but not opened by --stream.
# NB: getChannelClassName() returns the 'Phidget'-prefixed form, not the class
# name used in the import statement.
_OF_INTEREST = ('PhidgetHumiditySensor', 'PhidgetTemperatureSensor')

# Network server defaults: the speclab installation (loopback only).
DEFAULT_SERVER = '127.0.0.1:5661'
# Local alias under which this process registers the server with the Phidget
# library.  Channels are NOT pinned to it with setServerName: that matches the
# server's published host name, not this alias, and left every channel
# unattached (tested 2026-10-13; same rule as automation/phidgets.py).
_SERVER_ALIAS = 'speclab-debug'


# =============================================================================
# ============================== connection ===================================
# =============================================================================
def add_connection_args(ap: argparse.ArgumentParser) -> None:
    """
    Add ``--server`` / ``--local`` to a script's argument parser.

    Parameters
    ----------
    ap : argparse.ArgumentParser
        Parser to extend.
    """
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--server', default=DEFAULT_SERVER, metavar='HOST:PORT',
                       help=f'Phidget Network Server to read through '
                            f'(default {DEFAULT_SERVER})')
    group.add_argument('--local', action='store_true',
                       help='open the USB hub directly; only works while the '
                            'network server is stopped')


def connect(args: argparse.Namespace) -> bool:
    """
    Register the network server unless ``--local`` was given.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments from a parser extended by :func:`add_connection_args`.

    Returns
    -------
    bool
        True for remote (server) mode, False for local USB.

    Raises
    ------
    SystemExit
        If ``--server`` is not ``HOST:PORT`` or registration fails.
    """
    if args.local:
        print("Mode: LOCAL USB (fails with 'device in use' while the network "
              "server is running)\n")
        return False
    host, sep, port = args.server.rpartition(':')
    if not sep or not host or not port.isdigit():
        raise SystemExit(f"--server must be HOST:PORT, got {args.server!r}")
    try:
        Net.addServer(_SERVER_ALIAS, host, int(port), '', 0)
    except PhidgetException as exc:
        raise SystemExit(f"Could not register Phidget server {args.server}: "
                         f"{exc.details}")
    print(f"Mode: REMOTE via Phidget Network Server {host}:{port}\n")
    return True


def no_channels_hint(remote: bool, server: str) -> str:
    """Why nothing was found, and what to check, for the current mode."""
    if remote:
        return (f"No channels served by {server}.  Is the Windows service "
                f"'Phidget22NetworkServer' running (services.msc)?  With the "
                f"server stopped, use --local.")
    return ("No Phidget channels found -- check the USB cable to the hub.  "
            "(The Phidget Control Panel may stay open: Phidget22 allows "
            "several processes to hold the same channel simultaneously.)")


# =============================================================================
# ============================== enumerate ====================================
# =============================================================================
def enumerate_channels(settle_s: float = 2.0, remote: bool = True) -> list[dict]:
    """
    List every Phidget channel currently attached, as seen in one mode.

    Uses the Phidget Manager, which fires one attach event per *channel* (not
    per device): a HUM1001 humidity sensor reports twice, once as a
    HumiditySensor and once as a TemperatureSensor.  With a server registered
    the Manager reports every channel twice more -- the local USB copy and
    the server's copy (checked 2026-12-14) -- so only the copies matching
    *remote* are kept.

    Parameters
    ----------
    settle_s : float, optional
        Seconds to wait for attach events to arrive before returning.  The
        Manager enumerates asynchronously; 2 s is generous for a USB hub.
    remote : bool, optional
        Keep the server's copies (True, after :func:`connect`) or the local
        USB ones (False).

    Returns
    -------
    list of dict
        One entry per channel, each with the addressing fields needed to
        re-open it later: ``serial``, ``hub_port``, ``channel``,
        ``is_hub_port_device``, ``is_remote``, plus descriptive
        ``class_name``, ``name``, ``sku`` and ``label``.
    """
    found: list[dict] = []
    lock = threading.Lock()

    def on_attach(_manager, channel) -> None:
        # Addressing properties are readable on an unopened channel handed to
        # us by the Manager; measurement getters are not.
        try:
            entry = {
                'class_name':         channel.getChannelClassName(),
                'name':               channel.getDeviceName(),
                'sku':                channel.getDeviceSKU(),
                'serial':             channel.getDeviceSerialNumber(),
                'hub_port':           channel.getHubPort(),
                'channel':            channel.getChannel(),
                'is_hub_port_device': channel.getIsHubPortDevice(),
                'label':              channel.getDeviceLabel(),
                'is_remote':          channel.getIsRemote(),
            }
        except PhidgetException as exc:
            print(f"  ! attach handler failed: {exc.details}")
            return
        if entry['is_remote'] != remote:
            return
        with lock:
            found.append(entry)

    manager = Manager()
    manager.setOnAttachHandler(on_attach)
    manager.open()
    time.sleep(settle_s)
    manager.close()

    with lock:
        return sorted(found, key=lambda e: (e['serial'], e['hub_port'],
                                            e['class_name'], e['channel']))


def print_inventory(entries: list[dict], show_all: bool = False,
                    hint: str = '') -> None:
    """
    Print the enumeration result as an aligned table.

    Parameters
    ----------
    entries : list of dict
        Output of :func:`enumerate_channels`.
    show_all : bool, optional
        By default only real sensor channels are listed.  A VINT hub also
        advertises a generic DigitalInput/DigitalOutput/VoltageInput/
        VoltageRatioInput channel for *every* port whether or not anything is
        plugged in, which buries the two HUM1001s in ~30 rows of noise.  Pass
        True to see them.
    hint : str, optional
        Printed when nothing was found (see :func:`no_channels_hint`).
    """
    if not entries:
        print(hint or no_channels_hint(False, ''))
        return

    rows = entries if show_all else [e for e in entries
                                     if e['class_name'] in _OF_INTEREST]
    if not rows:
        print(f"{len(entries)} channels attached, but no humidity/temperature "
              f"sensors among them.  Re-run with --all to see everything.")
        return

    hdr = (f"{'SKU':<12} {'Device':<30} {'Class':<26} "
           f"{'Serial':>8} {'Port':>5} {'Ch':>3} {'HubPortDev':>11}")
    print(hdr)
    print('-' * len(hdr))
    for e in rows:
        print(f"{e['sku'][:12]:<12} {e['name'][:30]:<30} {e['class_name']:<26} "
              f"{e['serial']:>8} {e['hub_port']:>5} {e['channel']:>3} "
              f"{str(e['is_hub_port_device']):>11}")
    if not show_all:
        print(f"\n({len(entries) - len(rows)} generic hub-port channels hidden; "
              f"--all to show)")
    print()


# =============================================================================
# ================================ stream =====================================
# =============================================================================
def open_channel(entry: dict, data_interval_ms: int | None = None,
                 timeout_ms: int = 5000):
    """
    Open one enumerated channel and return the attached Phidget handle.

    Parameters
    ----------
    entry : dict
        One element of :func:`enumerate_channels` output; its ``is_remote``
        decides whether the channel opens through the server.
    data_interval_ms : int or None, optional
        Sampling interval to set, local mode only.  Clamped to the channel's
        advertised min/max after attachment, since limits are
        device-specific.  None leaves the device's current interval untouched.
    timeout_ms : int, optional
        Attachment timeout.

    Returns
    -------
    Phidget
        An open, attached channel.  Caller is responsible for ``close()``.

    Raises
    ------
    ValueError
        If an interval is requested for a remote channel: the device setting
        is shared by every client of the server, so setting it here would
        silently change the logger's and AutomateFTIR's rate.
    """
    if entry['is_remote'] and data_interval_ms is not None:
        raise ValueError(
            "DataInterval is shared by every client of the network server; "
            "change phidgets.data_interval_ms in instrument_config.yaml "
            "instead (or use --local with the server stopped)")
    cls = {'PhidgetHumiditySensor': HumiditySensor,
           'PhidgetTemperatureSensor': TemperatureSensor}[entry['class_name']]
    ch = cls()
    ch.setDeviceSerialNumber(entry['serial'])
    ch.setHubPort(entry['hub_port'])
    ch.setIsHubPortDevice(entry['is_hub_port_device'])
    ch.setChannel(entry['channel'])
    ch.setIsRemote(entry['is_remote'])
    ch.openWaitForAttachment(timeout_ms)

    if data_interval_ms is not None:
        lo, hi = ch.getMinDataInterval(), ch.getMaxDataInterval()
        ch.setDataInterval(max(lo, min(hi, data_interval_ms)))
    return ch


def stream(entries: list[dict], duration_s: float, data_interval_ms: int | None = None,
           include_temp: bool = False,
           port_map: dict[int, str] | None = None) -> None:
    """
    Open sensor channels and print a compact live table for *duration_s*.

    Demonstrates the event model that the production controller will use: the
    channel pushes a value every DataInterval, and the program caches the most
    recent one rather than requesting a reading on demand.

    Parameters
    ----------
    entries : list of dict
        Enumeration output; non-sensor channels are ignored.
    duration_s : float
        How long to stream before closing.
    data_interval_ms : int or None, optional
        Sampling interval to set (local mode only); None keeps the device's.
    include_temp : bool, optional
        Also show air temperature.  Off by default: six sensors times two
        quantities is too wide to read at a glance while watching a purge.
    port_map : dict or None, optional
        Hub port -> unit label from ``phidget_label.py``.  Columns are headed
        by label when mapped, ``p<port>`` otherwise.
    """
    wanted = (_OF_INTEREST if include_temp else ('PhidgetHumiditySensor',))
    targets = [e for e in entries if e['class_name'] in wanted]
    if not targets:
        print("No matching sensor channels to stream.")
        return

    # Latest value per channel, written by event callbacks on the Phidget
    # library's own thread and read by the main thread.
    latest: dict[str, tuple[float, float]] = {}   # key -> (value, monotonic_ts)
    lock = threading.Lock()
    labels = port_map or {}

    def key_of(e: dict) -> str:
        name = labels.get(e['hub_port'], f"p{e['hub_port']}")
        if not include_temp:
            return name
        return f"{name} {'RH' if e['class_name'] == 'PhidgetHumiditySensor' else 'T'}"

    def make_handler(k: str):
        def handler(_ch, value):
            with lock:
                latest[k] = (value, time.monotonic())
        return handler

    opened = []
    try:
        for e in targets:
            k = key_of(e)
            try:
                ch = open_channel(e, data_interval_ms)
            except PhidgetException as exc:
                hint = ('' if e['is_remote'] else
                        '  (local open: is the network server running?)')
                print(f"  ! open failed for {k}: {exc.details}{hint}")
                continue
            if e['class_name'] == 'PhidgetHumiditySensor':
                ch.setOnHumidityChangeHandler(make_handler(k))
            else:
                ch.setOnTemperatureChangeHandler(make_handler(k))
            # Change handlers only fire on *change*; seed with a direct read so
            # the first table row is populated even in a stable environment.
            try:
                seed = (ch.getHumidity() if e['class_name'] == 'PhidgetHumiditySensor'
                        else ch.getTemperature())
                with lock:
                    latest[k] = (seed, time.monotonic())
            except PhidgetException:
                pass   # value not yet available; the first event will fill it
            opened.append((k, ch))

        if not opened:
            return

        keys = sorted(k for k, _ in opened)
        width = max(9, max(len(k) for k in keys))
        # A value older than this is shown as '--' rather than as a number
        # that looks current but is not.
        interval_ms = max(ch.getDataInterval() for _, ch in opened)
        print(f"DataInterval: {interval_ms} ms"
              + (' (fleet-wide device setting, not changed)'
                 if opened[0][1].getIsRemote() else ''))
        stale_s = max(5.0, 3.0 * interval_ms / 1000.0)
        header = f"{'time':<9}" + ''.join(f'{k:>{width + 1}}' for k in keys)
        quantity = 'RH (%) and air T (C)' if include_temp else 'RH (%)'
        print(f"\nStreaming {quantity} for {len(keys)} channel(s); "
              f"'--' = no reading in the last {stale_s:.0f} s.  Ctrl+C to stop.\n")

        t_end = time.monotonic() + duration_s
        row = 0
        while time.monotonic() < t_end:
            if row % 20 == 0:
                print(header)
            with lock:
                snapshot = dict(latest)
            now = time.monotonic()
            cells = []
            for k in keys:
                val_ts = snapshot.get(k)
                if val_ts is None or now - val_ts[1] > stale_s:
                    cells.append(f"{'--':>{width + 1}}")
                else:
                    cells.append(f"{val_ts[0]:>{width + 1}.3f}")
            print(f"{datetime.now():%H:%M:%S} " + ''.join(cells))
            row += 1
            time.sleep(1.0)
    finally:
        for k, ch in opened:
            try:
                ch.close()
            except PhidgetException:
                pass
        print("\nAll channels closed.")


# =============================================================================
# ================================= main ======================================
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stream', type=float, default=0.0, metavar='SECONDS',
                    help='after enumerating, stream readings for this long')
    ap.add_argument('--interval', type=int, default=None, metavar='MS',
                    help='data interval to set per channel, --local only '
                         '(default: leave the device setting)')
    ap.add_argument('--settle', type=float, default=2.0, metavar='SECONDS',
                    help='enumeration settle time (default 2)')
    ap.add_argument('--all', action='store_true',
                    help='list every channel, including generic hub ports')
    ap.add_argument('--with-temp', action='store_true',
                    help='also stream air temperature (default: humidity only)')
    add_connection_args(ap)
    args = ap.parse_args()

    print(f"Phidget library: {Phidget.getLibraryVersion()}\n")
    remote = connect(args)
    if remote and args.interval is not None:
        ap.error("--interval needs --local: through the server DataInterval is "
                 "shared by every client (set phidgets.data_interval_ms)")
    entries = enumerate_channels(args.settle, remote)
    print_inventory(entries, args.all, no_channels_hint(remote, args.server))

    if args.stream > 0:
        # Imported here, not at module top: phidget_label imports this module.
        from phidget_label import load_map
        try:
            stream(entries, args.stream, args.interval,
                   include_temp=args.with_temp, port_map=load_map())
        except KeyboardInterrupt:
            pass   # channels are closed by stream()'s finally block


if __name__ == '__main__':
    main()
