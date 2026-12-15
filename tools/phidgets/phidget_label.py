"""
Maintain the port -> physical-sensor map for Phidget humidity units.

Why a file, not the hardware
----------------------------
There is no way to store identity on these sensors:

* VINT devices carry no serial number of their own.  ``getDeviceSerialNumber``
  returns the *hub's* serial, identical for every unit on that hub;
  ``getDeviceID`` is a device-type constant and ``getDeviceVersion`` is
  firmware.
* ``writeDeviceLabel`` fails on this hardware with ``EPHIDGET_UNEXPECTED``
  (code 20) for every input, including an empty label.  Phidgets' own
  documentation gives two reasons: labels can only be written to Phidgets that
  have serial numbers, and label writes are unsupported on Windows outside a
  narrow set of LPC1343-based devices.

So the mapping from hub port to physical sensor is **operator-asserted**.  The
software cannot verify it.  That makes two things mandatory:

1. Physically mark every sensor (``HUM-01`` ... ``HUM-99``) with tape or a
   label maker.  The mark on the hardware is the real identity; this file only
   records where each one is currently plugged in.
2. Re-run ``--guided`` after **any** re-cabling.  A stale map silently
   mislabels every subsequent measurement, which is worse than no map at all.

Numbering is zero-padded to two digits so labels sort correctly as text and
later units slot in without renumbering.

Usage
-----
    python tools/phidgets/phidget_label.py --list
    python tools/phidgets/phidget_label.py --guided                 # build the map
    python tools/phidgets/phidget_label.py --guided --start 7 --count 2
    python tools/phidgets/phidget_label.py --set 0 HUM-01
    python tools/phidgets/phidget_label.py --try-flash 0            # diagnostic only

Channels are read through the Phidget Network Server by default, so this runs
while the long-term logger and AutomateFTIR are reading the sensors; add
``--local`` only when the server is stopped (see phidget_discover.py).

Saving the map rewrites ``hub_serial`` and ``ports`` and keeps every other
top-level section (e.g. ``roles:``) verbatim, comments included.

``--guided`` walks a cumulative plug-in: start with nothing connected, then add
one sensor at a time.  Each step detects the single newly-appeared port, so the
sensor in your hand is necessarily the one being recorded.  It ends with every
sensor connected and the map matching physical reality.  Needs an interactive
shell.
"""

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

from Phidget22.PhidgetException import PhidgetException
from Phidget22.Devices.HumiditySensor import HumiditySensor

from phidget_discover import (add_connection_args, connect, enumerate_channels,
                              no_channels_hint)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8')
    except (AttributeError, OSError):
        pass

_HUMIDITY_CLASS = 'PhidgetHumiditySensor'
_MAX_UNIT_NUMBER = 99
_DEFAULT_MAP = Path(__file__).resolve().parent / 'phidget_map.yaml'
# Top-level keys save_map() owns; every other section is carried over as text.
_OWNED_KEYS = ('hub_serial', 'ports')
_TOP_LEVEL_KEY = re.compile(r'^([A-Za-z_][\w-]*)\s*:')


def make_label(prefix: str, number: int) -> str:
    """
    Build a zero-padded unit label.

    Parameters
    ----------
    prefix : str
        Label prefix, e.g. ``'HUM-'``.
    number : int
        Unit number, 1 to 99.

    Returns
    -------
    str
        e.g. ``'HUM-01'``.

    Raises
    ------
    ValueError
        If *number* is outside 1-99, which two digits cannot encode.
    """
    if not 1 <= number <= _MAX_UNIT_NUMBER:
        raise ValueError(f"unit number {number} outside 1-{_MAX_UNIT_NUMBER}")
    return f"{prefix}{number:02d}"


# =============================================================================
# ================================ map file ===================================
# =============================================================================
def load_map(path: Path = _DEFAULT_MAP) -> dict[int, str]:
    """
    Read the port -> unit-label map.

    Parameters
    ----------
    path : Path, optional
        YAML map file.  Missing file yields an empty map rather than an error,
        so an unmapped run still works (keyed by port, with a warning).

    Returns
    -------
    dict
        Hub port -> unit label.
    """
    if not path.exists():
        return {}
    doc = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    return {int(k): str(v) for k, v in (doc.get('ports') or {}).items() if v}


def _other_sections(text: str) -> str:
    """
    The top-level sections of a map file that :func:`save_map` does not own.

    A section is a top-level ``key:`` line, the indented or blank lines that
    follow it, and the comment lines directly above it (its description).
    Comments above the first section belong to the file header, which
    :func:`save_map` regenerates, and are not returned.

    Parameters
    ----------
    text : str
        Current file content.

    Returns
    -------
    str
        The sections whose key is not in ``_OWNED_KEYS``, in file order,
        verbatim; empty if there are none.
    """
    lines = text.splitlines(keepends=True)
    starts = [i for i, ln in enumerate(lines) if _TOP_LEVEL_KEY.match(ln)]
    blocks = []
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        # Comment lines directly above the next key describe that key, so
        # they end this block and start the next one.
        while end > i + 1 and lines[end - 1].lstrip().startswith('#') \
                and n + 1 < len(starts):
            end -= 1
        begin = i
        if n > 0:
            while begin > 0 and lines[begin - 1].lstrip().startswith('#'):
                begin -= 1
        key = _TOP_LEVEL_KEY.match(lines[i]).group(1)
        if key not in _OWNED_KEYS:
            blocks.append(''.join(lines[begin:end]).strip('\n') + '\n')
    return '\n'.join(blocks)


def save_map(mapping: dict[int, str], hub_serial: int,
             path: Path = _DEFAULT_MAP) -> None:
    """
    Write the port -> unit-label map, with the warnings it needs to carry.

    ``hub_serial`` and ``ports`` are rewritten; every other top-level section
    of an existing file (notably ``roles:``, role -> unit) is kept verbatim,
    comments included.  Roles naming a unit no longer in the map are
    reported, since they now point at nothing.

    Parameters
    ----------
    mapping : dict
        Hub port -> unit label.
    hub_serial : int
        Serial of the hub the mapping refers to.
    path : Path, optional
        Destination.

    Raises
    ------
    RuntimeError
        If the carried-over sections would not read back unchanged (the file
        is then left as it was).
    """
    old_text = path.read_text(encoding='utf-8') if path.exists() else ''
    old_doc = (yaml.safe_load(old_text) or {}) if old_text else {}
    kept = _other_sections(old_text)
    header = (
        "# Port -> physical-sensor map for Phidget humidity units.\n"
        "#\n"
        "# OPERATOR-ASSERTED. The software cannot verify this mapping: VINT\n"
        "# devices have no readable identity, and writeDeviceLabel is not\n"
        "# supported on this hardware/platform (EPHIDGET_UNEXPECTED, code 20).\n"
        "#\n"
        "# The physical mark on each sensor is the real identity. This file\n"
        "# only records where each one is currently plugged in.\n"
        "#\n"
        "# RE-RUN `phidget_label.py --guided` AFTER ANY RE-CABLING.\n"
        "# A stale map silently mislabels every measurement that follows.\n"
        f"#\n# Written: {datetime.now().isoformat(timespec='seconds')}\n\n"
    )
    body = yaml.safe_dump(
        {'hub_serial': hub_serial,
         'ports': {int(k): v for k, v in sorted(mapping.items())}},
        sort_keys=False, default_flow_style=False)
    text = header + body + (f'\n{kept}' if kept else '')

    new_doc = yaml.safe_load(text) or {}
    lost = {k: v for k, v in old_doc.items()
            if k not in _OWNED_KEYS and new_doc.get(k) != v}
    if lost:
        raise RuntimeError(f"{path}: sections {sorted(lost)} would not survive "
                           f"the rewrite; map not written")
    path.write_text(text, encoding='utf-8')
    print(f"\nMap written: {path}")
    if kept:
        print(f"  Kept section(s): "
              f"{', '.join(k for k in new_doc if k not in _OWNED_KEYS)}")
    units = set(new_doc['ports'].values())
    for role, unit in (new_doc.get('roles') or {}).items():
        if unit not in units:
            print(f"  ** role '{role}' names {unit}, which is not in the map "
                  f"any more: update the roles section")


# =============================================================================
# ================================ inspection =================================
# =============================================================================
def humidity_units(settle: float, remote: bool) -> list[dict]:
    """
    Enumerate attached humidity units, sorted by port.

    Parameters
    ----------
    settle : float
        Enumeration settle time.
    remote : bool
        Through the network server (True) or local USB.

    Returns
    -------
    list of dict
        Humidity-channel entries.
    """
    return sorted((e for e in enumerate_channels(settle, remote)
                   if e['class_name'] == _HUMIDITY_CLASS),
                  key=lambda e: (e['serial'], e['hub_port']))


def list_units(settle: float, path: Path, remote: bool, hint: str = '') -> None:
    """
    Print attached units alongside their mapped labels.

    Parameters
    ----------
    settle : float
        Enumeration settle time.
    path : Path
        Map file to cross-reference.
    remote : bool
        Through the network server (True) or local USB.
    hint : str, optional
        Printed when no unit is found.
    """
    units = humidity_units(settle, remote)
    mapping = load_map(path)
    if not units:
        print("No humidity units attached." + (f"  {hint}" if hint else ''))
        return

    print(f"{'port':>5}  {'hub serial':>10}  {'SKU':<10}  {'mapped unit':<14}")
    print('-' * 48)
    for e in units:
        label = mapping.get(e['hub_port'], '(unmapped)')
        print(f"{e['hub_port']:>5}  {e['serial']:>10}  {e['sku']:<10}  {label:<14}")

    unmapped = [e['hub_port'] for e in units if e['hub_port'] not in mapping]
    stale = [p for p in mapping if p not in {e['hub_port'] for e in units}]
    print()
    if unmapped:
        print(f"  ** {len(unmapped)} attached port(s) not in the map: "
              f"{', '.join(map(str, unmapped))}")
    if stale:
        print(f"  ** map references port(s) with nothing attached: "
              f"{', '.join(map(str, stale))}")
    if not unmapped and not stale:
        print(f"  Map matches what is attached ({len(units)} units).")
    print(f"  Map file: {path}\n")


def try_flash_label(serial: int, hub_port: int, label: str, remote: bool) -> None:
    """
    Attempt a flash label write, purely as a diagnostic.

    Parameters
    ----------
    serial : int
        Hub serial number.
    hub_port : int
        VINT port index.
    label : str
        Label to attempt.
    remote : bool
        Through the network server (True) or local USB.

    Notes
    -----
    Expected to fail on this hardware.  Retained so the limitation can be
    re-checked after a driver or firmware update rather than taken on faith
    from a comment.
    """
    ch = HumiditySensor()
    ch.setDeviceSerialNumber(serial)
    ch.setHubPort(hub_port)
    ch.setIsHubPortDevice(False)
    ch.setChannel(0)
    ch.setIsRemote(remote)
    try:
        ch.openWaitForAttachment(5000)
        ch.writeDeviceLabel(label)
        print(f"✓ Flash label written: {ch.getDeviceLabel()!r}")
        print("  Flash labelling now WORKS — the file-based map is no longer "
              "needed.")
    except PhidgetException as exc:
        print(f"✗ code={exc.code}  {exc.details}")
        print("  Expected: VINT devices have no serial to attach a label to, "
              "and label")
        print("  writes are unsupported on Windows. Use the file-based map.")
    finally:
        try:
            ch.close()
        except PhidgetException:
            pass


# =============================================================================
# ================================= guided ====================================
# =============================================================================
def guided(prefix: str, start: int, count: int, settle: float,
           path: Path, remote: bool) -> None:
    """
    Build the map by adding one sensor at a time.

    Start with nothing connected, then plug sensors in cumulatively.  Each step
    detects the single newly-appeared port, so the sensor in your hand is
    necessarily the one being recorded.  The procedure ends with every sensor
    connected and the map consistent with the cabling.

    Parameters
    ----------
    prefix : str
        Label prefix, e.g. ``'HUM-'``.
    start : int
        First unit number to assign.
    count : int
        How many sensors to map.
    settle : float
        Enumeration settle time per step.
    path : Path
        Map file to write.
    remote : bool
        Through the network server (True) or local USB.  Plugging sensors
        in and out works either way: the server reports attach and detach.
    """
    first = make_label(prefix, start)
    last = make_label(prefix, start + count - 1)
    print(f"\nGuided mapping: {count} sensor(s), {first} through {last}")
    print("\nUNPLUG ALL SENSORS from the hub before continuing.")
    print("Then add them ONE AT A TIME, leaving each one connected.\n")

    try:
        input("  Press Enter once every sensor is unplugged... ")
    except EOFError:
        print("\n✗ Guided mode needs an interactive terminal (stdin).")
        print("  Run this script directly in your own shell.")
        return

    seen = {e['hub_port'] for e in humidity_units(settle, remote)}
    if seen:
        print(f"  ** {len(seen)} unit(s) still attached on port(s) "
              f"{', '.join(map(str, sorted(seen)))}.")
        print("     Those will be treated as already-present and skipped.")

    mapping = load_map(path)
    assigned: list[tuple[str, int]] = []
    hub_serial = 0

    for i in range(count):
        label = make_label(prefix, start + i)
        while True:
            try:
                input(f"  [{i + 1}/{count}] Plug in the sensor to be called "
                      f"{label} (leave the others in), then press Enter... ")
            except EOFError:
                print("\n✗ Interrupted; map not written.")
                return

            units = humidity_units(settle, remote)
            current = {e['hub_port'] for e in units}
            new_ports = current - seen

            if not new_ports:
                print("      No new sensor detected. Check the cable, "
                      "try again.")
                continue
            if len(new_ports) > 1:
                print(f"      {len(new_ports)} new sensors appeared (ports "
                      f"{', '.join(map(str, sorted(new_ports)))}).")
                print("      Add only one at a time — unplug the extras.")
                continue

            port = new_ports.pop()
            hub_serial = next(e['serial'] for e in units
                              if e['hub_port'] == port)
            mapping[port] = label
            assigned.append((label, port))
            seen = current
            print(f"      ✓ {label} -> port {port}")
            print(f"      >>> Mark this sensor physically: {label}")
            break

    print(f"\n{'':-^40}")
    print(f"{'unit':<14}{'port':>10}")
    print(f"{'':-^40}")
    for label, port in assigned:
        print(f"{label:<14}{port:>10}")
    print(f"{'':-^40}")

    save_map(mapping, hub_serial, path)
    print("Every sensor should now be connected and physically marked.")
    print("Re-run this after ANY re-cabling, or the map goes stale.\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true',
                    help='show attached units and their mapped labels')
    ap.add_argument('--guided', action='store_true',
                    help='build the map one sensor at a time (interactive)')
    ap.add_argument('--count', type=int, default=6, metavar='N',
                    help='sensors to map in --guided mode (default 6)')
    ap.add_argument('--start', type=int, default=1, metavar='N',
                    help='first unit number to assign (default 1)')
    ap.add_argument('--set', nargs=2, metavar=('PORT', 'LABEL'),
                    help='manually map PORT to LABEL')
    ap.add_argument('--prefix', default='HUM-',
                    help='label prefix (default "HUM-")')
    ap.add_argument('--try-flash', type=int, metavar='PORT',
                    help='diagnostic: attempt a flash label write on PORT')
    ap.add_argument('--map', type=Path, default=_DEFAULT_MAP,
                    help=f'map file (default {_DEFAULT_MAP.name})')
    ap.add_argument('--settle', type=float, default=2.0, metavar='SECONDS',
                    help='enumeration settle time (default 2)')
    add_connection_args(ap)
    args = ap.parse_args()
    remote = connect(args)
    hint = no_channels_hint(remote, args.server)

    if args.try_flash is not None:
        units = humidity_units(args.settle, remote)
        match = [e for e in units if e['hub_port'] == args.try_flash]
        if not match:
            print(f"No humidity unit on port {args.try_flash}.")
            return
        try_flash_label(match[0]['serial'], args.try_flash,
                        make_label(args.prefix, args.start), remote)
        return

    if args.guided:
        guided(args.prefix, args.start, args.count, args.settle, args.map, remote)
        return

    if args.set:
        port, label = int(args.set[0]), args.set[1]
        units = humidity_units(args.settle, remote)
        mapping = load_map(args.map)
        mapping[port] = label
        if units:
            serial = units[0]['serial']
        else:
            # Nothing visible (e.g. server down): keep the recorded hub.
            doc = (yaml.safe_load(args.map.read_text(encoding='utf-8'))
                   if args.map.exists() else None) or {}
            serial = int(doc.get('hub_serial') or 0)
        save_map(mapping, serial, args.map)
        list_units(args.settle, args.map, remote, hint)
        return

    list_units(args.settle, args.map, remote, hint)


if __name__ == '__main__':
    main()
