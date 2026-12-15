# Air humidity monitoring (Phidget HUM1001)

Maintainer guide for the optional air-sensor system of AutomateFTIR: what the
parts are, how to set it up on a new machine, how to check it, how to turn it
off, and what to do when something goes wrong.  Written for someone who has
never seen the system.

Companion guides: [`spectrometer_omnic.md`](spectrometer_omnic.md) (the FTIR,
through OMNIC) and [`multimeter_keithley.md`](multimeter_keithley.md)
(temperatures and blackbody).

Everything here is **optional**.  Without a `phidgets` section in
`instrument_config.yaml` AutomateFTIR behaves exactly as it did before air
monitoring existed, and its output files are byte-identical.

---

## 1. What it does

Six Phidget HUM1001 sensors measure relative humidity (RH) and air
temperature in the purged volumes of the FTIR and in the room.  The readings
are used in three places:

| Where | What |
|---|---|
| AutomateFTIR **Air monitor** tab | Live RH / air temperature per location, refreshed every second |
| AutomateFTIR **Wait for dry** | Optional wait before a collection until every sensor on that mode's beam path has read 0.00 %RH for a hold time |
| Session files | Per-collection mean / std / min / max per location in `measurement-info`; snapshots in the session live log |
| Long-term log | A background logger writes one row per minute, all day, every day, whether or not AutomateFTIR is open |

All values are **raw and uncorrected** (no calibration is applied).  Every
unit clips at exactly 0.000 %RH once the air is dry, so 0.00 means "at or
below this unit's dry-end limit", not "no water" (section 9).

---

## 2. How the parts fit together

```
 6 x HUM1001 ──── HUB0002 VINT hub ──USB── PC
                                            │
                          Phidget22 Network Server   (Windows service, owns the hub,
                          127.0.0.1:5661 only)        shares it with every client)
                             │          │         │
            long-term logger │          │         │ tools/phidgets/*.py
       (scheduled task, SYSTEM)   AutomateFTIR GUI   (maintenance scripts)
                 │                      │
   C:\ProgramData\speclab\humidity\   session folders
     phidget_longterm_YYYYMMDD.csv    (measurement-info, live log)
```

Why a server: a USB hub can be opened by only one program at a time.  The
logger runs as SYSTEM and would lock the sensors so the GUI could not read
them (seen 8 Oct 2026).  The Phidget22 Network Server owns the hub and serves
the sensors over a loopback TCP port to any number of clients.  **Every
consumer opens its channels remote, through the server**; a direct (local)
USB open is refused with "device in use" while the server is serving.

Rules the code relies on (do not break them when changing anything):

1. **Remote only.**  The logger, the GUI and the maintenance scripts all go
   through the server.  Mixing local and remote opens is first-come-wins.
2. **One sampling interval for everyone.**  `DataInterval` is a property of
   the *device*, shared by all clients of the server; the last writer wins
   and the value persists after that client closes.  It is set from
   `phidgets.data_interval_ms` (250 ms) by the driver on every attach;
   nothing else may set it.  The maintenance scripts refuse to, unless run
   with `--local` while the server is stopped.
3. **Library callbacks never log.**  The Phidget library calls back on its own
   thread; logging from there deadlocked the GUI (13 Oct 2026).  The driver
   queues events and the GUI / logger write them from their own thread.

---

## 3. Where everything lives

| Item | Location |
|---|---|
| Driver | `automation/phidgets.py` (`PhidgetController`, `AirReading`) |
| Long-term logger | `automation/phidget_logger.py` |
| Session-file columns, header upgrade | `automation/air_records.py` |
| Config validation, wait-for-dry defaults | `automation/settings.py` |
| Location names, humidity formulas | `utils.py` (`AIR_ROLES`, `dewpoint_c`, `absolute_humidity_gm3`, ...) |
| Configuration | `instrument_config.yaml`, section `phidgets` (untracked; template in `instrument_config.example.yaml`) |
| Maintenance scripts | `tools/phidgets/` (section 10) |
| Port -> unit map | `tools/phidgets/phidget_map.yaml` |
| Server config template | `tools/phidgets/setup/phidget22networkserver.pc` |
| Logger task template | `tools/phidgets/setup/SpeclabAirLogger.xml` |
| Server program | `C:\Program Files\Phidgets\Phidget22\NetworkServer.exe` (installed with Phidget22) |
| Server config (live) | `C:\ProgramData\Phidgets\phidget22networkserver.pc` |
| Server log | `C:\ProgramData\Phidgets\logs\Phidget22NetworkServer_networkserver.log` |
| Long-term data and logger log | `phidgets.longterm.directory`, normally `C:\ProgramData\speclab\humidity\` (`phidget_longterm_*.csv`, `phidget_logger.log`) |

---

## 4. Hardware and sensor identity

| Item | Value |
|---|---|
| Hub | Phidget HUB0002, 6-port USB VINT hub |
| Sensors | 6 x Phidget HUM1001 humidity/temperature, one per hub port (0-5) |
| Driver | Phidget22 (Phidget Control Panel installer), `phidget22.dll` |
| Python | `pip install phidget22` (or `pip install -e ".[phidgets]"`); imported as `Phidget22` |
| Tested with | Phidget22 1.26 |

**A HUM1001 has no identity the software can read.**  Its serial number is
the hub's (the same for all six), and writing a label to it fails on this
hardware and on Windows (`EPHIDGET_UNEXPECTED`, code 20).  Identity is
therefore kept in three layers:

| Layer | Identifies | Kept in | Changes when |
|---|---|---|---|
| Physical mark on the sensor (`HUM-01` ... `HUM-99`) | which sensor | tape / label on the hardware | never |
| Port -> unit | which port holds which sensor | `tools/phidgets/phidget_map.yaml` | a cable moves |
| Location (role) -> port and unit | where it is | `instrument_config.yaml` -> `phidgets.sensors` | a sensor is moved |

The middle layer cannot be verified by software.  **After any re-cabling,
re-run `phidget_label.py --guided`** (section 7); a stale map silently
mislabels every measurement that follows.  Calibration, when it exists, will
follow the *unit*, not the location.

Locations are fixed in code (`utils.AIR_ROLES`), in file column order:

| Role | Location | Unit (Oct 2026) | Port |
|---|---|---|---|
| `room` | lab air | HUM-06 | 5 |
| `enclosure` | large purged enclosure | HUM-03 | 2 |
| `chamber` | environmental can (emission) | HUM-01 | 0 |
| `mirror` | mirror assembly | HUM-02 | 1 |
| `spectrometer` | interferometer | HUM-05 | 4 |
| `sample_compartment` | sample compartment | HUM-04 | 3 |

---

## 5. Setting it up on a new machine

Admin steps need an administrator account (services, scheduled tasks).
Work through them in order; each ends with a check.

### 5.1 Phidget22 software

1. Install the Phidget22 drivers with the Phidget Control Panel installer
   from phidgets.com.  This also installs the Network Server program and
   registers the Windows service **Phidget22 Network Server**.
2. In the speclab environment: `pip install -e ".[phidgets]"` (adds the
   `phidget22` Python package).
3. Plug in the hub by USB, sensors on ports 0-5.

Check: with the server service **stopped** (`services.msc`), run
`python tools/phidgets/phidget_discover.py --local` - all six HUM1001 appear,
each as a HumiditySensor and a TemperatureSensor.

### 5.2 Label the sensors

Mark each sensor physically (`HUM-01` ...), then build the port map, one
sensor at a time (section 7):

```
python tools/phidgets/phidget_label.py --guided --local      # server stopped
python tools/phidgets/phidget_label.py --guided              # server running
```

Check: `python tools/phidgets/phidget_label.py --list` ends with
"Map matches what is attached (6 units)".

### 5.3 Network server (admin)

1. Stop the service **Phidget22 Network Server** (`services.msc`, or an
   elevated prompt: `sc stop Phidget22NetworkServer`).
2. Back up `C:\ProgramData\Phidgets\phidget22networkserver.pc` (e.g. to
   `.bak`) and replace it with `tools/phidgets/setup/phidget22networkserver.pc`.
   Compared with the installer's default it changes three things:

   | Setting | Default | speclab |
   |---|---|---|
   | `network.ipv4.address` | all interfaces | `'127.0.0.1'` (this PC only) |
   | `network.publish.enabled` (mDNS announcement) | true | false |
   | `www.enabled` (web interface, port 8989) | true | false |

   The server has no password; restricting it to loopback is what keeps
   other machines out.  Port 5661 is the default.
3. Service properties: Startup type **Automatic**, Log On as **Local System
   account**.  Start the service.

Check, in any prompt: `netstat -ano | findstr 5661` shows
`127.0.0.1:5661 ... LISTENING` (and nothing on `0.0.0.0:5661`).  Then
`python tools/phidgets/phidget_discover.py` (remote, the default) lists the
six sensors.

### 5.4 Configuration

Copy the `phidgets` section from `instrument_config.example.yaml` into
`instrument_config.yaml` and fill in, per installation:

- `hubs.<name>.serial` - the serial printed on the hub (also shown by
  `phidget_discover.py`);
- `sensors.<role>` - `hub`, `port` and `unit` for each installed sensor,
  from the physical marks and `phidget_map.yaml`;
- `longterm.directory` - local folder for the long-term files.  Use a local
  folder, **not** a synced one (Nextcloud / OneDrive): a file written every
  minute invites sync conflicts.

Leave `data_interval_ms: 250` and `server` as they are unless you changed the
server.  `purge_gate` is optional (section 6.2).  AutomateFTIR validates the
section at startup and names the offending key if anything is wrong - even
when `enabled: false`.

Check: start AutomateFTIR; the bottom-right panel has an **Air monitor** tab
showing "6/6 air sensors live".

### 5.5 Long-term logger task (admin)

1. Edit a copy of `tools/phidgets/setup/SpeclabAirLogger.xml`: replace
   `PYTHONW_EXE` with the full path of `pythonw.exe` of the Python that has
   speclab installed, and `START_IN` with the folder that **contains** the
   speclab checkout (e.g. `C:\Users\<user>\Documents` for
   `C:\Users\<user>\Documents\speclab`).
2. Task Scheduler -> Import Task... -> the edited file.  It runs as SYSTEM
   at startup (+1 min), without time limit, restarting every 5 min on
   failure.
3. Run the task once (right-click -> Run) instead of rebooting.

Check: within two minutes `phidget_longterm_<today>.csv` appears in the
long-term directory and gains a row per minute with `n_<role>` = 60; the GUI's
"Long-term log" line is green.  `phidget_logger.log` beside it records
starts, stops and sensor detach / re-attach.

The logger can also be run by hand for a test (writes to a scratch folder):
`python -m speclab.automation.phidget_logger --directory <tmp> --interval 10 --duration 120`.

---

## 6. Day to day

### 6.1 Checks

- **AutomateFTIR, Air monitor tab**: "Sensors: 6/6 air sensors live" and the
  **Long-term log** line - green "last write N s ago" while the logger runs,
  red when its newest file is older than 2.5 intervals.  Red means the logger
  (or the server) has stopped: section 8.
- **Long-term files**: one per day, `iso_time` = start of the minute (local
  time with UTC offset), per role mean / min / max of RH and air temperature
  and `n` (valid 1-s samples, normally 60).  Read with
  `pandas.read_csv(path, comment='#')`.  A missing minute = logger not
  running; `n = 0` = running, sensor silent.  A file `..._b.csv` on the same
  day = the sensor mapping changed that day (new header).

### 6.2 Wait for dry

Toolbar, per mode: **Purge delay** (a minimum countdown) and **Wait for dry**
(with sensors).  Wait for dry holds the collection until every gating sensor
of the mode has read 0.00 %RH continuously for `purge_gate.hold_s` (15 s);
any reading above 0.00 restarts that sensor's hold.  Defaults
(`automation/settings.py`, `PURGE_GATE_DEFAULTS`), overridable in
`phidgets.purge_gate`:

| Mode | Gating sensors | Shown for information |
|---|---|---|
| Transmission | sample_compartment, spectrometer | - |
| Reflectance | spectrometer (the UpIR / DiffusIR accessories keep the lid ajar and purge themselves) | sample_compartment |
| Emission | chamber, mirror, spectrometer, sample_compartment | enclosure |

If a gating sensor is unavailable the wait falls back to the timer alone;
**Proceed Now** always proceeds.  Each wait is logged with how it ended and
the readings at that moment.

---

## 7. Changing sensors

**Swapping or moving a sensor, or moving a cable:**

1. Physically mark any new sensor with the next free number (`HUM-07` ...).
2. `python tools/phidgets/phidget_label.py --guided` (unplug all, add one at
   a time; the server can stay running), or `--set PORT LABEL` for a single
   change.  The map keeps its `roles:` section; it warns if a role now names
   a unit that is no longer plugged in.
3. Update `phidgets.sensors` in `instrument_config.yaml` (`port`, `unit`).
4. Restart AutomateFTIR; the logger picks up the change at its next start
   (Task Scheduler: End, then Run).  The changed mapping starts a new
   `_b` long-term file for the day, so two mappings never share a header.
5. Confirm with a warm finger or a breath on each moved sensor: its reading
   in the Air monitor tab must react.

---

## 8. Turning things off, and troubleshooting

| You want | Do |
|---|---|
| Stop long-term logging, keep sensors in the GUI | Disable the `\SpeclabAirLogger` task (admin).  The GUI's Long-term log line then stays red. |
| Turn every humidity feature off | `phidgets: enabled: false` in `instrument_config.yaml`.  The logger exits at its next start; the GUI's Air monitor tab reads "Disabled in instrument_config.yaml" and Wait for dry is not offered.  Deleting the whole section instead restores the stand-alone Multimeter panel and the original file formats. |
| Stop the server | `sc stop Phidget22NetworkServer` (admin).  The GUI and logger then see no sensors (no crash): the GUI shows them unavailable and Wait for dry falls back to the timer; the logger writes `n = 0` rows and retries every minute.  Both recover by themselves when the server is started again. |

speclab never starts, stops or configures the server; that is a Windows
service and needs an administrator.

| Symptom | Likely cause | Fix |
|---|---|---|
| "device is in use" | A local (direct USB) open while the server serves | Run the script without `--local`; never open sensors directly in the Phidget Control Panel while the server runs |
| GUI: sensors unavailable, logger `n = 0` for every role | Server stopped, or hub unplugged | `services.msc` -> start Phidget22 Network Server; check the USB cable; `phidget_discover.py` |
| One role "—" / `n = 0` | That sensor's cable | Re-seat it; it re-attaches by itself |
| Long-term log line red | Logger task not running | Task Scheduler: task status, Last Run Result; `phidget_logger.log`; run the task |
| No long-term file at all after setup | Wrong `START_IN` / `PYTHONW_EXE` in the task, or `phidgets` disabled | Check the task's action; run the logger by hand with `python -m ...` to see the error |
| AutomateFTIR refuses to start, names a `phidgets.*` key | Config error | Fix the named key (section 5.4) |
| A script refuses `--interval` | Rule 2, section 2 | Change `phidgets.data_interval_ms` instead |
| Readings all shifted / wrong location | Stale port map after re-cabling | Section 7 |

---

## 9. Measurement notes (calibration campaign, Sept-Oct 2026)

- Bench co-location (all units side by side, ~59 %RH, 15 Sept): short-term
  noise 0.04-0.08 %RH; unit-to-unit offsets within 0.44 %RH (spec +/- 2 %RH)
  and 0.29 C (spec +/- 1 C), stable over the run.  These are wet-end
  numbers; dry-end offsets cannot be measured because every unit clips.
- **Dry-end clip.**  Every unit reports exactly 0.000 %RH once dry (the
  driver will not report negative RH).  Each unit stops resolving at its own
  "blind zone" above zero, so 0.00 means "drier than this":

  | Unit | Blind zone (%RH, +/- ~0.2) |
  |---|---|
  | HUM-02 | ~0.1 (best) |
  | HUM-05 | ~0.2 |
  | HUM-01 | ~0.2-0.4 (least certain) |
  | HUM-03, HUM-04 | ~0.3 |
  | HUM-06 | ~0.6 (worst at the dry end) |

  Measured at ~21 C; the spectrometer runs warmer when on.
- Dewpoint is undefined at 0 %RH (`utils.dewpoint_c` returns NaN there);
  absolute humidity is defined but adds no sensitivity at the dry end.
- Door events of 1-4 %RH are well above the blind zones and are visible in
  the long-term `max` columns.

The raw campaign data (baseline CSVs, notes and plots) are not in the
repository.  They are on the lab Nextcloud under
`FTIR Data/jfsmekens/PhidgetDataOnboarding/` (layout described in its
`README.txt`).

---

## 10. Maintenance scripts (`tools/phidgets/`)

Stand-alone; not imported by speclab.  Run from any folder; they read
through the network server unless `--local` is given (server stopped).
Output CSVs go to the current directory unless `--out` is given.

| Script | Purpose |
|---|---|
| `phidget_discover.py` | List the sensors the hub reports; `--stream 30 --with-temp` prints live readings |
| `phidget_label.py` | Maintain the port -> unit map: `--list`, `--guided`, `--set PORT LABEL`, `--try-flash PORT` (re-checks whether label writes work after a driver update) |
| `phidget_baseline.py` | Log every sensor to a CSV for a run (co-location, purge-down): `--duration 3600 --label "..."` |
| `phidget_analyze.py` | From a baseline CSV: noise, unit offsets, their stability, drift (`--plot`) |
| `phidget_decay.py` | Fit purge-down curves: each unit's floor and time constant, with reliability checks (`--plot`) |
