# Temperature and blackbody readings (Keithley 2701)

Maintainer guide for how AutomateFTIR talks to the Keithley 2701 multimeter:
what it measures, how speclab reads it, where the numbers end up, how to set
it up on a new machine, and what to do when it fails.  Written for someone
who has never seen the system.

Companion guides: [`spectrometer_omnic.md`](spectrometer_omnic.md) (the FTIR,
through OMNIC) and [`air_monitoring.md`](air_monitoring.md) (optional
humidity sensors).

---

## 1. What it does

The Keithley 2701 is a multimeter with a relay multiplexer card.  Each
channel of the card is wired to one probe; to read a channel, the instrument
closes that channel's relay and measures through it.  speclab uses seven
channels, **in Emission mode only**:

| Channel | Label (`utils.CHANNEL_LABELS`) | Measures | Unit | Used for |
|---|---|---|---|---|
| 101 | BB resistance low | Pt1000 PRT, 4-wire resistance | Ω | Blackbody temperature, with 102 |
| 102 | BB resistance high | Pt1000 PRT, 4-wire resistance | Ω | Blackbody temperature, with 101 |
| 103 | Mirror | type K thermocouple | °C | Housekeeping |
| 104 | Chamber exterior | type K thermocouple | °C | Housekeeping |
| 105 | Chamber interior | type K thermocouple | °C | **Downwelling radiance** in `emcal` |
| 106 | Chamber door | type K thermocouple | °C | Housekeeping |
| 107 | Detector | type K thermocouple | °C | Housekeeping |

Channels 101 and 102 are two Pt1000 platinum resistance thermometers
(PRTs: R₀ = 1000 Ω at 0 °C, about 1080 Ω at room temperature) at two
positions on the **same** blackbody; "low" and "high" name the positions.
`utils.r2t_nau` converts each resistance to temperature (Callendar-Van Dusen,
IEC 60751 coefficients) and averages the two; the result is in kelvin.
The calibration (`functions.emcal`) depends on two readings: the
blackbody temperature from the 101/102 pair (BB collections), and channel 105
(every sample).  The others are recorded for diagnosis.

Transmission and Reflectance do not use the multimeter at all.

---

## 2. How the parts fit together

```
 probes ── multiplexer card ── Keithley 2701 ──Ethernet (TCP/IP, raw socket)── PC
                                                                              │
                                              pyvisa  →  automation/multimeter.py
                                                         MultimeterController
                                                                              │
                                     AutomateFTIR: Multimeter panel, Collect BB dialog,
                                     per-collection statistics → session files
```

speclab sends SCPI text commands over a TCP socket opened by `pyvisa`.  No
vendor software (KickStart, ExceLINX) is involved or needed.

**One channel read** (`MultimeterController.read_channel`):

```
:ROUTe:CLOSe (@<channel>)          close that channel's relay
:SENSe:FUNCtion 'FRES'             4-wire resistance (101, 102)
            or 'Temperature'       temperature (103-107)
:SENSe:DATA:FRESh?                 wait for a new reading and return it
```

The reply's first field is parsed after removing the unit suffix the
instrument appends (5 characters for 4-wire ohms, 2 for temperature; found
empirically in the original lab script).  A "sweep" is all seven
channels read one after another.

**On disconnect** speclab sends `:SYSTem:LOCal`.  Any SCPI command puts the
instrument in REMOTE, which locks its front panel; without this the operator
would have to press LOCAL on the instrument after closing the GUI.

Rules the code relies on (do not break them when changing anything):

1. **The channel map is a data contract, not configuration.**  The numbers
   101-107 are the `channel_101` ... `channel_107` columns of every
   measurement-info file, read back by `utils`, `functions`, `plot` and
   `EmissionLWIR`; the pipeline binds roles to numbers (105 = downwelling,
   101/102 = blackbody PRTs).  Re-wiring a probe to another channel silently
   invalidates every dataset that follows.  The map lives in
   `automation/multimeter.py` (`CHANNEL_MODES`) and `utils.py`
   (`CHANNEL_LABELS`).
2. **Relays wear out; reads are budgeted.**  Every sweep closes seven relays.
   The idle poll was raised from 60 to 300 s (v0.10.2) for that reason
   (~7600 → ~2400 closures on a 30-collection day).  Do not shorten
   `poll_interval_s` to get a livelier display.
3. **One command stream at a time.**  The live poll, collection sampling and
   the Collect BB read run on different threads; a re-entrant lock in
   `MultimeterController` keeps their commands from interleaving, and
   `disconnect` waits for an in-flight read so `:SYSTem:LOCal` is never
   followed by a command that re-locks the panel.

---

## 3. When readings are taken

| Situation | Reading | Interval (config key) |
|---|---|---|
| Idle, Emission mode, Live | Background sweep for the Multimeter panel | 300 s (`multimeter.poll_interval_s`) |
| Connect | One sweep at once, so the panel is not blank | - |
| **Refresh** button | One sweep | on demand |
| **Collect BB** | One sweep before the dialog opens, so the Warm / Hot pre-selection uses a current temperature | on demand |
| During an Emission collection | One sweep before `CollectSample`, then every 30 s, then one after the scan ends | 30 s (`multimeter.measurement_interval_s`) |
| Transmission / Reflectance | None | - |

The background poll pauses during a collection (the collection sampler takes
over) and resumes afterwards.  Automatic sweeps are never closer together than
`poll_interval_s`, however often the poll is restarted (mode change,
Live / Sample switch, session load).

**Collect BB dialog.**  From the blackbody temperature it pre-selects
**BB Warm** (≥ `blackbody.warm_min_c`, 40 °C) or **BB Hot**
(≥ `blackbody.hot_min_c`, 90 °C); below 40 °C nothing is pre-selected.  The
operator can always override.

---

## 4. Where the numbers go

**`<session>-measurement-info.csv`**, one row per spectrum:

- `channel_1NN` = mean of the samples taken during that collection, plus
  `channel_1NN_std` (sample std, ddof = 1), `_min`, `_max`, and
  `n_multi_samples`.  Four decimals.
- 101 / 102 are filled **only for blackbody collections**; blank for samples.
- All channel cells are blank for Transmission / Reflectance rows.
- A channel that failed every read in a collection is blank; a transient
  failure (NaN) is excluded from the statistics and logged.

**`<session>-live-log.csv`**: every individual sweep (time, sample name,
is_bb, one column per channel), idle polls included.

**`AutomateFTIR.log`**: connects, disconnects, read failures.

---

## 5. Setting it up on a new machine

### 5.1 Instrument and network

1. Install the multiplexer card and wire the probes **to the channels in the
   table of section 1**.  This wiring is the data contract (rule 1).
2. On the instrument's front panel, give it a fixed IP address on the lab
   network (or have IT reserve one) and note it.
3. Temperature channels 103-107: speclab only selects the `Temperature`
   function; the **sensor type** and the **reference (cold) junction**
   setting are stored in the instrument, not in speclab.  Set them on the
   front panel to match the probes: **thermocouple, type K** (checked
   Dec 2026).  The reference-junction setting has not been recorded yet;
   note it here when it is next checked.  A replacement or new instrument
   comes up with its own defaults, so this step must be redone.
4. Leave the reading format at the instrument's default.  The parser assumes
   the default unit suffix (section 2); a changed `FORMat:ELEMents` setting
   would break it.

### 5.2 PC software

1. In the speclab environment: `pip install -e ".[windows]"` (adds `pyvisa`,
   its pure-Python backend `pyvisa-py`, and `pywin32`).
2. A VISA backend.  The lab PC uses the pure-Python backend `pyvisa-py`,
   installed by step 1 (tested with PyVISA 1.15 / PyVISA-py 0.8).  With no
   vendor VISA (NI-VISA, Keysight IO Libraries) installed, pyvisa picks it
   automatically, so no code change is needed.  If a vendor VISA is installed
   later, pyvisa will use that instead; both work for a TCP socket.

Check, in Python:

```python
import pyvisa
rm = pyvisa.ResourceManager()
r = rm.open_resource('TCPIP::<address>::1394::SOCKET')
r.read_termination = '\n'
print(r.query('*IDN?'))      # KEITHLEY INSTRUMENTS INC.,MODEL 2701,...
r.write(':SYSTem:LOCal'); r.close()
```

Port 1394 is the 2701's raw-socket port.

### 5.3 Configuration

In `instrument_config.yaml` (created from `instrument_config.example.yaml` on
first launch), section `multimeter`:

| Key | Meaning |
|---|---|
| `address` | VISA resource string, `TCPIP::<ip>::1394::SOCKET` |
| `poll_interval_s` | Idle poll, 300 s; a relay-wear budget (rule 2) |
| `measurement_interval_s` | Sampling during a collection, 30 s |

and `blackbody.warm_min_c` / `hot_min_c` for the Collect BB pre-selection.

The address can also be set from **Settings → Instrument configuration**.
Its **Test** button opens the address and sends `*IDN?`, so it tells "the
Keithley answered" apart from "something answered".  **Save** reconnects
without restarting the GUI.  Interval changes need a restart.

Check: start AutomateFTIR in Emission mode; the multimeter light turns green
and the panel fills within a few seconds.  Then close the GUI and confirm the
instrument's front panel responds without pressing LOCAL (REMOTE indicator
off).

---

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Light red at startup, "Multimeter connection failed" | Instrument off, wrong address, network | Check power and cable; **Settings → Test**; ping the address |
| "Multimeter connection lost — click Connect" | Socket dropped (instrument power-cycled, network blip) | Click **Connect**.  speclab does not reconnect by itself |
| "MM read warning — no data on channel(s) [...]" | One transient failed read | Logged and excluded; investigate if it repeats (loose probe, open thermocouple) |
| Warning when starting an Emission collection | Multimeter not connected | Connect first; collecting anyway gives a spectrum with no temperatures in measurement-info |
| Front panel locked (REMOTE) after the GUI closed | GUI crashed before `:SYSTem:LOCal` | Press LOCAL on the instrument |
| Values parse wrongly / off by a factor | Reading format changed on the instrument | Restore the default format (section 5.1) |
| A temperature channel reads absurdly | Channel not set to type K thermocouple (e.g. after a reset or a replaced instrument), or an open probe | Check the channel setup on the front panel |
| Blackbody temperature implausible | 101 / 102 wiring or PRT | Read the two resistances on the panel: about 1080 Ω at room temperature, close to each other; ~108 Ω would mean a Pt100 was fitted, which `r2t_nau` does not handle |

---

## 7. Where everything lives

| Item | Location |
|---|---|
| Driver | `automation/multimeter.py` (`MultimeterController`, `CHANNEL_MODES`) |
| Channel labels, PRT conversion | `utils.py` (`CHANNEL_LABELS`, `r2t_nau`) |
| Polling, Collect BB, collection sampling, file writing | `AutomateFTIR.pyw` |
| Configuration | `instrument_config.yaml`, sections `multimeter`, `blackbody` |
| Consumers of the channel columns | `functions.emcal`, `utils.readEmissionCSVnotes`, `plot`, `EmissionLWIR` |
