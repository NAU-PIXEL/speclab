# Spectrometer control (Thermo Nicolet FTIR through OMNIC)

Maintainer guide for how AutomateFTIR drives the FTIR: speclab never talks to
the spectrometer hardware itself; it remote-controls the vendor program,
OMNIC, which does.  This page covers how that link works, what one
collection looks like from start to finish, how to set it up on a new
machine, and what to do when it fails.

Companion guides: [`multimeter_keithley.md`](multimeter_keithley.md)
(temperatures and blackbody, Emission) and
[`air_monitoring.md`](air_monitoring.md) (optional humidity sensors).

---

## 1. What it does

For every spectrum AutomateFTIR asks OMNIC to:

1. load the experiment parameter file (`.exp`) chosen for the mode,
2. collect a spectrum under the operator's name,
3. export it as a CSV into the session folder.

AutomateFTIR then reads the CSV back, plots it, and writes the
measurement-info row.  Everything about *how* the spectrum is measured
(resolution, number of scans, gain, aperture, detector, beamsplitter,
background handling) is set in the `.exp` file inside OMNIC, not in speclab.

---

## 2. How the parts fit together

```
 Nicolet FTIR bench ──vendor link ────────── OMNIC (omnic32.exe)
                                                   ▲  │
                                  DDE (Windows inter-process messages)
                                                   │  ▼
                       automation/spectrometer.py  SpectrometerController
                                                   │
                                  AutomateFTIR ── <session>/<name>.CSV
```

**DDE** (Dynamic Data Exchange) is an old Windows mechanism for one program to
send commands to another running program.  OMNIC is a DDE *server* under the
service name `OMNIC`, topic `SPECTRA`; speclab opens a *conversation* with it
through `pywin32`'s `dde` module.  Two kinds of message are used:

- **Execute**: a command in square brackets, e.g. `[Export "C:\...\x.CSV"]`.
  OMNIC either accepts it (ACK) or refuses it (NACK), which speclab sees as
  an exception.  OMNIC NACKs while it is busy, so a NACK is often "try again"
  rather than "error".
- **Request**: read a value, e.g. `Collect Status`.

Commands used (`SpectrometerController`):

| Method | DDE message | Purpose |
|---|---|---|
| `load_experiment` | `[LoadParameters "<param_dir>\<file>.exp"]` | Load the mode's experiment |
| `query_exp_params` | Request `Collect Resolution`, `Collect NumScans`, `Collect ApodizationFunction`, `Collect ZeroFill`, `Bench HighCutoff`, `Bench LowCutoff`, `Bench Gain`, `Bench BeamSplitter`, `Bench Velocity` | Record the parameters (`exp_*` columns of measurement-info) |
| `start_collect` | `[CollectSample "<name>" Auto Polling]` | Start a collection; returns at once, no OMNIC prompts or windows |
| `poll_collect_status` | Request `Collect Status` | Progress: field 0 = scans done, field 7 = percent |
| `display` | `[Display]` | Show the new spectrum |
| `export_csv` | `[Export "<folder>\<name>.CSV"]` | Write the spectrum to disk |
| `hide_selected` | `[HideSelectedSpectra]` | Keep OMNIC's window from filling up |
| `bench_align` | `[Invoke StartBenchAlign]` | Bench alignment (toolbar button) |
| `set_option` | `[Set Options <name> <value>]` | Available, currently unused |

Rules the code relies on (do not break them when changing anything):

1. **DDE calls run on the GUI's main thread.**  Win32 DDE needs a message
   loop; the Tk main loop provides it.  Collection progress is therefore
   polled with `after()` callbacks every 2 s, never from a worker thread.
2. **OMNIC must run in the same Windows session as AutomateFTIR**, as the
   same user, on the same PC.  DDE does not cross user sessions; this is why
   OMNIC cannot be driven by a background service the way the humidity
   logger is.
3. **One conversation.**  speclab holds a single DDE conversation.  The
   settings dialog's Test button deliberately does not probe OMNIC, so a
   second conversation can never disturb a running collection.
4. **The `.exp` files decide the measurement.**  They must leave the
   shutters in manual / always-open mode and must not prompt (the
   `Auto Polling` flag suppresses OMNIC's own prompts; a prompt in the
   experiment would stall the collection).  The Transmission / Reflectance
   purge wait is done by AutomateFTIR before `CollectSample`, not by OMNIC.

---

## 3. One collection, step by step

What happens after the operator clicks a Collect button
(`AutomateFTIR._run_collection` and the `_coll_*` steps):

| Step | Where | What |
|---|---|---|
| 0 | GUI | Checks: no collection running, save folder chosen, OMNIC connected; Emission warns if the multimeter is not connected; a duplicate name (in memory or already on disk) asks before overwriting |
| 1 | GUI | Optional wait: purge timer and/or Wait for dry ([`air_monitoring.md`](air_monitoring.md)) |
| 2 | Emission only | Pre-collection multimeter sweep |
| 3 | DDE | `[CollectSample "<name>" Auto Polling]`.  A NACK is retried every 2 s, up to 30 times (`omnic.collect_retry_delay_s`, `collect_max_retries`) |
| 4 | DDE | Request `Collect Status` every 2 s; progress bar and scan count.  Up to 5 consecutive failed polls are tolerated (OMNIC can NACK during its shutter / purge sequence) |
| 5 | DDE | At 100 %: `[Display]` (a NACK is expected and ignored: in T/R OMNIC displays the result itself), then `[Export "<folder>\<name>.CSV"]`.  A failed export aborts the collection |
| 6 | Emission only | Post-collection multimeter sweep |
| 7 | GUI + DDE | Statistics, measurement-info row, `[HideSelectedSpectra]` |
| 8 | GUI | `utils.readOMNIC` reads the CSV back and plots it |

Timestamps in measurement-info: `start_dtime` = `CollectSample` accepted,
`end_dtime` = status reached 100 %, `dtime` = midpoint.

The spectrum file is `<name>.CSV` in the session folder, two columns
(wavenumber, value), exactly as OMNIC exports it.  An existing file of the
same name is overwritten by OMNIC (after the operator confirmed).

---

## 4. Connecting

At startup AutomateFTIR tries a DDE connection.  If OMNIC is already open it
connects at once.  If not, it **launches OMNIC** (`omnic.exe` in the config) and retries
every 5 s for up to 120 s (`omnic.autoconnect_poll_ms`,
`autoconnect_timeout_s`) while OMNIC loads and initialises the bench.  After
connecting it loads the selected `.exp` file and records its parameters.

The **Connect** button retries by hand (and cancels a running auto-connect).
Switching mode loads that mode's default `.exp`; choosing another file in the
drop-down loads it at once; **Load** reloads the current one; **Show Params**
shows the parameters that will be recorded.

**Bench alignment** (button): sends the alignment command, which OMNIC NACKs
and which leaves the conversation unusable.  AutomateFTIR therefore asks the
operator to wait for OMNIC's alignment dialog to finish, then drops the
conversation and reconnects with the startup loop.

Closing AutomateFTIR drops the conversation but leaves OMNIC open.

---

## 5. Setting it up on a new machine

1. Install OMNIC and its bench drivers from Thermo; confirm in OMNIC alone
   that the bench is detected and a spectrum can be collected by hand.
2. In the speclab environment: `pip install -e ".[windows]"` (`pywin32`
   provides `win32ui` and `dde`; `pyvisa` / `pyvisa-py` are for the multimeter).
3. **Experiment files.**  For each mode, create and save an `.exp` in OMNIC's
   parameter folder (rule 4: shutters manual / always open, no prompts).
   File names must contain a keyword of their mode, which is how the
   drop-down is filtered:

   | Mode | Keywords (case-insensitive) | Default file |
   |---|---|---|
   | Emission | `emission` | `Emission_MIR - Heated Sample.exp` |
   | Transmission | `transmiss` | `Transmission MIR.exp` |
   | Reflectance | `diffusir`, `reflect`, `upir` | `DiffusIR_MIR.exp` |

4. `instrument_config.yaml`, section `omnic`:

   | Key | Meaning |
   |---|---|
   | `param_dir` | OMNIC's parameter folder (default `C:\my documents\omnic\Param`) |
   | `exe` | `omnic32.exe`, used to launch OMNIC (default `C:\Program Files (x86)\omnic\omnic32.exe`) |
   | `autoconnect_poll_ms`, `autoconnect_timeout_s` | Launch-and-wait loop |
   | `collect_max_retries`, `collect_retry_delay_s` | `CollectSample` retries |
   | `experiments.<Mode>.file` / `.keywords` | Default file and drop-down filter per mode |

   Write Windows paths unquoted or single-quoted.  **Settings → Instrument
   configuration** edits `param_dir` and `exe`; its **Test** button checks
   that they exist on disk.

Check: close OMNIC, start AutomateFTIR; it launches OMNIC, the spectrometer
light turns green within two minutes, and the status bar says
"Ready — parameters loaded: <file>".  Collect one spectrum into a scratch
folder and confirm `<name>.CSV` appears and plots.

---

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "OMNIC did not respond in 120s" | OMNIC still initialising, or showing a dialog (bench not found, licence) | Look at OMNIC's window, answer it, then **Connect** |
| "Could not launch OMNIC" | Wrong `omnic.exe` path in the config | Settings → Test; fix the path, or start OMNIC by hand and **Connect** |
| "Spectrometer connection failed — is OMNIC open?" | OMNIC not running, or running as another user / elevated | Start OMNIC normally in the same session (rule 2) |
| "Ready — parameter load failed" | `.exp` file missing from `param_dir` | Check the drop-down entry exists in the folder |
| Collection retries many times, then "Collection failed" | OMNIC busy or showing a modal dialog | Look at OMNIC; close the dialog; check the `.exp` has no prompts |
| Collection sits at 0 % | Experiment waiting for something (prompt, background) | As above; abort, fix the `.exp` |
| "[Export] failed" | Session folder unreachable (e.g. sync client), name with characters OMNIC rejects | Check the folder; the spectrum is still in OMNIC and can be exported by hand |
| Connection lost after bench alignment | Expected (section 4) | Wait for the automatic reconnect |
| Spectrum missing from the plot but CSV exists | `readOMNIC` could not parse it | See `AutomateFTIR.log` |

---

## 7. Where everything lives

| Item | Location |
|---|---|
| Driver | `automation/spectrometer.py` (`SpectrometerController`, `OMNIC_SERVER_NAME`, `OMNIC_TOPIC_NAME`) |
| Collection state machine, auto-connect, bench align | `AutomateFTIR.pyw` (`_run_collection`, `_coll_*`, `_auto_connect`, `_on_bench_align`) |
| CSV reader | `utils.readOMNIC` |
| Configuration | `instrument_config.yaml`, section `omnic` |
| Experiment files | OMNIC's parameter folder (`omnic.param_dir`), not in the repository |
