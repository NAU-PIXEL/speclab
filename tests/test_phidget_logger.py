"""
Unit tests for ``speclab.automation.phidget_logger``, the long-term background
air logger: interval statistics, clock-aligned intervals, daily files, restart
de-duplication, and a new ``_b`` file when the sensor mapping changes.

The main loop runs against a fake clock (``time.monotonic`` / ``time.time`` /
``time.sleep``) and a fake controller, so hours of logging take milliseconds.
Behaviour on the real sensors: the logger has run as the SYSTEM task
``\\SpeclabAirLogger`` since October 2026 (C:\\ProgramData\\speclab\\humidity);
restart de-duplication and the mapping-change file were checked by hand then.
"""
import logging
import types
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

import speclab
from speclab.automation import phidget_logger as L
from speclab.automation.phidgets import AirReading

NAN = float('nan')

SECTION = {
    'enabled': True,
    'server': {'address': '127.0.0.1', 'port': 5661},
    'data_interval_ms': 250,
    'stale_after_s': 10,
    'hubs': {'main': {'serial': 781882}},
    'sensors': {
        # Deliberately not in AIR_ROLES order: files use AIR_ROLES order.
        'spectrometer': {'hub': 'main', 'port': 4, 'unit': 'HUM-05'},
        'room': {'hub': 'main', 'port': 5, 'unit': 'HUM-06'},
    },
    'longterm': {'directory': 'unused', 'summary_interval_s': 60},
}
ROLES = ['room', 'spectrometer']
T0 = datetime(2026, 12, 14, 10, 0, 0).astimezone()


def reading(role: str, rh: float, t: float) -> AirReading:
    return AirReading(role, 'U', rh, t, 0.1, True)


def data_rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, comment='#', dtype=str, keep_default_na=False)


def local(ts: float) -> datetime:
    return datetime.fromtimestamp(ts).astimezone()


# =============================================================================
# ================================ columns ====================================
# =============================================================================
def test_columns():
    assert L.columns(['room']) == ['iso_time', 'rh_room', 'rh_room_min', 'rh_room_max',
                                   'airT_room', 'airT_room_min', 'airT_room_max', 'n_room']
    assert len(L.columns(ROLES)) == 1 + 7 * 2


# =============================================================================
# ============================ _IntervalAccumulator ===========================
# =============================================================================
class TestAccumulator:
    def test_row(self):
        acc = L._IntervalAccumulator(ROLES)
        for rh, t in ((1.0, 20.0), (2.0, 21.0), (6.0, 22.0)):
            acc.add({'room': reading('room', rh, t)})
        start = local(1_765_756_800)
        row = acc.row(start)
        assert row[0] == start.isoformat(timespec='seconds')
        assert row[1:8] == ['3.000', '1.00', '6.00', '21.000', '20.00', '22.00', '3']
        assert row[8:] == [''] * 6 + ['0']               # spectrometer: no data

    def test_sample_counts_only_when_both_valid(self):
        acc = L._IntervalAccumulator(['room'])
        acc.add({'room': reading('room', 5.0, NAN)})
        acc.add({'room': reading('room', NAN, 20.0)})
        assert not acc.has_samples()
        acc.add({'room': reading('room', 5.0, 20.0)})
        assert acc.has_samples()
        assert acc.row(T0)[-1] == '1'

    def test_missing_role_and_empty_read(self):
        acc = L._IntervalAccumulator(ROLES)
        acc.add({})
        acc.add({'detector': reading('detector', 1.0, 1.0)})
        assert not acc.has_samples()

    def test_zero_rh_counts(self):
        acc = L._IntervalAccumulator(['spectrometer'])
        acc.add({'spectrometer': reading('spectrometer', 0.0, 22.0)})
        assert acc.row(T0)[1:4] == ['0.000', '0.00', '0.00']


# =============================================================================
# ================================= header ====================================
# =============================================================================
def test_header_mapping_line():
    lines, mapping = L._header(SECTION, ROLES, 60.0)
    assert mapping == '# mapping: room=HUM-06@781882:5; spectrometer=HUM-05@781882:4'
    assert mapping in lines
    assert all(line.startswith('#') for line in lines)
    assert any('summary_interval_s: 60;' in line for line in lines)
    assert any(f'speclab {speclab.__version__}' in line for line in lines)


# =============================================================================
# ================================ _DailyWriter ===============================
# =============================================================================
def writer(tmp_path: Path, section: dict = SECTION) -> L._DailyWriter:
    roles = [r for r in ('room', 'enclosure', 'chamber', 'mirror', 'spectrometer',
                         'sample_compartment') if r in section['sensors']]
    lines, mapping = L._header(section, roles, 60.0)
    return L._DailyWriter(tmp_path, roles, lines, mapping)


def row_at(ts: datetime, n: int = 60) -> list[str]:
    acc = L._IntervalAccumulator(ROLES)
    for _ in range(n):
        acc.add({'room': reading('room', 10.0, 20.0)})
    return acc.row(ts)


def at(minutes: float) -> datetime:
    return datetime.fromtimestamp(T0.timestamp() + 60 * minutes).astimezone()


class TestDailyWriter:
    def test_new_file_layout(self, tmp_path):
        w = writer(tmp_path)
        w.write(T0, row_at(T0))
        path = tmp_path / 'phidget_longterm_20261214.csv'
        assert w.path == path
        text = path.read_text(encoding='utf-8').splitlines()
        header_lines, mapping = L._header(SECTION, ROLES, 60.0)
        assert text[:len(header_lines)] == header_lines
        assert text[len(header_lines)] == ','.join(L.columns(ROLES))
        df = data_rows(path)
        assert list(df.columns) == L.columns(ROLES)
        assert list(df.iso_time) == [T0.isoformat(timespec='seconds')]

    def test_appends(self, tmp_path):
        w = writer(tmp_path)
        for m in range(3):
            w.write(at(m), row_at(at(m)))
        assert len(data_rows(w.path)) == 3

    def test_skips_row_not_after_last(self, tmp_path, caplog):
        caplog.set_level(logging.INFO)
        w = writer(tmp_path)
        w.write(at(1), row_at(at(1)))
        w.write(at(1), row_at(at(1), n=5))               # same interval
        w.write(at(0), row_at(at(0)))                    # clock set back
        df = data_rows(w.path)
        assert list(df.iso_time) == [at(1).isoformat(timespec='seconds')]
        assert df.n_room.tolist() == ['60']
        assert 'Skipping interval' in caplog.text

    def test_restart_dedup_across_instances(self, tmp_path):
        # The process restarts within the interval it last wrote: the new
        # instance reads the file's last timestamp and drops that interval.
        writer(tmp_path).write(at(5), row_at(at(5)))
        w2 = writer(tmp_path)
        w2.write(at(5), row_at(at(5), n=20))
        w2.write(at(6), row_at(at(6)))
        df = data_rows(w2.path)
        assert list(df.iso_time) == [at(5).isoformat(timespec='seconds'),
                                     at(6).isoformat(timespec='seconds')]
        assert df.n_room.tolist() == ['60', '60']
        assert df.iso_time.is_unique

    def test_mapping_change_starts_b_file(self, tmp_path):
        writer(tmp_path).write(at(0), row_at(at(0)))
        moved = yaml.safe_load(yaml.safe_dump(SECTION))
        moved['sensors']['room']['unit'] = 'HUM-07'      # sensor swapped
        w2 = writer(tmp_path, moved)
        w2.write(at(1), row_at(at(1)))
        assert w2.path.name == 'phidget_longterm_20261214_b.csv'
        assert len(data_rows(tmp_path / 'phidget_longterm_20261214.csv')) == 1
        assert '# mapping: room=HUM-07@781882:5' in w2.path.read_text(encoding='utf-8')

    def test_mapping_change_then_back_appends_to_matching_file(self, tmp_path):
        writer(tmp_path).write(at(0), row_at(at(0)))
        moved = yaml.safe_load(yaml.safe_dump(SECTION))
        moved['sensors']['room']['port'] = 3
        writer(tmp_path, moved).write(at(1), row_at(at(1)))
        w3 = writer(tmp_path)
        w3.write(at(2), row_at(at(2)))
        assert w3.path.name == 'phidget_longterm_20261214.csv'
        assert len(data_rows(w3.path)) == 2
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            'phidget_longterm_20261214.csv', 'phidget_longterm_20261214_b.csv']

    def test_role_added_starts_new_file(self, tmp_path):
        writer(tmp_path).write(at(0), row_at(at(0)))
        more = yaml.safe_load(yaml.safe_dump(SECTION))
        more['sensors']['mirror'] = {'hub': 'main', 'port': 1, 'unit': 'HUM-02'}
        w2 = writer(tmp_path, more)
        acc = L._IntervalAccumulator(w2._roles)
        w2.write(at(1), acc.row(at(1)))
        assert w2.path.name.endswith('_b.csv')
        assert 'n_mirror' in data_rows(w2.path).columns

    def test_new_day_new_file(self, tmp_path):
        w = writer(tmp_path)
        late = datetime(2026, 12, 14, 23, 59, 0).astimezone()
        early = datetime(2026, 12, 15, 0, 0, 0).astimezone()
        w.write(late, row_at(late))
        w.write(early, row_at(early))
        assert w.path.name == 'phidget_longterm_20261215.csv'
        assert len(data_rows(tmp_path / 'phidget_longterm_20261214.csv')) == 1
        assert len(data_rows(w.path)) == 1


class TestLastTimestamp:
    def test_header_only(self, tmp_path):
        w = writer(tmp_path)
        w._create(tmp_path / 'f.csv')
        assert L._last_timestamp(tmp_path / 'f.csv') is None

    def test_missing(self, tmp_path):
        assert L._last_timestamp(tmp_path / 'absent.csv') is None

    def test_torn_last_line(self, tmp_path):
        # A process killed mid-write leaves a partial line; look further back.
        w = writer(tmp_path)
        w.write(at(0), row_at(at(0)))
        with open(w.path, 'a', encoding='utf-8', newline='') as fh:
            fh.write('2026-12-14T10:0')
        assert L._last_timestamp(w.path) == at(0)

    def test_reads_tail_of_long_file(self, tmp_path):
        w = writer(tmp_path)
        for m in range(400):                              # > 8 KB of rows
            w.write(at(m), row_at(at(m)))
        assert w.path.stat().st_size > 8192
        assert L._last_timestamp(w.path) == at(399)


# =============================================================================
# ========================== run(): fake clock loop ===========================
# =============================================================================
class FakeClock:
    """time.monotonic / time.time / time.sleep sharing one timeline."""

    def __init__(self, epoch: float) -> None:
        self.epoch = epoch
        self.mono = 50_000.0

    def monotonic(self) -> float:
        return self.mono

    def time(self) -> float:
        return self.epoch

    def sleep(self, s: float) -> None:
        self.mono += s
        self.epoch += s


class FakeController:
    """Readings from a function of wall-clock time; optional connect failures."""

    def __init__(self, clock: FakeClock, fn, fail_connects: int = 0) -> None:
        self.clock, self.fn = clock, fn
        self.fail_connects = fail_connects
        self.connected = False
        self.connect_times: list[float] = []
        self.unavailable_reason = ''
        self.disconnected = False

    def connect(self) -> bool:
        self.connect_times.append(self.clock.mono)
        if self.fail_connects > 0:
            self.fail_connects -= 1
            self.unavailable_reason = 'server unreachable'
            return False
        self.connected = True
        return True

    def read(self) -> dict:
        return self.fn(self.clock.epoch)

    def log_events(self) -> None:
        pass

    def disconnect(self) -> None:
        self.connected = False
        self.disconnected = True


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    """Run the logger loop on a fake clock; return the controller used."""
    def _run(start_epoch: float, duration_s: float, fn=None, interval_s: float = 60.0,
             fail_connects: int = 0) -> FakeController:
        clock = FakeClock(start_epoch)
        fn = fn or (lambda t: {'room': reading('room', 10.0, 20.0),
                               'spectrometer': reading('spectrometer', 0.0, 22.0)})
        ctrl = FakeController(clock, fn, fail_connects)
        monkeypatch.setattr(L, 'time', types.SimpleNamespace(
            monotonic=clock.monotonic, time=clock.time, sleep=clock.sleep))
        monkeypatch.setattr(L, 'controller_from_config', lambda section: ctrl)
        L.run(SECTION, tmp_path, interval_s, duration_s)
        return ctrl
    return _run


# 2026-12-14 17:00:00 UTC, a whole minute; offsets below put the start mid-minute.
MINUTE = 1_797_267_600.0


def files(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.glob('phidget_longterm_*.csv'))


class TestRun:
    def test_clock_aligned_intervals_and_partial_ends(self, fake_run, tmp_path):
        ctrl = fake_run(MINUTE + 25.0, duration_s=180.0)
        df = data_rows(files(tmp_path)[0])
        starts = [MINUTE + 60 * k for k in range(4)]
        assert list(df.iso_time) == [local(s).isoformat(timespec='seconds') for s in starts]
        # Partial first interval (25 s in), two full ones, partial last (clean stop).
        assert df.n_room.astype(int).tolist() == [35, 60, 60, 25]
        assert df.rh_room.unique().tolist() == ['10.000']
        assert df.rh_spectrometer_max.unique().tolist() == ['0.00']
        assert ctrl.disconnected

    def test_rows_reflect_interval_values(self, fake_run, tmp_path):
        # RH steps from 5 to 15 at the start of the second minute, with a
        # 10-s door event (40 %RH) inside it that only max shows.
        def fn(t):
            k = int((t - MINUTE) // 60)
            rh = 5.0 if k == 0 else (40.0 if 20 <= (t - MINUTE) % 60 < 30 else 15.0)
            return {'room': reading('room', rh, 20.0)}
        fake_run(MINUTE, duration_s=120.0, fn=fn)
        df = data_rows(files(tmp_path)[0])
        assert df.rh_room.tolist()[:2] == ['5.000', f'{(50 * 15 + 10 * 40) / 60:.3f}']
        assert df.rh_room_max.tolist()[:2] == ['5.00', '40.00']
        assert df.rh_room_min.tolist()[:2] == ['5.00', '15.00']
        assert df.n_spectrometer.tolist()[:2] == ['0', '0']
        assert df.rh_spectrometer.tolist()[:2] == ['', '']

    def test_other_interval(self, fake_run, tmp_path):
        fake_run(MINUTE + 3.0, duration_s=40.0, interval_s=10.0)
        df = data_rows(files(tmp_path)[0])
        assert df.n_room.astype(int).tolist() == [7, 10, 10, 10, 3]

    def test_unconnected_intervals_written_with_n_zero(self, fake_run, tmp_path):
        ctrl = fake_run(MINUTE, duration_s=150.0, fail_connects=2)
        # Retries every 60 s: fails at 0 and 60, connects at 120.
        assert [round(t - ctrl.connect_times[0]) for t in ctrl.connect_times] == [0, 60, 120]
        df = data_rows(files(tmp_path)[0])
        assert df.n_room.astype(int).tolist() == [0, 0, 30]
        assert df.rh_room.tolist()[:2] == ['', '']

    def test_no_partial_row_without_samples(self, fake_run, tmp_path):
        fake_run(MINUTE + 10.0, duration_s=100.0, fn=lambda t: {})
        df = data_rows(files(tmp_path)[0])
        # Bucket change at 60 s writes the (empty) first interval; the empty
        # partial at stop is not written.
        assert len(df) == 1 and df.n_room.tolist() == ['0']

    def test_restart_within_interval_does_not_duplicate(self, fake_run, tmp_path):
        fake_run(MINUTE + 5.0, duration_s=100.0)          # stops 45 s into minute 1
        fake_run(MINUTE + 110.0, duration_s=70.0)         # restarts in minute 1
        df = data_rows(files(tmp_path)[0])
        assert df.iso_time.is_unique
        assert list(df.iso_time) == [local(MINUTE + 60 * k).isoformat(timespec='seconds')
                                     for k in range(3)]
        # Minute 1 keeps the first run's partial row (45 samples), not the
        # restart's 10; minute 2 is the restart's clean-stop row.
        assert df.n_room.astype(int).tolist() == [55, 45, 60]

    def test_suspend_resynchronises(self, fake_run, tmp_path):
        # A 10-min jump (PC suspended) does not burst-sample to catch up.
        calls = {'n': 0}

        def fn(t):
            calls['n'] += 1
            if calls['n'] == 30:
                L.time.sleep(600.0)
            return {'room': reading('room', 1.0, 20.0)}
        fake_run(MINUTE, duration_s=700.0, fn=fn)
        df = data_rows(files(tmp_path)[0])
        assert df.n_room.astype(int).max() <= 60
        assert calls['n'] < 700 - 600 + 5


# =============================================================================
# ================================== main() ===================================
# =============================================================================
EXAMPLE = Path(speclab.__file__).parent / 'instrument_config.example.yaml'


def config_file(tmp_path: Path, mutate=None) -> Path:
    doc = yaml.safe_load(EXAMPLE.read_text(encoding='utf-8'))
    if mutate is not None:
        mutate(doc)
    path = tmp_path / 'instrument_config.yaml'
    path.write_text(yaml.safe_dump(doc), encoding='utf-8')
    return path


class TestMain:
    def test_section_absent_exits_zero(self, tmp_path, capsys):
        cfg = config_file(tmp_path, lambda d: d.pop('phidgets'))
        assert L.main(['--config', str(cfg), '--directory', str(tmp_path / 'out')]) == 0
        assert 'absent or disabled' in capsys.readouterr().out
        assert not (tmp_path / 'out').exists()

    def test_disabled_exits_zero(self, tmp_path):
        cfg = config_file(tmp_path, lambda d: d['phidgets'].update(enabled=False))
        assert L.main(['--config', str(cfg)]) == 0

    def test_missing_config_exits_two(self, tmp_path, capsys):
        assert L.main(['--config', str(tmp_path / 'nope.yaml')]) == 2
        assert 'no such file' in capsys.readouterr().err

    def test_invalid_config_exits_two(self, tmp_path, capsys):
        cfg = config_file(tmp_path, lambda d: d['phidgets'].update(data_interval_ms=0))
        assert L.main(['--config', str(cfg)]) == 2
        assert 'data_interval_ms' in capsys.readouterr().err
