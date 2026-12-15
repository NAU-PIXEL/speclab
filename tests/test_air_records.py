"""
Unit tests for ``speclab.automation.air_records``: per-collection air
statistics, live-log snapshot cells, and the header-upgrading CSV writer used
for measurement-info and the live log.

Behaviour validated before these tests were written
(debug/validation_scripts/check_air_records.py and check_mi_writer.py, 13 Oct
2026, on copies of real session folders): statistics exclude dropouts, a
role that never reads stays blank, the stats row round-trips through the
parser, upgrading an old file appends the new columns after the old ones
without touching old cells and keeps it readable by pandas, a writer with
only legacy columns is byte-identical to the previous ``csv.writer`` path,
and unknown keys are rejected.
"""
import csv
import math
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

import speclab
from speclab.automation import air_records as A
from speclab.automation.phidgets import AirReading
from speclab.utils import AIR_ROLES

NAN = float('nan')
LEGACY_MI = Path(speclab.__file__).parent / 'example_data' / 'WardRocks_igneous1' / 'measurement-info.csv'


def reading(role: str, rh: float, temp: float) -> AirReading:
    return AirReading(role, 'HUM-00', rh, temp, 0.1, not (math.isnan(rh) and math.isnan(temp)))


def read_rows(path: Path) -> list[list[str]]:
    with open(path, newline='') as fh:
        return list(csv.reader(fh))


# =============================================================================
# ================================ column names ===============================
# =============================================================================
class TestColumns:
    def test_measurement_info_count_and_order(self):
        cols = A.measurement_info_columns()
        assert len(cols) == 49
        assert cols[:8] == ['rh_room', 'rh_room_std', 'rh_room_min', 'rh_room_max',
                            'airT_room', 'airT_room_std', 'airT_room_min', 'airT_room_max']
        assert cols[-1] == A.N_AIR_SAMPLES == 'n_air_samples'
        # Roles appear in AIR_ROLES order.
        means = {f'rh_{r}' for r in AIR_ROLES}
        assert [c for c in cols if c in means] == [f'rh_{r}' for r in AIR_ROLES]

    def test_live_log_columns(self):
        cols = A.live_log_air_columns()
        assert len(cols) == 12
        assert cols == [f'{q}_{r}' for r in AIR_ROLES for q in ('rh', 'airT')]

    @pytest.mark.parametrize('cols', [A.measurement_info_columns(), A.live_log_air_columns()])
    def test_unique_and_disjoint_from_legacy(self, cols):
        # Analysis code selects legacy columns by name and the channel_ prefix.
        assert len(set(cols)) == len(cols)
        assert not any(c.startswith('channel_') for c in cols)
        legacy = read_rows(LEGACY_MI)[0]
        assert not set(cols) & set(legacy)
        assert A.ISO_TIME not in cols


# =============================================================================
# ============================= compute_air_stats =============================
# =============================================================================
@pytest.fixture
def samples() -> list[dict[str, AirReading]]:
    """Ten 1-s samples: one room temperature dropout, mirror never valid."""
    out = []
    for i in range(10):
        s = {r: reading(r, 1.0 + i, 20.0) for r in AIR_ROLES}
        s['room'] = reading('room', 50.0, NAN if i == 3 else 18.0)
        s['mirror'] = reading('mirror', NAN, NAN)
        out.append(s)
    return out


class TestComputeAirStats:
    def test_statistics(self, samples):
        stats, n = A.compute_air_stats(samples)
        rh = stats['chamber']['rh']
        assert rh['mean'] == pytest.approx(5.5)
        assert rh['std'] == pytest.approx(3.0276503540974917)   # ddof = 1
        assert (rh['min'], rh['max'], rh['n']) == (1.0, 10.0, 10)
        assert n == 10

    def test_nan_excluded_per_quantity(self, samples):
        stats, _ = A.compute_air_stats(samples)
        assert stats['room']['airT']['n'] == 9
        assert stats['room']['airT']['mean'] == 18.0
        assert stats['room']['rh']['n'] == 10

    def test_never_valid_role_blank(self, samples):
        stats, _ = A.compute_air_stats(samples)
        assert stats['mirror']['rh'] == {'mean': '', 'std': '', 'min': '', 'max': '', 'n': 0}
        assert stats['mirror']['airT']['n'] == 0

    def test_single_sample_std_zero(self):
        stats, n = A.compute_air_stats([{'room': reading('room', 12.5, 21.0)}])
        assert stats['room']['rh']['std'] == 0.0
        assert stats['room']['rh']['mean'] == 12.5
        assert n == 1

    def test_n_samples_is_largest_count(self):
        samples = [{'room': reading('room', 10.0, NAN if i else 20.0),
                    'chamber': reading('chamber', NAN if i < 3 else 1.0, 20.0)}
                   for i in range(5)]
        stats, n = A.compute_air_stats(samples)
        assert stats['room']['airT']['n'] == 1
        assert stats['chamber']['rh']['n'] == 2
        assert n == 5

    def test_empty(self):
        assert A.compute_air_stats([]) == ({}, 0)

    def test_only_roles_seen(self):
        stats, _ = A.compute_air_stats([{'spectrometer': reading('spectrometer', 0.0, 22.0)}])
        assert list(stats) == ['spectrometer']
        # 0.00 %RH is a real reading, not missing.
        assert stats['spectrometer']['rh']['n'] == 1
        assert stats['spectrometer']['rh']['mean'] == 0.0

    def test_values_are_python_types(self, samples):
        stats, n = A.compute_air_stats(samples)
        s = stats['chamber']['rh']
        assert all(type(s[k]) is float for k in A.STAT_KEYS)
        assert type(s['n']) is int and type(n) is int


# =============================================================================
# ======================== air_stats_row / parse_air_stats ====================
# =============================================================================
class TestStatsRow:
    def test_keys_match_columns(self, samples):
        row = A.air_stats_row(*A.compute_air_stats(samples))
        assert list(row) == A.measurement_info_columns()

    def test_formatting(self, samples):
        row = A.air_stats_row(*A.compute_air_stats(samples))
        assert row['rh_chamber'] == '5.5000'
        assert row['rh_chamber_std'] == '3.0277'
        assert row['rh_chamber_min'] == '1.0000'
        assert row['airT_room'] == '18.0000'
        assert row['n_air_samples'] == '10'

    def test_blank_where_no_value(self, samples):
        row = A.air_stats_row(*A.compute_air_stats(samples))
        assert all(row[c] == '' for c in row if c.endswith('_mirror')
                   or '_mirror_' in c)

    def test_unbound_role_blank(self):
        stats, n = A.compute_air_stats([{'room': reading('room', 30.0, 21.0)}])
        row = A.air_stats_row(stats, n)
        assert row['rh_room'] == '30.0000'
        assert all(v == '' for c, v in row.items() if 'room' not in c and c != 'n_air_samples')

    def test_empty_stats_all_blank(self):
        row = A.air_stats_row({}, 0)
        assert set(row.values()) == {''}

    def test_round_trip(self, samples):
        stats, n = A.compute_air_stats(samples)
        back = A.parse_air_stats(A.air_stats_row(stats, n))
        assert 'mirror' not in back
        assert set(back) == set(AIR_ROLES) - {'mirror'}
        for role, per_role in back.items():
            for q, s in per_role.items():
                for k in A.STAT_KEYS:
                    assert s[k] == pytest.approx(stats[role][q][k], abs=5e-5)

    def test_legacy_row_parses_empty(self):
        assert A.parse_air_stats({'sample_name': 'x', 'channel_105': '22.1'}) == {}

    def test_partial_quantity(self):
        row = {'rh_room': '12.0', 'rh_room_std': ' ', 'airT_room': ''}
        assert A.parse_air_stats(row) == {
            'room': {'rh': {'mean': 12.0, 'std': '', 'min': '', 'max': ''}}}

    def test_none_cells_tolerated(self):
        # csv.DictReader fills missing trailing cells with None.
        assert A.parse_air_stats({'rh_room': None, 'airT_room': '20.5'}) == {
            'room': {'airT': {'mean': 20.5, 'std': '', 'min': '', 'max': ''}}}


# =============================================================================
# ============================== live-log cells ===============================
# =============================================================================
class TestSnapshotCells:
    def test_none_all_blank(self):
        cells = A.air_snapshot_cells(None)
        assert list(cells) == A.live_log_air_columns()
        assert set(cells.values()) == {''}

    def test_formatting_and_nan(self):
        cells = A.air_snapshot_cells({
            'room': reading('room', 12.346, 21.0),
            'chamber': reading('chamber', 0.0, NAN),
        })
        assert cells['rh_room'] == '12.35'
        assert cells['airT_room'] == '21.00'
        assert cells['rh_chamber'] == '0.00'
        assert cells['airT_chamber'] == ''
        assert cells['rh_mirror'] == ''

    def test_unknown_role_ignored(self):
        cells = A.air_snapshot_cells({'detector': reading('detector', 5.0, 20.0)})
        assert list(cells) == A.live_log_air_columns()
        assert set(cells.values()) == {''}


class TestIsoTime:
    def test_whole_seconds_with_offset(self):
        ts = datetime(2026, 12, 14, 17, 3, 9, 987654, tzinfo=timezone(timedelta(hours=-7)))
        out = A.iso_time(ts)
        back = datetime.fromisoformat(out)
        assert back.tzinfo is not None
        assert back == ts.replace(microsecond=0)
        assert '.' not in out

    def test_naive_is_local(self):
        ts = datetime(2026, 12, 14, 9, 0, 0)
        back = datetime.fromisoformat(A.iso_time(ts))
        assert back.tzinfo is not None
        assert back.replace(tzinfo=None) == ts


# =============================================================================
# ========================= header-upgrading CSV writer =======================
# =============================================================================
@pytest.fixture
def legacy_mi(tmp_path) -> Path:
    """Copy of a real pre-humidity measurement-info file."""
    dst = tmp_path / 'session-measurement-info.csv'
    shutil.copyfile(LEGACY_MI, dst)
    return dst


def no_temp_files(folder: Path) -> bool:
    return not list(folder.glob('*.tmp'))


class TestReadHeader:
    def test_missing_file(self, tmp_path):
        assert A.read_header(tmp_path / 'absent.csv') is None

    def test_empty_file(self, tmp_path):
        p = tmp_path / 'empty.csv'
        p.write_text('')
        assert A.read_header(p) is None

    def test_header(self, legacy_mi):
        assert A.read_header(legacy_mi)[:3] == ['spectrum_number', 'sample_name', 'dtime']


class TestAppendRows:
    def test_creates_file_with_columns(self, tmp_path):
        p = tmp_path / 'new.csv'
        A.append_rows(p, [{'a': '1', 'c': '3'}], ['a', 'b', 'c'])
        assert read_rows(p) == [['a', 'b', 'c'], ['1', '', '3']]

    def test_legacy_only_byte_identical_to_csv_writer(self, tmp_path):
        hdr = ['spectrum_number', 'sample_name', 'mode', 'channel_105']
        vals = [3, 'basalt, "wet"', 'Emission', '22.1000']
        p_old, p_new = tmp_path / 'old.csv', tmp_path / 'new.csv'
        with open(p_old, 'a', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(hdr)
            w.writerow(vals)
        A.append_rows(p_new, [dict(zip(hdr, map(str, vals)))], hdr)
        assert p_old.read_bytes() == p_new.read_bytes()

    def test_append_same_columns_does_not_rewrite(self, tmp_path):
        p = tmp_path / 'f.csv'
        A.append_rows(p, [{'a': '1'}], ['a', 'b'])
        before = p.read_bytes()
        A.append_rows(p, [{'b': '2'}], ['a', 'b'])
        assert p.read_bytes().startswith(before)
        assert read_rows(p) == [['a', 'b'], ['1', ''], ['', '2']]

    def test_upgrade_real_measurement_info(self, legacy_mi, samples):
        before = pd.read_csv(legacy_mi)
        old_header = A.read_header(legacy_mi)
        stats_row = A.air_stats_row(*A.compute_air_stats(samples))
        new = {c: '' for c in old_header}
        new.update(sample_name='TEST', **stats_row)
        A.append_rows(legacy_mi, [new], old_header + A.measurement_info_columns())

        after = pd.read_csv(legacy_mi)               # must not raise
        assert list(after.columns) == old_header + A.measurement_info_columns()
        assert len(after) == len(before) + 1
        pd.testing.assert_frame_equal(after.iloc[:len(before)][old_header], before)
        assert after.iloc[:len(before)][A.measurement_info_columns()].isna().all().all()
        assert after.iloc[-1]['sample_name'] == 'TEST'
        assert after.iloc[-1]['rh_chamber'] == pytest.approx(5.5)
        assert no_temp_files(legacy_mi.parent)

    def test_upgrade_preserves_old_cells_textually(self, legacy_mi):
        old = read_rows(legacy_mi)
        A.append_rows(legacy_mi, [{'sample_name': 'X'}], old[0] + ['iso_time'])
        new = read_rows(legacy_mi)
        assert new[0] == old[0] + ['iso_time']
        for o, n in zip(old[1:], new[1:len(old)]):
            assert n == o + ['']

    def test_live_log_upgrade(self, tmp_path):
        p = tmp_path / 'session-live-log.csv'
        p.write_bytes(b'dtime,channel_101\r\n12:00:00,1.0\r\n')
        cols = A.read_header(p) + A.live_log_air_columns() + [A.ISO_TIME]
        cells = A.air_snapshot_cells({'room': reading('room', 9.5, 21.0)})
        A.append_rows(p, [{'dtime': '12:00:01', **cells,
                           A.ISO_TIME: '2026-12-14T12:00:01-07:00'}], cols)
        rows = read_rows(p)
        assert rows[0] == cols
        assert rows[0][-1] == A.ISO_TIME
        assert rows[1] == ['12:00:00', '1.0'] + [''] * 13
        assert rows[2][cols.index('rh_room')] == '9.50'
        pd.read_csv(p)

    def test_short_rows_padded(self, tmp_path):
        # Older writers could leave trailing cells off a row.
        p = tmp_path / 'short.csv'
        p.write_bytes(b'a,b,c\r\n1\r\n1,2,3\r\n')
        A.append_rows(p, [{'d': '4'}], ['a', 'b', 'c', 'd'])
        assert read_rows(p) == [['a', 'b', 'c', 'd'], ['1', '', '', ''],
                                ['1', '2', '3', ''], ['', '', '', '4']]

    def test_existing_columns_never_move(self, tmp_path):
        p = tmp_path / 'f.csv'
        A.append_rows(p, [{'b': '1', 'a': '2'}], ['b', 'a'])
        A.append_rows(p, [{'a': '3', 'z': '4'}], ['a', 'z', 'b'])
        assert read_rows(p) == [['b', 'a', 'z'], ['1', '2', ''], ['', '3', '4']]

    def test_unknown_key_rejected_and_file_untouched(self, legacy_mi):
        before = legacy_mi.read_bytes()
        with pytest.raises(ValueError, match=r"Row keys not in the column list: \['bogus'\]"):
            A.append_rows(legacy_mi, [{'sample_name': 'x', 'bogus': '1'}],
                          A.read_header(legacy_mi))
        assert legacy_mi.read_bytes() == before

    def test_unknown_key_rejected_before_creating_file(self, tmp_path):
        p = tmp_path / 'new.csv'
        with pytest.raises(ValueError):
            A.append_rows(p, [{'a': '1'}, {'zz': '2'}], ['a'])
        assert not p.exists()


class TestUpgradeHeader:
    def test_nothing_missing_leaves_file(self, legacy_mi):
        before = legacy_mi.read_bytes()
        mtime = os.stat(legacy_mi).st_mtime_ns
        header = A.upgrade_header(legacy_mi, ['sample_name', 'dtime'])
        assert header == read_rows(LEGACY_MI)[0]
        assert legacy_mi.read_bytes() == before
        assert os.stat(legacy_mi).st_mtime_ns == mtime

    def test_returns_new_header(self, legacy_mi):
        old = A.read_header(legacy_mi)
        assert A.upgrade_header(legacy_mi, ['x', 'sample_name', 'y']) == old + ['x', 'y']

    def test_interrupted_rewrite_keeps_original(self, legacy_mi, monkeypatch):
        before = legacy_mi.read_bytes()

        def fail(src, dst):
            raise OSError('simulated failure')
        monkeypatch.setattr(A.os, 'replace', fail)
        with pytest.raises(OSError, match='simulated'):
            A.upgrade_header(legacy_mi, ['rh_room'])
        assert legacy_mi.read_bytes() == before
        assert no_temp_files(legacy_mi.parent)


class TestRewriteRows:
    def test_replaces_content(self, legacy_mi):
        with open(legacy_mi, newline='') as fh:
            rows = list(csv.DictReader(fh))
        header = list(rows[0])
        rows[1]['sample_name'] = 'RECOLLECTED'
        A.rewrite_rows(legacy_mi, header, rows)
        new = read_rows(legacy_mi)
        assert new[0] == header
        assert new[2][1] == 'RECOLLECTED'
        assert len(new) == len(rows) + 1
        assert no_temp_files(legacy_mi.parent)

    def test_missing_keys_blank(self, tmp_path):
        p = tmp_path / 'f.csv'
        A.rewrite_rows(p, ['a', 'b'], [{'a': '1'}, {'b': '2'}])
        assert read_rows(p) == [['a', 'b'], ['1', ''], ['', '2']]
