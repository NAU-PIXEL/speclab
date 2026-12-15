"""
Unit tests for the duplicate-name check before a collection
(``AutomateFTIR._name_saved_in_folder`` and the prompt in ``_run_collection``).

The in-memory check misses spectra saved before the GUI was restarted, so
the session folder itself is searched: the measurement-info ``sample_name``
column and ``<name>.CSV`` (case-insensitive on Windows, as OMNIC would
overwrite it).  Validated with debug/validation_scripts/sim_dupname.py on a
copy of the 14 Dec 2026 emission-test2 session; the folder here is built to
the same layout.
"""
import csv
import os

import pytest


@pytest.fixture
def sim(make_sim):
    """Headless GUI whose session folder holds bbhot and test, and a stray CSV."""
    s = make_sim(air=False)
    folder = s.session
    with open(folder / f'{folder.name}-measurement-info.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['spectrum_number', 'sample_name', 'mode', 'channel_105'])
        w.writerow(['1', 'bbhot', 'Emission', '80.1'])
        w.writerow(['2', 'test', 'Emission', '22.0'])
    (folder / 'bbhot.CSV').write_text('1000,1.0\n')
    (folder / 'test.CSV').write_text('1000,1.0\n')
    (folder / 'orphan.CSV').write_text('1000,1.0\n')       # file without a row
    return s


class TestNameSavedInFolder:
    @pytest.mark.parametrize('name, expected', [
        ('bbhot', 'measurement-info row, bbhot.CSV'),
        ('test', 'measurement-info row, test.CSV'),
        ('orphan', 'orphan.CSV'),
        ('bbwarm', ''),
    ])
    def test_found(self, sim, name, expected):
        assert sim.app._name_saved_in_folder(name) == expected

    @pytest.mark.skipif(os.name != 'nt', reason='case-insensitive file system')
    def test_csv_match_is_case_insensitive(self, sim):
        # The row lookup is exact; the file lookup follows the file system,
        # which is what OMNIC would overwrite.
        assert sim.app._name_saved_in_folder('BBHOT') == 'BBHOT.CSV'

    def test_row_without_csv(self, sim):
        (sim.session / 'bbhot.CSV').unlink()
        assert sim.app._name_saved_in_folder('bbhot') == 'measurement-info row'

    def test_no_measurement_info(self, sim):
        (sim.session / f'{sim.session.name}-measurement-info.csv').unlink()
        assert sim.app._name_saved_in_folder('bbhot') == 'bbhot.CSV'
        assert sim.app._name_saved_in_folder('bbwarm') == ''

    def test_no_folder(self, sim):
        sim.app._save_fdir = None
        assert sim.app._name_saved_in_folder('bbhot') == ''

    def test_unreadable_folder_logged_not_raised(self, sim, monkeypatch, caplog):
        info = sim.session / f'{sim.session.name}-measurement-info.csv'
        real_open = open

        def failing_open(path, *a, **k):
            if str(path) == str(info):
                raise PermissionError('locked by another program')
            return real_open(path, *a, **k)
        monkeypatch.setattr('builtins.open', failing_open)
        assert sim.app._name_saved_in_folder('bbhot') == ''
        assert 'Duplicate-name check could not read' in caplog.text

    def test_upgraded_measurement_info(self, sim):
        # A file whose header was upgraded with air columns still matches.
        from speclab.automation import air_records as A
        info = sim.session / f'{sim.session.name}-measurement-info.csv'
        A.append_rows(info, [{'sample_name': 'wet basalt'}],
                      A.read_header(info) + A.measurement_info_columns())
        assert sim.app._name_saved_in_folder('wet basalt') == 'measurement-info row'


class TestPrompt:
    @pytest.fixture
    def asked(self, sim, monkeypatch):
        """Record the prompt; answer from ``asked.answer``; stop before the wait."""
        record = type('Asked', (), {'answer': False, 'messages': []})()

        def askyesno(title, message, **kw):
            record.messages.append((title, message, kw))
            return record.answer
        monkeypatch.setattr(sim.gui.messagebox, 'askyesno', askyesno)
        sim.app._coll_purge_delay = lambda *a, **k: None
        sim.app._mode_var.set('Transmission')
        return record

    def test_answer_no_cancels(self, sim, asked):
        sim.app._run_collection('bbhot', True)
        assert not sim.app._collection_active
        title, message, kw = asked.messages[0]
        assert title == 'Duplicate name'
        assert 'A spectrum named "bbhot" already exists.' in message
        assert ('It was saved earlier in this session folder '
                '(measurement-info row, bbhot.CSV).') in message
        assert kw['default'] == 'no'

    def test_answer_yes_overwrites(self, sim, asked, caplog):
        asked.answer = True
        sim.app._run_collection('bbhot', True)
        assert sim.app._collection_active
        assert sim.app._collection_overwrite is True
        assert 'Overwriting existing spectrum: bbhot' in caplog.text

    def test_new_name_not_asked(self, sim, asked):
        sim.app._run_collection('bbwarm', True)
        assert asked.messages == []
        assert sim.app._collection_active
        assert sim.app._collection_overwrite is False

    def test_in_memory_name_asked_without_folder_text(self, sim, asked):
        sim.app._spectra_data['fresh'] = {}
        sim.app._run_collection('fresh', False)
        _, message, _ = asked.messages[0]
        assert 'A spectrum named "fresh" already exists.' in message
        assert 'saved earlier in this session folder' not in message
