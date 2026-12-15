"""
Unit tests for the pre-collection wait in AutomateFTIR: purge timer and
"Wait for dry" (every gating sensor of the mode at 0.00 %RH for
``phidgets.purge_gate.hold_s``).

The real GUI runs headless on a fake clock (``conftest.make_sim``).  Each
scenario was validated with debug/validation_scripts/sim_purge.py on
14 Dec 2026; the expected start times and log lines below are that run's
output (re-run unchanged before these tests were written).  Air ticks fall on
whole simulation seconds, so a role that turns dry at t = 40 s is dry for
hold_s = 15 s at t = 55 s.
"""
import logging
import math

import pandas as pd
import pytest

from speclab.automation.phidgets import AirReading

NAN = float('nan')


@pytest.fixture
def logs(caplog):
    caplog.set_level(logging.INFO)

    def _messages(level: int = logging.INFO) -> list[str]:
        return [r.getMessage() for r in caplog.records
                if r.levelno >= level and r.name == 'root']
    return _messages


def wait_lines(messages: list[str]) -> list[str]:
    return [m for m in messages if 'wait' in m.lower() or 'dry' in m.lower()]


# =============================================================================
# ============================ Transmission ===================================
# =============================================================================
class TestTransmission:
    def test_wet_then_dry(self, make_sim, logs):
        # SC wet until t=40, then 0.00; spectrometer dry.  Timer 30 s from t=5.
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: 1.0 if t < 40 else 0.0
        sim.setup('Transmission', True, 30, True)
        sim.collect(5)
        assert sim.dialog()
        sim.run_until(20)
        assert sim.rows() == {'sample_compartment': ('1.00', 'not dry'),
                              'spectrometer': ('0.00', 'dry ✓')}
        assert sim.dialog()._state_var.get() == 'Waiting for timer and dry air'
        sim.run_until(50)
        assert sim.rows()['sample_compartment'] == ('0.00', '0.00 for 10 / 15 s')
        assert sim.dialog()._state_var.get() == 'Waiting for dry air'
        sim.run_until(80)
        assert sim.spec.started_at == 55
        assert not sim.dialogs()
        lines = wait_lines(logs())
        assert lines[0] == ('Pre-collection wait started: timer 30 s, '
                            'wait for dry on (sample_compartment, spectrometer)')
        assert lines[-1].startswith('Pre-collection wait: 50 s, ended by dry '
                                    '(sample_compartment 0.00 %RH (0.00 for 15 s)')

    def test_blip_restarts_hold(self, make_sim, logs):
        # SC 0.00 except a 0.02 blip at t=28; timer 10 s ends at 35; the hold
        # restarts at 29, so the collection starts at 29 + 15 = 44.
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: 0.02 if 28 <= t < 29 else 0.0
        sim.setup('Transmission', True, 10, True)
        sim.collect(25)
        sim.run_until(80)
        assert sim.spec.started_at == 44
        assert wait_lines(logs())[-1] == (
            'Pre-collection wait: 19 s, ended by dry (sample_compartment 0.00 %RH '
            '(0.00 for 15 s), spectrometer 0.00 %RH (0.00 for 44 s))')

    def test_wait_for_dry_off_is_timer_only(self, make_sim, logs):
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: 2.0
        sim.setup('Transmission', True, 30, False)
        sim.collect(5)
        assert sim.dialog()._rows == {}
        sim.run_until(80)
        assert sim.spec.started_at == 35
        assert wait_lines(logs()) == [
            'Pre-collection wait started: timer 30 s, wait for dry off',
            'Pre-collection wait: 30 s, ended by timer']

    def test_unavailable_falls_back_to_timer(self, make_sim, logs):
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: NAN
        sim.setup('Transmission', True, 30, True)
        sim.collect(5)
        assert sim.dialog()._rows == {}               # gate dropped before the dialog
        sim.run_until(80)
        assert sim.spec.started_at == 35
        assert logs(logging.WARNING) == [
            'Wait for dry: sample_compartment unavailable — timer only']
        assert 'Pre-collection wait: 30 s, ended by timer' in logs()

    def test_stale_mid_wait_proceeds_on_timer(self, make_sim, logs):
        # SC wet; it goes stale at t=50, after the 30 s timer: proceed then.
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: 1.0 if t < 50 else NAN
        sim.setup('Transmission', True, 30, True)
        sim.collect(5)
        sim.run_until(49)
        assert sim.spec.started_at is None
        sim.run_until(80)
        assert sim.spec.started_at == 50
        assert wait_lines(logs())[-1] == (
            'Pre-collection wait: 45 s, ended by timer (sample_compartment — %RH, '
            'spectrometer 0.00 %RH (0.00 for 50 s))')

    def test_hold_from_config(self, make_sim):
        def mutate(cfg):
            cfg['phidgets']['purge_gate']['hold_s'] = 30
        sim = make_sim(mutate=mutate)
        sim.air.rh_fn['sample_compartment'] = lambda t: 1.0 if t < 40 else 0.0
        sim.setup('Transmission', True, 30, True)
        sim.collect(5)
        sim.run_until(100)
        assert sim.spec.started_at == 70


# =============================================================================
# ============================= Reflectance ===================================
# =============================================================================
class TestReflectance:
    def test_sample_compartment_shown_for_information_only(self, make_sim, logs):
        # Lid ajar: SC humid throughout, spectrometer dry -> start at timer end.
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: 5.0
        sim.setup('Reflectance', True, 30, True)
        sim.collect(5)
        sim.run_until(10)
        assert list(sim.dialog()._rows) == ['spectrometer', 'sample_compartment']
        assert sim.rows() == {'spectrometer': ('0.00', '0.00 for 10 / 15 s'),
                              'sample_compartment': ('5.00', '')}
        assert sim.dialog()._state_var.get() == 'Waiting for timer and dry air'
        sim.run_until(80)
        assert sim.spec.started_at == 35
        assert wait_lines(logs())[0] == (
            'Pre-collection wait started: timer 30 s, wait for dry on (spectrometer)')

    def test_spectrometer_gates(self, make_sim):
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: 5.0
        sim.air.rh_fn['spectrometer'] = lambda t: 0.3 if t < 50 else 0.0
        sim.setup('Reflectance', True, 30, True)
        sim.collect(5)
        sim.run_until(100)
        assert sim.spec.started_at == 65

    def test_proceed_now(self, make_sim, logs):
        sim = make_sim()
        sim.air.rh_fn['sample_compartment'] = lambda t: 1.0
        sim.setup('Reflectance', True, 30, True)
        sim.collect(5)
        sim.run_until(12)
        sim.dialog()._proceed('manual')
        sim.run_until(80)
        assert sim.spec.started_at == 12
        assert sim.spec.started_names == ['S1']          # exactly once
        assert wait_lines(logs())[-1] == (
            'Pre-collection wait: 7 s, ended by Proceed Now '
            '(spectrometer 0.00 %RH (0.00 for 12 s))')

    def test_window_close_proceeds(self, make_sim):
        sim = make_sim()
        sim.air.rh_fn['spectrometer'] = lambda t: 1.0
        sim.setup('Reflectance', True, 30, True)
        sim.collect(5)
        dlg = sim.dialog()
        closed_at = sim.clock.s
        dlg.tk.call(dlg.protocol('WM_DELETE_WINDOW'))
        sim.run_until(60)
        assert sim.spec.started_at == closed_at
        assert sim.spec.started_names == ['S1']


# =============================================================================
# =============================== Emission ====================================
# =============================================================================
class TestEmission:
    def test_already_dry_skips_dialog(self, make_sim, logs):
        sim = make_sim()
        sim.setup('Emission', False, 30, True)
        sim.collect(40)
        assert not sim.dialogs()
        assert sim.spec.started_at == 40
        assert wait_lines(logs()) == [
            'Wait for dry: already dry (chamber 0.00 %RH (0.00 for 40 s), '
            'mirror 0.00 %RH (0.00 for 40 s), spectrometer 0.00 %RH (0.00 for 40 s), '
            'sample_compartment 0.00 %RH (0.00 for 40 s))']

    def test_dry_but_not_held_long_enough_waits(self, make_sim):
        sim = make_sim()
        sim.air.rh_fn['mirror'] = lambda t: 0.4 if t < 30 else 0.0
        sim.setup('Emission', False, 30, True)
        sim.collect(40)                                   # mirror dry for 10 s only
        assert sim.dialog()
        sim.run_until(60)
        assert sim.spec.started_at == 45

    def test_timer_only(self, make_sim, logs):
        sim = make_sim()
        sim.setup('Emission', True, 20, False)
        sim.collect(10)
        sim.run_until(60)
        assert sim.spec.started_at == 30
        assert 'Pre-collection wait: 20 s, ended by timer' in logs()

    def test_unavailable_without_timer_does_not_wait(self, make_sim, logs):
        sim = make_sim()
        sim.air.rh_fn['mirror'] = lambda t: NAN
        sim.setup('Emission', False, 30, True)
        sim.collect(10)
        assert not sim.dialogs()
        assert sim.spec.started_at == 10
        assert logs(logging.WARNING) == ['Wait for dry: mirror unavailable — not waiting']

    def test_sensor_lost_mid_wait_without_timer(self, make_sim, logs):
        sim = make_sim()
        sim.air.rh_fn['mirror'] = lambda t: 0.5 if t < 50 else NAN
        sim.setup('Emission', False, 30, True)
        sim.collect(40)
        sim.run_until(49)
        assert sim.dialog()._state_var.get() == 'Waiting for dry air'
        sim.run_until(80)
        assert sim.spec.started_at == 50
        assert wait_lines(logs())[-1].startswith('Pre-collection wait: 10 s, ended by timer')

    def test_custom_roles_from_config(self, make_sim):
        def mutate(cfg):
            cfg['phidgets']['purge_gate']['emission_roles'] = ['spectrometer']
        sim = make_sim(mutate=mutate)
        sim.air.rh_fn['mirror'] = lambda t: 3.0
        sim.setup('Emission', False, 30, True)
        sim.collect(40)
        assert not sim.dialogs()
        assert sim.spec.started_at == 40

    def test_wet_with_live_log_ordering(self, make_sim, logs):
        # Mirror wet until t=60; enclosure wet throughout (information only).
        # Live multimeter sweeps during the wait (45.5 s, 55.5 s) must reach the
        # live log in time order with the air rows.
        sim = make_sim()
        sim.air.rh_fn['mirror'] = lambda t: 0.4 if t < 60 else 0.0
        sim.air.rh_fn['enclosure'] = lambda t: 0.5
        sim.setup('Emission', False, 30, True)
        sim.collect(40)
        assert list(sim.dialog()._rows) == ['chamber', 'mirror', 'spectrometer',
                                            'sample_compartment', 'enclosure']
        assert sim.rows()['enclosure'][1] == ''
        for t in (45.5, 55.5):
            sim.run_until(t)
            sim.app._on_live_reading({ch: 20.0 for ch in sim.gui._PANEL_ORDER})
        sim.run_until(100)
        assert sim.spec.started_at == 75
        assert wait_lines(logs())[0] == (
            'Pre-collection wait started: timer off, wait for dry on '
            '(chamber, mirror, spectrometer, sample_compartment)')
        sim.app._coll_abort('test end')                   # flush buffered rows

        ll = pd.read_csv(sim.session / 'sim-session-live-log.csv', dtype=str,
                         keep_default_na=False)
        assert ll.iso_time.is_unique
        assert list(ll.iso_time) == sorted(ll.iso_time)
        kind = ['MM' if c else 'air' for c in ll.channel_101]
        assert list(zip(ll.dtime, ll.sample_name, kind, ll.rh_mirror, ll.rh_enclosure)) == [
            ('16:00:00', '', 'air', '0.40', '0.50'),
            ('16:00:41', 'S1', 'air', '0.40', '0.50'),
            ('16:00:45', 'S1', 'MM', '0.40', '0.50'),
            ('16:00:51', 'S1', 'air', '0.40', '0.50'),
            ('16:00:55', 'S1', 'MM', '0.40', '0.50'),
            ('16:01:01', 'S1', 'air', '0.00', '0.50'),
            ('16:01:11', 'S1', 'air', '0.00', '0.50'),
            ('16:01:21', 'S1', 'air', '0.00', '0.50'),
            ('16:01:31', 'S1', 'air', '0.00', '0.50'),
        ]


# =============================================================================
# ====================== per-mode settings, no sensors ========================
# =============================================================================
def test_settings_independent_per_mode(make_sim):
    sim = make_sim()
    sim.setup('Transmission', True, 45, True)
    sim.setup('Reflectance', True, 120, False)
    sim.setup('Emission', False, 10, True)
    seen = {}
    for mode in ('Transmission', 'Reflectance', 'Emission'):
        sim.app._mode_var.set(mode)
        sim.app._refresh_buttons()
        seen[mode] = (sim.app._purge_spinbox.get(), str(sim.app._purge_spinbox.cget('state')),
                      sim.app._purge_settings[mode]['dry'].get(),
                      sim.app._purge_gate_roles(mode))
    assert seen == {
        'Transmission': ('45', 'normal', True, ['sample_compartment', 'spectrometer']),
        'Reflectance': ('120', 'normal', False, ['spectrometer']),
        'Emission': ('10', 'disabled', True,
                     ['chamber', 'mirror', 'spectrometer', 'sample_compartment']),
    }


class TestWithoutSensors:
    def test_transmission_timer(self, make_sim, logs):
        sim = make_sim(air=False)
        sim.setup('Transmission', True, 30, True)
        assert sim.app._dry_check is None
        assert sim.app._purge_gate is None
        sim.collect(5)
        sim.run_until(80)
        assert sim.spec.started_at == 35
        assert wait_lines(logs()) == [
            'Pre-collection wait started: timer 30 s, wait for dry off',
            'Pre-collection wait: 30 s, ended by timer']

    def test_emission_no_wait(self, make_sim, logs):
        sim = make_sim(air=False)
        sim.setup('Emission', False, 30, True)
        sim.collect(5)
        assert not sim.dialogs()
        assert sim.spec.started_at == 5
        assert wait_lines(logs()) == []


# =============================================================================
# ============================= dry tracking ==================================
# =============================================================================
def readings(sim, **rh) -> dict:
    return {r: AirReading(r, 'U', rh.get(r, 0.0), 22.0, 0.1, True)
            for r in sim.gui._AIR_ROLES}


class TestDryTracking:
    @pytest.mark.parametrize('rh, dry', [(0.0, True), (0.004, True), (0.005, False),
                                         (0.01, False), (NAN, False)])
    def test_threshold(self, make_sim, rh, dry):
        # "0.00" means displays as 0.00: below 0.005 %RH.
        sim = make_sim()
        sim.app._update_dry_tracking(readings(sim, mirror=rh))
        assert (sim.app._air_dry_since['mirror'] is not None) is dry

    def test_since_kept_while_dry_and_reset_by_blip(self, make_sim):
        sim = make_sim()
        app = sim.app
        sim.clock.s = 10.0
        app._update_dry_tracking(readings(sim))
        sim.clock.s = 20.0
        app._update_dry_tracking(readings(sim))
        assert app._air_dry_since['mirror'] == 10.0
        app._update_dry_tracking(readings(sim, mirror=0.01))
        assert app._air_dry_since['mirror'] is None
        sim.clock.s = 21.0
        app._update_dry_tracking(readings(sim))
        assert app._air_dry_since['mirror'] == 21.0

    def test_missing_role_resets(self, make_sim):
        sim = make_sim()
        app = sim.app
        app._update_dry_tracking(readings(sim))
        r = readings(sim)
        r.pop('mirror')
        app._update_dry_tracking(r)
        assert app._air_dry_since['mirror'] is None

    def test_gate_status(self, make_sim):
        sim = make_sim()
        app = sim.app
        sim.clock.s = 100.0
        app._update_dry_tracking(readings(sim, chamber=0.2))
        sim.clock.s = 120.0
        st = app._dry_gate_status(['mirror', 'chamber'])
        assert st['roles'] == ['mirror', 'chamber']
        assert st['dry_for'] == {'mirror': 20.0, 'chamber': None}
        assert st['rh']['chamber'] == 0.2 and set(st['rh']) == set(sim.gui._AIR_ROLES)
        assert st['available'] and not st['met']
        assert app._dry_gate_status(['mirror'])['met']

    def test_gate_unavailable_when_disconnected(self, make_sim):
        sim = make_sim()
        sim.app._update_dry_tracking(readings(sim))
        sim.clock.s = 60.0
        sim.air.connected = False
        st = sim.app._dry_gate_status(['mirror'])
        assert not st['available'] and not st['met']

    def test_gate_unavailable_on_nan(self, make_sim):
        sim = make_sim()
        sim.app._update_dry_tracking(readings(sim, mirror=NAN))
        st = sim.app._dry_gate_status(['mirror', 'chamber'])
        assert math.isnan(st['rh']['mirror'])
        assert not st['available']
