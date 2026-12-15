"""
Unit tests for the optional ``phidgets`` section of instrument_config.yaml:
validation in ``automation.settings._validate_phidgets`` and the resolution of
wait-for-dry settings in ``purge_gate_config``.

Behaviour validated interactively before these tests were written
(debug/validation_scripts/check_config.py, 13 Oct and 14 Dec 2026): the
tracked example loads, a config without the section loads unchanged, and each
malformed case below is rejected with a message naming the dotted key.
"""
import copy
from pathlib import Path

import pytest
import yaml

import speclab
from speclab.automation.settings import (
    PURGE_GATE_DEFAULTS,
    PURGE_GATE_ROLE_KEYS,
    InstrumentConfigError,
    load_instrument_config,
    purge_gate_config,
)
from speclab.utils import AIR_ROLES

EXAMPLE = Path(speclab.__file__).parent / 'instrument_config.example.yaml'


@pytest.fixture(scope='module')
def base_doc() -> dict:
    """The tracked example as a plain YAML document (phidgets section included)."""
    return yaml.safe_load(EXAMPLE.read_text(encoding='utf-8'))


@pytest.fixture
def load(tmp_path, base_doc):
    """Write a mutated copy of the example and load it through the real loader."""
    def _load(mutate=None) -> dict:
        doc = copy.deepcopy(base_doc)
        if mutate is not None:
            mutate(doc)
        path = tmp_path / 'instrument_config.yaml'
        path.write_text(yaml.safe_dump(doc), encoding='utf-8')
        cfg, first_run = load_instrument_config(path)
        assert first_run is False
        return cfg
    return _load


def ph(doc: dict) -> dict:
    return doc['phidgets']


def gate(doc: dict) -> dict:
    return doc['phidgets']['purge_gate']


# =============================================================================
# ============================ valid configurations ===========================
# =============================================================================
class TestValid:
    def test_example_loads(self, load):
        cfg = load()
        assert cfg['phidgets']['enabled'] is True
        assert set(cfg['phidgets']['sensors']) == set(AIR_ROLES)

    def test_longterm_directory_coerced_to_path(self, load):
        cfg = load()
        assert isinstance(cfg['phidgets']['longterm']['directory'], Path)

    def test_section_absent_loads_without_phidgets_key(self, load):
        cfg = load(lambda d: d.pop('phidgets'))
        assert 'phidgets' not in cfg

    def test_disabled_section_still_valid(self, load):
        cfg = load(lambda d: ph(d).update(enabled=False))
        assert cfg['phidgets']['enabled'] is False

    def test_subset_of_roles_bound(self, load):
        # The default purge_gate role lists are filtered to bound roles, but an
        # explicit list naming an unbound role is an error, so drop the gate.
        def mutate(d):
            for role in ('room', 'mirror', 'chamber'):
                ph(d)['sensors'].pop(role)
            ph(d).pop('purge_gate')
        cfg = load(mutate)
        assert set(cfg['phidgets']['sensors']) == {'enclosure', 'spectrometer',
                                                   'sample_compartment'}

    def test_purge_gate_absent(self, load):
        cfg = load(lambda d: ph(d).pop('purge_gate'))
        assert 'purge_gate' not in cfg['phidgets']

    def test_purge_gate_partial(self, load):
        cfg = load(lambda d: ph(d).update(purge_gate={'hold_s': 30}))
        assert cfg['phidgets']['purge_gate'] == {'hold_s': 30}

    def test_purge_gate_hold_zero_allowed(self, load):
        load(lambda d: gate(d).update(hold_s=0))

    def test_purge_gate_hold_float_allowed(self, load):
        load(lambda d: gate(d).update(hold_s=7.5))


# =============================================================================
# ================================ rejections =================================
# =============================================================================
def _swap_role(d: dict) -> None:
    sensors = ph(d)['sensors']
    sensors['spectrometr'] = sensors.pop('spectrometer')


REJECT_CASES = [
    # (id, mutate, substring of the message after the file path)
    ('section not mapping',
     lambda d: d.update(phidgets=[1, 2]),
     "'phidgets' must be a mapping, got list"),
    ('enabled missing',
     lambda d: ph(d).pop('enabled'),
     "missing required key 'phidgets.enabled'"),
    ('enabled not bool',
     lambda d: ph(d).update(enabled='yes'),
     "'phidgets.enabled' must be true or false"),
    ('role misspelt',
     _swap_role,
     "unknown role 'spectrometr' in 'phidgets.sensors'"),
    ('port out of range',
     lambda d: ph(d)['sensors']['room'].update(port=6),
     "'phidgets.sensors.room.port' must be 0-5, got 6"),
    ('port negative',
     lambda d: ph(d)['sensors']['room'].update(port=-1),
     "'phidgets.sensors.room.port' must be 0-5, got -1"),
    ('port is bool',
     lambda d: ph(d)['sensors']['room'].update(port=True),
     "'phidgets.sensors.room.port' must be an integer, got bool"),
    ('duplicate port',
     lambda d: ph(d)['sensors']['room'].update(port=2),
     "both use hub 'main' port 2"),
    ('duplicate unit',
     lambda d: ph(d)['sensors']['room'].update(unit='HUM-03'),
     "unit 'HUM-03' is bound to both"),
    ('unknown hub',
     lambda d: ph(d)['sensors']['room'].update(hub='second'),
     "'phidgets.sensors.room.hub' names unknown hub 'second'"),
    ('missing unit',
     lambda d: ph(d)['sensors']['room'].pop('unit'),
     "missing required key 'phidgets.sensors.room.unit'"),
    ('blank unit',
     lambda d: ph(d)['sensors']['room'].update(unit='  '),
     "'phidgets.sensors.room.unit' must be a non-empty string"),
    ('sensor spec not mapping',
     lambda d: ph(d)['sensors'].update(room='HUM-06'),
     "'phidgets.sensors.room' must be a mapping, got str"),
    ('no sensors',
     lambda d: ph(d).update(sensors={}),
     "'phidgets.sensors' must bind at least one role"),
    ('data_interval_ms zero',
     lambda d: ph(d).update(data_interval_ms=0),
     "'phidgets.data_interval_ms' must be greater than zero, got 0"),
    ('data_interval_ms float',
     lambda d: ph(d).update(data_interval_ms=250.0),
     "'phidgets.data_interval_ms' must be an integer, got float"),
    ('stale_after_s negative',
     lambda d: ph(d).update(stale_after_s=-1),
     "'phidgets.stale_after_s' must be greater than zero, got -1"),
    ('server port 70000',
     lambda d: ph(d)['server'].update(port=70000),
     "'phidgets.server.port' must be 1-65535, got 70000"),
    ('server port zero',
     lambda d: ph(d)['server'].update(port=0),
     "'phidgets.server.port' must be 1-65535, got 0"),
    ('empty server address',
     lambda d: ph(d)['server'].update(address=' '),
     "'phidgets.server.address' must be a non-empty string"),
    ('no hubs',
     lambda d: ph(d).update(hubs={}),
     "'phidgets.hubs' must name at least one hub"),
    ('hub serial not int',
     lambda d: ph(d)['hubs']['main'].update(serial='781882'),
     "'phidgets.hubs.main.serial' must be an integer, got str"),
    ('missing longterm',
     lambda d: ph(d).pop('longterm'),
     "missing required key 'phidgets.longterm'"),
    ('blank longterm directory',
     lambda d: ph(d)['longterm'].update(directory=''),
     "'phidgets.longterm.directory' must be a non-empty string"),
    ('summary interval negative',
     lambda d: ph(d)['longterm'].update(summary_interval_s=-1),
     "'phidgets.longterm.summary_interval_s' must be greater than zero, got -1"),
    # ---- purge_gate --------------------------------------------------------
    ('purge_gate not mapping',
     lambda d: ph(d).update(purge_gate=15),
     "'phidgets.purge_gate' must be a mapping, got int"),
    ('purge_gate unknown key',
     lambda d: gate(d).update(hold=15),
     "unknown key(s) hold in 'phidgets.purge_gate'"),
    ('purge_gate hold negative',
     lambda d: gate(d).update(hold_s=-1),
     "'phidgets.purge_gate.hold_s' must not be negative, got -1"),
    ('purge_gate hold bool',
     lambda d: gate(d).update(hold_s=True),
     "'phidgets.purge_gate.hold_s' must be a number, got bool"),
    ('purge_gate hold string',
     lambda d: gate(d).update(hold_s='15'),
     "'phidgets.purge_gate.hold_s' must be a number, got str"),
    ('purge_gate roles empty',
     lambda d: gate(d).update(transmission_roles=[]),
     "'phidgets.purge_gate.transmission_roles' must be a non-empty list of roles"),
    ('purge_gate roles not list',
     lambda d: gate(d).update(reflectance_roles='spectrometer'),
     "'phidgets.purge_gate.reflectance_roles' must be a non-empty list of roles"),
    ('purge_gate role unbound',
     lambda d: ph(d)['sensors'].pop('mirror'),
     "'phidgets.purge_gate.emission_roles' names 'mirror', which is not bound"),
    ('purge_gate role unknown',
     lambda d: gate(d).update(emission_roles=['chamber', 'detector']),
     "'phidgets.purge_gate.emission_roles' names 'detector', which is not bound"),
    ('purge_gate role twice',
     lambda d: gate(d).update(transmission_roles=['spectrometer', 'spectrometer']),
     "'phidgets.purge_gate.transmission_roles' lists a role twice"),
]


@pytest.mark.parametrize('mutate, match', [c[1:] for c in REJECT_CASES],
                         ids=[c[0] for c in REJECT_CASES])
def test_rejected(load, tmp_path, mutate, match):
    with pytest.raises(InstrumentConfigError) as info:
        load(mutate)
    message = str(info.value)
    assert match in message
    # Every message starts with the offending file so the user can find it.
    assert message.startswith(f"{tmp_path / 'instrument_config.yaml'}: ")


def test_disabled_section_still_validated(load):
    """A typo is caught at startup, not the day someone enables the sensors."""
    def mutate(d):
        ph(d).update(enabled=False)
        ph(d)['sensors']['room'].update(port=9)
    with pytest.raises(InstrumentConfigError, match=r"must be 0-5, got 9"):
        load(mutate)


# =============================================================================
# ============================ purge_gate_config ==============================
# =============================================================================
def _section(**overrides) -> dict:
    """A validated-looking phidgets section with all six roles bound."""
    sec = {
        'enabled': True,
        'sensors': {r: {'hub': 'main', 'port': i, 'unit': f'HUM-0{i + 1}'}
                    for i, r in enumerate(AIR_ROLES)},
    }
    sec.update(overrides)
    return sec


class TestPurgeGateConfig:
    @pytest.mark.parametrize('section', [None, {}, {'enabled': False, 'sensors': {}}])
    def test_absent_or_disabled_is_none(self, section):
        assert purge_gate_config(section) is None

    def test_defaults_when_gate_absent(self):
        out = purge_gate_config(_section())
        assert out == {'hold_s': float(PURGE_GATE_DEFAULTS['hold_s']),
                       **{k: PURGE_GATE_DEFAULTS[k] for k in PURGE_GATE_ROLE_KEYS.values()}}

    def test_defaults_match_documented_values(self):
        # Decided by the operator 2026-12-14; a change here is a behaviour change.
        assert PURGE_GATE_DEFAULTS == {
            'hold_s': 15,
            'transmission_roles': ['sample_compartment', 'spectrometer'],
            'reflectance_roles': ['spectrometer'],
            'emission_roles': ['chamber', 'mirror', 'spectrometer', 'sample_compartment'],
        }
        assert PURGE_GATE_ROLE_KEYS == {'Emission': 'emission_roles',
                                        'Transmission': 'transmission_roles',
                                        'Reflectance': 'reflectance_roles'}

    def test_empty_gate_mapping_gives_defaults(self):
        assert purge_gate_config(_section(purge_gate={})) == purge_gate_config(_section())
        assert purge_gate_config(_section(purge_gate=None)) == purge_gate_config(_section())

    def test_hold_s_is_float(self):
        out = purge_gate_config(_section(purge_gate={'hold_s': 30}))
        assert out['hold_s'] == 30.0
        assert isinstance(out['hold_s'], float)

    def test_default_lists_filtered_to_bound_roles_in_order(self):
        sec = _section()
        for role in ('mirror', 'sample_compartment'):
            sec['sensors'].pop(role)
        out = purge_gate_config(sec)
        assert out['emission_roles'] == ['chamber', 'spectrometer']
        assert out['transmission_roles'] == ['spectrometer']
        assert out['reflectance_roles'] == ['spectrometer']

    def test_default_list_may_end_up_empty(self):
        sec = _section()
        sec['sensors'] = {'room': sec['sensors']['room']}
        out = purge_gate_config(sec)
        assert all(out[k] == [] for k in PURGE_GATE_ROLE_KEYS.values())

    def test_explicit_lists_kept_and_copied(self):
        explicit = ['spectrometer', 'sample_compartment']
        out = purge_gate_config(_section(purge_gate={'reflectance_roles': explicit}))
        assert out['reflectance_roles'] == explicit
        assert out['reflectance_roles'] is not explicit
        # Other modes still get defaults.
        assert out['transmission_roles'] == PURGE_GATE_DEFAULTS['transmission_roles']

    def test_returned_lists_do_not_alias_defaults(self):
        out = purge_gate_config(_section())
        out['emission_roles'].append('room')
        assert 'room' not in PURGE_GATE_DEFAULTS['emission_roles']

    def test_from_loaded_example(self, load):
        out = purge_gate_config(load()['phidgets'])
        assert out['hold_s'] == 15.0
        assert out['emission_roles'] == ['chamber', 'mirror', 'spectrometer',
                                         'sample_compartment']
