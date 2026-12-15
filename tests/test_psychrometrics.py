"""
Unit tests for the psychrometric conversions in ``speclab.utils``:
``saturation_vapour_pressure_hpa``, ``dewpoint_c`` and ``absolute_humidity_gm3``.

The scalar versions were hand-verified in tools/phidgets/phidget_baseline.py
(2026-09-15) and vectorised into utils.  The Magnus/Sonntag form is checked
here against independent reference values for saturation vapour pressure over
liquid water (Murphy & Koop 2005, Q. J. R. Meteorol. Soc. 131, eq. 10), which
it reproduces to better than 0.5 % between -20 and +40 deg C, and against
exact identities of the formulae (Magnus A at 0 deg C, dewpoint = T at
saturation, inversion round trip).
"""
import warnings

import numpy as np
import pytest

from speclab.utils import absolute_humidity_gm3, dewpoint_c, saturation_vapour_pressure_hpa

# Murphy & Koop (2005) saturation vapour pressure over (supercooled) liquid, hPa.
MURPHY_KOOP_HPA = {
    -20.0: 1.2563,
    0.0: 6.1121,
    10.0: 12.282,
    20.0: 23.389,
    30.0: 42.467,
    40.0: 73.844,
}


# =============================================================================
# ======================= saturation_vapour_pressure_hpa ======================
# =============================================================================
class TestSaturationVapourPressure:
    def test_magnus_a_at_zero(self):
        assert saturation_vapour_pressure_hpa(0.0) == 6.112

    @pytest.mark.parametrize('temp_c, ref_hpa', MURPHY_KOOP_HPA.items())
    def test_reference_values(self, temp_c, ref_hpa):
        assert saturation_vapour_pressure_hpa(temp_c) == pytest.approx(ref_hpa, rel=5e-3)

    def test_monotonic_increasing(self):
        t = np.linspace(-40.0, 60.0, 201)
        assert np.all(np.diff(saturation_vapour_pressure_hpa(t)) > 0)

    def test_scalar_returns_python_float(self):
        assert type(saturation_vapour_pressure_hpa(20)) is float

    def test_array_shape_preserved(self):
        t = np.full((3, 4), 20.0)
        out = saturation_vapour_pressure_hpa(t)
        assert isinstance(out, np.ndarray)
        assert out.shape == (3, 4)

    def test_vectorised_matches_scalar(self):
        t = np.array(list(MURPHY_KOOP_HPA))
        expected = [saturation_vapour_pressure_hpa(float(x)) for x in t]
        np.testing.assert_array_equal(saturation_vapour_pressure_hpa(t), expected)

    def test_nan_propagates(self):
        assert np.isnan(saturation_vapour_pressure_hpa(np.nan))
        out = saturation_vapour_pressure_hpa(np.array([20.0, np.nan]))
        assert np.isfinite(out[0]) and np.isnan(out[1])


# =============================================================================
# ================================ dewpoint_c =================================
# =============================================================================
class TestDewpoint:
    @pytest.mark.parametrize('temp_c', [-20.0, 0.0, 21.5, 40.0])
    def test_saturation_gives_air_temperature(self, temp_c):
        assert dewpoint_c(100.0, temp_c) == pytest.approx(temp_c, abs=1e-10)

    @pytest.mark.parametrize('rh, temp_c', [(0.5, 21.0), (5.0, 20.0), (50.0, 20.0),
                                            (85.0, -5.0), (30.0, 35.0)])
    def test_inverts_vapour_pressure(self, rh, temp_c):
        # e(Td) = RH/100 * e(T) is the definition the Magnus inversion solves.
        td = dewpoint_c(rh, temp_c)
        ratio = saturation_vapour_pressure_hpa(td) / saturation_vapour_pressure_hpa(temp_c)
        assert 100.0 * ratio == pytest.approx(rh, rel=1e-10)

    def test_reference_value(self):
        # 20 deg C, 50 %RH: dewpoint 9.3 deg C in standard psychrometric tables.
        assert dewpoint_c(50.0, 20.0) == pytest.approx(9.3, abs=0.05)

    def test_below_air_temperature_when_unsaturated(self):
        rh = np.array([1.0, 10.0, 50.0, 99.0])
        assert np.all(dewpoint_c(rh, 22.0) < 22.0)

    def test_monotonic_in_rh(self):
        rh = np.linspace(0.1, 100.0, 500)
        assert np.all(np.diff(dewpoint_c(rh, 22.0)) > 0)

    @pytest.mark.parametrize('rh', [0.0, -0.5])
    def test_zero_or_negative_rh_is_nan_without_warning(self, rh):
        # RH = 0.000 is the normal reading in a purged volume (HUM1001 clips at 0).
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert np.isnan(dewpoint_c(rh, 21.0))

    def test_array_with_zeros_without_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = dewpoint_c(np.array([0.0, 50.0, 0.0]), 20.0)
        assert np.isnan(out[0]) and np.isnan(out[2])
        assert out[1] == pytest.approx(dewpoint_c(50.0, 20.0))

    @pytest.mark.parametrize('rh, temp_c', [(np.nan, 20.0), (50.0, np.nan)])
    def test_nan_input_is_nan(self, rh, temp_c):
        assert np.isnan(dewpoint_c(rh, temp_c))

    def test_broadcasting(self):
        rh = np.array([10.0, 50.0, 90.0])[:, None]
        t = np.array([0.0, 20.0])[None, :]
        out = dewpoint_c(rh, t)
        assert out.shape == (3, 2)
        assert out[1, 1] == pytest.approx(dewpoint_c(50.0, 20.0))

    def test_scalar_returns_python_float(self):
        assert type(dewpoint_c(50, 20)) is float
        assert type(dewpoint_c(0, 20)) is float


# =============================================================================
# =========================== absolute_humidity_gm3 ===========================
# =============================================================================
class TestAbsoluteHumidity:
    def test_ideal_gas_law(self):
        # rho_v = e / (R_v T), e in Pa, R_v = 461.5 J/(kg K), result in g/m^3.
        rh, t = 50.0, 20.0
        e_pa = rh / 100.0 * saturation_vapour_pressure_hpa(t) * 100.0
        expected = e_pa / (461.5 * (t + 273.15)) * 1000.0
        assert absolute_humidity_gm3(rh, t) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize('rh, temp_c, ref', [
        (100.0, 20.0, 17.3),   # saturation at 20 deg C, standard tables
        (50.0, 20.0, 8.65),
        (100.0, 0.0, 4.85),
    ])
    def test_reference_values(self, rh, temp_c, ref):
        assert absolute_humidity_gm3(rh, temp_c) == pytest.approx(ref, rel=1e-2)

    def test_zero_rh_is_zero(self):
        assert absolute_humidity_gm3(0.0, 21.0) == 0.0

    def test_linear_in_rh(self):
        rh = np.array([10.0, 20.0, 40.0])
        out = absolute_humidity_gm3(rh, 22.0)
        np.testing.assert_allclose(out / rh, out[0] / rh[0], rtol=1e-12)

    @pytest.mark.parametrize('rh, temp_c', [(np.nan, 20.0), (50.0, np.nan)])
    def test_nan_input_is_nan(self, rh, temp_c):
        assert np.isnan(absolute_humidity_gm3(rh, temp_c))

    def test_broadcasting_and_types(self):
        out = absolute_humidity_gm3(np.array([[0.0], [50.0]]), np.array([0.0, 20.0, 40.0]))
        assert out.shape == (2, 3)
        assert np.all(out[0] == 0.0)
        assert type(absolute_humidity_gm3(50, 20)) is float
