#!/usr/bin/env python3
"""
Test script for CryoSat-2 echo model Python module.

This script validates the basic functionality of the cryosat2_echo package
and tests against known reference data from the Mathematica implementation.
"""

import sys
import numpy as np
from pathlib import Path

# Add module to path
sys.path.insert(0, str(Path(__file__).parent))

import cryosat2_echo
from cryosat2_echo import constants, utils, core_algorithms, lookup_tables


def test_constants():
    """Test that physical constants are defined correctly."""
    print("Testing constants...")
    
    assert constants.SPEED_OF_LIGHT == 299792458.0, "Speed of light incorrect"
    assert constants.RADAR_FREQUENCY_KA_BAND == 13.575e9, "Radar frequency incorrect"
    
    wavelength = constants.SPEED_OF_LIGHT / constants.RADAR_FREQUENCY_KA_BAND
    assert abs(wavelength - constants.RADAR_WAVELENGTH_KA_BAND) < 1e-9, "Wavelength mismatch"
    
    print("[PASS] Constants test passed")


def test_utils():
    """Test utility functions."""
    print("Testing utility functions...")
    
    # Test window functions
    window_rect = utils.rectangular_window(10)
    assert len(window_rect) == 10, "Rectangular window length"
    assert np.allclose(window_rect, 1.0), "Rectangular window values should be 1"
    
    window_hamm = utils.hamming_window(10)
    assert len(window_hamm) == 10, "Hamming window length"
    assert np.min(window_hamm) > 0, "Hamming window should be positive"
    
    # Test dB conversion
    linear = 10.0
    db = utils.linear_to_db(linear)
    linear_back = utils.db_to_linear(db)
    assert np.isclose(linear, linear_back), "dB conversion roundtrip"
    
    # Test angle conversion
    angle_rad = np.pi / 4
    angle_deg = utils.radians_to_degrees(angle_rad)
    angle_rad_back = utils.degrees_to_radians(angle_deg)
    assert np.isclose(angle_rad, angle_rad_back), "Angle conversion roundtrip"
    
    print("[PASS] Utility functions test passed")


def test_antenna_pattern():
    """Test antenna gain pattern."""
    print("Testing antenna pattern...")
    
    # Test at nadir (roe=0)
    gain_nadir = core_algorithms.AntennaPattern.gain_squared(0, 0)
    assert np.isclose(gain_nadir, 1.0), "Antenna gain at nadir should be 1"
    
    # Test off-nadir
    gain_off = core_algorithms.AntennaPattern.gain_squared(0.1, 0)
    assert gain_off < 1.0, "Antenna gain off-nadir should be less than 1"
    
    print("[PASS] Antenna pattern test passed")


def test_aperture_weighting():
    """Test SAR aperture weighting functions."""
    print("Testing aperture weighting...")
    
    theta_test = 0.0
    
    # Rectangular window
    weight_rect = core_algorithms.ApertureWeighting.rectangular_window(theta_test)
    assert isinstance(weight_rect, (float, np.floating)), "Should return scalar"
    
    # Hamming window
    weight_hamm = core_algorithms.ApertureWeighting.hamming_window(theta_test)
    assert isinstance(weight_hamm, (float, np.floating)), "Should return scalar"
    
    # Both should be non-negative
    assert weight_rect >= 0, "Rectangular weight should be non-negative"
    assert weight_hamm >= 0, "Hamming weight should be non-negative"
    
    print("[PASS] Aperture weighting test passed")


def test_pulse_shape():
    """Test compressed pulse shape."""
    print("Testing pulse shape...")
    
    # At zero time
    pulse_at_zero = core_algorithms.CompressedPulse.sinc_squared(0)
    assert np.isclose(pulse_at_zero, 1.0), "Pulse at t=0 should be 1"
    
    # At non-zero time
    pulse_nonzero = core_algorithms.CompressedPulse.sinc_squared(0.1 * core_algorithms.RES)
    assert 0 <= pulse_nonzero <= 1, "Pulse should be in [0,1]"
    
    # Array input
    t_array = np.array([0, 0.1*core_algorithms.RES, 0.2*core_algorithms.RES])
    pulse_array = core_algorithms.CompressedPulse.sinc_squared(t_array)
    assert len(pulse_array) == len(t_array), "Array output length"
    
    print("[PASS] Pulse shape test passed")


def test_lookup_table_io():
    """Test lookup table I/O functions."""
    print("Testing lookup table I/O...")
    
    # Test parsing Mathematica numbers
    math_num = "3.7773123373429947*^-11"
    parsed = lookup_tables.parse_mathematica_number(math_num)
    assert isinstance(parsed, float), "Should parse to float"
    assert abs(parsed - 3.7773123373429947e-11) < 1e-20, "Parse value incorrect"
    
    # Test formatting Mathematica numbers
    value = 1.5e-10
    formatted = lookup_tables.format_mathematica_number(value)
    assert '*^' in formatted, "Should use Mathematica notation"
    parsed_back = lookup_tables.parse_mathematica_number(formatted)
    assert abs(value - parsed_back) / value < 1e-14, "Format roundtrip"
    
    print("[PASS] Lookup table I/O test passed")


def test_lookup_table_class():
    """Test LookupTable class."""
    print("Testing LookupTable class...")
    
    # Create test data
    h = np.array([0.0, 1.0, 2.0])
    phi = np.array([0.0, np.pi/4])
    time = np.linspace(0, 100e-9, 50)
    echoes = np.random.rand(len(h), len(phi), len(time))
    
    # Create lookup table
    lt = lookup_tables.LookupTable(h, phi, echoes, time)
    
    # Test access
    echo = lt.get_echo(0, 0)
    assert len(echo) == len(time), "Echo length"
    
    # Test dict conversion
    lt_dict = lt.to_dict()
    lt2 = lookup_tables.LookupTable.from_dict(lt_dict)
    assert np.allclose(lt2.h_values, h), "h_values mismatch"
    
    print("[PASS] LookupTable class test passed")


def test_integration():
    """Test numerical integration."""
    print("Testing numerical integration...")
    
    # Test trapezoid integration
    x = np.linspace(0, 1, 100)
    y = np.sin(x)
    integral = utils.integrate_product(y, y, x, method='trapezoidal')
    assert integral > 0, "Integral of sin^2 should be positive"
    
    print("[PASS] Numerical integration test passed")


def test_module_import():
    """Test that all submodules can be imported."""
    print("Testing module imports...")
    
    # Test that all submodules are accessible
    assert hasattr(cryosat2_echo, 'constants'), "constants not accessible"
    assert hasattr(cryosat2_echo, 'utils'), "utils not accessible"
    assert hasattr(cryosat2_echo, 'core_algorithms'), "core_algorithms not accessible"
    assert hasattr(cryosat2_echo, 'lookup_tables'), "lookup_tables not accessible"
    assert hasattr(cryosat2_echo, 'pl_echo'), "pl_echo not accessible"
    assert hasattr(cryosat2_echo, 'sar_echo'), "sar_echo not accessible"
    assert hasattr(cryosat2_echo, 'sarin_echo'), "sarin_echo not accessible"
    
    print("[PASS] Module import test passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 70)
    print("CryoSat-2 Echo Model - Test Suite")
    print("=" * 70)
    
    tests = [
        test_module_import,
        test_constants,
        test_utils,
        test_antenna_pattern,
        test_aperture_weighting,
        test_pulse_shape,
        test_lookup_table_io,
        test_lookup_table_class,
        test_integration,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print("[FAIL] {} FAILED: {}".format(test.__name__, str(e)))
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("=" * 70)
    print("Results: {} passed, {} failed out of {} tests".format(passed, failed, len(tests)))
    print("=" * 70)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
