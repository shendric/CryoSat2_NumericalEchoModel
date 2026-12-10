"""
Physical and instrument constants for CryoSat-2 echo model.

This module defines constants related to the CryoSat-2 satellite radar altimeter,
including radar wavelength, beam characteristics, pulse parameters, and other
physical constants used in echo modeling.
"""

import numpy as np

# Physical Constants
SPEED_OF_LIGHT = 299792458.0  # m/s - speed of light in vacuum
PI = np.pi

# CryoSat-2 Radar Parameters
# Transmitter frequency
RADAR_FREQUENCY_KA_BAND = 13.575e9  # Hz - Ka-band frequency
RADAR_WAVELENGTH_KA_BAND = SPEED_OF_LIGHT / RADAR_FREQUENCY_KA_BAND  # m

# Pulse parameters
PULSE_DURATION_DEFAULT = 20e-6  # s - standard pulse duration (20 microseconds)

# Antenna and beam parameters
# These define the antenna pattern and beam characteristics
ANTENNA_GAIN_MIN = 36.0  # dB - minimum antenna gain
ANTENNA_3DB_BEAMWIDTH = 1.1  # degrees - 3dB beamwidth

# SAR mode parameters
SAR_BEAM_COUNT = 63  # number of beams in SAR mode
SAR_BEAM_ANGLE_STEP = 0.286  # degrees - angular spacing between beams (approximately)

# Integration and numerical parameters
DEFAULT_NUM_GATES = 128  # default number of time gates for echo
DEFAULT_NUM_RANGE_BINS = 512  # default number of range bins
DEFAULT_WAVEFORM_SAMPLES = 1024  # default number of waveform samples

# Window parameters
WINDOW_TYPE_RECTANGULAR = 'rectangular'
WINDOW_TYPE_HAMMING = 'hamming'
WINDOW_TYPE_HANN = 'hann'

# Default configuration
DEFAULT_WINDOW_TYPE = WINDOW_TYPE_RECTANGULAR
DEFAULT_SAR_WINDOW_TYPE = WINDOW_TYPE_HAMMING

# Numerical precision parameters
NUMERICAL_PRECISION = 1e-14  # relative tolerance for numerical comparisons
INTEGRATION_TOLERANCE = 1e-10  # tolerance for numerical integration

# Physical surface parameters for testing
# These are typical values used in examples
DEFAULT_SEA_STATE = 'moderate'  # 'calm', 'moderate', 'rough'
DEFAULT_INCIDENCE_ANGLE = 2.5  # degrees - nominal nadir-looking angle
DEFAULT_SIGNIFICANT_WAVE_HEIGHT = 2.0  # m - typical SWH

# Echo model modes
MODE_PULSE_LIMITED = 'PL'
MODE_SAR = 'SAR'
MODE_SARIN = 'SARin'
MODE_SAR_HAMMING = 'SAR_Hamming'

# Lookup table configuration
LOOKUP_TABLE_NUM_POINTS = 128  # typical number of points in lookup tables
LOOKUP_TABLE_H_RANGE = [0, 2]  # range of h values (significant wave height)
LOOKUP_TABLE_PHI_RANGE = [-np.pi, np.pi]  # full range of azimuth angles

# Constants related to mathematical functions
EARTH_RADIUS = 6371000.0  # m - Earth's mean radius
