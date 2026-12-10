"""
CryoSat-2 Numerical Echo Model

A Python implementation of the CryoSat-2 pulse-limited (PL), SAR, and SARin echo models.

This module provides tools for generating synthetic CryoSat-2 radar echoes and lookup tables,
based on the Mathematica implementation by Duncan J. Wingham et al.

References:
    Giles, K. A., Wingham, D. J., Galin, N., Cullen, R., & Smith, W. H. F. (2013).
    Precise estimates of ocean surface parameters from the CryoSat-2 synthetic aperture,
    interferometric altimeter. Geophysical Research Letters, 40(21), 5629-5634.
"""

__version__ = "0.1.0"
__author__ = "Python Implementation (original Mathematica code by Duncan J. Wingham)"

from . import constants
from . import utils
from . import core_algorithms
from . import lookup_tables
from . import pl_echo
from . import sar_echo
from . import sarin_echo

__all__ = [
    'constants',
    'utils',
    'core_algorithms',
    'lookup_tables',
    'pl_echo',
    'sar_echo',
    'sarin_echo',
]
