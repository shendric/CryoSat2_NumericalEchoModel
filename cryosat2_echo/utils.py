"""
Utility functions for CryoSat-2 echo modeling.

This module provides signal processing utilities including window functions,
FFT operations, convolution, interpolation, and other mathematical operations
used throughout the echo model.
"""

import numpy as np
from scipy import signal, interpolate, integrate
from . import constants


def rectangular_window(N, normalized=False):
    """
    Create a rectangular (uniform) window.
    
    Parameters
    ----------
    N : int
        Length of the window
    normalized : bool, optional
        If True, normalize the window to unit sum. Default is False.
    
    Returns
    -------
    window : ndarray
        Rectangular window of length N
    """
    window = np.ones(N)
    if normalized:
        window = window / np.sum(window)
    return window


def hamming_window(N, normalized=False):
    """
    Create a Hamming window.
    
    The Hamming window is defined as:
    w(n) = 0.54 - 0.46 * cos(2*pi*n / (N-1))
    
    Parameters
    ----------
    N : int
        Length of the window
    normalized : bool, optional
        If True, normalize the window to unit sum. Default is False.
    
    Returns
    -------
    window : ndarray
        Hamming window of length N
    """
    window = signal.windows.hamming(N)
    if normalized:
        window = window / np.sum(window)
    return window


def hann_window(N, normalized=False):
    """
    Create a Hann (Hanning) window.
    
    Parameters
    ----------
    N : int
        Length of the window
    normalized : bool, optional
        If True, normalize the window to unit sum. Default is False.
    
    Returns
    -------
    window : ndarray
        Hann window of length N
    """
    window = signal.windows.hann(N)
    if normalized:
        window = window / np.sum(window)
    return window


def get_window(window_type, N, normalized=False):
    """
    Get a window function of specified type.
    
    Parameters
    ----------
    window_type : str
        Type of window: 'rectangular', 'hamming', 'hann'
    N : int
        Length of the window
    normalized : bool, optional
        If True, normalize the window to unit sum. Default is False.
    
    Returns
    -------
    window : ndarray
        Window function of specified type and length
    
    Raises
    ------
    ValueError
        If window_type is not recognized
    """
    window_type = window_type.lower()
    
    if window_type == 'rectangular':
        return rectangular_window(N, normalized)
    elif window_type == 'hamming':
        return hamming_window(N, normalized)
    elif window_type == 'hann':
        return hann_window(N, normalized)
    else:
        raise ValueError(f"Unknown window type: {window_type}")


def convolve_1d(signal_x, kernel, mode='same'):
    """
    Perform 1D convolution.
    
    Parameters
    ----------
    signal_x : ndarray
        Input signal
    kernel : ndarray
        Convolution kernel
    mode : str, optional
        Convolution mode: 'full', 'same', 'valid'. Default is 'same'.
    
    Returns
    -------
    result : ndarray
        Convolved signal
    """
    return signal.convolve(signal_x, kernel, mode=mode)


def correlate_1d(signal_x, kernel, mode='same'):
    """
    Perform 1D correlation.
    
    Parameters
    ----------
    signal_x : ndarray
        Input signal
    kernel : ndarray
        Correlation kernel
    mode : str, optional
        Correlation mode: 'full', 'same', 'valid'. Default is 'same'.
    
    Returns
    -------
    result : ndarray
        Correlated signal
    """
    return signal.correlate(signal_x, kernel, mode=mode)


def fft_convolve(signal_x, kernel):
    """
    Perform convolution using FFT (more efficient for large signals).
    
    Parameters
    ----------
    signal_x : ndarray
        Input signal
    kernel : ndarray
        Convolution kernel
    
    Returns
    -------
    result : ndarray
        Convolved signal (same length as signal_x)
    """
    # Pad to avoid circular convolution artifacts
    N = len(signal_x) + len(kernel) - 1
    result = signal.fftconvolve(signal_x, kernel, mode='same')
    return result


def gaussian_pulse(t, fc, bw, amplitude=1.0):
    """
    Generate a Gaussian-modulated pulse.
    
    Parameters
    ----------
    t : ndarray
        Time array
    fc : float
        Center frequency
    bw : float
        Bandwidth
    amplitude : float, optional
        Pulse amplitude. Default is 1.0.
    
    Returns
    -------
    pulse : ndarray
        Gaussian pulse
    """
    # Gaussian envelope centered at t=0
    sigma = 1.0 / (2 * np.pi * bw)
    envelope = amplitude * np.exp(-t**2 / (2 * sigma**2))
    
    # Modulate with carrier frequency
    pulse = envelope * np.cos(2 * np.pi * fc * t)
    
    return pulse


def sinc_pulse(t, duration, amplitude=1.0):
    """
    Generate a sinc pulse (rectangular spectrum).
    
    Parameters
    ----------
    t : ndarray
        Time array
    duration : float
        Pulse duration
    amplitude : float, optional
        Pulse amplitude. Default is 1.0.
    
    Returns
    -------
    pulse : ndarray
        Sinc pulse
    """
    # Avoid divide by zero
    t_safe = np.where(t == 0, 1e-16, t)
    bw = 1.0 / duration
    
    pulse = amplitude * np.sinc(bw * t_safe)
    
    return pulse


def integrate_product(f1, f2, x, method='trapezoidal'):
    """
    Integrate the product of two functions over x.
    
    Parameters
    ----------
    f1, f2 : ndarray
        Function values at sample points
    x : ndarray
        Sample points (should have same length as f1 and f2)
    method : str, optional
        Integration method: 'trapezoidal', 'simps'. Default is 'trapezoidal'.
    
    Returns
    -------
    integral : float
        Result of integration
    """
    if method == 'trapezoidal':
        # Use trapezoid for newer NumPy, fall back to trapz for older versions
        try:
            return np.trapezoid(f1 * f2, x)
        except AttributeError:
            return np.trapz(f1 * f2, x)
    elif method == 'simps':
        return integrate.simps(f1 * f2, x)
    else:
        raise ValueError(f"Unknown integration method: {method}")


def interpolate_1d(x, y, x_new, kind='cubic', fill_value='extrapolate'):
    """
    Interpolate 1D data.
    
    Parameters
    ----------
    x : ndarray
        Original x coordinates
    y : ndarray
        Original y values
    x_new : ndarray
        New x coordinates for interpolation
    kind : str, optional
        Type of interpolation: 'linear', 'cubic', 'quadratic'. Default is 'cubic'.
    fill_value : str or float, optional
        How to handle extrapolation. Default is 'extrapolate'.
    
    Returns
    -------
    y_new : ndarray
        Interpolated y values
    """
    if kind == 'linear':
        f = interpolate.interp1d(x, y, kind='linear', fill_value=fill_value, bounds_error=False)
    elif kind == 'cubic':
        f = interpolate.interp1d(x, y, kind='cubic', fill_value=fill_value, bounds_error=False)
    elif kind == 'quadratic':
        f = interpolate.interp1d(x, y, kind='quadratic', fill_value=fill_value, bounds_error=False)
    else:
        f = interpolate.interp1d(x, y, kind=kind, fill_value=fill_value, bounds_error=False)
    
    return f(x_new)


def normalize_power(signal_x):
    """
    Normalize signal to unit power.
    
    Parameters
    ----------
    signal_x : ndarray
        Input signal
    
    Returns
    -------
    normalized : ndarray
        Normalized signal (unit power)
    """
    power = np.sum(np.abs(signal_x)**2) / len(signal_x)
    if power > 0:
        return signal_x / np.sqrt(power)
    return signal_x


def normalize_amplitude(signal_x, peak_value=1.0):
    """
    Normalize signal to specified peak amplitude.
    
    Parameters
    ----------
    signal_x : ndarray
        Input signal
    peak_value : float, optional
        Desired peak value. Default is 1.0.
    
    Returns
    -------
    normalized : ndarray
        Normalized signal
    """
    peak = np.max(np.abs(signal_x))
    if peak > 0:
        return signal_x * (peak_value / peak)
    return signal_x


def db_to_linear(db_value):
    """
    Convert dB value to linear.
    
    Parameters
    ----------
    db_value : float
        Value in dB
    
    Returns
    -------
    linear_value : float
        Value in linear scale
    """
    return 10.0 ** (db_value / 10.0)


def linear_to_db(linear_value):
    """
    Convert linear value to dB.
    
    Parameters
    ----------
    linear_value : float
        Value in linear scale
    
    Returns
    -------
    db_value : float
        Value in dB
    """
    if linear_value <= 0:
        return -np.inf
    return 10.0 * np.log10(linear_value)


def radians_to_degrees(radians):
    """
    Convert radians to degrees.
    
    Parameters
    ----------
    radians : float or ndarray
        Angle in radians
    
    Returns
    -------
    degrees : float or ndarray
        Angle in degrees
    """
    return radians * 180.0 / np.pi


def degrees_to_radians(degrees):
    """
    Convert degrees to radians.
    
    Parameters
    ----------
    degrees : float or ndarray
        Angle in degrees
    
    Returns
    -------
    radians : float or ndarray
        Angle in radians
    """
    return degrees * np.pi / 180.0
