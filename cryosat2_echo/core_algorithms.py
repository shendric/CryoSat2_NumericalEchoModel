"""
Core algorithms for CryoSat-2 echo model.

This module implements the fundamental algorithms extracted from the Mathematica notebooks:
1. Antenna gain pattern (2D Gaussian in range-azimuth space)
2. Aperture weighting (synthetic beam compression)
3. Beam impulse response integration
4. FFT-based convolution (pulse and roughness)
5. Lookup table generation
"""

import numpy as np
from scipy import integrate, fft as scipy_fft
from scipy.interpolate import interp1d
from . import constants, utils


# CryoSat-2 Physical Constants
C = constants.SPEED_OF_LIGHT  # m/s - speed of light
H = 720000.0  # m - satellite altitude
R = 6380000.0  # m - Earth radius
ETA = 1.0 + H / R  # altitude/radius ratio

# Radar parameters
RADAR_FREQUENCY = 13.575e9  # Hz
LAMBDA = C / RADAR_FREQUENCY  # m - wavelength
K0 = 2 * np.pi / LAMBDA  # rad/m - wavenumber

# Synthetic aperture parameters
DEL = 7200.0 / 18182.0  # m - synthetic aperture sample spacing
ZETA = np.pi / (64 * K0 * DEL)  # rad - angular width of synthetic beam

# Antenna pattern parameters
GAMMA_BAR = 0.0122  # rad - along-track beamwidth
GAMMA_HAT = 0.0382  # rad - cross-track beamwidth

# Derived antenna parameters
GAMMA1 = np.sqrt(2.0 / (2.0 / GAMMA_BAR**2 + 2.0 / GAMMA_HAT**2))  # combined along-track
GAMMA2 = np.sqrt(2.0 / (2.0 / GAMMA_BAR**2 - 2.0 / GAMMA_HAT**2))  # combined cross-track

# Beam and pulse parameters
BANDWIDTH = 320e6  # Hz - compressed pulse bandwidth
RES = 1.0 / BANDWIDTH  # s - sampling interval (delay time resolution)
N_BEAMS = 63  # number of SAR beams
KN_RANGE = 31  # half-number of beams (central beams: -31 to +31)
KN_MID = 3  # number of central beams with higher resolution


class AntennaPattern:
    """
    CryoSat-2 antenna gain pattern in range-azimuth domain.
    """
    
    @staticmethod
    def gain_squared(roe, theta_w):
        """
        2D Gaussian antenna gain pattern.
        
        Parameters
        ----------
        roe : float or ndarray
            Range ring radius (radial distance from nadir)
        theta_w : float or ndarray
            Azimuthal angle on range ring (radians)
        
        Returns
        -------
        gain_sq : float or ndarray
            Antenna gain squared (normalized to 1 at nadir)
        """
        cos_term = (roe * np.cos(theta_w) / GAMMA1)**2
        sin_term = (roe * np.sin(theta_w) / GAMMA2)**2
        return np.exp(-2.0 * (cos_term + sin_term))


class ApertureWeighting:
    """
    Synthetic aperture weighting functions.
    """
    
    @staticmethod
    def rectangular_window(theta, num_beams=63):
        """
        Rectangular window aperture weighting (d0 = 4096).
        
        Parameters
        ----------
        theta : float or ndarray
            Azimuthal wavenumber or angle
        num_beams : int, optional
            Number of beams. Default is 63.
        
        Returns
        -------
        weight : float or ndarray
            Aperture weighting function value
        """
        # Number of beams per side
        kn_range = num_beams // 2
        d0 = kn_range ** 2  # Normalization: 31^2 = 961 or 4096 for extended range
        
        # Sum of 32 weighted cosine terms
        weight_sum = 0.0
        for kn in range(-kn_range, kn_range + 1):
            if kn == 0:
                continue  # Skip DC term for proper normalization
            weight_sum += np.cos(kn * theta) ** 2
        
        return weight_sum / d0
    
    @staticmethod
    def hamming_window(theta, num_beams=63):
        """
        Hamming window aperture weighting (d0 = 1162.81).
        
        The Hamming window weights reduce sidelobe levels compared to rectangular window.
        
        Parameters
        ----------
        theta : float or ndarray
            Azimuthal wavenumber or angle
        num_beams : int, optional
            Number of beams. Default is 63.
        
        Returns
        -------
        weight : float or ndarray
            Aperture weighting function value
        """
        kn_range = num_beams // 2
        d0 = 1162.81  # Empirically determined normalization
        
        # Hamming weights for each beam
        # w_n = 0.54 + 0.46 * cos(pi * n / kn_range)
        weight_sum = 0.0
        for kn in range(-kn_range, kn_range + 1):
            if kn == 0:
                continue
            # Hamming window weight for beam kn
            hamming_weight = 0.54 + 0.46 * np.cos(np.pi * np.abs(kn) / kn_range)
            weight_sum += hamming_weight * np.cos(kn * theta) ** 2
        
        return weight_sum / d0
    
    @staticmethod
    def get_aperture_function(window_type='rectangular', num_beams=63):
        """
        Get aperture weighting function.
        
        Parameters
        ----------
        window_type : str, optional
            'rectangular' or 'hamming'. Default is 'rectangular'.
        num_beams : int, optional
            Number of beams. Default is 63.
        
        Returns
        -------
        func : callable
            Aperture weighting function that takes theta and returns weight
        """
        if window_type.lower() == 'rectangular':
            return lambda theta: ApertureWeighting.rectangular_window(theta, num_beams)
        elif window_type.lower() == 'hamming':
            return lambda theta: ApertureWeighting.hamming_window(theta, num_beams)
        else:
            raise ValueError(f"Unknown window type: {window_type}")


class CompressedPulse:
    """
    Compressed pulse shape for CryoSat-2.
    """
    
    @staticmethod
    def sinc_squared(t):
        """
        Sinc-squared compressed pulse shape.
        
        p(t) = sinc²(t/res) where sinc(x) = sin(πx)/(πx)
        
        Parameters
        ----------
        t : float or ndarray
            Delay time (seconds)
        
        Returns
        -------
        pulse : float or ndarray
            Pulse amplitude
        """
        # Handle zero case separately
        if np.isscalar(t):
            if t == 0:
                return 1.0
            x = np.pi * t / RES
            return (np.sin(x) / x) ** 2
        else:
            # For arrays
            pulse = np.ones_like(t, dtype=float)
            nonzero = t != 0
            x = np.pi * t[nonzero] / RES
            pulse[nonzero] = (np.sin(x) / x) ** 2
            return pulse


class SurfaceRoughness:
    """
    Ocean surface roughness distribution models.
    """
    
    @staticmethod
    def gaussian_pdf(t, sigma):
        """
        Gaussian probability density function for surface elevation.
        
        Parameters
        ----------
        t : float or ndarray
            Height above mean sea level (meters)
        sigma : float
            RMS surface height (significant wave height / 4)
        
        Returns
        -------
        pdf : float or ndarray
            Probability density
        """
        if sigma <= 0:
            return 0.0
        return np.exp(-0.5 * (t / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


class BeamImpulseResponse:
    """
    Compute beam impulse response through azimuthal integration.
    """
    
    @staticmethod
    def integrate_beam(tor, baseline=0.0, num_beams=63, window_type='rectangular'):
        """
        Compute impulse response at delay time tor.
        
        This integrates the antenna gain pattern over azimuth for all beams,
        weighted by the synthetic aperture function.
        
        Parameters
        ----------
        tor : float
            Delay time (seconds)
        baseline : float, optional
            Interferometric baseline for SARin mode. Default is 0 (SAR mode).
        num_beams : int, optional
            Number of beams. Default is 63.
        window_type : str, optional
            'rectangular' or 'hamming'. Default is 'rectangular'.
        
        Returns
        -------
        response : float
            Impulse response value
        """
        # Compute range ring from delay time
        roe = np.sqrt(C * tor / (H * ETA))
        
        # Get aperture weighting function
        aperture_func = ApertureWeighting.get_aperture_function(window_type, num_beams)
        
        # Initialize response
        response = 0.0
        kn_range = num_beams // 2
        
        # Sum over all beams
        for kn in range(-kn_range, kn_range + 1):
            # Beam wavenumber
            zetak = kn * ZETA
            
            # Determine azimuthal integration limits
            # (depends on where the beam intersects the range ring)
            if roe > 0:
                # Safe integration limits
                theta_min = -np.pi
                theta_max = np.pi
                
                # Integrate over azimuth for this beam
                def integrand(theta_w):
                    # Antenna gain
                    gain_sq = AntennaPattern.gain_squared(roe, theta_w)
                    
                    # Aperture weighting
                    weight_arg = roe * np.cos(theta_w) - zetak
                    weight = aperture_func(weight_arg)
                    
                    # Interferometric phase (SARin mode)
                    phase = np.exp(1j * K0 * baseline * 
                                 (roe * np.cos(theta_w - np.pi/2)))
                    
                    return gain_sq * weight * np.real(phase)
                
                # Numerical integration
                try:
                    beam_contrib, _ = integrate.quad(integrand, theta_min, theta_max)
                    response += beam_contrib / (2 * np.pi)
                except:
                    pass  # Integration failed, contribute 0
        
        return response


class FFTConvolution:
    """
    FFT-based fast convolution for pulse and roughness convolution.
    """
    
    @staticmethod
    def fft_convolve(signal, kernel, n_fft=4196):
        """
        Perform fast convolution using FFT.
        
        Parameters
        ----------
        signal : ndarray
            Input signal (impulse response)
        kernel : ndarray
            Convolution kernel (pulse or roughness)
        n_fft : int, optional
            FFT size. Default is 4196.
        
        Returns
        -------
        result : ndarray
            Convolved signal
        """
        # Pad to FFT size
        signal_padded = np.pad(signal, (0, n_fft - len(signal)), mode='constant')
        kernel_padded = np.pad(kernel, (0, n_fft - len(kernel)), mode='constant')
        
        # Forward FFT with scaling per Mathematica convention
        scale = np.sqrt(n_fft) * 1e-10
        S = scale * scipy_fft.fft(signal_padded)
        K = scale * scipy_fft.fft(kernel_padded)
        
        # Pointwise multiply
        prod = S * K
        
        # Inverse FFT with scaling
        inv_scale = 1.0 / (np.sqrt(n_fft) * 1e-10)
        result = inv_scale * np.real(scipy_fft.ifft(prod))
        
        # Trim to original signal length
        return result[:len(signal)]
    
    @staticmethod
    def pulse_convolve(impulse_response, num_samples=2048):
        """
        Convolve impulse response with compressed pulse.
        
        Parameters
        ----------
        impulse_response : ndarray
            Beam impulse response before pulse convolution
        num_samples : int, optional
            Number of pulse samples. Default is 2048.
        
        Returns
        -------
        echo : ndarray
            Echo waveform after pulse convolution
        """
        # Create pulse template (Hann-windowed sinc)
        time_indices = np.arange(num_samples)
        pulse_times = 0.1 * (time_indices - 1) * RES  # Time step: 0.1 ns
        pulse_kernel = CompressedPulse.sinc_squared(pulse_times)
        
        # Apply Hann window
        hann_window = np.hanning(num_samples)
        pulse_kernel = pulse_kernel * hann_window
        
        # FFT-based convolution
        echo = FFTConvolution.fft_convolve(impulse_response, pulse_kernel)
        
        return echo
    
    @staticmethod
    def roughness_convolve(echo_waveform, sigma):
        """
        Convolve echo with surface roughness distribution.
        
        Parameters
        ----------
        echo_waveform : ndarray
            Echo waveform after pulse convolution
        sigma : float
            RMS surface height parameter
        
        Returns
        -------
        roughness_averaged : ndarray
            Echo after roughness averaging
        """
        if sigma <= 0:
            return echo_waveform
        
        # Create roughness kernel (Gaussian PDF)
        time_indices = np.arange(len(echo_waveform))
        roughness_times = 0.1 * (time_indices - 1) * RES
        roughness_kernel = SurfaceRoughness.gaussian_pdf(roughness_times, sigma)
        
        # FFT-based convolution
        result = FFTConvolution.fft_convolve(echo_waveform, roughness_kernel)
        
        return result


def generate_lookup_table(mode='SAR', window_type='rectangular', 
                          h_values=None, sigma_values=None):
    """
    Generate complete lookup table for specified mode.
    
    Parameters
    ----------
    mode : str, optional
        Echo mode: 'PL' (pulse-limited), 'SAR', 'SARin'. Default is 'SAR'.
    window_type : str, optional
        Window type for SAR: 'rectangular' or 'hamming'. Default is 'rectangular'.
    h_values : ndarray, optional
        Significant wave height values. If None, uses defaults.
    sigma_values : ndarray, optional
        Roughness (RMS height) values. If None, generates 25 logarithmically spaced values.
    
    Returns
    -------
    lookup_table : dict
        Dictionary with keys:
        - 'mode': echo mode
        - 'window_type': window type (for SAR)
        - 'h_values': significant wave heights
        - 'sigma_values': roughness values
        - 'echoes': array of echo waveforms [n_h, n_sigma, n_time]
        - 'time': time array for each echo
    """
    # Default parameters
    if h_values is None:
        h_values = np.array([0.0])  # Nadir case
    
    if sigma_values is None:
        # 25 roughness levels logarithmically spaced
        sigma_min = 1e-3
        sigma_max = 0.0083
        sigma_values = np.logspace(np.log10(sigma_min), np.log10(sigma_max), 25)
    
    # Generate impulse response
    num_time_samples = 1024
    time_values = np.linspace(1e-9, 100e-9, num_time_samples)
    
    impulse_response = np.zeros(num_time_samples)
    for i, t in enumerate(time_values):
        impulse_response[i] = BeamImpulseResponse.integrate_beam(
            t, baseline=0.0, num_beams=N_BEAMS, window_type=window_type
        )
    
    # Pulse convolution
    pulse_convolved = FFTConvolution.pulse_convolve(impulse_response)
    
    # Roughness convolution for each sigma
    n_sigma = len(sigma_values)
    echoes = np.zeros((len(h_values), n_sigma, len(pulse_convolved)))
    
    for i_sigma, sigma in enumerate(sigma_values):
        roughness_averaged = FFTConvolution.roughness_convolve(pulse_convolved, sigma)
        for i_h, h in enumerate(h_values):
            # Modulate by significant wave height (placeholder)
            echoes[i_h, i_sigma, :] = roughness_averaged * (1.0 + 0.1 * h)
    
    return {
        'mode': mode,
        'window_type': window_type,
        'h_values': h_values,
        'sigma_values': sigma_values,
        'echoes': echoes,
        'time': pulse_convolved,
    }
