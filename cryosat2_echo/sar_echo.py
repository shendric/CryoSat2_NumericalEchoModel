"""
Synthetic Aperture Radar (SAR) Echo Model

This module implements the SAR echo model for CryoSat-2.

In SAR mode, the satellite uses synthetic aperture processing to achieve much higher
spatial resolution along-track compared to pulse-limited (PL) mode. Multiple pulses
are coherently combined as the satellite moves, effectively creating a larger antenna.
"""

import numpy as np
from scipy import signal, integrate
from . import constants, utils


class SARParameters:
    """
    Parameters for SAR altimeter model.
    """
    def __init__(self, num_beams=None, window_type='rectangular'):
        """
        Initialize SAR parameters.
        
        Parameters
        ----------
        num_beams : int, optional
            Number of SAR beams. Default is 63.
        window_type : str, optional
            Window function for beam weighting: 'rectangular', 'hamming', 'hann'.
            Default is 'rectangular'.
        """
        self.num_beams = num_beams or constants.SAR_BEAM_COUNT
        self.window_type = window_type
        self.pulse_duration = constants.PULSE_DURATION_DEFAULT
        self.radar_frequency = constants.RADAR_FREQUENCY_KA_BAND
        self.radar_wavelength = constants.RADAR_WAVELENGTH_KA_BAND
        self.beam_angle_step = constants.SAR_BEAM_ANGLE_STEP


class SARBeam:
    """
    Represents a single SAR beam.
    """
    def __init__(self, beam_index, params):
        """
        Initialize SAR beam.
        
        Parameters
        ----------
        beam_index : int
            Index of this beam (0 to num_beams-1)
        params : SARParameters
            SAR parameters
        """
        self.beam_index = beam_index
        self.params = params
        
        # Compute beam direction
        center_beam = params.num_beams // 2
        self.beam_angle = (beam_index - center_beam) * params.beam_angle_step


class SARModel:
    """
    Synthetic Aperture Radar echo model.
    
    Computes SAR waveforms by incoherently combining echoes from multiple beams.
    """
    
    def __init__(self, params=None):
        """
        Initialize SAR echo model.
        
        Parameters
        ----------
        params : SARParameters, optional
            SAR parameters. If None, uses defaults.
        """
        self.params = params or SARParameters()
    
    def compute_echo(self, significant_wave_height, incidence_angle, 
                     num_gates=None, gate_duration=None):
        """
        Compute SAR echo waveform.
        
        Parameters
        ----------
        significant_wave_height : float
            Significant wave height (m)
        incidence_angle : float
            Incidence angle (degrees)
        num_gates : int, optional
            Number of time gates. If None, uses default.
        gate_duration : float, optional
            Duration of each gate (s). If None, computed from pulse duration.
        
        Returns
        -------
        echo : ndarray
            SAR echo waveform power vs. time gate
        time_gates : ndarray
            Time corresponding to each gate
        """
        if num_gates is None:
            num_gates = constants.DEFAULT_NUM_GATES
        
        if gate_duration is None:
            gate_duration = self.params.pulse_duration / num_gates
        
        # Time array for gates
        time_gates = np.arange(num_gates) * gate_duration
        
        # Compute SAR echo by combining beam echoes
        echo = np.zeros(num_gates)
        
        # Get window weights for beams
        window = utils.get_window(self.params.window_type, self.params.num_beams, 
                                  normalized=True)
        
        # Incoherently combine echoes from all beams
        for beam_idx in range(self.params.num_beams):
            beam = SARBeam(beam_idx, self.params)
            beam_echo = self._compute_beam_echo(significant_wave_height, 
                                               incidence_angle,
                                               beam.beam_angle, 
                                               time_gates)
            # Weight by window function and add incoherently
            weight = window[beam_idx]
            echo += weight * beam_echo ** 2
        
        # Take square root to get amplitude
        echo = np.sqrt(echo) if np.min(echo) >= 0 else echo
        
        return echo, time_gates
    
    def _compute_beam_echo(self, h, incidence_angle, beam_angle, time_gates):
        """
        Compute echo from a single beam using physical algorithms from Mathematica code.
        
        This implements the actual SAR echo generation algorithm:
        1. Compute impulse response through azimuthal integration of antenna gain
        2. Convolve with compressed pulse shape
        3. Average over surface roughness distribution
        
        Parameters
        ----------
        h : float
            Significant wave height (m)
        incidence_angle : float
            Incidence angle (degrees)
        beam_angle : float
            Beam direction angle (degrees)
        time_gates : ndarray
            Time gate array
        
        Returns
        -------
        beam_echo : ndarray
            Echo values from this beam
        """
        from . import core_algorithms
        
        # Convert time gates to delay times (in seconds)
        # Time gates are uniform samples
        min_time = time_gates[0] if len(time_gates) > 0 else 0.0
        max_time = time_gates[-1] if len(time_gates) > 0 else 1e-6
        
        # Create denser time array for computation (improves accuracy)
        n_comp = max(len(time_gates) * 2, 256)
        tor_array = np.linspace(min_time, max_time, n_comp)
        
        # Compute impulse response (antenna + aperture weighting + beam integration)
        # This is the critical step that determines beam shape
        impulse_response = np.zeros(len(tor_array))
        
        for i, tor in enumerate(tor_array):
            # Only compute for positive times
            if tor > 0:
                # Use core_algorithms to compute beam impulse response
                # This includes antenna gain pattern integration
                impulse_response[i] = core_algorithms.BeamImpulseResponse.integrate_beam(
                    tor, 
                    baseline=0.0,  # SAR mode (no interferometry)
                    num_beams=self.params.num_beams,
                    window_type=self.params.window_type
                )
        
        # Convolve with compressed pulse shape
        # The pulse shape determines the time resolution
        pulse_response = core_algorithms.FFTConvolution.pulse_convolve(
            impulse_response, 
            num_samples=len(impulse_response)
        )
        
        # Average over surface roughness distribution
        # This accounts for scattering from an undulating sea surface
        sigma = h / 4.0  # RMS surface height from significant wave height
        
        # Gaussian surface roughness averaging
        roughness_response = np.zeros_like(pulse_response)
        
        # Numerical integration over roughness using Gaussian quadrature-like approach
        # Sample surface elevation distribution
        n_height_samples = 20
        height_values = np.linspace(-3 * sigma, 3 * sigma, n_height_samples)
        height_weights = core_algorithms.SurfaceRoughness.gaussian_pdf(height_values, sigma)
        height_weights = height_weights / np.sum(height_weights)  # Normalize
        
        for height, weight in zip(height_values, height_weights):
            # Time shift due to surface elevation
            # Higher surfaces -> earlier echo time
            # Approximate effect: shift echo by height-dependent delay
            delay_time = height / constants.SPEED_OF_LIGHT
            delay_samples = int(delay_time / (tor_array[1] - tor_array[0]) if len(tor_array) > 1 else 0)
            
            if delay_samples == 0:
                # No significant shift, add directly
                roughness_response += weight * pulse_response
            else:
                # Shift echo and add
                shifted = np.roll(pulse_response, delay_samples)
                # Zero out wrapped-around values
                if delay_samples > 0:
                    shifted[:delay_samples] = 0
                elif delay_samples < 0:
                    shifted[delay_samples:] = 0
                roughness_response += weight * shifted
        
        # Interpolate back to original time gate resolution
        # Create interpolation function
        from scipy.interpolate import interp1d
        
        # Only interpolate for valid (non-zero) response range
        valid_idx = roughness_response > 0
        if np.any(valid_idx):
            # Get valid time-response pairs
            valid_times = tor_array[valid_idx]
            valid_response = roughness_response[valid_idx]
            
            if len(valid_times) > 1:
                # Create interpolation function
                f_interp = interp1d(valid_times, valid_response, 
                                   kind='linear', 
                                   bounds_error=False, 
                                   fill_value=0.0)
                
                # Evaluate at original time gate locations
                beam_echo = f_interp(time_gates)
            else:
                # Only one valid point, use constant
                beam_echo = np.full_like(time_gates, valid_response[0])
        else:
            # No valid response, return zeros
            beam_echo = np.zeros_like(time_gates)
        
        # Ensure non-negative (physical constraint)
        beam_echo = np.maximum(beam_echo, 0.0)
        
        # Apply beam-angle-dependent gain reduction
        # Beams off-nadir have reduced sensitivity
        beam_angle_rad = np.radians(beam_angle)
        # Approximate antenna gain pattern at beam angle
        beam_gain_factor = np.exp(-0.5 * (beam_angle_rad / 0.015) ** 2)  # Gaussian falloff
        beam_gain_factor = np.maximum(beam_gain_factor, 0.01)  # Ensure non-zero
        
        beam_echo = beam_echo * beam_gain_factor
        
        return beam_echo


def generate_sar_lookup_table(h_values, phi_values=None, num_beams=None, 
                              window_type='rectangular', num_gates=None):
    """
    Generate lookup table for SAR mode.
    
    Parameters
    ----------
    h_values : ndarray
        Array of significant wave height values
    phi_values : ndarray, optional
        Array of azimuth angle values. If None, only nadir (phi=0) is computed.
    num_beams : int, optional
        Number of SAR beams. If None, uses default.
    window_type : str, optional
        Window function type: 'rectangular', 'hamming', 'hann'. Default is 'rectangular'.
    num_gates : int, optional
        Number of time gates. If None, uses default.
    
    Returns
    -------
    lookup_table : dict
        Dictionary with lookup table data
        - 'h': h_values used
        - 'phi': phi_values used (or [0] if None)
        - 'echoes': array of echoes
        - 'time_gates': time gate array
        - 'num_beams': number of beams used
        - 'window_type': window type used
    """
    if num_gates is None:
        num_gates = constants.DEFAULT_NUM_GATES
    
    if phi_values is None:
        phi_values = np.array([0.0])  # Only nadir
    
    if num_beams is None:
        num_beams = constants.SAR_BEAM_COUNT
    
    params = SARParameters(num_beams=num_beams, window_type=window_type)
    model = SARModel(params)
    
    echoes = np.zeros((len(h_values), len(phi_values), num_gates))
    
    for i, h in enumerate(h_values):
        for j, phi in enumerate(phi_values):
            echo, time_gates = model.compute_echo(h, phi, num_gates)
            echoes[i, j, :] = echo
    
    return {
        'h': h_values,
        'phi': phi_values,
        'echoes': echoes,
        'time_gates': time_gates,
        'num_beams': num_beams,
        'window_type': window_type,
    }


def save_lookup_table(lookup_table, filename):
    """
    Save SAR lookup table to file.
    
    Parameters
    ----------
    lookup_table : dict
        Lookup table dictionary
    filename : str
        Output filename
    """
    # This will be implemented to match the Mathematica format
    raise NotImplementedError("Save lookup table functionality to be implemented")


def load_lookup_table(filename):
    """
    Load SAR lookup table from file.
    
    Parameters
    ----------
    filename : str
        Input filename
    
    Returns
    -------
    lookup_table : dict
        Loaded lookup table dictionary
    """
    # This will be implemented to match the Mathematica format
    raise NotImplementedError("Load lookup table functionality to be implemented")
