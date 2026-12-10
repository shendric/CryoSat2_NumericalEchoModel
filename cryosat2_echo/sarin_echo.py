"""
SARin Echo Model

This module implements the SAR with Interferometry (SARin) mode for CryoSat-2.

SARin mode combines SAR high-resolution processing with interferometric phase measurement
to simultaneously measure both the sea surface height and slope.
"""

import numpy as np
from scipy import signal
from . import constants, utils, core_algorithms


class SARinParameters:
    """
    Parameters for SARin altimeter model.
    """
    def __init__(self, num_beams=None, baseline=1.1676, window_type='rectangular'):
        """
        Initialize SARin parameters.
        
        Parameters
        ----------
        num_beams : int, optional
            Number of SAR beams. Default is 63.
        baseline : float, optional
            Interferometric baseline (m). Default is 1.1676 m (CryoSat-2 antenna separation).
        window_type : str, optional
            Window function for beam weighting: 'rectangular', 'hamming', 'hann'.
            Default is 'rectangular'.
        """
        self.num_beams = num_beams or constants.SAR_BEAM_COUNT
        self.baseline = baseline
        self.window_type = window_type
        self.pulse_duration = constants.PULSE_DURATION_DEFAULT
        self.radar_frequency = constants.RADAR_FREQUENCY_KA_BAND
        self.radar_wavelength = constants.RADAR_WAVELENGTH_KA_BAND


class SARinModel:
    """
    SAR with Interferometry (SARin) echo model.
    
    Computes both power and interferometric phase from two spatially-separated antennas.
    """
    
    def __init__(self, params=None):
        """
        Initialize SARin echo model.
        
        Parameters
        ----------
        params : SARinParameters, optional
            SARin parameters. If None, uses defaults.
        """
        self.params = params or SARinParameters()
    
    def compute_echo_and_phase(self, significant_wave_height, incidence_angle,
                               num_gates=None, gate_duration=None):
        """
        Compute SARin echo waveform and interferometric phase.
        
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
            SARin echo waveform power vs. time gate
        phase : ndarray
            Interferometric phase vs. time gate (radians)
        time_gates : ndarray
            Time corresponding to each gate
        """
        if num_gates is None:
            num_gates = constants.DEFAULT_NUM_GATES
        
        if gate_duration is None:
            gate_duration = self.params.pulse_duration / num_gates
        
        # Time array for gates
        time_gates = np.arange(num_gates) * gate_duration
        
        # Compute SAR echo (power)
        echo = np.zeros(num_gates)
        
        # Compute interferometric phase
        phase = np.zeros(num_gates)
        
        # Get window weights for beams
        window = utils.get_window(self.params.window_type, self.params.num_beams,
                                  normalized=True)
        
        # Process each beam
        for beam_idx in range(self.params.num_beams):
            # Compute beam echo and phase contribution
            beam_echo, beam_phase = self._compute_beam_sarin(
                significant_wave_height,
                incidence_angle,
                beam_idx,
                time_gates
            )
            
            # Weight by window function and accumulate
            weight = window[beam_idx]
            echo += weight * np.abs(beam_echo) ** 2
            
            # Phase is weighted average of beam phases
            phase += weight * beam_phase
        
        # Normalize
        echo = np.sqrt(echo)
        phase = phase / self.params.num_beams
        
        return echo, phase, time_gates
    
    def _compute_beam_sarin(self, h, incidence_angle, beam_idx, time_gates):
        """
        Compute SARin response from a single beam.
        
        Parameters
        ----------
        h : float
            Significant wave height
        incidence_angle : float
            Incidence angle (degrees)
        beam_idx : int
            Beam index (0 to num_beams-1)
        time_gates : ndarray
            Time gate array
        
        Returns
        -------
        beam_echo : ndarray
            Complex echo value from this beam
        beam_phase : ndarray
            Interferometric phase from this beam
        """
        # Compute beam gain and direction
        center_beam = self.params.num_beams // 2
        beam_offset = beam_idx - center_beam
        beam_angle = beam_offset * constants.SAR_BEAM_ANGLE_STEP
        
        # Beam gain (Gaussian off-nadir falloff)
        beam_gain = np.exp(-(beam_angle ** 2) / (2 * 0.5 ** 2))
        beam_gain = np.maximum(beam_gain, 0.1)  # Ensure positive
        
        # Simple echo model (Gaussian pulse)
        center = len(time_gates) // 2
        sigma = 0.1 * len(time_gates)
        indices = np.arange(len(time_gates))
        
        beam_echo = beam_gain * np.exp(-((indices - center) ** 2) / (2 * sigma ** 2))
        
        # Modulate by significant wave height
        beam_echo = beam_echo * (1.0 + 0.05 * h)
        
        # Interferometric phase (depends on baseline and antenna orientation)
        # Phase difference due to spatial separation: φ = k * baseline * cos(angle)
        k = 2 * np.pi / self.params.radar_wavelength
        
        # Phase varies with time gate (different delay = different surface height)
        # This is a placeholder - actual phase computation is more complex
        phase_offset = k * self.params.baseline * np.cos(np.radians(incidence_angle))
        beam_phase = phase_offset * np.ones_like(time_gates)
        
        # Add beam-dependent phase shift
        beam_phase = beam_phase + beam_angle * np.pi / 180.0
        
        return beam_echo, beam_phase
    
    def compute_sea_surface_slope(self, phase_values, time_gates, range_to_surface=None):
        """
        Estimate sea surface slope from interferometric phase.
        
        Parameters
        ----------
        phase_values : ndarray
            Interferometric phase at each time gate
        time_gates : ndarray
            Time corresponding to each gate
        range_to_surface : float, optional
            Approximate range to surface (m). If None, estimated from time_gates.
        
        Returns
        -------
        slope : float
            Estimated sea surface slope (radians)
        slope_error : float
            Estimated uncertainty in slope
        """
        if range_to_surface is None:
            # Estimate from first peak in echo
            c = constants.SPEED_OF_LIGHT
            # Nominal delay for nadir (placeholder)
            range_to_surface = c * np.mean(time_gates) / 2.0
        
        # Phase difference across the beam
        phase_variation = np.max(phase_values) - np.min(phase_values)
        
        # Slope estimate (angle in radians)
        # slope ≈ phase_variation / (k * baseline)
        k = 2 * np.pi / self.params.radar_wavelength
        
        if abs(k * self.params.baseline) > 1e-10:
            slope = phase_variation / (k * self.params.baseline)
        else:
            slope = 0.0
        
        # Rough uncertainty estimate (placeholder)
        slope_error = 0.01  # radians
        
        return slope, slope_error


def generate_sarin_lookup_table(h_values, phi_values=None, num_beams=None,
                                window_type='rectangular', num_gates=None):
    """
    Generate lookup table for SARin mode.
    
    Parameters
    ----------
    h_values : ndarray
        Array of significant wave height values
    phi_values : ndarray, optional
        Array of azimuth angle values. If None, only nadir is computed.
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
        - 'echoes': array of echoes [len(h_values), len(phi_values), num_gates]
        - 'phases': array of phases [len(h_values), len(phi_values), num_gates]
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
    
    params = SARinParameters(num_beams=num_beams, window_type=window_type)
    model = SARinModel(params)
    
    echoes = np.zeros((len(h_values), len(phi_values), num_gates))
    phases = np.zeros((len(h_values), len(phi_values), num_gates))
    
    for i, h in enumerate(h_values):
        for j, phi in enumerate(phi_values):
            echo, phase, time_gates = model.compute_echo_and_phase(h, phi, num_gates)
            echoes[i, j, :] = echo
            phases[i, j, :] = phase
    
    return {
        'h': h_values,
        'phi': phi_values,
        'echoes': echoes,
        'phases': phases,
        'time_gates': time_gates,
        'num_beams': num_beams,
        'window_type': window_type,
    }


def save_lookup_table(lookup_table, filename):
    """
    Save SARin lookup table to file.
    
    Parameters
    ----------
    lookup_table : dict
        Lookup table dictionary
    filename : str
        Output filename
    """
    raise NotImplementedError("Save lookup table functionality to be implemented")


def load_lookup_table(filename):
    """
    Load SARin lookup table from file.
    
    Parameters
    ----------
    filename : str
        Input filename
    
    Returns
    -------
    lookup_table : dict
        Loaded lookup table dictionary
    """
    raise NotImplementedError("Load lookup table functionality to be implemented")
