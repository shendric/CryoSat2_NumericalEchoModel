"""
Lookup table I/O utilities for CryoSat-2 echo models.

This module provides functions to read and write lookup tables in the Mathematica format,
as well as convert between different formats.
"""

import numpy as np
import re
from pathlib import Path


def parse_mathematica_number(s):
    """
    Parse a Mathematica-format floating-point number.
    
    Mathematica uses scientific notation like 3.7773123373429947*^-11 instead of 3.7773123373429947e-11.
    
    Parameters
    ----------
    s : str
        Mathematica number string
    
    Returns
    -------
    value : float
        Parsed floating-point value
    """
    # Replace Mathematica's *^ with e
    s = s.replace('*^', 'e')
    return float(s)


def format_mathematica_number(value, precision=16):
    """
    Format a Python float in Mathematica notation.
    
    Parameters
    ----------
    value : float
        Value to format
    precision : int, optional
        Number of significant digits. Default is 16.
    
    Returns
    -------
    formatted : str
        Mathematica-format number string
    """
    if value == 0:
        return "0.0"
    
    # Format with specified precision
    formatted = f"{value:.{precision}e}"
    
    # Replace e with Mathematica notation *^
    formatted = formatted.replace('e', '*^')
    
    return formatted


def parse_lookup_table_file(filename):
    """
    Parse a lookup table file in Mathematica format.
    
    The file should contain a Mathematica list of numbers:
    {num1, num2, num3, ...}
    
    Parameters
    ----------
    filename : str or Path
        Input filename
    
    Returns
    -------
    data : ndarray
        Parsed numerical data
    """
    with open(filename, 'r') as f:
        content = f.read()
    
    # Remove brackets and whitespace
    content = content.strip()
    if content.startswith('{'):
        content = content[1:]
    if content.endswith('}'):
        content = content[:-1]
    
    # Split by comma
    numbers = content.split(',')
    
    # Parse each number
    data = []
    for num_str in numbers:
        num_str = num_str.strip()
        if num_str:
            try:
                value = parse_mathematica_number(num_str)
                data.append(value)
            except (ValueError, AttributeError):
                # Skip unparseable numbers
                pass
    
    return np.array(data)


def save_lookup_table_file(data, filename, format='mathematica'):
    """
    Save lookup table to file.
    
    Parameters
    ----------
    data : ndarray or list
        Numerical data to save
    filename : str or Path
        Output filename
    format : str, optional
        Output format: 'mathematica', 'csv', 'numpy'. Default is 'mathematica'.
    
    Raises
    ------
    ValueError
        If format is not recognized
    """
    data = np.asarray(data)
    
    if format.lower() == 'mathematica':
        # Format as Mathematica list
        formatted_numbers = [format_mathematica_number(x) for x in data.flat]
        content = '{' + ', '.join(formatted_numbers) + '}'
        
        with open(filename, 'w') as f:
            f.write(content)
    
    elif format.lower() == 'csv':
        # Save as CSV
        np.savetxt(filename, data.reshape(-1, 1), delimiter=',', fmt='%.16e')
    
    elif format.lower() == 'numpy':
        # Save as NumPy binary
        np.save(filename, data)
    
    else:
        raise ValueError(f"Unknown format: {format}")


def load_lookup_table_mathematica(filename):
    """
    Load lookup table from Mathematica format file.
    
    Assumes the file contains a list of time-delay/power pairs or similar data.
    
    Parameters
    ----------
    filename : str or Path
        Input filename
    
    Returns
    -------
    data : dict
        Dictionary with keys:
        - 'raw': raw parsed data array
        - 'time': time values (if 2D input, first column)
        - 'power': power values (if 2D input, second column)
    """
    data = parse_lookup_table_file(filename)
    
    # Determine if data is 1D or 2D
    if data.ndim == 1:
        return {'raw': data}
    elif data.ndim == 2 and data.shape[1] == 2:
        return {
            'raw': data,
            'time': data[:, 0],
            'power': data[:, 1],
        }
    else:
        return {'raw': data}


def convert_lookup_table_format(input_file, output_file, 
                                input_format='mathematica', output_format='csv'):
    """
    Convert lookup table between formats.
    
    Parameters
    ----------
    input_file : str or Path
        Input filename
    output_file : str or Path
        Output filename
    input_format : str, optional
        Input format: 'mathematica', 'csv', 'numpy'. Default is 'mathematica'.
    output_format : str, optional
        Output format: 'mathematica', 'csv', 'numpy'. Default is 'csv'.
    """
    # Load data
    if input_format.lower() == 'mathematica':
        data = parse_lookup_table_file(input_file)
    elif input_format.lower() == 'csv':
        data = np.loadtxt(input_file, delimiter=',')
    elif input_format.lower() == 'numpy':
        data = np.load(input_file)
    else:
        raise ValueError(f"Unknown input format: {input_format}")
    
    # Save data
    save_lookup_table_file(data, output_file, format=output_format)


class LookupTable:
    """
    Lookup table for CryoSat-2 echoes.
    
    Stores echo waveforms indexed by surface parameters (SWH, azimuth angle, etc.)
    with efficient interpolation.
    """
    
    def __init__(self, h_values, phi_values, echoes, time_gates):
        """
        Initialize lookup table.
        
        Parameters
        ----------
        h_values : ndarray
            Significant wave height values
        phi_values : ndarray
            Azimuth angle values
        echoes : ndarray
            Echo waveforms [n_h, n_phi, n_time]
        time_gates : ndarray
            Time corresponding to each gate
        """
        self.h_values = np.asarray(h_values)
        self.phi_values = np.asarray(phi_values)
        self.echoes = np.asarray(echoes)
        self.time_gates = np.asarray(time_gates)
        
        # Validate dimensions
        assert self.echoes.shape[0] == len(self.h_values), "Mismatch in h dimension"
        assert self.echoes.shape[1] == len(self.phi_values), "Mismatch in phi dimension"
        assert self.echoes.shape[2] == len(self.time_gates), "Mismatch in time dimension"
    
    def get_echo(self, h_index, phi_index):
        """
        Get echo waveform for specified indices.
        
        Parameters
        ----------
        h_index : int
            Index into h_values
        phi_index : int
            Index into phi_values
        
        Returns
        -------
        echo : ndarray
            Echo waveform at specified indices
        """
        return self.echoes[h_index, phi_index, :]
    
    def interpolate_echo(self, h, phi):
        """
        Interpolate echo for arbitrary h and phi values.
        
        Parameters
        ----------
        h : float
            Significant wave height
        phi : float
            Azimuth angle
        
        Returns
        -------
        echo : ndarray
            Interpolated echo waveform
        """
        from scipy.interpolate import griddata
        
        # Create meshgrid of known points
        h_grid, phi_grid = np.meshgrid(self.h_values, self.phi_values, indexing='ij')
        
        # Reshape for griddata
        points = np.column_stack([h_grid.ravel(), phi_grid.ravel()])
        
        # For each time gate, interpolate
        echo_interp = np.zeros(len(self.time_gates))
        for i_time in range(len(self.time_gates)):
            values = self.echoes[:, :, i_time].ravel()
            echo_interp[i_time] = griddata(points, values, ([h], [phi]), method='cubic')[0]
        
        return echo_interp
    
    def to_dict(self):
        """
        Convert lookup table to dictionary.
        
        Returns
        -------
        dict_repr : dict
            Dictionary representation
        """
        return {
            'h_values': self.h_values,
            'phi_values': self.phi_values,
            'echoes': self.echoes,
            'time_gates': self.time_gates,
        }
    
    @classmethod
    def from_dict(cls, data):
        """
        Create lookup table from dictionary.
        
        Parameters
        ----------
        data : dict
            Dictionary with keys: 'h_values', 'phi_values', 'echoes', 'time_gates'
        
        Returns
        -------
        lookup_table : LookupTable
            Initialized lookup table
        """
        return cls(data['h_values'], data['phi_values'], data['echoes'], data['time_gates'])
    
    def save_npz(self, filename):
        """
        Save lookup table to NumPy .npz file.
        
        Parameters
        ----------
        filename : str or Path
            Output filename
        """
        np.savez(filename,
                 h_values=self.h_values,
                 phi_values=self.phi_values,
                 echoes=self.echoes,
                 time_gates=self.time_gates)
    
    @classmethod
    def load_npz(cls, filename):
        """
        Load lookup table from NumPy .npz file.
        
        Parameters
        ----------
        filename : str or Path
            Input filename
        
        Returns
        -------
        lookup_table : LookupTable
            Loaded lookup table
        """
        data = np.load(filename)
        return cls(data['h_values'], data['phi_values'], 
                   data['echoes'], data['time_gates'])
