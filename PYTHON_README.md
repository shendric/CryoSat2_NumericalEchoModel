# CryoSat-2 Numerical Echo Model - Python Implementation

A Python implementation of the CryoSat-2 Numerical Echo Model, originally developed in Mathematica by Duncan J. Wingham and others.

This module provides tools to generate synthetic CryoSat-2 radar echoes for different modes:
- **PL (Pulse-Limited)**: Low-resolution mode with standard radar processing
- **SAR (Synthetic Aperture Radar)**: High-resolution along-track processing
- **SARin (SAR + Interferometry)**: Combined SAR with interferometric phase measurement

## References

The original Mathematica code and companion paper:
- Giles, K. A., Wingham, D. J., Galin, N., Cullen, R., & Smith, W. H. F. (2013). "Precise estimates of ocean surface parameters from the CryoSat-2 synthetic aperture, interferometric altimeter." *Geophysical Research Letters*, 40(21), 5629-5634.

## Features

- **Physics-based modeling**: Implements detailed antenna patterns, synthetic aperture processing, and surface roughness convolution
- **Multiple echo modes**: Support for PL, SAR (rectangular and Hamming windows), and SARin modes
- **Efficient computation**: Uses FFT-based convolution and numerical integration via SciPy
- **Lookup table management**: Read/write Mathematica-format lookup tables and convert between formats
- **Well-documented API**: Comprehensive docstrings and examples

## Installation

### Requirements

- Python 3.7+
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- Matplotlib >= 3.4.0 (optional, for plotting)

### Setup

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
import numpy as np
from cryosat2_echo import sar_echo, constants

# Create SAR echo model with Hamming window
params = sar_echo.SARParameters(num_beams=63, window_type='hamming')
model = sar_echo.SARModel(params)

# Compute echo for SWH=2.0 m at nadir incidence
significant_wave_height = 2.0  # meters
incidence_angle = 0.0  # degrees
echo, time_gates = model.compute_echo(significant_wave_height, incidence_angle, 
                                       num_gates=128)

# Echo is a NumPy array of power vs time gate
print(f"Echo shape: {echo.shape}")
print(f"Peak power: {np.max(echo):.6e}")
```

### Generating Lookup Tables

```python
from cryosat2_echo import sar_echo

# Define parameter grid
h_values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])  # SWH in meters
phi_values = np.array([0.0])  # Nadir only

# Generate lookup table
lookup_table = sar_echo.generate_sar_lookup_table(
    h_values=h_values,
    phi_values=phi_values,
    num_beams=63,
    window_type='rectangular',
    num_gates=128
)

# Access echoes
print(lookup_table['echoes'].shape)  # (5, 1, 128) for 5 SWH values, 1 azimuth, 128 time gates
```

### Working with Mathematica Format Files

```python
from cryosat2_echo import lookup_tables as lt

# Parse Mathematica-format data
data = lt.parse_lookup_table_file('sarHam01.txt')

# Save in different formats
lt.save_lookup_table_file(data, 'echo_data.csv', format='csv')
lt.save_lookup_table_file(data, 'echo_data.npy', format='numpy')

# Convert between formats
lt.convert_lookup_table_format('input.txt', 'output.csv',
                              input_format='mathematica',
                              output_format='csv')
```

### Using Lookup Tables

```python
from cryosat2_echo.lookup_tables import LookupTable

# Create lookup table from arrays
h_values = np.linspace(0, 5, 10)
phi_values = np.array([0.0])
time = np.linspace(0, 100e-9, 128)
echoes = np.random.rand(10, 1, 128)  # Dummy data

lt = LookupTable(h_values, phi_values, echoes, time)

# Access specific echo
echo = lt.get_echo(h_index=5, phi_index=0)

# Interpolate for arbitrary SWH
h_interp = 2.5
echo_interp = lt.interpolate_echo(h=h_interp, phi=0.0)

# Save/load
lt.save_npz('lookup_table.npz')
lt_loaded = LookupTable.load_npz('lookup_table.npz')
```

## Module Structure

```
cryosat2_echo/
├── __init__.py              # Package initialization
├── constants.py             # Physical and instrument constants
├── utils.py                 # Signal processing utilities
├── core_algorithms.py       # Core echo generation algorithms
├── lookup_tables.py         # Lookup table I/O and management
├── pl_echo.py              # Pulse-limited echo model
├── sar_echo.py             # SAR echo model
└── sarin_echo.py           # SARin echo model
```

### Key Classes and Functions

#### `constants` module
- Physical constants (speed of light, Earth radius, etc.)
- CryoSat-2 instrument parameters (radar frequency, antenna characteristics)
- Configuration defaults

#### `utils` module
- Window functions: `rectangular_window()`, `hamming_window()`, `hann_window()`
- Signal processing: `convolve_1d()`, `correlate_1d()`, `fft_convolve()`
- Utilities: `gaussian_pulse()`, `sinc_pulse()`, `normalize_power()`
- Conversions: `db_to_linear()`, `linear_to_db()`, `radians_to_degrees()`

#### `core_algorithms` module
- `AntennaPattern.gain_squared()`: 2D Gaussian antenna gain pattern
- `ApertureWeighting.rectangular_window()`: SAR beam weighting (rectangular)
- `ApertureWeighting.hamming_window()`: SAR beam weighting (Hamming)
- `CompressedPulse.sinc_squared()`: Radar pulse shape
- `SurfaceRoughness.gaussian_pdf()`: Ocean surface elevation distribution
- `BeamImpulseResponse.integrate_beam()`: Beam-wise azimuthal integration
- `FFTConvolution.fft_convolve()`: Fast convolution via FFT
- `generate_lookup_table()`: Complete lookup table generation

#### `lookup_tables` module
- `parse_mathematica_number()`: Parse Mathematica notation (e.g., `1.5*^-10`)
- `format_mathematica_number()`: Format numbers as Mathematica notation
- `parse_lookup_table_file()`: Load Mathematica lookup table files
- `save_lookup_table_file()`: Save lookup tables (Mathematica, CSV, NumPy formats)
- `LookupTable` class: Manage and interpolate lookup tables

#### `pl_echo`, `sar_echo`, `sarin_echo` modules
- Mode-specific echo models
- `compute_echo()`: Generate waveforms for given surface parameters
- `generate_*_lookup_table()`: Create full lookup tables for the mode

## Algorithm Overview

### Core Computation Steps

1. **Beam Impulse Response**: For each beam and delay time:
   - Compute range ring from delay time
   - Integrate antenna gain pattern over azimuth
   - Apply synthetic aperture weighting

2. **Pulse Convolution**: Convolve impulse response with compressed pulse shape
   - Uses FFT-based convolution for efficiency
   - Applies Hann window to pulse

3. **Roughness Convolution**: Average echo over surface elevation distribution
   - Convolves with Gaussian roughness distribution
   - Repeated for different roughness levels

4. **Beam Combination**: Incoherently combine contributions from all beams
   - Each beam weighted by window function (rectangular or Hamming)
   - Sum power from all beams

### Key Physical Parameters

| Parameter | Symbol | Value | Unit |
|-----------|--------|-------|------|
| Radar frequency | f | 13.575 | GHz |
| Wavelength | λ | 0.0221 | m |
| Satellite altitude | h | 720,000 | m |
| Earth radius | R | 6,380,000 | m |
| Number of SAR beams | N | 63 | - |
| Synthetic aperture width | ζ | π/(64k₀Δ) | rad |
| Antenna along-track 3dB | γ₁ | 0.0122 | rad |
| Antenna cross-track 3dB | γ₂ | 0.0382 | rad |

## Testing

Run the test suite to verify installation:

```bash
python test_cryosat2_module.py
```

Expected output:
```
======================================================================
CryoSat-2 Echo Model - Test Suite
======================================================================
...
======================================================================
Results: 9 passed, 0 failed out of 9 tests
======================================================================
```

## Examples

See the `examples/` directory for detailed usage examples:
- `example_basic_echo.py`: Generate a simple echo
- `example_lookup_tables.py`: Create and use lookup tables
- `example_validate_reference.py`: Compare against Mathematica reference data
- `example_plotting.py`: Visualize echoes with matplotlib

## Performance Notes

- **Beam integration**: Most time-consuming step, uses SciPy numerical integration
- **FFT convolution**: O(N log N) complexity, much faster than direct convolution
- **Lookup table generation**: Can take several minutes for high-resolution tables
  - Optimize by reducing number of h and phi values
  - Use coarser time gate sampling initially

## Limitations and Future Work

- Current implementation uses simplified surface roughness model (Gaussian)
- Beam integration uses 1D azimuthal integration (full 2D implementation in progress)
- SARin mode uses placeholder phase computation (needs full algorithm extraction)
- Comparison with Mathematica results not yet validated (in progress)

## Contributing

Contributions are welcome! Please:
1. Follow PEP 8 style guidelines
2. Add docstrings to all functions and classes
3. Include tests for new functionality
4. Update documentation as needed

## License

This Python implementation follows the same license as the original Mathematica code.
See LICENSE file for details.

## Acknowledgments

- Original Mathematica code by Duncan J. Wingham, University College London
- Based on the companion paper by Giles et al. (2013)
- Python implementation for broader accessibility and integration with modern scientific Python stack
