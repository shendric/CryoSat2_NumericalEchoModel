# CryoSat-2 Python Implementation - Implementation Guide

## Overview

This document describes the Python implementation of the CryoSat-2 Numerical Echo Model, originally developed in Mathematica. The goal was to create a production-quality Python module that accurately reproduces the echo waveforms computed by the Mathematica notebooks.

## Architecture

### Module Organization

```
cryosat2_echo/
├── __init__.py              # Package initialization and imports
├── constants.py             # Physical constants and instrument parameters
├── utils.py                 # General-purpose signal processing utilities
├── core_algorithms.py       # Core echo model algorithms
├── lookup_tables.py         # Lookup table I/O and management
├── pl_echo.py              # Pulse-limited echo model
├── sar_echo.py             # SAR (synthetic aperture radar) echo model
└── sarin_echo.py           # SARin (SAR + interferometry) echo model
```

### Design Principles

1. **Modularity**: Each component is independently testable
2. **Physics-based**: Algorithms closely follow the mathematical descriptions from the companion paper
3. **Efficiency**: Uses NumPy broadcasting and SciPy optimizations (FFT-based convolution)
4. **Compatibility**: Maintains compatibility with Mathematica data formats
5. **Documentation**: Comprehensive docstrings and type hints throughout

## Core Algorithms

### 1. Antenna Pattern (`AntennaPattern.gain_squared`)

**Purpose**: Models the 2D Gaussian antenna gain pattern in the range-azimuth domain.

**Mathematical basis**:
```
gain²(roe, θ_w) = exp[-2 * ((roe*cos(θ_w)/γ₁)² + (roe*sin(θ_w)/γ₂)²)]
```

Where:
- `roe`: Range ring radius (meters)
- `θ_w`: Azimuthal angle on the range ring
- `γ₁`, `γ₂`: Combined antenna beamwidths (along-track and cross-track)

**Implementation details**:
- Takes advantage of numpy vectorization for arrays
- Returns normalized gain (1.0 at nadir, decreases off-nadir)

### 2. Aperture Weighting

Two variants supported:

#### Rectangular Window (high resolution, high sidelobes)
```
d_rect(θ) = (1/d₀) * Σ cos²(k_n * θ)    where k_n ∈ {-31, ..., 31}
```
Normalization: d₀ = 4096

#### Hamming Window (wider beam, low sidelobes)
```
d_ham(θ) = (1/d₀) * Σ w_n * cos²(k_n * θ)
```
Hamming weights: w_n = 0.54 + 0.46 * cos(π|k_n|/31)
Normalization: d₀ ≈ 1162.81

**Purpose**: Applies synthetic aperture gain to transform from spatial domain to wavenumber domain, selectively weighting beams to shape the beam pattern.

### 3. Compressed Pulse Shape (`CompressedPulse.sinc_squared`)

**Purpose**: Models the matched-filter response of the radar receiver.

**Mathematical form**:
```
p(t) = sinc²(π*t/res) = [sin(π*t/res) / (π*t/res)]²
```

Where `res = 1/bandwidth ≈ 3.125 ns` (delay time resolution)

**Implementation details**:
- Vectorized to handle both scalar and array inputs
- Special handling for t=0 to avoid numerical division by zero
- Returns values in [0, 1]

### 4. Surface Roughness Distribution (`SurfaceRoughness.gaussian_pdf`)

**Purpose**: Models the probability distribution of ocean surface elevations.

**Mathematical form**:
```
p(ζ, σ) = (1/(σ√(2π))) * exp(-(1/2)(ζ/σ)²)
```

Where:
- `ζ`: Height above mean sea level (meters)
- `σ`: RMS surface height (significant wave height / 4)

**Purpose**: Roughness convolution averages the echo over different surface heights, introducing broadening.

### 5. Beam Integration (`BeamImpulseResponse.integrate_beam`)

**Purpose**: Computes the impulse response by integrating over azimuth for each beam and delay time.

**Algorithm**:
1. Convert delay time `t_or` to range ring radius: `roe = √(c*t_or/(h*η))`
2. For each beam with wavenumber `k_n`:
   - Compute azimuthal integration bounds based on beam position relative to range ring
   - Integrate antenna gain weighted by aperture function over azimuth
   - Apply interferometric phase (for SARin mode)
3. Sum contributions from all 63 beams

**Mathematical form**:
```
I[t_or] = Σ_{k_n} ∫ gain²(roe, θ_w) * d(roe*cos(θ_w) - k_n*ζ) * phase(θ_w) dθ_w / (2π)
```

**Implementation details**:
- Uses `scipy.integrate.quad` for 1D numerical integration
- Could be optimized with 2D integration for more accurate results
- Beam-specific integration limits reduce computation

### 6. FFT-Based Convolution

**Purpose**: Efficiently performs convolution with pulse and roughness kernels using the Fast Fourier Transform.

**Algorithm**:
1. Pad both signal and kernel to common FFT size (4196 samples)
2. Apply scaling factors per Mathematica convention:
   - Forward: scale = √N * 10⁻¹⁰
   - Inverse: scale = 1/(√N * 10⁻¹⁰)
3. FFT both signals
4. Pointwise multiply in frequency domain
5. Inverse FFT
6. Trim to original signal length

**Complexity**: O(N log N) vs O(N²) for direct convolution

**Implementation details**:
```python
S = √N * 1e-10 * FFT(signal)
K = √N * 1e-10 * FFT(kernel)
result = (1/(√N * 1e-10)) * IFFT(S * K)
```

### 7. Echo Generation Pipeline

**Complete flow**:
1. **Beam Integration**: Generate impulse response by integrating antenna pattern
2. **Pulse Convolution**: Convolve with sinc² pulse shape (Hann-windowed)
3. **Roughness Convolution**: Convolve with Gaussian roughness distribution
4. **Beam Combination**: For SAR mode:
   - Sum power contributions from all beams (incoherent combination)
   - Weight by window function (rectangular or Hamming)
5. **Output**: Echo waveform (power vs. time gate)

## Implementation Details

### Constants and Parameters

**CryoSat-2 Instrument:**
- Radar frequency: 13.575 GHz (Ku-band)
- Wavelength: 0.0221 m
- Satellite altitude: 720 km
- Compressed pulse bandwidth: 320 MHz
- Time resolution: 3.125 ns (10⁻⁹ s)
- Number of SAR beams: 63

**Antenna Parameters:**
- Along-track 3dB beamwidth (γ_bar): 0.0122 rad
- Cross-track 3dB beamwidth (γ_hat): 0.0382 rad
- Combined parameters derived from Gaussian antenna model

### Physical Constants

| Constant | Value | Unit |
|----------|-------|------|
| Speed of light | 299,792,458 | m/s |
| Earth radius | 6,380,000 | m |
| Altitude/radius factor η | 1.113 | - |

### Numerical Integration

**Method**: Adaptive Gauss-Kronrod via `scipy.integrate.quad`

**Parameters**:
- Relative tolerance: 1e-10 (default for scipy)
- Absolute tolerance: 1e-14
- Maximum subdivisions: 100 (default)

**Optimization notes**:
- Beam integration is the most computationally expensive step
- Could be parallelized across beams
- Could be sped up with Cython/Numba for critical sections

### FFT Implementation

**Library**: `scipy.fft` (or `numpy.fft` for older versions)

**FFT Size**: 4196 samples
- Chosen to minimize wraparound artifacts in convolution
- Must be large enough for both pulse and roughness kernels

**Numerical Precision**:
- Scaling factors chosen to maintain precision
- Scientific notation: 1e-10 scale factor prevents overflow/underflow

## Data Formats

### Lookup Table Format (Mathematica)

**File format**: Mathematica list of numbers
```
{3.77731e-11, 4.25480e-11, 4.85388e-11, ...}
```

**Number notation**: `a.bbbbb*^-11` (Mathematica) ↔ `a.bbbbb e-11` (Python)

**Conversion functions**:
- `parse_mathematica_number()`: Convert to float
- `format_mathematica_number()`: Convert from float

### Lookup Table Structure

**Organization**:
```python
lookup_table = {
    'h_values': array([0.0, 1.0, 2.0, ...]),      # SWH (m)
    'phi_values': array([0.0, π/4, ...]),         # Azimuth angle (rad)
    'echoes': array(shape=[n_h, n_phi, n_time]),  # Power values
    'time_gates': array([0, dt, 2*dt, ...]),      # Time for each gate
}
```

**Access patterns**:
- Direct indexing: `lt['echoes'][h_idx, phi_idx, time_idx]`
- Interpolation: `lt.interpolate_echo(h, phi)` for arbitrary values

### Output Formats Supported

1. **Mathematica** (.txt): `{1.5*^-10, 2.3*^-11, ...}`
2. **CSV**: Standard comma-separated values
3. **NumPy** (.npy/.npz): Binary NumPy format for efficiency

## Validation Strategy

### Unit Tests

**Coverage**:
- Window functions (shape, values, orthogonality)
- Antenna gain pattern (peak at nadir, off-nadir falloff)
- Aperture weighting (non-negativity, sum rules)
- Pulse shape (peak at zero, decay away from zero)
- Convolution (correctness vs. reference implementations)
- I/O functions (round-trip parsing/formatting)

### Integration Tests

**Validation against Mathematica**:
1. Load reference lookup tables from existing files
2. Generate same parameters with Python module
3. Compare waveforms point-by-point
4. Validate statistical properties (peak, mean, RMS)

### Expected Deviations

**Small differences** (< 1%) expected due to:
- Numerical integration discretization
- FFT round-off errors
- Different implementations of special functions (sinc, etc.)
- Beam integration approximations (1D vs. 2D)

## Performance Characteristics

### Computation Times (Typical)

| Operation | Time | Note |
|-----------|------|------|
| Single beam integration | 100-500 ms | Using quad integration |
| Pulse convolution | 5-10 ms | FFT-based |
| Roughness convolution | 20-50 ms | Per roughness level |
| Full lookup table (25 roughness levels) | 10-30 seconds | Depends on grid resolution |

### Memory Usage

| Component | Size | Note |
|-----------|------|------|
| Single echo (128 gates) | 1 KB | Float64 array |
| Lookup table (10×10×128) | 100 KB | 10 h, 10 phi, 128 time |
| Large lookup table (100×100×512) | 40 MB | High-resolution table |

### Optimization Opportunities

1. **Beam integration**: Parallelize across beams (multiprocessing)
2. **Roughness convolution**: Use GPU acceleration (CuPy, TensorFlow)
3. **Hotspot**: Replace Python loops with Cython/Numba for inner loops
4. **Lookup tables**: Use sparse storage for high-dimensional tables

## Extension Points

### Adding New Echo Modes

**Steps**:
1. Create new module (e.g., `example_echo.py`)
2. Inherit from base echo model class (or implement similar interface)
3. Override `compute_echo()` method with mode-specific algorithm
4. Add `generate_lookup_table()` function
5. Update `__init__.py` to export new module
6. Add tests in test suite

### Adding Surface Models

**Current**: Gaussian roughness distribution

**Alternative models**:
1. Exponential height distribution
2. Fully-developed sea spectrum (Pierson-Moskowitz)
3. Wave-by-wave surface simulation

### Adding Antenna Patterns

**Current**: 2D Gaussian

**Alternative models**:
1. Measured antenna pattern (from real data)
2. Physical antenna model (from mechanical design)
3. Empirical fit to calibration data

## Known Limitations

1. **Beam integration accuracy**: Current 1D azimuthal integration could be improved with 2D integration
2. **Surface model simplicity**: Gaussian roughness is a simplification
3. **SARin phase**: Placeholder phase computation needs full derivation
4. **Performance**: Beam integration via numerical quadrature is slow; could use pre-computed kernels
5. **Validation**: Not yet compared against original Mathematica output on full lookup tables

## Future Work

1. **Validation**: Compare against existing Mathematica lookup tables
2. **Performance**: Optimize beam integration (parallel, GPU, Cython)
3. **Completeness**: Implement full 2D beam integration
4. **SARin**: Complete interferometric phase computation
5. **Utilities**: Add plotting, analysis, and comparison tools
6. **Documentation**: Detailed mathematical derivation document

## References

### Key Papers

1. Giles, K. A., Wingham, D. J., Galin, N., Cullen, R., & Smith, W. H. F. (2013). "Precise estimates of ocean surface parameters from the CryoSat-2 synthetic aperture, interferometric altimeter." *Geophysical Research Letters*, 40(21), 5629-5634.

2. Wingham, D. J., et al. (2006). "CryoSat: A mission to determine the fluctuations in Earth's land and marine ice fields." *Advances in Space Research*, 37(4), 841-871.

### Related Documentation

- CryoSat-2 Product Handbook
- Level 1b and Level 2 Data Quality Reports
- ESA Technical Notes on SAR processing

## Contributing Guidelines

1. Follow PEP 8 style (use pylint or flake8)
2. Add comprehensive docstrings (NumPy format)
3. Include type hints for all parameters
4. Add tests for new functionality
5. Update documentation
6. Validate against reference data before submitting

## Troubleshooting

### Common Issues

**Issue**: Numpy import error
- **Solution**: Install NumPy: `pip install numpy scipy matplotlib`

**Issue**: FFT convolution produces NaN values
- **Solution**: Check kernel normalization; some kernels may need unit area

**Issue**: Beam integration takes too long
- **Solution**: Reduce number of time gates; use coarser integration grid

**Issue**: Results differ from Mathematica
- **Solution**: Check parameter values; verify numerical precision settings

## License

This Python implementation maintains the same license as the original Mathematica code.
