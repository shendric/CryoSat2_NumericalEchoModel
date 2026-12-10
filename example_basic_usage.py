#!/usr/bin/env python3
"""
Example 1: Basic Echo Generation

This example demonstrates how to generate a CryoSat-2 SAR echo waveform
for specified surface conditions.
"""

import sys
from pathlib import Path

# Add module to path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from cryosat2_echo import sar_echo, pl_echo, constants


def example_sar_echo():
    """Generate and plot a SAR echo waveform."""
    print("Example 1: SAR Echo Generation")
    print("-" * 60)
    
    # Create SAR model with Hamming window
    params = sar_echo.SARParameters(num_beams=63, window_type='hamming')
    model = sar_echo.SARModel(params)
    
    # Generate echo for different sea states
    sea_states = [
        {'swh': 0.5, 'label': 'Calm (SWH=0.5m)'},
        {'swh': 2.0, 'label': 'Moderate (SWH=2.0m)'},
        {'swh': 4.0, 'label': 'Rough (SWH=4.0m)'},
    ]
    
    # Create figure
    fig, axes = plt.subplots(len(sea_states), 1, figsize=(10, 10))
    if len(sea_states) == 1:
        axes = [axes]
    
    for ax, state in zip(axes, sea_states):
        swh = state['swh']
        incidence_angle = 0.0  # nadir
        num_gates = 128
        
        # Compute echo
        echo, time_gates = model.compute_echo(swh, incidence_angle, num_gates)
        
        # Convert time to nanoseconds for plotting
        time_ns = time_gates * 1e9
        
        # Plot
        ax.plot(time_ns, echo, linewidth=2, color='blue')
        ax.set_xlabel('Time (ns)')
        ax.set_ylabel('Echo Power')
        ax.set_title('SAR Echo - ' + state['label'])
        ax.grid(True, alpha=0.3)
        
        # Print statistics
        print(f"  {state['label']}:")
        print(f"    Peak power: {np.max(echo):.6e}")
        print(f"    Mean power: {np.mean(echo):.6e}")
        print(f"    RMS: {np.sqrt(np.mean(echo**2)):.6e}")
    
    plt.tight_layout()
    plt.savefig('sar_echo_example.png', dpi=100)
    print(f"\n  Saved plot to: sar_echo_example.png")
    print()


def example_pl_echo():
    """Generate and plot a pulse-limited echo."""
    print("Example 2: Pulse-Limited (PL) Echo")
    print("-" * 60)
    
    # Create PL model
    model = pl_echo.PulseEcho()
    
    # Generate echo
    swh = 2.0
    incidence_angle = 0.0
    num_gates = 128
    
    echo, time_gates = model.compute_echo(swh, incidence_angle, num_gates)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    time_ns = time_gates * 1e9
    ax.plot(time_ns, echo, linewidth=2, color='green')
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Echo Power')
    ax.set_title('Pulse-Limited Echo (SWH=2.0m)')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('pl_echo_example.png', dpi=100)
    print(f"  Peak power: {np.max(echo):.6e}")
    print(f"  Saved plot to: pl_echo_example.png")
    print()


def example_lookup_table():
    """Generate a small lookup table."""
    print("Example 3: Lookup Table Generation")
    print("-" * 60)
    
    # Define parameter grid
    h_values = np.linspace(0, 4, 5)  # SWH from 0 to 4 m
    phi_values = np.array([0.0])  # Nadir only
    
    print(f"  Generating lookup table for:")
    print(f"    SWH values: {h_values}")
    print(f"    Azimuth angles: {phi_values}")
    print(f"    Time gates: 64")
    
    # Generate lookup table
    lt = sar_echo.generate_sar_lookup_table(
        h_values=h_values,
        phi_values=phi_values,
        num_beams=63,
        window_type='rectangular',
        num_gates=64
    )
    
    # Print info
    print(f"\n  Lookup table generated:")
    print(f"    Shape: {lt['echoes'].shape}")
    print(f"    h_values: {lt['h']}")
    print(f"    phi_values: {lt['phi']}")
    print(f"    Time gates: {len(lt['time_gates'])}")
    
    # Find peak power for each SWH
    print(f"\n  Peak power for each SWH:")
    for i, h in enumerate(h_values):
        peak = np.max(lt['echoes'][i, 0, :])
        print(f"    SWH={h:.1f}m: {peak:.6e}")
    print()


def example_window_comparison():
    """Compare rectangular and Hamming window SAR echoes."""
    print("Example 4: Window Type Comparison (Rectangular vs Hamming)")
    print("-" * 60)
    
    swh = 2.0
    incidence_angle = 0.0
    num_gates = 128
    
    # Create models with different windows
    models = {
        'Rectangular': sar_echo.SARModel(sar_echo.SARParameters(window_type='rectangular')),
        'Hamming': sar_echo.SARModel(sar_echo.SARParameters(window_type='hamming')),
    }
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {'Rectangular': 'blue', 'Hamming': 'red'}
    
    for name, model in models.items():
        echo, time_gates = model.compute_echo(swh, incidence_angle, num_gates)
        time_ns = time_gates * 1e9
        ax.plot(time_ns, echo, linewidth=2, label=name, color=colors[name])
        
        print(f"  {name} window:")
        print(f"    Peak: {np.max(echo):.6e}")
        print(f"    Mean: {np.mean(echo):.6e}")
    
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Echo Power')
    ax.set_title('SAR Echo - Window Comparison (SWH=2.0m)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('window_comparison.png', dpi=100)
    print(f"\n  Saved plot to: window_comparison.png")
    print()


if __name__ == '__main__':
    print("=" * 60)
    print("CryoSat-2 Echo Model - Examples")
    print("=" * 60)
    print()
    
    try:
        example_sar_echo()
        example_pl_echo()
        example_lookup_table()
        example_window_comparison()
        
        print("=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
