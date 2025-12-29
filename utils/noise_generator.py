"""
Noise Generation Utilities

This module provides functions for generating temporally correlated noise
for time series generation.
"""

import numpy as np


def generate_temporal_noise(batch_size, feature_dim, sequence_length):
    """
    Generate temporally correlated noise using a Wiener process.
    
    This function creates noise that has temporal correlation, making it
    suitable for time series generation. The first dimension is treated
    as time and is generated to be monotonically increasing.
    
    Args:
        batch_size: Number of sequences to generate
        feature_dim: Dimension of features
        sequence_length: Length of each sequence
        
    Returns:
        list: List of noise sequences with shape [sequence_length, feature_dim]
    """
    # Initialize sequence lengths for each batch
    sequence_lengths = [sequence_length] * batch_size
    noise_sequences = []
    
    # Parameters for the Wiener process
    wiener_scale = 0.05  # Standard deviation of increments
    initial_value = 0.5  # Initial value for non-time dimensions
    
    for i in range(batch_size):
        # Initialize noise sequence
        sequence = np.zeros([sequence_length, feature_dim])
        
        # Generate time dimension (first dimension)
        # Start with a random value and add random increments
        time_start = np.random.uniform(0.0, 0.2)
        time_increments = np.random.uniform(0.01, 0.03, size=sequence_lengths[i]-1)
        
        time_values = np.zeros(sequence_lengths[i])
        time_values[0] = time_start
        
        # Generate monotonically increasing time values
        for t in range(1, sequence_lengths[i]):
            time_values[t] = time_values[t-1] + time_increments[t-1]
        
        # Generate other dimensions using Wiener process
        # 1. Generate random Gaussian increments
        increments = np.random.normal(
            loc=0.0, 
            scale=wiener_scale, 
            size=(sequence_lengths[i], feature_dim-1)
        )
        
        # 2. Compute cumulative sum to create Wiener process
        initial_values = np.full(feature_dim-1, initial_value)
        wiener_process = np.cumsum(increments, axis=0) + initial_values
        
        # Combine time dimension with other dimensions
        combined_sequence = np.column_stack((
            time_values.reshape(-1, 1), 
            wiener_process
        ))
        
        # Store the sequence
        sequence[:sequence_lengths[i], :] = combined_sequence
        noise_sequences.append(combined_sequence)
    
    return noise_sequences


def generate_sine_data(num_samples, sequence_length, feature_dim):
    """
    Generate synthetic sine wave data.
    
    This function creates synthetic time series data based on sine waves
    with random frequencies and phases.
    
    Args:
        num_samples: Number of sequences to generate
        sequence_length: Length of each sequence
        feature_dim: Dimension of features
        
    Returns:
        list: List of sine wave sequences
    """
    data = []
    
    for i in range(num_samples):
        # Initialize sequence
        sequence = []
        
        # Generate features
        for k in range(feature_dim):
            # Random frequency and phase
            frequency = np.random.uniform(0, 0.1)
            phase = np.random.uniform(0, 0.1)
            
            # Generate sine wave
            feature = [np.sin(frequency * j + phase) for j in range(sequence_length)]
            sequence.append(feature)
        
        # Transpose to get shape [sequence_length, feature_dim]
        sequence = np.transpose(np.asarray(sequence))
        
        # Normalize to [0, 1]
        sequence = (sequence + 1) * 0.5
        
        data.append(sequence)
    
    return data
