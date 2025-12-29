"""
Data Preprocessing Utilities

This module provides functions for preprocessing time series data.
"""

import numpy as np


def normalize_data(data):
    """
    Min-Max normalization for time series data.
    
    Args:
        data: Raw time series data of shape [num_samples, seq_len, feature_dim]
        
    Returns:
        tuple: (normalized_data, min_values, max_values)
    """
    # Find minimum values across samples and time steps
    min_values = np.min(np.min(data, axis=0), axis=0)
    
    # Subtract minimum values
    centered_data = data - min_values
    
    # Find maximum values after centering
    max_values = np.max(np.max(centered_data, axis=0), axis=0)
    
    # Normalize to [0, 1] range with small epsilon to avoid division by zero
    normalized_data = centered_data / (max_values + 1e-7)
    
    return normalized_data, min_values, max_values


def denormalize_data(normalized_data, min_values, max_values):
    """
    Reverse min-max normalization to recover original scale.
    
    Args:
        normalized_data: Normalized data in [0, 1] range
        min_values: Minimum values used for normalization
        max_values: Maximum values used for normalization
        
    Returns:
        np.ndarray: Data in original scale
    """
    # Scale back to original range
    scaled_data = normalized_data * max_values
    
    # Shift back to original position
    original_scale_data = scaled_data + min_values
    
    return original_scale_data
