"""
TimeGAN Implementation - Main Entry Point
This module serves as the entry point for training and generating synthetic time series data.
"""

import numpy as np
import pandas as pd
import glob
import os
import time
import argparse
from datetime import datetime
from synthetic_gan import train_and_generate
from utils.visualization import create_visualizations


class DataLoader:
    """Handles loading and preprocessing of time series data."""
    
    @staticmethod
    def load_thermal_dataset(data_dir, sequence_length):
        """
        Load thermal data from CSV files.
        
        Args:
            data_dir: Directory containing CSV files
            sequence_length: Maximum length of sequences to use
            
        Returns:
            np.ndarray: Array of time series sequences
        """
        csv_paths = sorted(glob.glob(os.path.join(data_dir, '*.csv')))
        print(f"✓ Located {len(csv_paths)} CSV files.")
        
        time_series_collection = []
        
        for file_path in csv_paths:
            dataframe = pd.read_csv(file_path)
            
            # Extract time as first feature
            time_column = dataframe['Time (s)'].values
            temperature_columns = dataframe[[
                'T_outer (C)', 
                'T_inner (C)', 
                'T_avg (C)', 
                'Input Temperature (C)'
            ]].values
            
            # Combine features
            combined_features = np.column_stack((
                time_column.reshape(-1, 1), 
                temperature_columns
            ))
            
            # Truncate if longer than sequence_length
            if len(combined_features) > sequence_length:
                combined_features = combined_features[:sequence_length]
            
            time_series_collection.append(combined_features)

        dataset = np.array(time_series_collection)
        print(f"✓ Dataset shape: {dataset.shape}")
        return dataset


class SyntheticDataExporter:
    """Handles exporting of synthetic data to CSV files."""
    
    @staticmethod
    def export_to_csv(synthetic_data, output_dir='synthetic_data'):
        """
        Export synthetic data to CSV files.
        
        Args:
            synthetic_data: Generated synthetic data
            output_dir: Directory to save CSV files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        for idx, sequence in enumerate(synthetic_data):
            print(f"Sequence {idx+1} shape:", sequence.shape)
            
            # Extract features
            time_values = sequence[:, 0]
            temp_values = sequence[:, 1:]
            
            # Create DataFrame
            df = pd.DataFrame({
                'Time (s)': time_values,
                'T_outer (C)': temp_values[:, 0],
                'T_inner (C)': temp_values[:, 1],
                'T_avg (C)': temp_values[:, 2],
                'Input Temperature (C)': temp_values[:, 3]
            })

            # Save to CSV
            output_path = os.path.join(output_dir, f'Synthetic_Sequence_{idx+1}.csv')
            df.to_csv(output_path, index=False)

        print(f"✓ Exported {len(synthetic_data)} synthetic sequences to {output_dir}/")


def run_pipeline(config):
    """
    Run the complete TimeGAN pipeline.
    
    Args:
        config: Configuration parameters
        
    Returns:
        tuple: Original and synthetic data
    """
    # Load data
    if config.dataset in ['stock', 'sine']:
        raise ValueError(
            "Stock/sine datasets not supported in this version. "
            "Please use 'thermal' dataset."
        )
    elif config.dataset == 'thermal':
        data_path = '/Users/ajaythumala/Desktop/UCI/Coursework/Q3/275P/project/data/Linear Charging 2'
        original_data = DataLoader.load_thermal_dataset(data_path, config.seq_length)
    
    # Set up model parameters
    model_params = {
        'latent_dim': config.latent_dim,
        'layer_count': config.layer_count,
        'epochs': config.epochs,
        'batch_size': config.batch_size,
        'output_dir': config.output_dir
    }
    
    # Train model and generate synthetic data
    synthetic_data = train_and_generate(original_data, model_params)
    
    # Create visualizations
    create_visualizations(
        original_data[:,:,1:], 
        synthetic_data[:,:,1:], 
        'pca', 
        config.output_dir
    )
    create_visualizations(
        original_data[:,:,1:], 
        synthetic_data[:,:,1:], 
        'tsne', 
        config.output_dir
    )
    
    return original_data, synthetic_data


if __name__ == '__main__':
    # Set up command line arguments
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    arg_parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    arg_parser.add_argument(
        '--dataset', 
        choices=['sine', 'stock', 'thermal'], 
        default='thermal', 
        type=str, 
        help='dataset to use'
    )
    arg_parser.add_argument(
        '--seq_length', 
        default=81, 
        type=int, 
        help='sequence length for time series'
    )
    arg_parser.add_argument(
        '--latent_dim', 
        default=128, 
        type=int, 
        help='dimension of latent space'
    )
    arg_parser.add_argument(
        '--layer_count', 
        default=3, 
        type=int, 
        help='number of network layers'
    )
    arg_parser.add_argument(
        '--epochs', 
        default=200, 
        type=int, 
        help='training epochs'
    )
    arg_parser.add_argument(
        '--batch_size', 
        default=32, 
        type=int, 
        help='batch size for training'
    )
    arg_parser.add_argument(
        '--output_dir', 
        default=f'experiment_{timestamp}', 
        type=str, 
        help='directory for output files'
    )
    
    config = arg_parser.parse_args()
    
    # Run the pipeline
    original_data, synthetic_data = run_pipeline(config)
    
    # Export synthetic data
    SyntheticDataExporter.export_to_csv(synthetic_data)
