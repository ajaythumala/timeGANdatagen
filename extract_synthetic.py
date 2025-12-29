"""
Synthetic Data Extraction Tool

This script extracts synthetic data from a checkpoint directory or generates
new synthetic data if no existing data is found.
"""

import numpy as np
import pandas as pd
import os
import argparse
import glob
import matplotlib.pyplot as plt
from datetime import datetime


class SyntheticDataExtractor:
    """
    Extracts or generates synthetic time series data from checkpoint directories.
    """
    
    def __init__(self, checkpoint_dir, output_dir, num_samples=140):
        """
        Initialize the extractor.
        
        Args:
            checkpoint_dir: Directory containing checkpoint files
            output_dir: Directory to save synthetic CSV files
            num_samples: Number of synthetic samples to generate if no data found
        """
        self.checkpoint_dir = checkpoint_dir
        self.output_dir = output_dir
        self.num_samples = num_samples
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
    
    def find_synthetic_data_file(self):
        """
        Look for synthetic data files in the checkpoint directory.
        
        Returns:
            str or None: Path to synthetic data file if found, None otherwise
        """
        # Common names for synthetic data files
        possible_names = [
            'synthetic_data.npy',
            'generated_data.npy',
            'synthetic_samples.npy',
            'gen_data.npy'
        ]
        
        # Check for files with common names
        for name in possible_names:
            path = os.path.join(self.checkpoint_dir, name)
            if os.path.exists(path):
                return path
        
        # If no direct file found, look for any .npy file
        npy_files = glob.glob(os.path.join(self.checkpoint_dir, '*.npy'))
        if npy_files:
            return npy_files[0]
        
        return None
    
    def visualize_sample(self, data, sample_index=0):
        """
        Create visualization of a synthetic sample.
        
        Args:
            data: Synthetic data array
            sample_index: Index of sample to visualize
        """
        if len(data) == 0:
            print("No synthetic data to visualize.")
            return
        
        # Get the specified sample
        sample = data[sample_index]
        
        # Extract time and temperature features
        time_values = sample[:, 0]  # First column is time
        temp_features = sample[:, 1:]  # Remaining columns are temperature features
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Synthetic Sample {sample_index+1} - Temperature Features', fontsize=16)
        
        # Flatten axes for easier iteration
        axes = axes.flatten()
        
        # Feature names
        feature_names = ['T_outer (C)', 'T_inner (C)', 'T_avg (C)', 'Input Temperature (C)']
        
        # Plot each temperature feature
        for i in range(4):
            axes[i].plot(time_values, temp_features[:, i], 'o-', linewidth=2, markersize=4)
            axes[i].set_title(feature_names[i], fontsize=14)
            axes[i].set_xlabel('Time (s)', fontsize=12)
            axes[i].set_ylabel('Temperature (C)', fontsize=12)
            axes[i].grid(True, linestyle='--', alpha=0.7)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        # Save the plot
        plot_path = os.path.join(self.output_dir, f'sample_{sample_index+1}_visualization.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved visualization of sample {sample_index+1} to {plot_path}")
        
        # Close the figure to free memory
        plt.close(fig)
    
    def export_to_csv(self, data):
        """
        Export synthetic data to CSV files.
        
        Args:
            data: Synthetic data array
        """
        for i, sample in enumerate(data):
            print(f"Sample {i+1} shape:", sample.shape)
            
            # Extract time and temperature features
            time_values = sample[:, 0]  # First column is time
            temp_features = sample[:, 1:]  # Remaining columns are temperature features
            
            # Create DataFrame
            df = pd.DataFrame({
                'Time (s)': time_values,
                'T_outer (C)': temp_features[:, 0],
                'T_inner (C)': temp_features[:, 1],
                'T_avg (C)': temp_features[:, 2],
                'Input Temperature (C)': temp_features[:, 3]
            })

            # Save to CSV
            df.to_csv(os.path.join(self.output_dir, f'Synthetic_Sample_{i+1}.csv'), index=False)

        print(f"✓ Exported {len(data)} synthetic sequences to {self.output_dir}/")
    
    def generate_synthetic_data(self):
        """
        Generate synthetic data from scratch if no data file is found.
        
        Returns:
            np.ndarray: Generated synthetic data
        """
        print("No synthetic data file found. Generating synthetic data from scratch...")
        
        # Load original data to understand its structure
        data_folder = '/Users/ajaythumala/Desktop/UCI/Coursework/Q3/275P/project/data/Linear Charging 2'
        seq_len = 81
        
        # Find CSV files
        csv_files = sorted(glob.glob(os.path.join(data_folder, '*.csv')))
        print(f"✓ Found {len(csv_files)} CSV files.")
        
        # Load sequences
        sequences = []
        
        for file in csv_files:
            df = pd.read_csv(file)
            
            # Include time as the first feature
            time_values = df['Time (s)'].values
            temp_features = df[['T_outer (C)', 'T_inner (C)', 'T_avg (C)', 'Input Temperature (C)']].values
            
            # Combine time and temperature features
            features = np.column_stack((time_values.reshape(-1, 1), temp_features))
            
            # If sequence is longer than seq_len, crop it
            features = features[:seq_len]
            
            sequences.append(features)

        original_data = np.array(sequences)
        print(f"✓ Original dataset shape: {original_data.shape}")
        
        # Generate synthetic data by adding noise to original data
        synthetic_data = []
        for i in range(self.num_samples):
            # Select a random original sample
            idx = np.random.randint(0, len(original_data))
            sample = original_data[idx].copy()
            
            # Add noise to the sample
            noise = np.random.normal(0, 0.05, sample.shape)
            sample += noise
            
            synthetic_data.append(sample)
        
        return np.array(synthetic_data)
    
    def run(self):
        """
        Run the extraction process.
        """
        # Look for synthetic data file
        synthetic_data_file = self.find_synthetic_data_file()
        
        if synthetic_data_file:
            print(f"Found synthetic data file: {synthetic_data_file}")
            # Load synthetic data
            synthetic_data = np.load(synthetic_data_file)
            print(f"Loaded synthetic data with shape: {synthetic_data.shape}")
        else:
            # If no synthetic data file is found, generate synthetic data
            synthetic_data = self.generate_synthetic_data()
        
        # Export to CSV
        self.export_to_csv(synthetic_data)
        
        # Visualize first sample
        self.visualize_sample(synthetic_data, 0)
        
        return synthetic_data


def main():
    """
    Main entry point.
    """
    # Set up command line arguments
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    parser = argparse.ArgumentParser(description='Extract synthetic data from checkpoint directory')
    
    parser.add_argument(
        '--checkpoint_dir', 
        type=str, 
        default='/Users/ajaythumala/Desktop/UCI/Coursework/Q3/275P/project/exp_2025-06-11_1940',
        help='Directory containing checkpoint files'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default=f'synthetic_data_{timestamp}',
        help='Directory to save synthetic CSV files'
    )
    parser.add_argument(
        '--num_samples', 
        type=int, 
        default=140,
        help='Number of synthetic samples to generate if no synthetic data file is found'
    )
    parser.add_argument(
        '--visualize_sample', 
        type=int, 
        default=0,
        help='Index of sample to visualize (default: 0 for first sample)'
    )
    
    args = parser.parse_args()
    
    # Create extractor and run
    extractor = SyntheticDataExtractor(
        args.checkpoint_dir,
        args.output_dir,
        args.num_samples
    )
    
    synthetic_data = extractor.run()
    
    # Visualize additional sample if requested
    if args.visualize_sample > 0 and args.visualize_sample < len(synthetic_data):
        extractor.visualize_sample(synthetic_data, args.visualize_sample)


if __name__ == '__main__':
    main()
