"""
Visualization Utilities

This module provides functions for visualizing original and synthetic time series data.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os


def create_visualizations(original_data, synthetic_data, method, output_dir):
    """
    Create visualizations of original and synthetic data using dimensionality reduction.
    
    Args:
        original_data: Original time series data
        synthetic_data: Synthetic time series data
        method: Dimensionality reduction method ('pca' or 'tsne')
        output_dir: Directory to save visualizations
    """
    # Convert to numpy arrays
    original_data = np.asarray(original_data)
    synthetic_data = np.asarray(synthetic_data)
    
    # Limit sample size for visualization
    max_samples = min(1000, len(original_data), len(synthetic_data))
    
    # Sample from original data if needed
    if len(original_data) > max_samples:
        idx_original = np.random.permutation(len(original_data))[:max_samples]
        original_data = original_data[idx_original]
    
    # Sample from synthetic data if needed
    if len(synthetic_data) > max_samples:
        idx_synthetic = np.random.permutation(len(synthetic_data))[:max_samples]
        synthetic_data = synthetic_data[idx_synthetic]
    
    # Use the same number of samples for both
    sample_count = min(len(original_data), len(synthetic_data))
    original_data = original_data[:sample_count]
    synthetic_data = synthetic_data[:sample_count]
    
    # Get data dimensions
    num_samples, seq_length, feature_dim = original_data.shape
    
    # Preprocess data for dimensionality reduction
    # Average across features for each time step
    original_processed = np.zeros((sample_count, seq_length))
    synthetic_processed = np.zeros((sample_count, seq_length))
    
    for i in range(sample_count):
        original_processed[i] = np.mean(original_data[i, :, :], axis=1)
        synthetic_processed[i] = np.mean(synthetic_data[i, :, :], axis=1)
    
    # Set colors for visualization
    original_colors = ["#FF5555" for _ in range(sample_count)]  # Red
    synthetic_colors = ["#5555FF" for _ in range(sample_count)]  # Blue
    
    if method == 'pca':
        # PCA dimensionality reduction
        pca = PCA(n_components=2)
        pca.fit(original_processed)
        
        # Transform data
        original_reduced = pca.transform(original_processed)
        synthetic_reduced = pca.transform(synthetic_processed)
        
        # Get explained variance
        explained_variance = pca.explained_variance_ratio_
        print(f"Explained variance: {explained_variance[0]:.2f}, {explained_variance[1]:.2f}")
        print(f"Total variance explained: {sum(explained_variance):.2f}")
        
        # Add jitter to better visualize overlapping points
        jitter_scale = 0.01
        original_jittered = original_reduced + np.random.normal(0, jitter_scale, original_reduced.shape)
        synthetic_jittered = synthetic_reduced + np.random.normal(0, jitter_scale, synthetic_reduced.shape)
        
        # Create plot
        fig, ax = plt.subplots(1, figsize=(12, 10))
        
        # Plot synthetic data first
        plt.scatter(
            synthetic_jittered[:, 0], 
            synthetic_jittered[:, 1],
            c=synthetic_colors, 
            alpha=0.4, 
            label="Synthetic", 
            s=60,
            edgecolors='#0000AA', 
            linewidths=0.5
        )
        
        # Then plot original data
        plt.scatter(
            original_jittered[:, 0], 
            original_jittered[:, 1],
            c=original_colors, 
            alpha=0.5, 
            label="Original", 
            s=80,
            edgecolors='#AA0000', 
            linewidths=0.5
        )
        
        # Add grid
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # Add legend and labels
        ax.legend()
        plt.title(f'PCA Visualization - Explained variance: PC1 {explained_variance[0]:.2%}, PC2 {explained_variance[1]:.2%}')
        plt.xlabel(f'Principal Component 1 ({explained_variance[0]:.2%} variance)')
        plt.ylabel(f'Principal Component 2 ({explained_variance[1]:.2%} variance)')
        
        # Save plot
        plt.savefig(os.path.join(output_dir, 'pca_visualization.png'), bbox_inches='tight', dpi=300)
        plt.close()
        
    elif method == 'tsne':
        # Combine data for t-SNE
        combined_data = np.concatenate((original_processed, synthetic_processed), axis=0)
        
        # t-SNE dimensionality reduction
        tsne = TSNE(n_components=2, verbose=1, perplexity=10, max_iter=500)
        combined_reduced = tsne.fit_transform(combined_data)
        
        # Split results back into original and synthetic
        original_reduced = combined_reduced[:sample_count]
        synthetic_reduced = combined_reduced[sample_count:]
        
        # Add jitter
        jitter_scale = 0.1
        original_jittered = original_reduced + np.random.normal(0, jitter_scale, original_reduced.shape)
        synthetic_jittered = synthetic_reduced + np.random.normal(0, jitter_scale, synthetic_reduced.shape)
        
        # Create plot
        fig, ax = plt.subplots(1, figsize=(12, 10))
        
        # Plot synthetic data first
        plt.scatter(
            synthetic_jittered[:, 0], 
            synthetic_jittered[:, 1],
            c=synthetic_colors, 
            alpha=0.4, 
            label="Synthetic", 
            s=60,
            edgecolors='#0000AA', 
            linewidths=0.5
        )
        
        # Then plot original data
        plt.scatter(
            original_jittered[:, 0], 
            original_jittered[:, 1],
            c=original_colors, 
            alpha=0.5, 
            label="Original", 
            s=80,
            edgecolors='#AA0000', 
            linewidths=0.5
        )
        
        # Add grid
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # Add legend and labels
        ax.legend()
        plt.title('t-SNE Visualization')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        
        # Save plot
        plt.savefig(os.path.join(output_dir, 'tsne_visualization.png'), bbox_inches='tight', dpi=300)
        plt.close()


def plot_time_series(data, title, output_path):
    """
    Create a plot of time series data.
    
    Args:
        data: Time series data of shape [seq_len, feature_dim]
        title: Plot title
        output_path: Path to save the plot
    """
    seq_len, feature_dim = data.shape
    
    # Create figure with subplots for each feature
    fig, axes = plt.subplots(feature_dim, 1, figsize=(10, 2*feature_dim), sharex=True)
    
    # If there's only one feature, axes won't be an array
    if feature_dim == 1:
        axes = [axes]
    
    # Time values
    time_values = np.arange(seq_len)
    
    # Feature names
    feature_names = [f"Feature {i+1}" for i in range(feature_dim)]
    
    # Plot each feature
    for i in range(feature_dim):
        axes[i].plot(time_values, data[:, i], 'o-', linewidth=1.5, markersize=3)
        axes[i].set_ylabel(feature_names[i])
        axes[i].grid(True, linestyle='--', alpha=0.7)
    
    # Set title and labels
    fig.suptitle(title)
    axes[-1].set_xlabel('Time Step')
    
    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    
    # Save plot
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_loss_comparison(losses_dict, title, output_path):
    """
    Create a comparison plot of multiple loss curves.
    
    Args:
        losses_dict: Dictionary mapping loss names to lists of loss values
        title: Plot title
        output_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    
    # Plot each loss curve
    for loss_name, loss_values in losses_dict.items():
        plt.plot(loss_values, label=loss_name)
    
    # Add labels and title
    plt.title(title)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Save plot
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
