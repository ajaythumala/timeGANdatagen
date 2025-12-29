"""
Synthetic Time Series GAN Implementation

This module implements a GAN-based approach for generating synthetic time series data.
It uses a combination of supervised and unsupervised learning to capture temporal
patterns in the data.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from utils.preprocessing import normalize_data
from utils.noise_generator import generate_temporal_noise
from models.network_architectures import (
    EncoderNetwork, 
    DecoderNetwork, 
    SequencePredictor, 
    LatentGenerator, 
    Critic
)


def ensure_directory_exists(directory_path):
    """Create directory if it doesn't exist."""
    try:
        os.makedirs(directory_path)
    except FileExistsError:
        pass
    return directory_path


def create_loss_plot(loss_values, title, y_label, save_path):
    """
    Create and save a plot of loss values.
    
    Args:
        loss_values: List of loss values
        title: Plot title
        y_label: Y-axis label
        save_path: Path to save the plot
    """
    plt.figure(figsize=(6, 4))
    plt.plot(loss_values)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(y_label)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✓ Saved: {save_path}")
    plt.close()


def train_and_generate(original_data, parameters):
    """
    Train the GAN model and generate synthetic time series data.
    
    Args:
        original_data: Original time series data
        parameters: Model parameters
        
    Returns:
        np.ndarray: Generated synthetic data
    """
    # Set device (GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")

    # Extract parameters
    latent_dim = parameters['latent_dim']
    layer_count = parameters['layer_count']
    epochs = parameters['epochs']
    batch_size = parameters['batch_size']
    output_dir = parameters['output_dir']
    
    # Get data dimensions
    num_samples, seq_length, feature_dim = original_data.shape
    
    # Normalize data
    normalized_data, min_values, max_values = normalize_data(original_data)
    
    # Create data loader
    train_loader = DataLoader(
        torch.from_numpy(normalized_data).float(), 
        shuffle=True, 
        batch_size=batch_size, 
        drop_last=True
    )
    
    # Create output directory
    ensure_directory_exists(output_dir)
    
    # Initialize models
    encoder = EncoderNetwork(
        input_dim=feature_dim, 
        hidden_dim=latent_dim, 
        num_layers=layer_count, 
        output_dim=latent_dim
    ).to(device)
    
    decoder = DecoderNetwork(
        input_dim=latent_dim, 
        hidden_dim=latent_dim, 
        num_layers=layer_count, 
        output_dim=feature_dim
    ).to(device)
    
    predictor = SequencePredictor(
        input_dim=latent_dim, 
        hidden_dim=latent_dim, 
        num_layers=layer_count-1, 
        output_dim=latent_dim
    ).to(device)
    
    generator = LatentGenerator(
        input_dim=feature_dim, 
        hidden_dim=latent_dim, 
        num_layers=layer_count, 
        output_dim=latent_dim
    ).to(device)
    
    critic = Critic(
        input_dim=latent_dim, 
        hidden_dim=latent_dim, 
        num_layers=layer_count
    ).to(device)
    
    # Define loss functions
    bce_loss = nn.BCELoss()
    mse_loss = nn.MSELoss()
    
    # Phase 1: Train Encoder-Decoder (Autoencoder)
    print('Phase 1: Training autoencoder')
    autoencoder_optimizer = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), 
        lr=0.001
    )
    
    reconstruction_losses = []
    for epoch in range(epochs):
        for batch in train_loader:
            autoencoder_optimizer.zero_grad()
            
            # Move batch to device
            batch = batch.to(device)
            
            # Forward pass
            encoded = encoder(batch)
            reconstructed = decoder(encoded)
            
            # Compute loss
            reconstruction_error = mse_loss(batch, reconstructed)
            loss = 10 * torch.sqrt(reconstruction_error)
            
            # Backward pass
            loss.backward()
            autoencoder_optimizer.step()
            
            reconstruction_losses.append(reconstruction_error.item())
            
        if epoch % 10 == 0:
            # Save checkpoints
            torch.save(
                encoder.state_dict(), 
                os.path.join(output_dir, f'encoder_checkpoint_{epoch}.pt')
            )
            torch.save(
                decoder.state_dict(), 
                os.path.join(output_dir, f'decoder_checkpoint_{epoch}.pt')
            )
            print(f'Epoch {epoch}: Reconstruction Loss = {np.round(np.sqrt(reconstruction_error.item()), 4)}')
    
    print('Completed autoencoder training')
    
    # Phase 2: Train Generator-Predictor with supervised loss
    print('Phase 2: Training sequence prediction')
    sequence_optimizer = optim.Adam(
        list(generator.parameters()) + list(predictor.parameters()), 
        lr=0.001
    )
    
    supervised_losses = []
    for epoch in range(epochs):
        for batch in train_loader:
            sequence_optimizer.zero_grad()
            
            # Move batch to device
            batch = batch.to(device)
            
            # Forward pass through encoder to get latent representation
            encoded = encoder(batch)
            
            # Forward pass through predictor to predict next timestep
            predicted = predictor(encoded)
            
            # Compute supervised loss (predict next timestep)
            # Use all but last timestep as input, all but first as target
            supervised_loss = mse_loss(encoded[:, 1:, :], predicted[:, :-1, :])
            
            # Backward pass
            supervised_loss.backward()
            sequence_optimizer.step()
            
            supervised_losses.append(supervised_loss.item())
            
        if epoch % 10 == 0:
            # Save checkpoints
            torch.save(
                predictor.state_dict(), 
                os.path.join(output_dir, f'predictor_checkpoint_{epoch}.pt')
            )
            torch.save(
                generator.state_dict(), 
                os.path.join(output_dir, f'generator_checkpoint_{epoch}.pt')
            )
            print(f'Epoch {epoch}: Supervised Loss = {np.round(np.sqrt(supervised_loss.item()), 4)}')
    
    print('Completed sequence prediction training')
    
    # Phase 3: Joint training of all components
    print('Phase 3: Joint adversarial training')
    generator_optimizer = optim.Adam(
        list(generator.parameters()) + list(predictor.parameters()), 
        lr=0.0005
    )
    encoder_optimizer = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), 
        lr=0.0005
    )
    critic_optimizer = optim.Adam(
        critic.parameters(), 
        lr=0.0002
    )
    
    # Initialize loss tracking
    adversarial_losses = []
    supervised_losses = []
    moment_matching_losses = []
    reconstruction_losses = []
    critic_losses = []
    
    # Joint training loop
    for epoch in range(epochs):
        # Train generator and encoder twice for each critic update
        for _ in range(2):
            for batch in train_loader:
                # Zero all gradients
                generator_optimizer.zero_grad()
                encoder_optimizer.zero_grad()
                critic_optimizer.zero_grad()
                
                # Move batch to device
                batch = batch.to(device)
                
                # Generate random noise
                noise = generate_temporal_noise(batch_size, feature_dim, seq_length)
                noise = torch.from_numpy(np.array(noise)).float().to(device)
                
                # Diagnostic print for first epoch
                if epoch == 0 and _ == 0:
                    with torch.no_grad():
                        print(f"Noise mean/std: {noise.mean().item():.4f}/{noise.std().item():.4f}")
                        gen_latent = generator(noise)
                        gen_sequence = predictor(gen_latent)
                        gen_data = decoder(gen_sequence)
                        print(f"Generated data mean/std: {gen_data.mean().item():.4f}/{gen_data.std().item():.4f}")
                
                # Generate synthetic data
                gen_latent = generator(noise)
                gen_sequence = predictor(gen_latent)
                gen_data = decoder(gen_sequence)
                
                # Critic evaluations
                fake_score = critic(gen_sequence)
                fake_latent_score = critic(gen_latent)
                
                # Train generator with adversarial loss
                gen_adversarial_loss = bce_loss(fake_score, torch.ones_like(fake_score))
                gen_latent_adversarial_loss = bce_loss(fake_latent_score, torch.ones_like(fake_latent_score))
                
                # Get real latent representations
                real_latent = encoder(batch)
                predicted_latent = predictor(real_latent)
                
                # Supervised loss (sequence prediction)
                supervised_loss = mse_loss(real_latent[:, 1:, :], predicted_latent[:, :-1, :])
                
                # Separate time and temperature components for moment matching
                gen_time = gen_data[:, :, 0:1]  # Time dimension
                gen_temp = gen_data[:, :, 1:]   # Temperature dimensions
                real_time = batch[:, :, 0:1]    # Original time dimension
                real_temp = batch[:, :, 1:]     # Original temperature dimensions
                
                # Moment matching for temperature features
                temp_var_loss = torch.mean(torch.abs(
                    (torch.std(gen_temp, 0) + 1e-6) - (torch.std(real_temp, 0) + 1e-6)
                ))
                temp_mean_loss = torch.mean(torch.abs(
                    torch.mean(gen_temp, 0) - torch.mean(real_temp, 0)
                ))
                
                # Special handling for time dimension
                time_diffs_real = real_time[:, 1:, :] - real_time[:, :-1, :]
                time_diffs_gen = gen_time[:, 1:, :] - gen_time[:, :-1, :]
                
                # Penalize negative time differences (non-monotonic)
                monotonicity_loss = torch.mean(torch.relu(-time_diffs_gen))
                
                # Time dimension moment matching
                time_mean_loss = torch.mean(torch.abs(
                    torch.mean(gen_time, 0) - torch.mean(real_time, 0)
                ))
                time_var_loss = torch.mean(torch.abs(
                    (torch.std(gen_time, 0) + 1e-6) - (torch.std(real_time, 0) + 1e-6)
                ))
                
                # Combined time loss
                time_loss = time_mean_loss + time_var_loss + 10.0 * monotonicity_loss
                
                # Combined moment matching loss
                moment_matching_loss = temp_var_loss + temp_mean_loss + time_loss
                
                # Total generator loss
                generator_loss = (
                    5.0 * gen_adversarial_loss + 
                    2.0 * gen_latent_adversarial_loss + 
                    50.0 * torch.sqrt(supervised_loss) + 
                    200.0 * moment_matching_loss
                )
                
                # Backward pass for generator
                generator_loss.backward(retain_graph=True)
                
                # Train encoder-decoder
                reconstructed = decoder(real_latent)
                reconstruction_error = mse_loss(batch, reconstructed)
                encoder_loss = 10 * torch.sqrt(reconstruction_error) + 0.2 * supervised_loss
                
                # Backward pass for encoder-decoder
                encoder_loss.backward()
                
                # Update weights
                generator_optimizer.step()
                encoder_optimizer.step()
                
                # Track losses
                adversarial_losses.append(gen_adversarial_loss.item())
                supervised_losses.append(supervised_loss.item())
                moment_matching_losses.append(moment_matching_loss.item())
                reconstruction_losses.append(reconstruction_error.item())
        
        # Train critic
        for _ in range(2):
            for batch in train_loader:
                # Generate noise
                noise = generate_temporal_noise(batch_size, feature_dim, seq_length)
                noise = torch.from_numpy(np.array(noise)).float().to(device)
                
                critic_optimizer.zero_grad()
                
                # Move batch to device
                batch = batch.to(device)
                
                # Get real and fake latent representations
                real_latent = encoder(batch)
                gen_latent = generator(noise).detach()
                gen_sequence = predictor(gen_latent)
                
                # Critic evaluations
                real_score = critic(real_latent)
                fake_score = critic(gen_sequence)
                fake_latent_score = critic(gen_latent)
                
                # Label smoothing for stability
                real_labels = torch.ones_like(real_score) * 0.9
                fake_labels = torch.zeros_like(fake_score) + 0.1
                
                # Critic losses
                real_loss = bce_loss(real_score, real_labels)
                fake_loss = bce_loss(fake_score, fake_labels)
                fake_latent_loss = bce_loss(fake_latent_score, fake_labels)
                
                # Total critic loss
                critic_loss = real_loss + fake_loss + fake_latent_loss
                
                # Backward pass and update
                critic_loss.backward()
                critic_optimizer.step()
                
                critic_losses.append(critic_loss.item())
        
        # Save checkpoints every 10 epochs
        if epoch % 10 == 0:
            torch.save(
                predictor.state_dict(), 
                os.path.join(output_dir, f'predictor_checkpoint_{epoch}.pt')
            )
            torch.save(
                generator.state_dict(), 
                os.path.join(output_dir, f'generator_checkpoint_{epoch}.pt')
            )
            torch.save(
                encoder.state_dict(), 
                os.path.join(output_dir, f'encoder_checkpoint_{epoch}.pt')
            )
            torch.save(
                decoder.state_dict(), 
                os.path.join(output_dir, f'decoder_checkpoint_{epoch}.pt')
            )
            torch.save(
                critic.state_dict(), 
                os.path.join(output_dir, f'critic_checkpoint_{epoch}.pt')
            )
            
            # Print progress
            print(
                f'Epoch: {epoch} | '
                f'Critic: {critic_loss.item():.4f} | '
                f'Adversarial: {gen_adversarial_loss.item():.4f} | '
                f'Supervised: {supervised_loss.item():.4f} | '
                f'Moment: {moment_matching_loss.item():.4f} | '
                f'Reconstruction: {reconstruction_error.item():.4f}'
            )
    
    print('Completed joint training')
    
    # Create loss plots
    create_loss_plot(
        reconstruction_losses, 
        "Reconstruction Loss", 
        "MSE", 
        os.path.join(output_dir, "reconstruction_loss.png")
    )
    create_loss_plot(
        supervised_losses, 
        "Supervised Loss", 
        "MSE", 
        os.path.join(output_dir, "supervised_loss.png")
    )
    create_loss_plot(
        adversarial_losses, 
        "Adversarial Loss", 
        "Binary Cross Entropy", 
        os.path.join(output_dir, "adversarial_loss.png")
    )
    create_loss_plot(
        moment_matching_losses, 
        "Moment Matching Loss", 
        "MSE", 
        os.path.join(output_dir, "moment_matching_loss.png")
    )
    create_loss_plot(
        critic_losses, 
        "Critic Loss", 
        "Binary Cross Entropy", 
        os.path.join(output_dir, "critic_loss.png")
    )
    
    # Generate synthetic data
    print('Generating synthetic data')
    generator.eval()
    predictor.eval()
    decoder.eval()
    
    # Generate noise for synthetic data
    noise = generate_temporal_noise(num_samples, feature_dim, seq_length)
    noise = torch.from_numpy(np.array(noise)).float().to(device)
    
    # Generate synthetic data
    with torch.no_grad():
        gen_latent = generator(noise)
        gen_sequence = predictor(gen_latent)
        gen_data = decoder(gen_sequence)
    
    # Convert to numpy and denormalize
    gen_data = gen_data.detach().cpu().numpy()
    synthetic_data = gen_data * max_values
    synthetic_data = synthetic_data + min_values
    
    return synthetic_data
