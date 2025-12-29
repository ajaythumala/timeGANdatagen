"""
Neural Network Architectures for Time Series GAN

This module defines the neural network architectures used in the time series GAN model.
"""

import torch
import torch.nn as nn


def initialize_weights(model):
    """
    Initialize weights for recurrent and linear layers.
    
    Args:
        model: PyTorch model
    """
    for module in model.modules():
        if isinstance(module, (nn.GRU, nn.LSTM, nn.RNN)):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    param.data.fill_(0)


class EncoderNetwork(nn.Module):
    """
    Encoder network that maps original time series to latent space.
    
    Attributes:
        recurrent_layer: GRU layer for sequence processing
        projection_layers: Fully connected layers for latent space projection
    """
    
    def __init__(self, input_dim=5, hidden_dim=20, num_layers=3, output_dim=20):
        """
        Initialize encoder network.
        
        Args:
            input_dim: Dimension of input features
            hidden_dim: Dimension of hidden state
            num_layers: Number of recurrent layers
            output_dim: Dimension of output latent space
        """
        super(EncoderNetwork, self).__init__()
        
        self.recurrent_layer = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True
        )
        
        self.projection_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )
        
        initialize_weights(self)

    def forward(self, input_sequence):
        """
        Forward pass through encoder.
        
        Args:
            input_sequence: Input time series [batch, seq_len, input_dim]
            
        Returns:
            latent_representation: Encoded representation [batch, seq_len, output_dim]
        """
        sequence_features, _ = self.recurrent_layer(input_sequence)
        latent_representation = self.projection_layers(sequence_features)
        return latent_representation


class DecoderNetwork(nn.Module):
    """
    Decoder network that maps latent space back to original space.
    
    Attributes:
        recurrent_layer: GRU layer for sequence processing
        time_projection: Fully connected layers for time dimension
        temp_projection: Fully connected layers for temperature dimensions
    """
    
    def __init__(self, input_dim=20, hidden_dim=20, num_layers=3, output_dim=5):
        """
        Initialize decoder network.
        
        Args:
            input_dim: Dimension of input latent space
            hidden_dim: Dimension of hidden state
            num_layers: Number of recurrent layers
            output_dim: Dimension of output features
        """
        super(DecoderNetwork, self).__init__()
        
        self.recurrent_layer = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True
        )
        
        # Separate projections for time and temperature
        self.time_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1)  # No activation for time
        )
        
        self.temp_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim-1),
            nn.Sigmoid()  # Sigmoid for temperature features
        )
        
        initialize_weights(self)

    def forward(self, latent_representation):
        """
        Forward pass through decoder.
        
        Args:
            latent_representation: Encoded representation [batch, seq_len, input_dim]
            
        Returns:
            reconstructed_sequence: Reconstructed time series [batch, seq_len, output_dim]
        """
        sequence_features, _ = self.recurrent_layer(latent_representation)
        
        # Generate time and temperature components
        time_component = self.time_projection(sequence_features)
        temp_component = self.temp_projection(sequence_features)
        
        # Concatenate components
        reconstructed_sequence = torch.cat([time_component, temp_component], dim=2)
        
        return reconstructed_sequence


class LatentGenerator(nn.Module):
    """
    Generator network that produces synthetic data in latent space.
    
    Attributes:
        recurrent_layer: GRU layer for sequence processing
        projection_layers: Fully connected layers for latent space projection
    """
    
    def __init__(self, input_dim=5, hidden_dim=20, num_layers=3, output_dim=20):
        """
        Initialize generator network.
        
        Args:
            input_dim: Dimension of input noise
            hidden_dim: Dimension of hidden state
            num_layers: Number of recurrent layers
            output_dim: Dimension of output latent space
        """
        super(LatentGenerator, self).__init__()
        
        self.recurrent_layer = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True
        )
        
        self.projection_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )
        
        initialize_weights(self)

    def forward(self, noise):
        """
        Forward pass through generator.
        
        Args:
            noise: Random noise [batch, seq_len, input_dim]
            
        Returns:
            latent_representation: Generated latent representation [batch, seq_len, output_dim]
        """
        sequence_features, _ = self.recurrent_layer(noise)
        latent_representation = self.projection_layers(sequence_features)
        return latent_representation


class SequencePredictor(nn.Module):
    """
    Sequence predictor network that predicts future states in latent space.
    
    Attributes:
        recurrent_layer: GRU layer for sequence processing
        projection_layers: Fully connected layers for latent space projection
    """
    
    def __init__(self, input_dim=20, hidden_dim=20, num_layers=2, output_dim=20):
        """
        Initialize sequence predictor network.
        
        Args:
            input_dim: Dimension of input latent space
            hidden_dim: Dimension of hidden state
            num_layers: Number of recurrent layers
            output_dim: Dimension of output latent space
        """
        super(SequencePredictor, self).__init__()
        
        self.recurrent_layer = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True
        )
        
        self.projection_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )
        
        initialize_weights(self)

    def forward(self, latent_sequence):
        """
        Forward pass through sequence predictor.
        
        Args:
            latent_sequence: Input latent sequence [batch, seq_len, input_dim]
            
        Returns:
            predicted_sequence: Predicted latent sequence [batch, seq_len, output_dim]
        """
        sequence_features, _ = self.recurrent_layer(latent_sequence)
        predicted_sequence = self.projection_layers(sequence_features)
        return predicted_sequence


class Critic(nn.Module):
    """
    Critic network that discriminates between real and synthetic data.
    
    Attributes:
        recurrent_layer: GRU layer for sequence processing
        projection_layers: Fully connected layers for classification
    """
    
    def __init__(self, input_dim=20, hidden_dim=20, num_layers=3):
        """
        Initialize critic network.
        
        Args:
            input_dim: Dimension of input latent space
            hidden_dim: Dimension of hidden state
            num_layers: Number of recurrent layers
        """
        super(Critic, self).__init__()
        
        self.recurrent_layer = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True
        )
        
        self.projection_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        initialize_weights(self)

    def forward(self, latent_sequence):
        """
        Forward pass through critic.
        
        Args:
            latent_sequence: Input latent sequence [batch, seq_len, input_dim]
            
        Returns:
            classification: Real/fake classification [batch, seq_len, 1]
        """
        sequence_features, _ = self.recurrent_layer(latent_sequence)
        classification = self.projection_layers(sequence_features)
        return classification
