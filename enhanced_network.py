#!/usr/bin/env python3
"""
Enhanced Neural Network Architecture
====================================

Scalable neural network implementation optimized for geometric optimization.
Features modern architecture, proper initialization, and geometric-aware operations.

Improvements over base NeuralNetwork:
- Configurable architecture sizes  
- ReLU activations with proper gradient flow
- Layer-wise parameter grouping for geometric operations
- Better initialization schemes
- Parameter scaling awareness
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import json


@dataclass  
class NetworkConfig:
    """Configuration for enhanced neural network."""
    layer_sizes: List[int]
    activation: str = 'relu'  # 'relu', 'tanh', 'sigmoid'
    output_activation: str = 'sigmoid'
    initialization: str = 'xavier'  # 'xavier', 'he', 'normal'
    learning_rate: float = 0.01
    use_bias: bool = True


class EnhancedNeuralNetwork:
    """
    Enhanced neural network with modern architecture and geometric optimization support.
    
    Key improvements:
    - Configurable depth/width
    - ReLU activations for better gradient flow  
    - Proper initialization schemes
    - Layer-wise geometric operations
    - Parameter group scaling
    """
    
    def __init__(self, config: NetworkConfig):
        self.config = config
        self.layer_sizes = config.layer_sizes
        self.learning_rate = config.learning_rate
        
        # Initialize network parameters
        self.weights = []
        self.biases = []
        
        self._initialize_parameters()
        
        # Track parameter groups for geometric operations
        self._setup_parameter_groups()
    
    def _initialize_parameters(self):
        """Initialize weights and biases using specified scheme."""
        self.weights = []
        self.biases = []
        
        for i in range(len(self.layer_sizes) - 1):
            input_size = self.layer_sizes[i]
            output_size = self.layer_sizes[i + 1]
            
            # Initialize weights
            if self.config.initialization == 'xavier':
                # Xavier/Glorot initialization
                limit = np.sqrt(6.0 / (input_size + output_size))
                weights = np.random.uniform(-limit, limit, (output_size, input_size))
            elif self.config.initialization == 'he':
                # He initialization (good for ReLU)
                std = np.sqrt(2.0 / input_size)
                weights = np.random.normal(0, std, (output_size, input_size))
            else:  # normal
                weights = np.random.randn(output_size, input_size) * 0.1
            
            self.weights.append(weights)
            
            # Initialize biases
            if self.config.use_bias:
                biases = np.zeros((output_size, 1))
                self.biases.append(biases)
            else:
                self.biases.append(None)
    
    def _setup_parameter_groups(self):
        """Setup parameter groups for layer-wise geometric operations."""
        self.parameter_groups = {
            'weights': self.weights,
            'biases': [b for b in self.biases if b is not None]
        }
    
    def _activation_function(self, x: np.ndarray, activation_type: str) -> np.ndarray:
        """Apply activation function."""
        if activation_type == 'relu':
            return np.maximum(0, x)
        elif activation_type == 'tanh':
            return np.tanh(x)
        elif activation_type == 'sigmoid':
            return np.where(x >= 0, 
                           1 / (1 + np.exp(-x)), 
                           np.exp(x) / (1 + np.exp(x)))
        else:
            raise ValueError(f"Unknown activation: {activation_type}")
    
    def _activation_derivative(self, x: np.ndarray, activation_type: str) -> np.ndarray:
        """Compute activation derivative."""
        if activation_type == 'relu':
            return (x > 0).astype(float)
        elif activation_type == 'tanh':
            return 1 - np.tanh(x) ** 2
        elif activation_type == 'sigmoid':
            sigmoid_x = self._activation_function(x, 'sigmoid')
            return sigmoid_x * (1 - sigmoid_x)
        else:
            raise ValueError(f"Unknown activation: {activation_type}")
    
    def feedforward(self, input_data: np.ndarray) -> Dict[str, np.ndarray]:
        """Forward pass with support for multiple activation functions."""
        inputs = input_data.reshape(-1, 1)
        
        activations = [inputs]
        pre_activations = []
        
        for i in range(len(self.weights)):
            # Linear transformation
            z = np.dot(self.weights[i], activations[-1])
            if self.config.use_bias and self.biases[i] is not None:
                z = z + self.biases[i]
            
            pre_activations.append(z)
            
            # Apply activation
            if i == len(self.weights) - 1:
                # Output layer
                a = self._activation_function(z, self.config.output_activation)
            else:
                # Hidden layers
                a = self._activation_function(z, self.config.activation)
            
            activations.append(a)
        
        return {
            'activations': activations,
            'pre_activations': pre_activations,
            'outputs': activations[-1].flatten()
        }
    
    def calculate_loss(self, samples: List[Dict]) -> float:
        """Calculate average loss across samples."""
        total_loss = 0.0
        for sample in samples:
            result = self.feedforward(sample['input'])
            error = np.mean(np.abs(sample['output'] - result['outputs']))
            total_loss += error
        return total_loss / len(samples)
    
    def train_single(self, input_data: np.ndarray, target: np.ndarray) -> float:
        """Single backpropagation step with modern activations."""
        # Forward pass
        forward_result = self.feedforward(input_data)
        activations = forward_result['activations']
        pre_activations = forward_result['pre_activations']
        
        targets = target.reshape(-1, 1)
        
        # Backward pass
        errors = [None] * len(self.weights)
        gradients_w = [None] * len(self.weights)
        gradients_b = [None] * len(self.weights)
        
        # Output layer error
        output_error = targets - activations[-1]
        
        # Backpropagate errors
        for i in reversed(range(len(self.weights))):
            if i == len(self.weights) - 1:
                # Output layer
                activation_derivative = self._activation_derivative(
                    pre_activations[i], self.config.output_activation
                )
                errors[i] = output_error * activation_derivative
            else:
                # Hidden layers
                activation_derivative = self._activation_derivative(
                    pre_activations[i], self.config.activation
                )
                errors[i] = np.dot(self.weights[i + 1].T, errors[i + 1]) * activation_derivative
            
            # Compute gradients
            gradients_w[i] = np.dot(errors[i], activations[i].T)
            if self.config.use_bias and self.biases[i] is not None:
                gradients_b[i] = errors[i]
        
        # Update parameters
        for i in range(len(self.weights)):
            self.weights[i] += self.learning_rate * gradients_w[i]
            if self.config.use_bias and self.biases[i] is not None:
                self.biases[i] += self.learning_rate * gradients_b[i]
        
        return np.mean(np.abs(output_error))
    
    def to_vector(self) -> np.ndarray:
        """Flatten all network parameters into a single vector."""
        vectors = []
        
        # Flatten weights
        for weight_matrix in self.weights:
            vectors.append(weight_matrix.flatten())
        
        # Flatten biases
        for bias_vector in self.biases:
            if bias_vector is not None:
                vectors.append(bias_vector.flatten())
        
        return np.concatenate(vectors)
    
    def from_vector(self, vector: np.ndarray) -> None:
        """Restore network parameters from a flattened vector."""
        idx = 0
        
        # Restore weights
        for i, weight_matrix in enumerate(self.weights):
            size = weight_matrix.size
            self.weights[i] = vector[idx:idx + size].reshape(weight_matrix.shape)
            idx += size
        
        # Restore biases
        for i, bias_vector in enumerate(self.biases):
            if bias_vector is not None:
                size = bias_vector.size
                self.biases[i] = vector[idx:idx + size].reshape(bias_vector.shape)
                idx += size
    
    def layer_wise_to_vectors(self) -> List[np.ndarray]:
        """Get separate vectors for each layer (weights + biases)."""
        layer_vectors = []
        
        for i in range(len(self.weights)):
            layer_params = [self.weights[i].flatten()]
            if self.biases[i] is not None:
                layer_params.append(self.biases[i].flatten())
            layer_vectors.append(np.concatenate(layer_params))
        
        return layer_vectors
    
    def from_layer_vectors(self, layer_vectors: List[np.ndarray]) -> None:
        """Restore network from layer-wise vectors."""
        for i, layer_vector in enumerate(layer_vectors):
            idx = 0
            
            # Restore weight
            weight_size = self.weights[i].size
            self.weights[i] = layer_vector[idx:idx + weight_size].reshape(self.weights[i].shape)
            idx += weight_size
            
            # Restore bias
            if self.biases[i] is not None:
                bias_size = self.biases[i].size
                self.biases[i] = layer_vector[idx:idx + bias_size].reshape(self.biases[i].shape)
    
    def clone(self) -> 'EnhancedNeuralNetwork':
        """Create a deep copy of the network."""
        new_net = EnhancedNeuralNetwork(self.config)
        
        # Copy weights
        new_net.weights = [w.copy() for w in self.weights]
        
        # Copy biases
        new_net.biases = [b.copy() if b is not None else None for b in self.biases]
        
        return new_net
    
    def get_parameter_stats(self) -> Dict[str, float]:
        """Get statistics about network parameters."""
        all_weights = np.concatenate([w.flatten() for w in self.weights])
        
        stats = {
            'total_parameters': len(self.to_vector()),
            'weight_mean': float(np.mean(all_weights)),
            'weight_std': float(np.std(all_weights)),
            'weight_min': float(np.min(all_weights)),
            'weight_max': float(np.max(all_weights)),
            'num_layers': len(self.weights),
            'layer_sizes': self.layer_sizes
        }
        
        if any(b is not None for b in self.biases):
            all_biases = np.concatenate([b.flatten() for b in self.biases if b is not None])
            stats.update({
                'bias_mean': float(np.mean(all_biases)),
                'bias_std': float(np.std(all_biases))
            })
        
        return stats


class GeometricAwareOptimizer:
    """
    Enhanced optimizer with geometric awareness for parameter scaling.
    """
    
    def __init__(self, network: EnhancedNeuralNetwork):
        self.network = network
        self.parameter_scales = self._compute_parameter_scales()
    
    def _compute_parameter_scales(self) -> Dict[str, float]:
        """Compute appropriate scales for different parameter groups."""
        scales = {}
        
        # Weight scales based on layer sizes
        for i, weight_matrix in enumerate(self.network.weights):
            fan_in = weight_matrix.shape[1]
            fan_out = weight_matrix.shape[0]
            # Use Xavier-style scaling
            scale = np.sqrt(6.0 / (fan_in + fan_out))
            scales[f'weight_{i}'] = scale
        
        # Bias scales (typically smaller)
        for i, bias_vector in enumerate(self.network.biases):
            if bias_vector is not None:
                scales[f'bias_{i}'] = 0.1
        
        return scales
    
    def scale_perturbation(self, perturbation: np.ndarray) -> np.ndarray:
        """Scale perturbation vector according to parameter types."""
        scaled_perturbation = perturbation.copy()
        idx = 0
        
        # Scale weight perturbations
        for i, weight_matrix in enumerate(self.network.weights):
            size = weight_matrix.size
            scale = self.parameter_scales[f'weight_{i}']
            scaled_perturbation[idx:idx + size] *= scale
            idx += size
        
        # Scale bias perturbations
        for i, bias_vector in enumerate(self.network.biases):
            if bias_vector is not None:
                size = bias_vector.size
                scale = self.parameter_scales[f'bias_{i}']
                scaled_perturbation[idx:idx + size] *= scale
                idx += size
        
        return scaled_perturbation
    
    def geometric_step(self, direction: np.ndarray, step_size: float) -> np.ndarray:
        """Take a geometry-aware step in parameter space."""
        current_vector = self.network.to_vector()
        
        # Scale direction appropriately
        scaled_direction = self.scale_perturbation(direction)
        
        # Take step
        new_vector = current_vector + step_size * scaled_direction
        
        return new_vector


def create_standard_config() -> NetworkConfig:
    """Create standard enhanced network configuration."""
    return NetworkConfig(
        layer_sizes=[10, 128, 64, 10],
        activation='relu',
        output_activation='sigmoid', 
        initialization='he',
        learning_rate=0.001,
        use_bias=True
    )


def create_large_config() -> NetworkConfig:
    """Create large enhanced network configuration."""
    return NetworkConfig(
        layer_sizes=[10, 256, 128, 64, 10],
        activation='relu',
        output_activation='sigmoid',
        initialization='he', 
        learning_rate=0.001,
        use_bias=True
    )

def create_massive_config() -> NetworkConfig:
    """Create massive network configuration for maximum accuracy (~200K params)."""
    return NetworkConfig(
        layer_sizes=[10, 1024, 512, 256, 128, 10],
        activation='relu',
        output_activation='sigmoid',
        initialization='he',
        learning_rate=0.001,
        use_bias=True
    )

def create_ultra_config() -> NetworkConfig:
    """Create ultra-large network configuration for word sorting mastery (~400K params)."""
    return NetworkConfig(
        layer_sizes=[10, 2048, 1024, 512, 256, 128, 10],
        activation='relu',
        output_activation='sigmoid',
        initialization='he',
        learning_rate=0.001,
        use_bias=True
    )


def test_enhanced_network():
    """Test the enhanced network implementation."""
    print("Testing Enhanced Neural Network")
    print("=" * 40)
    
    # Test different configurations
    configs = {
        'standard': create_standard_config(),
        'large': create_large_config()
    }
    
    for name, config in configs.items():
        print(f"\nTesting {name} configuration:")
        print(f"Architecture: {' -> '.join(map(str, config.layer_sizes))}")
        
        network = EnhancedNeuralNetwork(config)
        
        # Test forward pass
        test_input = np.random.randn(10)
        result = network.feedforward(test_input)
        print(f"Forward pass output shape: {result['outputs'].shape}")
        
        # Test vector operations
        vector = network.to_vector()
        print(f"Parameter vector length: {len(vector)}")
        
        # Test cloning
        cloned = network.clone()
        clone_vector = cloned.to_vector()
        print(f"Clone vector identical: {np.allclose(vector, clone_vector)}")
        
        # Test parameter statistics
        stats = network.get_parameter_stats()
        print(f"Total parameters: {stats['total_parameters']}")
        print(f"Weight statistics: mean={stats['weight_mean']:.4f}, std={stats['weight_std']:.4f}")
        
        # Test geometric optimizer
        optimizer = GeometricAwareOptimizer(network)
        random_direction = np.random.randn(len(vector))
        scaled_direction = optimizer.scale_perturbation(random_direction)
        print(f"Perturbation scaling applied: {np.std(scaled_direction) / np.std(random_direction):.4f}")


if __name__ == "__main__":
    test_enhanced_network()