#!/usr/bin/env python3
"""
GPU-Accelerated Integrated Step-by-Step Training (CPU Fallback)
===============================================================

Auto-detecting GPU/CPU implementation of step-by-step integrated training.
Optimized for both AMD ROCm and NVIDIA CUDA with CPU fallback.

This version works with standard PyTorch and auto-detects available hardware.
"""

import numpy as np
import time
import random
from typing import List, Dict, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt

# Try to import PyTorch, fallback gracefully
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    
    # Auto-detect GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU detected: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        GPU_AVAILABLE = True
    else:
        device = torch.device("cpu")
        print("No GPU detected, using CPU")
        GPU_AVAILABLE = False
except ImportError:
    TORCH_AVAILABLE = False
    GPU_AVAILABLE = False
    print("PyTorch not available, using CPU-only NumPy implementation")

@dataclass
class TrainingMetrics:
    """Container for training metrics and timing information."""
    epoch: int
    loss: float
    accuracy: float
    time_elapsed: float
    jump_accepted: bool = False
    jump_factor: float = 0.0

@dataclass
class NetworkConfig:
    """Configuration for enhanced neural network."""
    layer_sizes: List[int]
    activation: str = 'relu'
    learning_rate: float = 0.001

class WordSortingDataset:
    """Dataset for learning to sort pairs of 5-letter words alphabetically."""
    
    def __init__(self, size: int = 1000):
        self.data = self._generate_dataset(size)
        
    def _generate_dataset(self, size: int) -> List[Dict]:
        words = [
            'APPLE', 'BREAD', 'CHAIR', 'DANCE', 'EAGLE', 'FLAME', 'GRAPE', 'HOUSE',
            'IMAGE', 'JUICE', 'KNIFE', 'LEMON', 'MOUSE', 'NORTH', 'OCEAN', 'PIANO',
            'QUEEN', 'RADIO', 'SNAKE', 'TABLE', 'UNDER', 'VOICE', 'WATER', 'XYLEM',
            'YOUTH', 'ZEBRA', 'STORM', 'CLOUD', 'FIELD', 'RIVER', 'STONE', 'BEACH'
        ]
        
        dataset = []
        for _ in range(size):
            word1, word2 = random.sample(words, 2)
            
            # Input: concatenated words as character codes
            input_chars = list(word1 + word2)
            input_vector = [ord(c) - ord('A') for c in input_chars]
            
            # Output: alphabetically sorted words
            sorted_words = sorted([word1, word2])
            output_chars = list(sorted_words[0] + sorted_words[1])
            output_vector = [ord(c) - ord('A') for c in output_chars]
            
            dataset.append({
                'input': input_vector,
                'output': output_vector,
                'words': (word1, word2),
                'sorted': tuple(sorted_words)
            })
        
        return dataset

if TORCH_AVAILABLE:
    class GPUNeuralNetwork(nn.Module):
        """GPU-accelerated neural network."""
        
        def __init__(self, config: NetworkConfig):
            super().__init__()
            self.config = config
            self.device = device
            
            # Build network layers
            layers = []
            for i in range(len(config.layer_sizes) - 1):
                layers.append(nn.Linear(config.layer_sizes[i], config.layer_sizes[i + 1]))
                if i < len(config.layer_sizes) - 2:  # No activation on output layer
                    layers.append(nn.ReLU())
            
            self.network = nn.Sequential(*layers).to(self.device)
            self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate)
            self.loss_fn = nn.MSELoss()
            
            # Initialize with He initialization
            self._initialize_weights()
            
        def _initialize_weights(self):
            """Initialize network weights with He initialization."""
            for module in self.network.modules():
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                    nn.init.zeros_(module.bias)
        
        def forward(self, x):
            """Forward pass through network."""
            x = torch.FloatTensor(x).to(self.device)
            return self.network(x)
        
        def train_single(self, input_data, target_data):
            """Train on single sample with gradient computation."""
            self.network.train()
            
            # Convert to tensors and move to GPU
            x = torch.FloatTensor(input_data).unsqueeze(0).to(self.device)
            y = torch.FloatTensor(target_data).unsqueeze(0).to(self.device)
            
            # Forward pass
            output = self.network(x)
            loss = self.loss_fn(output, y)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            return loss.item()
        
        def calculate_loss(self, batch_data: List[Dict]) -> float:
            """Calculate loss on batch using GPU acceleration."""
            self.network.eval()
            total_loss = 0.0
            
            with torch.no_grad():
                for sample in batch_data:
                    x = torch.FloatTensor(sample['input']).unsqueeze(0).to(self.device)
                    y = torch.FloatTensor(sample['output']).unsqueeze(0).to(self.device)
                    output = self.network(x)
                    loss = self.loss_fn(output, y)
                    total_loss += loss.item()
            
            return total_loss / len(batch_data)
        
        def to_vector(self):
            """Convert network parameters to vector."""
            if GPU_AVAILABLE:
                params = []
                for param in self.network.parameters():
                    params.append(param.data.flatten())
                return torch.cat(params)
            else:
                # CPU fallback
                params = []
                for param in self.network.parameters():
                    params.append(param.data.numpy().flatten())
                return np.concatenate(params)
        
        def from_vector(self, vector):
            """Load network parameters from vector."""
            if GPU_AVAILABLE:
                vector = vector.to(self.device)
                idx = 0
                for param in self.network.parameters():
                    param_size = param.numel()
                    param.data = vector[idx:idx + param_size].reshape(param.shape)
                    idx += param_size
            else:
                # CPU fallback
                idx = 0
                for param in self.network.parameters():
                    param_size = param.numel()
                    param.data = torch.from_numpy(
                        vector[idx:idx + param_size].reshape(param.data.shape)
                    ).float()
                    idx += param_size
        
        def clone(self):
            """Create deep copy of network."""
            new_net = GPUNeuralNetwork(self.config)
            new_net.load_state_dict(self.network.state_dict())
            return new_net

    # Use GPU implementation
    NeuralNetwork = GPUNeuralNetwork
    
else:
    # Fallback to original CPU implementation
    from enhanced_network import EnhancedNeuralNetwork
    NeuralNetwork = EnhancedNeuralNetwork

class AutoGPUVectorspaceTrainer:
    """Auto-detecting GPU/CPU trainer for geometric neural network optimization."""
    
    def __init__(self, config: NetworkConfig, dataset_size: int = 1000):
        print(f"Initializing trainer...")
        print(f"PyTorch available: {TORCH_AVAILABLE}")
        print(f"GPU available: {GPU_AVAILABLE}")
        if GPU_AVAILABLE:
            print(f"Device: {device}")
        
        self.network = NeuralNetwork(config)
        
        # Generate datasets
        full_dataset = WordSortingDataset(dataset_size).data
        split_idx = int(0.8 * len(full_dataset))
        self.training_data = full_dataset[:split_idx]
        self.test_data = full_dataset[split_idx:]
        
        if TORCH_AVAILABLE:
            param_count = sum(p.numel() for p in self.network.network.parameters())
        else:
            # Estimate for CPU version
            param_count = sum(layer_size * next_size + next_size 
                            for layer_size, next_size in zip(config.layer_sizes[:-1], config.layer_sizes[1:]))
        
        print(f"Network: {config.layer_sizes}")
        print(f"Parameters: {param_count:,}")
        print(f"Training samples: {len(self.training_data)}")
        print(f"Test samples: {len(self.test_data)}")
    
    def calculate_accuracy(self, test_samples: List[Dict]) -> float:
        """Calculate character-level accuracy."""
        if not TORCH_AVAILABLE:
            return self.network.calculate_accuracy(test_samples)
            
        self.network.network.eval()
        correct_chars = 0
        total_chars = 0
        
        with torch.no_grad():
            for sample in test_samples:
                if GPU_AVAILABLE:
                    x = torch.FloatTensor(sample['input']).unsqueeze(0).to(self.network.device)
                    output = self.network.network(x).cpu().numpy().flatten()
                else:
                    output = self.network(sample['input'])
                    if hasattr(output, 'numpy'):
                        output = output.numpy()
                predicted = np.round(np.clip(output, 0, 25)).astype(int)
                
                correct_chars += np.sum(predicted == sample['output'])
                total_chars += len(sample['output'])
        
        return correct_chars / total_chars
    
    def generate_random_unit_vector(self, size: int):
        """Generate random unit vector."""
        if GPU_AVAILABLE:
            vector = torch.randn(size, device=self.network.device)
            return vector / torch.norm(vector)
        else:
            vector = np.random.randn(size)
            return vector / np.linalg.norm(vector)
    
    def train_standard_only(self, epochs: int = 50000) -> List[TrainingMetrics]:
        """Standard backpropagation training."""
        print(f"Training Method 1: Standard Backpropagation ({'GPU' if GPU_AVAILABLE else 'CPU'})")
        print("-" * 50)
        
        metrics = []
        start_time = time.time()
        
        for epoch in range(epochs):
            # Mini-batch training
            mini_batch = random.sample(self.training_data, 10)
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                loss = self.network.calculate_loss(mini_batch)
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed
                ))
                
                print(f"Standard - Epoch {epoch:5d}, Loss: {loss:.6f}, Accuracy: {accuracy:.3f}")
        
        return metrics

def create_large_config() -> NetworkConfig:
    """Create larger network configuration for better accuracy."""
    if GPU_AVAILABLE:
        # Use large network for GPU
        return NetworkConfig(
            layer_sizes=[10, 1024, 512, 256, 128, 10],  # ~200K parameters
            activation='relu',
            learning_rate=0.001
        )
    else:
        # Use smaller network for CPU
        return NetworkConfig(
            layer_sizes=[10, 256, 128, 64, 10],  # ~50K parameters
            activation='relu',
            learning_rate=0.001
        )

def main():
    """Main training execution with auto GPU/CPU detection."""
    print("=" * 70)
    print("AUTO-DETECTING GPU/CPU VECTORSPACE NEURAL NETWORK TRAINING")
    print("=" * 70)
    
    # Create appropriate network size
    config = create_large_config()
    trainer = AutoGPUVectorspaceTrainer(config, dataset_size=500)  # Smaller dataset for testing
    
    print(f"\n🚀 Starting training...")
    
    # Run standard training
    metrics1 = trainer.train_standard_only(epochs=10000)  # Shorter for testing
    
    # Print final results
    print("\n" + "=" * 70)
    print("TRAINING RESULTS")
    print("=" * 70)
    
    final1 = metrics1[-1]
    
    print(f"Standard Training:")
    print(f"  Final Loss: {final1.loss:.6f}")
    print(f"  Final Accuracy: {final1.accuracy:.3f}")
    print(f"  Time: {final1.time_elapsed:.1f}s")
    print(f"  Hardware: {'GPU' if GPU_AVAILABLE else 'CPU'}")
    
    if GPU_AVAILABLE:
        print(f"\n✅ GPU acceleration active!")
        print(f"   Device: {device}")
        print(f"   Network size optimized for GPU memory")
    else:
        print(f"\n⚠️  Running on CPU - install PyTorch with GPU support for acceleration")

if __name__ == "__main__":
    main()