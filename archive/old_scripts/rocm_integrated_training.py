#!/usr/bin/env python3
"""
ROCm-Accelerated Integrated Step-by-Step Training
=================================================

GPU-accelerated implementation of step-by-step integrated training using ROCm.
Optimized for AMD GPUs with vectorized geometric operations.

Requirements:
- PyTorch 2.4.1+rocm6.0 (see ../rocm/ROCm_Training_Success_Guide.md)
- ROCm 7.1.1 drivers
- AMD GPU with gfx906+ architecture
"""

import torch
import torch.nn as nn
import numpy as np
import time
import random
from typing import List, Dict, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt

# ROCm device detection and setup
print(f"=== GPU Detection Debug ===")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"ROCm GPU detected: {torch.cuda.get_device_name()}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    GPU_AVAILABLE = True
else:
    device = torch.device("cpu")
    print("Warning: ROCm GPU not detected, falling back to CPU")
    GPU_AVAILABLE = False

print(f"Final device: {device}")
print(f"GPU Available: {GPU_AVAILABLE}")
print(f"=============================")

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
    device: str = 'cuda'

class ROCmNeuralNetwork(nn.Module):
    """GPU-accelerated neural network for ROCm."""
    
    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        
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
    
    def to_vector(self) -> torch.Tensor:
        """Convert network parameters to GPU vector."""
        params = []
        for param in self.network.parameters():
            params.append(param.data.flatten())
        return torch.cat(params)
    
    def from_vector(self, vector: torch.Tensor):
        """Load network parameters from GPU vector."""
        vector = vector.to(self.device)
        idx = 0
        for param in self.network.parameters():
            param_size = param.numel()
            param.data = vector[idx:idx + param_size].reshape(param.shape)
            idx += param_size
    
    def clone(self):
        """Create deep copy of network."""
        new_net = ROCmNeuralNetwork(self.config)
        new_net.network.load_state_dict(self.network.state_dict())
        return new_net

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

class ROCmVectorspaceTrainer:
    """ROCm-accelerated trainer for geometric neural network optimization."""
    
    def __init__(self, config: NetworkConfig, dataset_size: int = 1000):
        print(f"Initializing ROCm trainer on device: {device}")
        
        # Update config for detected device
        config.device = str(device)
        
        self.network = ROCmNeuralNetwork(config)
        
        # Generate datasets
        full_dataset = WordSortingDataset(dataset_size).data
        split_idx = int(0.8 * len(full_dataset))
        self.training_data = full_dataset[:split_idx]
        self.test_data = full_dataset[split_idx:]
        
        print(f"Network parameters: {sum(p.numel() for p in self.network.network.parameters()):,}")
        print(f"Training samples: {len(self.training_data)}")
        print(f"Test samples: {len(self.test_data)}")
    
    def calculate_accuracy(self, test_samples: List[Dict]) -> float:
        """Calculate character-level accuracy."""
        self.network.network.eval()
        correct_chars = 0
        total_chars = 0
        
        with torch.no_grad():
            for sample in test_samples:
                x = torch.FloatTensor(sample['input']).unsqueeze(0).to(self.network.device)
                output = self.network.network(x).cpu().numpy().flatten()
                predicted = np.round(np.clip(output, 0, 25)).astype(int)
                
                correct_chars += np.sum(predicted == sample['output'])
                total_chars += len(sample['output'])
        
        return correct_chars / total_chars
    
    def generate_random_unit_vector(self, size: int) -> torch.Tensor:
        """Generate random unit vector on GPU."""
        vector = torch.randn(size, device=self.network.device)
        return vector / torch.norm(vector)
    
    def train_standard_only(self, epochs: int = 100000) -> List[TrainingMetrics]:
        """GPU-accelerated standard backpropagation training."""
        print("Training Method 1: Standard Backpropagation (ROCm)")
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
    
    def train_with_vector_jump(self, epochs: int = 100000) -> List[TrainingMetrics]:
        """GPU-accelerated backprop + vector jump training."""
        print("Training Method 2: Backpropagation + Vector Space Jump (ROCm)")
        print("-" * 50)
        
        metrics = []
        start_time = time.time()
        
        # Vector jump parameters
        jump_factor = 10.0
        jump_stats = {'accepted': 0, 'total': 0}
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # Step 1: Capture gradient direction from backprop
            v_before = self.network.to_vector()
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            v_after = self.network.to_vector()
            gradient_direction = v_after - v_before
            
            # Step 2: Vector space jump using GPU acceleration
            loss, jump_accepted = self._rocm_vector_jump_step(
                mini_batch, jump_factor, gradient_direction
            )
            
            # Update statistics
            jump_stats['total'] += 1
            if jump_accepted:
                jump_stats['accepted'] += 1
            else:
                jump_factor = max(0.05, jump_factor * 0.99)
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                jump_rate = jump_stats['accepted'] / jump_stats['total'] if jump_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed,
                    jump_accepted=jump_accepted,
                    jump_factor=jump_factor
                ))
                
                print(f"Backprop+Vector - Epoch {epoch:5d}, Loss: {loss:.6f}, Accuracy: {accuracy:.3f}, "
                      f"Jump Rate: {jump_rate:.3f}")
        
        return metrics
    
    def train_full_integrated(self, epochs: int = 100000) -> List[TrainingMetrics]:
        """GPU-accelerated full integrated training with all geometric methods."""
        print("Training Method 3: Full Integrated (Backprop + Vector + Hypersphere) ROCm")
        print("-" * 50)
        
        metrics = []
        start_time = time.time()
        
        # Method parameters
        jump_factor = 10.0
        sphere_radius = 1.0
        jump_stats = {'accepted': 0, 'total': 0}
        sphere_stats = {'accepted': 0, 'total': 0}
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # Step 1: Capture gradient direction from backprop
            v_before = self.network.to_vector()
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            v_after = self.network.to_vector()
            gradient_direction = v_after - v_before
            
            # Step 2: Vector space jump
            loss_after_jump, jump_accepted = self._rocm_vector_jump_step(
                mini_batch, jump_factor, gradient_direction
            )
            
            # Step 3: Hypersphere search
            final_loss, sphere_accepted = self._rocm_hypersphere_step(
                mini_batch, sphere_radius, gradient_direction
            )
            
            # Update statistics
            jump_stats['total'] += 1
            sphere_stats['total'] += 1
            
            if jump_accepted:
                jump_stats['accepted'] += 1
            else:
                jump_factor = max(0.05, jump_factor * 0.99)
                
            if sphere_accepted:
                sphere_stats['accepted'] += 1
            else:
                sphere_radius = max(0.01, sphere_radius * 0.995)
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                jump_rate = jump_stats['accepted'] / jump_stats['total'] if jump_stats['total'] > 0 else 0
                sphere_rate = sphere_stats['accepted'] / sphere_stats['total'] if sphere_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=final_loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed,
                    jump_accepted=sphere_accepted,
                    jump_factor=sphere_radius
                ))
                
                print(f"Full Integrated - Epoch {epoch:5d}, Loss: {final_loss:.6f}, Accuracy: {accuracy:.3f}, "
                      f"Jump: {jump_rate:.3f}, Sphere: {sphere_rate:.3f}")
        
        return metrics
    
    def _rocm_vector_jump_step(self, mini_batch: List[Dict], jump_factor: float, 
                              gradient_direction: torch.Tensor) -> Tuple[float, bool]:
        """GPU-accelerated vector jump step."""
        # Current state
        v1 = self.network.to_vector()
        current_loss = self.network.calculate_loss(mini_batch)
        
        # Generate candidates on GPU
        candidates = []
        
        # Gradient direction candidate
        if torch.norm(gradient_direction) > 1e-10:
            v2_gradient = v1 + jump_factor * gradient_direction
            candidates.append(('gradient', v2_gradient))
        
        # Random direction candidates
        for i in range(4):
            random_dir = self.generate_random_unit_vector(len(v1))
            distance = torch.norm(gradient_direction) * jump_factor
            v2_random = v1 + distance * random_dir
            candidates.append((f'random_{i}', v2_random))
        
        # Evaluate candidates on GPU
        best_loss = current_loss
        best_network = None
        jump_accepted = False
        
        for label, candidate_vec in candidates:
            candidate_net = self.network.clone()
            candidate_net.from_vector(candidate_vec)
            candidate_loss = candidate_net.calculate_loss(mini_batch)
            
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_network = candidate_net
                jump_accepted = True
        
        # Update network if improvement found
        if jump_accepted:
            self.network = best_network
        
        return best_loss, jump_accepted
    
    def _rocm_hypersphere_step(self, mini_batch: List[Dict], radius: float, 
                              gradient_direction: torch.Tensor) -> Tuple[float, bool]:
        """GPU-accelerated hypersphere search step."""
        v0 = self.network.to_vector()
        current_loss = self.network.calculate_loss(mini_batch)
        
        # Generate candidates on GPU
        candidates = []
        
        # Gradient direction
        if torch.norm(gradient_direction) > 1e-10:
            gradient_unit = gradient_direction / torch.norm(gradient_direction)
            candidate_vec = v0 + radius * gradient_unit
            candidates.append(('gradient', candidate_vec))
        
        # Random directions on GPU
        for i in range(7):
            random_dir = self.generate_random_unit_vector(len(v0))
            candidate_vec = v0 + radius * random_dir
            candidates.append((f'random_{i}', candidate_vec))
        
        # Evaluate candidates
        best_loss = current_loss
        best_network = None
        sphere_accepted = False
        
        for label, candidate_vec in candidates:
            candidate_net = self.network.clone()
            candidate_net.from_vector(candidate_vec)
            candidate_loss = candidate_net.calculate_loss(mini_batch)
            
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_network = candidate_net
                sphere_accepted = True
        
        # Update network if improvement found
        if sphere_accepted:
            self.network = best_network
        
        return best_loss, sphere_accepted

def create_large_config() -> NetworkConfig:
    """Create larger network configuration for higher accuracy."""
    return NetworkConfig(
        layer_sizes=[10, 1024, 512, 256, 128, 10],  # ~200K parameters
        activation='relu',
        learning_rate=0.001,
        device='cuda'
    )

def create_massive_config() -> NetworkConfig:
    """Create massive network configuration for maximum accuracy."""
    return NetworkConfig(
        layer_sizes=[10, 2048, 1024, 512, 256, 128, 10],  # ~400K parameters
        activation='relu',
        learning_rate=0.001,
        device='cuda'
    )

def main():
    """Main training execution with ROCm acceleration."""
    print("=" * 70)
    print("ROCm-ACCELERATED VECTORSPACE NEURAL NETWORK TRAINING")
    print("=" * 70)
    
    # Create large network for higher accuracy
    config = create_large_config()
    trainer = ROCmVectorspaceTrainer(config, dataset_size=1000)
    
    print(f"\nDevice: {device}")
    print(f"Network: {config.layer_sizes}")
    print(f"Parameters: {sum(p.numel() for p in trainer.network.network.parameters()):,}")
    
    # Run all three training methods
    print(f"\n🚀 Starting integrated training with GPU acceleration...")
    
    # Method 1: Standard backprop
    metrics1 = trainer.train_standard_only(epochs=50000)  # Reduced for demo
    
    # Method 2: Backprop + Vector jump  
    trainer2 = ROCmVectorspaceTrainer(config, dataset_size=1000)
    metrics2 = trainer2.train_with_vector_jump(epochs=50000)
    
    # Method 3: Full integrated
    trainer3 = ROCmVectorspaceTrainer(config, dataset_size=1000) 
    metrics3 = trainer3.train_full_integrated(epochs=50000)
    
    # Print final results
    print("\n" + "=" * 70)
    print("ROCm-ACCELERATED TRAINING RESULTS")
    print("=" * 70)
    
    final1 = metrics1[-1]
    final2 = metrics2[-1]  
    final3 = metrics3[-1]
    
    print(f"Standard Only:")
    print(f"  Final Loss: {final1.loss:.6f}")
    print(f"  Final Accuracy: {final1.accuracy:.3f}")
    print(f"  Time: {final1.time_elapsed:.1f}s")
    
    improvement2 = ((final1.loss - final2.loss) / final1.loss) * 100
    print(f"\nBackprop + Vector:")
    print(f"  Final Loss: {final2.loss:.6f}")
    print(f"  Final Accuracy: {final2.accuracy:.3f}")
    print(f"  Time: {final2.time_elapsed:.1f}s")
    print(f"  GPU Speedup: {final1.time_elapsed / final2.time_elapsed:.1f}x")
    print(f"  Improvement over standard: {improvement2:.1f}%")
    
    improvement3 = ((final2.loss - final3.loss) / final2.loss) * 100
    print(f"\nFull Integrated:")
    print(f"  Final Loss: {final3.loss:.6f}")
    print(f"  Final Accuracy: {final3.accuracy:.3f}")
    print(f"  Time: {final3.time_elapsed:.1f}s")
    print(f"  GPU Speedup: {final1.time_elapsed / final3.time_elapsed:.1f}x")
    print(f"  Improvement over backprop+vector: {improvement3:.1f}%")

if __name__ == "__main__":
    main()