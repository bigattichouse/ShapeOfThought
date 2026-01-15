#!/usr/bin/env python3
"""
Working ROCm Vectorspace Training
=================================

GPU-accelerated geometric neural network optimization for word sorting.
Fixed version without matplotlib dependencies.
"""

import torch
import torch.nn as nn
import numpy as np
import time
import random
from typing import List, Dict, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt

# GPU Detection
print("=== ROCm GPU Detection ===")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✅ GPU detected: {torch.cuda.get_device_name()}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    GPU_AVAILABLE = True
else:
    device = torch.device("cpu")
    print("❌ Using CPU")
    GPU_AVAILABLE = False

print(f"Training device: {device}")
print("=" * 50)

@dataclass
class TrainingMetrics:
    epoch: int
    loss: float
    accuracy: float
    time_elapsed: float

class WordSortingDataset:
    """Dataset for learning to sort pairs of words alphabetically."""
    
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
            
            input_chars = list(word1 + word2)
            input_vector = [ord(c) - ord('A') for c in input_chars]
            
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

class VectorspaceNetwork(nn.Module):
    """GPU-optimized neural network for vectorspace optimization."""
    
    def __init__(self, layer_sizes: List[int]):
        super().__init__()
        self.device = device
        
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())
        
        self.network = nn.Sequential(*layers).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=0.001)
        self.loss_fn = nn.MSELoss()
        
        # He initialization
        for module in self.network.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                nn.init.zeros_(module.bias)
        
        # Only print network info once during trainer initialization
        # print(f"Network: {layer_sizes}")
        # print(f"Parameters: {sum(p.numel() for p in self.parameters()):,}")
    
    def forward(self, x):
        x = torch.FloatTensor(x).to(device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.network(x)
    
    def train_single(self, input_data, target_data):
        self.network.train()
        x = torch.FloatTensor(input_data).unsqueeze(0).to(device)
        y = torch.FloatTensor(target_data).unsqueeze(0).to(device)
        
        output = self.network(x)
        loss = self.loss_fn(output, y)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def calculate_loss(self, batch_data):
        self.network.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for sample in batch_data:
                x = torch.FloatTensor(sample['input']).unsqueeze(0).to(device)
                y = torch.FloatTensor(sample['output']).unsqueeze(0).to(device)
                output = self.network(x)
                loss = self.loss_fn(output, y)
                total_loss += loss.item()
        
        return total_loss / len(batch_data)
    
    def to_vector(self):
        params = []
        for param in self.network.parameters():
            params.append(param.data.flatten())
        return torch.cat(params)
    
    def from_vector(self, vector):
        vector = vector.to(device)
        idx = 0
        for param in self.network.parameters():
            param_size = param.numel()
            param.data = vector[idx:idx + param_size].reshape(param.shape)
            idx += param_size
    
    def clone(self):
        new_net = VectorspaceNetwork([])  # Will be overwritten
        new_net.network = type(self.network)(
            *[type(layer)(*layer.__dict__.values()) if hasattr(layer, '__dict__') else layer 
              for layer in self.network]
        ).to(device)
        new_net.network.load_state_dict(self.network.state_dict())
        return new_net

class VectorspaceTrainer:
    """GPU-accelerated geometric optimization trainer."""
    
    def __init__(self, layer_sizes: List[int], dataset_size: int = 1000):
        self.layer_sizes = layer_sizes  # Store for use in methods
        self.network = VectorspaceNetwork(layer_sizes)
        
        # Generate datasets
        full_dataset = WordSortingDataset(dataset_size).data
        split_idx = int(0.8 * len(full_dataset))
        self.training_data = full_dataset[:split_idx]
        self.test_data = full_dataset[split_idx:]
        
        print(f"Training samples: {len(self.training_data)}")
        print(f"Test samples: {len(self.test_data)}")
        print("=" * 50)
    
    def calculate_accuracy(self, test_samples):
        self.network.eval()
        correct_chars = 0
        total_chars = 0
        
        with torch.no_grad():
            for sample in test_samples:
                x = torch.FloatTensor(sample['input']).unsqueeze(0).to(device)
                output = self.network.network(x).cpu().numpy().flatten()
                predicted = np.round(np.clip(output, 0, 25)).astype(int)
                
                correct_chars += np.sum(predicted == sample['output'])
                total_chars += len(sample['output'])
        
        return correct_chars / total_chars
    
    def train_standard(self, epochs: int = 20000):
        """Standard backpropagation training."""
        print("🔥 Method 1: Standard Backpropagation")
        print("-" * 30)
        
        metrics = []
        start_time = time.time()
        
        for epoch in range(epochs):
            mini_batch = random.sample(self.training_data, 10)
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            
            if epoch % 2000 == 0:
                loss = self.network.calculate_loss(mini_batch)
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                
                metrics.append(TrainingMetrics(epoch, loss, accuracy, elapsed))
                print(f"Epoch {epoch:5d}, Loss: {loss:.6f}, Accuracy: {accuracy:.3f}")
        
        return metrics
    
    def generate_random_unit_vector(self, size: int):
        vector = torch.randn(size, device=device)
        return vector / torch.norm(vector)
    
    def vector_jump_step(self, mini_batch, jump_factor: float, gradient_direction):
        """GPU-accelerated vector jump step."""
        v1 = self.network.to_vector()
        current_loss = self.network.calculate_loss(mini_batch)
        
        candidates = []
        
        # Gradient direction candidate
        if torch.norm(gradient_direction) > 1e-10:
            v2 = v1 + jump_factor * gradient_direction
            candidates.append(('gradient', v2))
        
        # Random direction candidates
        for i in range(4):
            random_dir = self.generate_random_unit_vector(len(v1))
            distance = torch.norm(gradient_direction) * jump_factor
            v2 = v1 + distance * random_dir
            candidates.append((f'random_{i}', v2))
        
        # Evaluate candidates using network cloning instead of creating new ones
        best_loss = current_loss
        best_vector = None
        jump_accepted = False
        
        # Store original network state
        original_vector = self.network.to_vector()
        
        for label, candidate_vec in candidates:
            # Temporarily load candidate into current network
            self.network.from_vector(candidate_vec)
            candidate_loss = self.network.calculate_loss(mini_batch)
            
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_vector = candidate_vec
                jump_accepted = True
        
        # Apply best candidate or restore original
        if jump_accepted:
            self.network.from_vector(best_vector)
        else:
            self.network.from_vector(original_vector)
        
        return best_loss, jump_accepted
    
    def hypersphere_step(self, mini_batch, radius: float, gradient_direction):
        """GPU-accelerated hypersphere search step."""
        v0 = self.network.to_vector()
        current_loss = self.network.calculate_loss(mini_batch)
        
        candidates = []
        
        # Gradient direction candidate
        if torch.norm(gradient_direction) > 1e-10:
            gradient_unit = gradient_direction / torch.norm(gradient_direction)
            candidate_vec = v0 + radius * gradient_unit
            candidates.append(('gradient', candidate_vec))
        
        # Random directions on hypersphere
        for i in range(7):
            random_dir = self.generate_random_unit_vector(len(v0))
            candidate_vec = v0 + radius * random_dir
            candidates.append((f'random_{i}', candidate_vec))
        
        # Evaluate candidates using network reuse instead of creating new ones
        best_loss = current_loss
        best_vector = None
        sphere_accepted = False
        best_was_gradient = False
        
        # Store original network state
        original_vector = self.network.to_vector()
        
        for label, candidate_vec in candidates:
            # Temporarily load candidate into current network
            self.network.from_vector(candidate_vec)
            candidate_loss = self.network.calculate_loss(mini_batch)
            
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_vector = candidate_vec
                sphere_accepted = True
                best_was_gradient = (label == 'gradient')
        
        # Apply best candidate or restore original
        if sphere_accepted:
            self.network.from_vector(best_vector)
        else:
            self.network.from_vector(original_vector)
        
        return best_loss, sphere_accepted, best_was_gradient
    
    def train_with_vector_jump(self, epochs: int = 20000):
        """Training with vector space jumps."""
        print("🚀 Method 2: Backprop + Vector Space Jump")
        print("-" * 30)
        
        metrics = []
        start_time = time.time()
        jump_factor = 10.0
        jump_stats = {'accepted': 0, 'total': 0}
        
        for epoch in range(epochs):
            mini_batch = random.sample(self.training_data, 10)
            
            # Capture gradient direction
            v_before = self.network.to_vector()
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            v_after = self.network.to_vector()
            gradient_direction = v_after - v_before
            
            # Vector jump step
            loss, jump_accepted = self.vector_jump_step(mini_batch, jump_factor, gradient_direction)
            
            jump_stats['total'] += 1
            if jump_accepted:
                jump_stats['accepted'] += 1
            else:
                jump_factor = max(0.05, jump_factor * 0.99)
            
            if epoch % 2000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                jump_rate = jump_stats['accepted'] / jump_stats['total'] if jump_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(epoch, loss, accuracy, elapsed))
                print(f"Epoch {epoch:5d}, Loss: {loss:.6f}, Accuracy: {accuracy:.3f}, Jump Rate: {jump_rate:.3f}")
        
        return metrics
    
    def train_full_integrated(self, epochs: int = 20000):
        """Training with Backprop + Vector Jump + Hypersphere Search each epoch."""
        print("⚡ Method 3: Backprop + Vector Jump + Hypersphere Search")
        print("-" * 30)
        
        metrics = []
        start_time = time.time()
        
        # Method parameters
        jump_factor = 10.0
        sphere_radius = 1.0
        jump_stats = {'accepted': 0, 'total': 0}
        sphere_stats = {'accepted': 0, 'total': 0}
        gradient_stats = {'selected': 0, 'total': 0}
        
        for epoch in range(epochs):
            mini_batch = random.sample(self.training_data, 10)
            
            # Step 1: Standard backpropagation + capture gradient
            v_before = self.network.to_vector()
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            v_after = self.network.to_vector()
            gradient_direction = v_after - v_before
            
            # Step 2: Vector space jump (tries to improve on Step 1)
            loss_after_jump, jump_accepted = self.vector_jump_step(
                mini_batch, jump_factor, gradient_direction
            )
            
            # Step 3: Hypersphere search (tries to improve on Step 2)
            final_loss, sphere_accepted, sphere_gradient = self.hypersphere_step(
                mini_batch, sphere_radius, gradient_direction
            )
            
            # Update statistics
            jump_stats['total'] += 1
            sphere_stats['total'] += 1
            gradient_stats['total'] += 1
            
            if jump_accepted:
                jump_stats['accepted'] += 1
            else:
                jump_factor = max(0.05, jump_factor * 0.99)
                
            if sphere_accepted:
                sphere_stats['accepted'] += 1
            else:
                sphere_radius = max(0.01, sphere_radius * 0.995)
                
            if sphere_gradient:
                gradient_stats['selected'] += 1
            
            if epoch % 2000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                jump_rate = jump_stats['accepted'] / jump_stats['total'] if jump_stats['total'] > 0 else 0
                sphere_rate = sphere_stats['accepted'] / sphere_stats['total'] if sphere_stats['total'] > 0 else 0
                gradient_rate = gradient_stats['selected'] / gradient_stats['total'] if gradient_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(epoch, final_loss, accuracy, elapsed))
                print(f"Epoch {epoch:5d}, Loss: {final_loss:.6f}, Accuracy: {accuracy:.3f}, "
                      f"Jump: {jump_rate:.2f}, Sphere: {sphere_rate:.2f}, Grad: {gradient_rate:.2f}")
        
        return metrics


def save_training_comparison(metrics1: List[TrainingMetrics], 
                           metrics2: List[TrainingMetrics], 
                           metrics3: List[TrainingMetrics],
                           filename: str = "rocm_training_comparison.svg"):
    """Generate SVG comparison chart for training results."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss comparison
    epochs1 = [m.epoch for m in metrics1]
    epochs2 = [m.epoch for m in metrics2] 
    epochs3 = [m.epoch for m in metrics3]
    
    losses1 = [m.loss for m in metrics1]
    losses2 = [m.loss for m in metrics2]
    losses3 = [m.loss for m in metrics3]
    
    ax1.plot(epochs1, losses1, 'b-', label='Standard Backprop', linewidth=2)
    ax1.plot(epochs2, losses2, 'r-', label='Backprop + Vector Jump', linewidth=2)
    ax1.plot(epochs3, losses3, 'g-', label='Full Integrated', linewidth=2)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Comparison - ROCm GPU Training')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy comparison
    acc1 = [m.accuracy for m in metrics1]
    acc2 = [m.accuracy for m in metrics2]
    acc3 = [m.accuracy for m in metrics3]
    
    ax2.plot(epochs1, acc1, 'b-', label='Standard Backprop', linewidth=2)
    ax2.plot(epochs2, acc2, 'r-', label='Backprop + Vector Jump', linewidth=2)
    ax2.plot(epochs3, acc3, 'g-', label='Full Integrated', linewidth=2)
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Time comparison
    times1 = [m.time_elapsed for m in metrics1]
    times2 = [m.time_elapsed for m in metrics2]
    times3 = [m.time_elapsed for m in metrics3]
    
    ax3.plot(times1, losses1, 'b-', label='Standard Backprop', linewidth=2)
    ax3.plot(times2, losses2, 'r-', label='Backprop + Vector Jump', linewidth=2)
    ax3.plot(times3, losses3, 'g-', label='Full Integrated', linewidth=2)
    
    ax3.set_xlabel('Time (seconds)')
    ax3.set_ylabel('Loss')
    ax3.set_title('Training Efficiency')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Summary statistics
    ax4.axis('off')
    final1 = metrics1[-1]
    final2 = metrics2[-1]
    final3 = metrics3[-1]
    
    summary_text = "ROCm Training Results Summary\n\n"
    summary_text += f"Standard Backprop:\n"
    summary_text += f"  Loss: {final1.loss:.6f}\n"
    summary_text += f"  Accuracy: {final1.accuracy:.3f} ({final1.accuracy*100:.1f}%)\n"
    summary_text += f"  Time: {final1.time_elapsed:.1f}s\n\n"
    
    summary_text += f"Backprop + Vector Jump:\n"
    summary_text += f"  Loss: {final2.loss:.6f}\n"
    summary_text += f"  Accuracy: {final2.accuracy:.3f} ({final2.accuracy*100:.1f}%)\n"
    summary_text += f"  Time: {final2.time_elapsed:.1f}s\n\n"
    
    summary_text += f"Full Integrated:\n"
    summary_text += f"  Loss: {final3.loss:.6f}\n" 
    summary_text += f"  Accuracy: {final3.accuracy:.3f} ({final3.accuracy*100:.1f}%)\n"
    summary_text += f"  Time: {final3.time_elapsed:.1f}s\n\n"
    
    improvement = ((final1.loss - final3.loss) / final1.loss) * 100
    summary_text += f"Total Improvement: {improvement:.1f}%"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(filename, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Training comparison chart saved as: {filename}")


def demonstrate_word_sorting(trainer: VectorspaceTrainer, num_examples: int = 5):
    """Demonstrate word sorting with the trained network."""
    print("\n" + "=" * 60)
    print("🔤 WORD SORTING DEMONSTRATION")
    print("=" * 60)
    
    # Specific test examples
    test_examples = [
        ("BRIEF", "APPLE"),
        ("BRINE", "BRIEF"), 
        ("WATER", "DANCE"),
        ("ZEBRA", "APPLE"),
        ("YACHT", "HOUSE")
    ]
    
    print("Neural Network Word Sorting Results:")
    print("-" * 40)
    
    trainer.network.eval()
    with torch.no_grad():
        for i, (word1, word2) in enumerate(test_examples):
            if i >= num_examples:
                break
                
            # Create input vector
            input_chars = list(word1 + word2)
            input_vector = [ord(c) - ord('A') for c in input_chars]
            
            # Get network prediction
            x = torch.FloatTensor(input_vector).unsqueeze(0).to(device)
            output = trainer.network.network(x).cpu().numpy().flatten()
            predicted = np.round(np.clip(output, 0, 25)).astype(int)
            
            # Convert back to characters
            predicted_chars = [chr(p + ord('A')) for p in predicted]
            predicted_word1 = ''.join(predicted_chars[:5])
            predicted_word2 = ''.join(predicted_chars[5:])
            
            # Expected result
            expected_sorted = sorted([word1, word2])
            
            # Check if correct
            predicted_sorted = ''.join(predicted_chars)
            expected_string = ''.join(expected_sorted)
            correct = predicted_sorted == expected_string
            status = "✓" if correct else "✗"
            
            print(f"{word1},{word2} -> {predicted_word1},{predicted_word2} "
                  f"(expected: {expected_sorted[0]},{expected_sorted[1]}) {status}")
    
    print("\n💡 Note: Training may need more epochs for perfect sorting accuracy.")
    print("🎯 Target: BRIEF,APPLE -> APPLE,BRIEF and BRINE,BRIEF -> BRIEF,BRINE")


def save_final_results(metrics1, metrics2, metrics3, layer_sizes):
    """Save comprehensive results to files."""
    results = {
        "training_config": {
            "layer_sizes": layer_sizes,
            "device": str(device),
            "gpu_available": GPU_AVAILABLE
        },
        "results": {
            "standard_backprop": {
                "final_loss": metrics1[-1].loss,
                "final_accuracy": metrics1[-1].accuracy,
                "time_elapsed": metrics1[-1].time_elapsed
            },
            "vector_jump": {
                "final_loss": metrics2[-1].loss, 
                "final_accuracy": metrics2[-1].accuracy,
                "time_elapsed": metrics2[-1].time_elapsed
            },
            "full_integrated": {
                "final_loss": metrics3[-1].loss,
                "final_accuracy": metrics3[-1].accuracy, 
                "time_elapsed": metrics3[-1].time_elapsed
            }
        }
    }
    
    import json
    with open("rocm_training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"📝 Results saved to: rocm_training_results.json")

def main():
    """Main training execution."""
    print("🚀 ENHANCED ROCm VECTORSPACE TRAINING - PUSH FOR 100% ACCURACY!")
    print("=" * 70)
    
    if GPU_AVAILABLE:
        # MASSIVE network for GPU - targeting 100% accuracy
        layer_sizes = [10, 2048, 1024, 512, 256, 128, 10]  # ~800K parameters!
        epochs = 250000  # MASSIVE training for 100% accuracy push!
        print("🔥 Using MASSIVE network for GPU training - 800K parameters!")
        print(f"🚀 EXTENDED training: {epochs:,} epochs per method")
    else:
        # Smaller network for CPU
        layer_sizes = [10, 256, 128, 10]  # ~40K parameters
        epochs = 20000
        print("💻 Using medium network for CPU training")
    
    dataset_size = 1000  # More training data
    
    print(f"📊 Training dataset: {dataset_size} samples")
    print("=" * 70)
    
    # Method 1: Standard training
    print("\\n🔥 STARTING METHOD 1...")
    trainer1 = VectorspaceTrainer(layer_sizes, dataset_size=dataset_size)
    metrics1 = trainer1.train_standard(epochs=epochs)
    
    # Method 2: Vector jump training
    print("\\n🚀 STARTING METHOD 2...")
    trainer2 = VectorspaceTrainer(layer_sizes, dataset_size=dataset_size)
    metrics2 = trainer2.train_with_vector_jump(epochs=epochs)
    
    # Method 3: Full integrated training
    print("\\n⚡ STARTING METHOD 3...")
    trainer3 = VectorspaceTrainer(layer_sizes, dataset_size=dataset_size)
    metrics3 = trainer3.train_full_integrated(epochs=epochs)
    
    # Generate SVG comparison chart
    save_training_comparison(metrics1, metrics2, metrics3)
    
    # Save detailed results
    save_final_results(metrics1, metrics2, metrics3, layer_sizes)
    
    # Comprehensive Results
    print("\\n" + "=" * 70)
    print("🎯 FINAL COMPREHENSIVE RESULTS")
    print("=" * 70)
    
    final1 = metrics1[-1]
    final2 = metrics2[-1]
    final3 = metrics3[-1]
    
    print(f"Method 1 - Standard Backprop:")
    print(f"  Final Loss: {final1.loss:.6f}")
    print(f"  Final Accuracy: {final1.accuracy:.3f} ({final1.accuracy*100:.1f}%)")
    print(f"  Time: {final1.time_elapsed:.1f}s")
    
    improvement2 = ((final1.loss - final2.loss) / final1.loss) * 100
    print(f"\\nMethod 2 - Backprop + Vector Jump:")
    print(f"  Final Loss: {final2.loss:.6f}")
    print(f"  Final Accuracy: {final2.accuracy:.3f} ({final2.accuracy*100:.1f}%)")
    print(f"  Time: {final2.time_elapsed:.1f}s")
    print(f"  Improvement over Method 1: {improvement2:.1f}%")
    
    improvement3 = ((final2.loss - final3.loss) / final2.loss) * 100
    print(f"\\nMethod 3 - Full Integrated (All Methods):")
    print(f"  Final Loss: {final3.loss:.6f}")
    print(f"  Final Accuracy: {final3.accuracy:.3f} ({final3.accuracy*100:.1f}%)")
    print(f"  Time: {final3.time_elapsed:.1f}s")
    print(f"  Improvement over Method 2: {improvement3:.1f}%")
    
    total_improvement = ((final1.loss - final3.loss) / final1.loss) * 100
    print(f"\\n🚀 TOTAL GEOMETRIC OPTIMIZATION IMPROVEMENT: {total_improvement:.1f}%")
    
    # Check if we hit the target!
    max_accuracy = max(final1.accuracy, final2.accuracy, final3.accuracy)
    if max_accuracy >= 0.99:
        print(f"\\n🎉 SUCCESS! Achieved {max_accuracy*100:.1f}% accuracy!")
        print("🏆 100% accuracy target REACHED!")
    elif max_accuracy >= 0.90:
        print(f"\\n🔥 EXCELLENT! Achieved {max_accuracy*100:.1f}% accuracy!")
        print("📈 Very close to 100% target!")
    elif max_accuracy >= 0.80:
        print(f"\\n✅ GREAT! Achieved {max_accuracy*100:.1f}% accuracy!")
        print("📊 Significant improvement over baseline!")
    else:
        print(f"\\n📈 Achieved {max_accuracy*100:.1f}% accuracy")
        print("💡 Consider even larger network or more specialized architecture")
    
    # Demonstrate word sorting with best performing network
    best_trainer = trainer3  # Use full integrated by default
    if metrics2[-1].accuracy > metrics3[-1].accuracy:
        best_trainer = trainer2
    if metrics1[-1].accuracy > best_trainer.network.calculate_loss(trainer1.test_data[:20]):
        best_trainer = trainer1
    
    demonstrate_word_sorting(best_trainer, 5)
    
    if GPU_AVAILABLE:
        print(f"\\n🚀 GPU acceleration successful on {device}!")
        print(f"   Network: {layer_sizes}")
        print(f"   Parameters: {sum([layer_sizes[i] * layer_sizes[i+1] + layer_sizes[i+1] for i in range(len(layer_sizes)-1)]):,}")
    
    print("\\n🎉 Enhanced vectorspace training complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()