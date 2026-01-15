#!/usr/bin/env python3
"""
Integrated Step-by-Step Training
===============================

Implementation of step-by-step integrated training where each epoch runs:
1. Standard Backprop (baseline)
2. Vector Jump (tries to improve on backprop)  
3. Hypersphere Search (tries to improve on vector jump)

Each method builds on the previous in the same training loop.
"""

import numpy as np
import time
import random
from typing import List, Dict, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt
from enhanced_network import EnhancedNeuralNetwork, create_large_config


@dataclass
class TrainingMetrics:
    """Container for training metrics and timing information."""
    epoch: int
    loss: float
    accuracy: float
    time_elapsed: float
    jump_accepted: bool = False
    random_selected: bool = False
    jump_factor: float = 0.0


class WordSortingDataset:
    """Generate training data for word sorting task."""
    
    TRAIN_WORDS = [
        'apple', 'beach', 'chair', 'dance', 'eagle', 'flame', 'grape', 'house', 'input',
        'joker', 'knife', 'lemon', 'mouse', 'night', 'ocean', 'peace', 'queen', 'river',
        'snake', 'table', 'under', 'voice', 'water', 'xenon', 'youth', 'zebra', 'stone',
        'plant', 'cloud', 'dream', 'earth', 'field', 'glass', 'heart', 'image', 'juice',
        'kings', 'light', 'metal', 'north', 'olive', 'paper', 'quest', 'radio', 'space',
        'tiger', 'unity', 'video', 'wheat', 'amber', 'brick', 'crown', 'devil', 'ember',
        'frost', 'ghost', 'honey', 'ivory', 'joint', 'karma', 'lance', 'magic', 'noble',
        'onion', 'prime', 'quilt', 'ranch', 'storm', 'thumb', 'urban', 'vault', 'widow',
        'yacht', 'zesty', 'actor', 'baker', 'cargo', 'depth', 'entry', 'focus', 'giant',
        'happy', 'index', 'jelly', 'knots', 'laser', 'melon', 'ninja', 'orbit', 'pixel',
        'quake', 'robot', 'solar', 'torch', 'ultra', 'valor', 'waves', 'xerox', 'yield'
    ]
    
    TEST_WORDS = [
        'abode', 'bench', 'chord', 'dried', 'exact', 'faith', 'globe', 'habit', 'ideal',
        'judge', 'kayak', 'lived', 'march', 'novel', 'olive', 'pound', 'quite', 'round',
        'sharp', 'trade', 'until', 'vital', 'worth', 'young', 'zones', 'basic', 'craft',
        'doubt', 'empty', 'fresh', 'girls', 'hands', 'issue', 'jokes', 'kinds', 'learn',
        'makes', 'needs', 'opens', 'plans', 'quiet', 'roads', 'seems', 'talks', 'users',
        'views', 'works', 'years', 'zones', 'agree', 'bread', 'clean', 'dress', 'early',
        'facts', 'games', 'hours', 'ideas', 'joins', 'keeps', 'liked', 'money', 'named',
        'opens', 'peace', 'quick', 'reads', 'story', 'tests', 'units', 'voice', 'world',
        'years', 'zeros', 'alone', 'below', 'cheap', 'drove', 'equal', 'false', 'given',
        'human', 'items', 'joint', 'known', 'local', 'moved', 'never', 'order', 'place',
        'right', 'small', 'these', 'under', 'value', 'white', 'wrong', 'youth', 'zones'
    ]
    
    @staticmethod
    def word_to_vector(word: str) -> np.ndarray:
        """Convert 5-letter word to normalized vector."""
        vector = np.zeros(5)
        for i in range(min(5, len(word))):
            vector[i] = (ord(word[i]) - ord('a')) / 25.0
        return vector
    
    @staticmethod
    def vector_to_word(vector: np.ndarray) -> str:
        """Convert vector back to word."""
        word = ''
        for i in range(5):
            char_code = int(round(vector[i] * 25)) + ord('a')
            char_code = max(ord('a'), min(ord('z'), char_code))
            word += chr(char_code)
        return word
    
    @classmethod
    def generate_training_data(cls, num_samples: int = 100) -> List[Dict]:
        """Generate training samples of word pairs to be sorted."""
        data = []
        for _ in range(num_samples):
            w1 = random.choice(cls.TRAIN_WORDS)
            w2 = random.choice(cls.TRAIN_WORDS)
            sorted_words = sorted([w1, w2])
            
            input_vec = np.concatenate([
                cls.word_to_vector(w1),
                cls.word_to_vector(w2)
            ])
            
            output_vec = np.concatenate([
                cls.word_to_vector(sorted_words[0]),
                cls.word_to_vector(sorted_words[1])
            ])
            
            data.append({
                'input': input_vec,
                'output': output_vec,
                'words': [w1, w2],
                'sorted': sorted_words
            })
        
        return data
    
    @classmethod
    def generate_test_data(cls, num_samples: int = 100) -> List[Dict]:
        """Generate test samples from separate vocabulary to prevent overfitting."""
        data = []
        for _ in range(num_samples):
            w1 = random.choice(cls.TEST_WORDS)
            w2 = random.choice(cls.TEST_WORDS)
            sorted_words = sorted([w1, w2])
            
            input_vec = np.concatenate([
                cls.word_to_vector(w1),
                cls.word_to_vector(w2)
            ])
            
            output_vec = np.concatenate([
                cls.word_to_vector(sorted_words[0]),
                cls.word_to_vector(sorted_words[1])
            ])
            
            data.append({
                'input': input_vec,
                'output': output_vec,
                'words': [w1, w2],
                'sorted': sorted_words
            })
        
        return data


class IntegratedTrainer:
    """Trainer that runs integrated step-by-step training methods."""
    
    def __init__(self, network: EnhancedNeuralNetwork):
        self.network = network
        self.training_data = WordSortingDataset.generate_training_data(100)
        self.test_data = WordSortingDataset.generate_test_data(100)
        
    def calculate_accuracy(self, data: List[Dict]) -> float:
        """Calculate character-level accuracy."""
        total_chars = 0
        correct_chars = 0
        
        for sample in data:
            result = self.network.feedforward(sample['input'])
            predicted_w1 = WordSortingDataset.vector_to_word(result['outputs'][:5])
            predicted_w2 = WordSortingDataset.vector_to_word(result['outputs'][5:])
            predicted = predicted_w1 + predicted_w2
            expected = ''.join(sample['sorted'])
            
            total_chars += len(expected)
            for pred_char, exp_char in zip(predicted, expected):
                if pred_char == exp_char:
                    correct_chars += 1
                
        return correct_chars / total_chars if total_chars > 0 else 0.0
    
    def generate_random_unit_vector(self, dim: int) -> np.ndarray:
        """Generate random unit vector."""
        vec = np.random.randn(dim)
        return vec / np.linalg.norm(vec)
    
    def train_standard_only(self, epochs: int = 100000) -> List[TrainingMetrics]:
        """Training with ONLY standard backpropagation (baseline)."""
        print("Training Method 1: Standard Backpropagation Only")
        print("-" * 50)
        
        metrics = []
        start_time = time.time()
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # ONLY Step 1: Standard backpropagation
            total_loss = 0.0
            for sample in mini_batch:
                loss = self.network.train_single(sample['input'], sample['output'])
                total_loss += loss
            avg_loss = total_loss / len(mini_batch)
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=avg_loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed
                ))
                
                print(f"Standard Only - Epoch {epoch:5d}, Loss: {avg_loss:.6f}, Accuracy: {accuracy:.3f}")
        
        return metrics
    
    def train_backprop_plus_vector(self, epochs: int = 100000) -> List[TrainingMetrics]:
        """Training with Standard Backprop + Vector Jump each epoch."""
        print("Training Method 2: Backpropagation + Vector Space Jump")
        print("-" * 50)
        
        metrics = []
        start_time = time.time()
        
        # Vector jump parameters
        jump_factor = 10.0
        jump_stats = {'accepted': 0, 'total': 0}
        random_stats = {'selected': 0, 'total': 0}
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # Step 1: Standard backpropagation (baseline)
            # Capture state before and after backprop to get actual gradient direction
            v_before = self.network.to_vector()
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            v_after = self.network.to_vector()
            gradient_direction = v_after - v_before
            
            # Step 2: Vector space jump (tries to improve on Step 1)
            loss, jump_accepted, random_selected = self._vector_jump_step(
                mini_batch, jump_factor, gradient_direction
            )
            
            # Update jump statistics
            jump_stats['total'] += 1
            if jump_accepted:
                jump_stats['accepted'] += 1
            else:
                jump_factor = max(0.05, jump_factor * 0.99)
            
            if random_selected:
                random_stats['selected'] += 1
            random_stats['total'] += 1
            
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
                      f"Jump Rate: {jump_rate:.3f}, Factor: {jump_factor:.3f}")
        
        return metrics
    
    def train_full_integrated(self, epochs: int = 100000) -> List[TrainingMetrics]:
        """Training with Backprop + Vector Jump + Hypersphere Search each epoch."""
        print("Training Method 3: Backprop + Vector Jump + Hypersphere Search")
        print("-" * 50)
        
        metrics = []
        start_time = time.time()
        
        # Method parameters
        jump_factor = 10.0
        sphere_radius = 1.0
        jump_stats = {'accepted': 0, 'total': 0}
        sphere_stats = {'accepted': 0, 'total': 0}
        gradient_stats = {'selected': 0, 'total': 0}
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # Step 1: Standard backpropagation (baseline)
            # Capture state before and after backprop to get actual gradient direction
            v_before = self.network.to_vector()
            for sample in mini_batch:
                self.network.train_single(sample['input'], sample['output'])
            v_after = self.network.to_vector()
            gradient_direction = v_after - v_before
            
            # Step 2: Vector space jump (tries to improve on Step 1)
            loss_after_jump, jump_accepted, jump_random = self._vector_jump_step(
                mini_batch, jump_factor, gradient_direction
            )
            
            # Step 3: Hypersphere search (tries to improve on Step 2)
            final_loss, sphere_accepted, sphere_gradient = self._hypersphere_step(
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
    
    def _vector_jump_step(self, mini_batch: List[Dict], jump_factor: float, gradient_direction: np.ndarray) -> Tuple[float, bool, bool]:
        """Execute vector space jump step."""
        # Current state (after backprop)
        v1 = self.network.to_vector()
        net_v1 = self.network.clone()
        loss_v1 = net_v1.calculate_loss(mini_batch)
        
        # Use actual gradient direction from backprop
        direction = gradient_direction
        
        # Generate candidates
        candidates = []
        
        # Gradient direction
        v2_gradient = v1 + jump_factor * direction
        candidates.append(('gradient', v2_gradient))
        
        # Random directions
        for i in range(4):
            random_dir = self.generate_random_unit_vector(len(v1))
            distance = np.linalg.norm(direction) * jump_factor
            v2_random = v1 + distance * random_dir
            candidates.append((f'random_{i}', v2_random))
        
        # Evaluate candidates
        best_loss = loss_v1
        best_network = net_v1
        best_label = 'gradient_fallback'
        
        for label, candidate_vec in candidates:
            candidate_net = self.network.clone()
            candidate_net.from_vector(candidate_vec)
            candidate_loss = candidate_net.calculate_loss(mini_batch)
            
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_network = candidate_net
                best_label = label
        
        # Update network if improvement found
        jump_accepted = best_loss < loss_v1
        if jump_accepted:
            self.network = best_network
        
        random_selected = 'random' in best_label
        return best_loss, jump_accepted, random_selected
    
    def _hypersphere_step(self, mini_batch: List[Dict], radius: float, gradient_direction: np.ndarray) -> Tuple[float, bool, bool]:
        """Execute hypersphere search step."""
        v0 = self.network.to_vector()
        current_loss = self.network.calculate_loss(mini_batch)
        
        # Generate candidates
        candidates = []
        labels = []
        
        # Use the passed gradient direction
        if np.linalg.norm(gradient_direction) > 1e-10:
            gradient_unit = gradient_direction / np.linalg.norm(gradient_direction)
            candidate_vec = v0 + radius * gradient_unit
            candidates.append(candidate_vec)
            labels.append('gradient')
        
        # Random directions
        for i in range(7):
            random_dir = self.generate_random_unit_vector(len(v0))
            candidate_vec = v0 + radius * random_dir
            candidates.append(candidate_vec)
            labels.append(f'random_{i}')
        
        # Evaluate candidates
        best_loss = current_loss
        best_network = self.network
        best_found = False
        best_label = None
        
        for candidate_vec, label in zip(candidates, labels):
            candidate_net = self.network.clone()
            candidate_net.from_vector(candidate_vec)
            candidate_loss = candidate_net.calculate_loss(mini_batch)
            
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_network = candidate_net
                best_found = True
                best_label = label
        
        # Update network if improvement found
        if best_found:
            self.network = best_network
        
        gradient_selected = best_label == 'gradient' if best_found else False
        return best_loss, best_found, gradient_selected


def save_integrated_comparison(standard_metrics: List[TrainingMetrics],
                              vector_metrics: List[TrainingMetrics], 
                              integrated_metrics: List[TrainingMetrics],
                              filename: str = "integrated_training_comparison.svg"):
    """Generate comparison visualization."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss comparison
    if standard_metrics:
        standard_epochs = [m.epoch for m in standard_metrics]
        standard_losses = [m.loss for m in standard_metrics]
        ax1.plot(standard_epochs, standard_losses, 'b-', label='Standard Only', linewidth=2)
    
    if vector_metrics:
        vector_epochs = [m.epoch for m in vector_metrics]
        vector_losses = [m.loss for m in vector_metrics]
        ax1.plot(vector_epochs, vector_losses, 'r-', label='Backprop + Vector', linewidth=2)
    
    if integrated_metrics:
        int_epochs = [m.epoch for m in integrated_metrics]
        int_losses = [m.loss for m in integrated_metrics]
        ax1.plot(int_epochs, int_losses, 'g-', label='Full Integrated', linewidth=2)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Comparison (Integrated Training)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy comparison
    if standard_metrics:
        standard_acc = [m.accuracy for m in standard_metrics]
        ax2.plot(standard_epochs, standard_acc, 'b-', label='Standard Only', linewidth=2)
    
    if vector_metrics:
        vector_acc = [m.accuracy for m in vector_metrics]
        ax2.plot(vector_epochs, vector_acc, 'r-', label='Backprop + Vector', linewidth=2)
    
    if integrated_metrics:
        int_acc = [m.accuracy for m in integrated_metrics]
        ax2.plot(int_epochs, int_acc, 'g-', label='Full Integrated', linewidth=2)
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Time comparison
    if standard_metrics and vector_metrics and integrated_metrics:
        std_times = [m.time_elapsed for m in standard_metrics]
        vec_times = [m.time_elapsed for m in vector_metrics]
        int_times = [m.time_elapsed for m in integrated_metrics]
        
        ax3.plot(std_times, standard_losses, 'b-', label='Standard Only', linewidth=2)
        ax3.plot(vec_times, vector_losses, 'r-', label='Backprop + Vector', linewidth=2)
        ax3.plot(int_times, int_losses, 'g-', label='Full Integrated', linewidth=2)
        
        ax3.set_xlabel('Time (seconds)')
        ax3.set_ylabel('Loss')
        ax3.set_title('Computational Efficiency')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # Summary statistics
    ax4.axis('off')
    summary_text = "Training Method Comparison\n\n"
    
    if standard_metrics:
        final_std = standard_metrics[-1]
        summary_text += f"Standard Only:\n"
        summary_text += f"  Final Loss: {final_std.loss:.6f}\n"
        summary_text += f"  Final Accuracy: {final_std.accuracy:.3f}\n"
        summary_text += f"  Time: {final_std.time_elapsed:.1f}s\n\n"
    
    if vector_metrics:
        final_vec = vector_metrics[-1]
        summary_text += f"Backprop + Vector:\n"
        summary_text += f"  Final Loss: {final_vec.loss:.6f}\n"
        summary_text += f"  Final Accuracy: {final_vec.accuracy:.3f}\n"
        summary_text += f"  Time: {final_vec.time_elapsed:.1f}s\n\n"
    
    if integrated_metrics:
        final_int = integrated_metrics[-1]
        summary_text += f"Full Integrated:\n"
        summary_text += f"  Final Loss: {final_int.loss:.6f}\n"
        summary_text += f"  Final Accuracy: {final_int.accuracy:.3f}\n"
        summary_text += f"  Time: {final_int.time_elapsed:.1f}s\n"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, 
            fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(filename, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Integrated training comparison saved as {filename}")


def main():
    """Run integrated step-by-step training comparison."""
    print("Integrated Step-by-Step Training - Enhanced 50K Parameter Network")
    print("=" * 70)
    
    # Create three identical networks
    config = create_large_config()
    print(f"Network architecture: {' -> '.join(map(str, config.layer_sizes))}")
    print(f"Total parameters: ~{len(EnhancedNeuralNetwork(config).to_vector())}")
    
    epochs = 100000
    
    # Method 1: Standard backprop only
    print(f"\n[1/3] Running Standard Backpropagation Only ({epochs:,} epochs)")
    standard_net = EnhancedNeuralNetwork(config)
    trainer1 = IntegratedTrainer(standard_net)
    standard_metrics = trainer1.train_standard_only(epochs)
    
    # Method 2: Backprop + Vector jump (starts fresh)
    print(f"\n[2/3] Running Backprop + Vector Jump ({epochs:,} epochs)")
    vector_net = EnhancedNeuralNetwork(config)
    trainer2 = IntegratedTrainer(vector_net)
    vector_metrics = trainer2.train_backprop_plus_vector(epochs)
    
    # Method 3: Full integration (starts fresh)
    print(f"\n[3/3] Running Full Integration ({epochs:,} epochs)")
    integrated_net = EnhancedNeuralNetwork(config)
    trainer3 = IntegratedTrainer(integrated_net)
    integrated_metrics = trainer3.train_full_integrated(epochs)
    
    # Generate comparison
    save_integrated_comparison(standard_metrics, vector_metrics, integrated_metrics)
    
    # Final results
    print("\n" + "=" * 70)
    print("INTEGRATED TRAINING RESULTS")
    print("=" * 70)
    
    if standard_metrics:
        std_final = standard_metrics[-1]
        print(f"Standard Only:")
        print(f"  Final Loss: {std_final.loss:.6f}")
        print(f"  Final Accuracy: {std_final.accuracy:.3f}")
        print(f"  Time: {std_final.time_elapsed:.1f}s")
    
    if vector_metrics:
        vec_final = vector_metrics[-1]
        print(f"\nBackprop + Vector:")
        print(f"  Final Loss: {vec_final.loss:.6f}")
        print(f"  Final Accuracy: {vec_final.accuracy:.3f}")
        print(f"  Time: {vec_final.time_elapsed:.1f}s")
        
        if standard_metrics:
            improvement = (std_final.loss - vec_final.loss) / std_final.loss * 100
            print(f"  Improvement over standard: {improvement:.1f}%")
    
    if integrated_metrics:
        int_final = integrated_metrics[-1]
        print(f"\nFull Integrated:")
        print(f"  Final Loss: {int_final.loss:.6f}")
        print(f"  Final Accuracy: {int_final.accuracy:.3f}")
        print(f"  Time: {int_final.time_elapsed:.1f}s")
        
        if vector_metrics:
            improvement = (vec_final.loss - int_final.loss) / vec_final.loss * 100
            print(f"  Improvement over backprop+vector: {improvement:.1f}%")


if __name__ == "__main__":
    main()