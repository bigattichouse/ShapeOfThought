#!/usr/bin/env python3
"""
Vectorspace Neural Network Training
===================================

Implementation of the vectorspace-based learning algorithm that treats neural networks
as points in vector space and uses geometric operations for optimization.

Based on the research documented in shapeOfMind.md, this implements:
1. Standard backpropagation baseline
2. Vector space jump with aggressive acceptance criteria
3. Multi-candidate hypersphere search

Author: Claude Code
Date: January 2026
"""

import numpy as np
import time
import json
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
import random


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


class NeuralNetwork:
    """
    Neural Network with vector space operations support.
    
    Architecture: 10 -> 32 -> 32 -> 10
    Task: Sort two 5-letter words alphabetically
    """
    
    def __init__(self, input_size: int = 10, hidden1_size: int = 32, 
                 hidden2_size: int = 32, output_size: int = 10, 
                 learning_rate: float = 0.1):
        """Initialize network with Xavier initialization."""
        self.learning_rate = learning_rate
        
        # Xavier initialization for better training stability
        self.weights_ih1 = np.random.randn(hidden1_size, input_size) * np.sqrt(2.0 / input_size)
        self.weights_h1h2 = np.random.randn(hidden2_size, hidden1_size) * np.sqrt(2.0 / hidden1_size)
        self.weights_h2o = np.random.randn(output_size, hidden2_size) * np.sqrt(2.0 / hidden2_size)
        
        self.bias_h1 = np.zeros((hidden1_size, 1))
        self.bias_h2 = np.zeros((hidden2_size, 1))
        self.bias_o = np.zeros((output_size, 1))
    
    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Stable sigmoid implementation."""
        return np.where(x >= 0, 
                       1 / (1 + np.exp(-x)), 
                       np.exp(x) / (1 + np.exp(x)))
    
    def sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid derivative."""
        return x * (1 - x)
    
    def to_vector(self) -> np.ndarray:
        """Flatten all network parameters into a single vector."""
        vectors = [
            self.weights_ih1.flatten(),
            self.weights_h1h2.flatten(), 
            self.weights_h2o.flatten(),
            self.bias_h1.flatten(),
            self.bias_h2.flatten(),
            self.bias_o.flatten()
        ]
        return np.concatenate(vectors)
    
    def from_vector(self, vector: np.ndarray) -> None:
        """Restore network parameters from a flattened vector."""
        idx = 0
        
        # Restore weights_ih1
        size = self.weights_ih1.size
        self.weights_ih1 = vector[idx:idx + size].reshape(self.weights_ih1.shape)
        idx += size
        
        # Restore weights_h1h2
        size = self.weights_h1h2.size
        self.weights_h1h2 = vector[idx:idx + size].reshape(self.weights_h1h2.shape)
        idx += size
        
        # Restore weights_h2o
        size = self.weights_h2o.size
        self.weights_h2o = vector[idx:idx + size].reshape(self.weights_h2o.shape)
        idx += size
        
        # Restore biases
        size = self.bias_h1.size
        self.bias_h1 = vector[idx:idx + size].reshape(self.bias_h1.shape)
        idx += size
        
        size = self.bias_h2.size
        self.bias_h2 = vector[idx:idx + size].reshape(self.bias_h2.shape)
        idx += size
        
        size = self.bias_o.size
        self.bias_o = vector[idx:idx + size].reshape(self.bias_o.shape)
    
    def clone(self) -> 'NeuralNetwork':
        """Create a deep copy of the network."""
        new_net = NeuralNetwork()
        new_net.weights_ih1 = self.weights_ih1.copy()
        new_net.weights_h1h2 = self.weights_h1h2.copy()
        new_net.weights_h2o = self.weights_h2o.copy()
        new_net.bias_h1 = self.bias_h1.copy()
        new_net.bias_h2 = self.bias_h2.copy()
        new_net.bias_o = self.bias_o.copy()
        new_net.learning_rate = self.learning_rate
        return new_net
    
    def feedforward(self, input_data: np.ndarray) -> Dict[str, np.ndarray]:
        """Forward pass through the network."""
        inputs = input_data.reshape(-1, 1)
        
        # First hidden layer
        z1 = np.dot(self.weights_ih1, inputs) + self.bias_h1
        a1 = self.sigmoid(z1)
        
        # Second hidden layer  
        z2 = np.dot(self.weights_h1h2, a1) + self.bias_h2
        a2 = self.sigmoid(z2)
        
        # Output layer
        z3 = np.dot(self.weights_h2o, a2) + self.bias_o
        outputs = self.sigmoid(z3)
        
        return {
            'hidden1': a1,
            'hidden2': a2, 
            'outputs': outputs.flatten()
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
        """Single backpropagation step."""
        inputs = input_data.reshape(-1, 1)
        targets = target.reshape(-1, 1)
        
        # Forward pass
        z1 = np.dot(self.weights_ih1, inputs) + self.bias_h1
        a1 = self.sigmoid(z1)
        
        z2 = np.dot(self.weights_h1h2, a1) + self.bias_h2
        a2 = self.sigmoid(z2)
        
        z3 = np.dot(self.weights_h2o, a2) + self.bias_o
        outputs = self.sigmoid(z3)
        
        # Backward pass
        output_error = targets - outputs
        
        # Output layer gradients
        d_output = output_error * self.sigmoid_derivative(outputs)
        d_weights_h2o = np.dot(d_output, a2.T)
        d_bias_o = d_output
        
        # Second hidden layer gradients
        hidden2_error = np.dot(self.weights_h2o.T, d_output)
        d_hidden2 = hidden2_error * self.sigmoid_derivative(a2)
        d_weights_h1h2 = np.dot(d_hidden2, a1.T)
        d_bias_h2 = d_hidden2
        
        # First hidden layer gradients
        hidden1_error = np.dot(self.weights_h1h2.T, d_hidden2)
        d_hidden1 = hidden1_error * self.sigmoid_derivative(a1)
        d_weights_ih1 = np.dot(d_hidden1, inputs.T)
        d_bias_h1 = d_hidden1
        
        # Update weights
        self.weights_h2o += self.learning_rate * d_weights_h2o
        self.bias_o += self.learning_rate * d_bias_o
        self.weights_h1h2 += self.learning_rate * d_weights_h1h2
        self.bias_h2 += self.learning_rate * d_bias_h2
        self.weights_ih1 += self.learning_rate * d_weights_ih1
        self.bias_h1 += self.learning_rate * d_bias_h1
        
        return np.mean(np.abs(output_error))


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


class VectorspaceTrainer:
    """Main trainer implementing vectorspace optimization algorithms."""
    
    def __init__(self, network: NeuralNetwork):
        self.network = network
        self.training_data = WordSortingDataset.generate_training_data(100)
        self.test_data = WordSortingDataset.generate_test_data(100)
        
    def calculate_accuracy(self, data: List[Dict]) -> float:
        """Calculate character-level accuracy (more lenient than exact match)."""
        total_chars = 0
        correct_chars = 0
        exact_matches = 0
        debug_count = 0
        
        for sample in data:
            result = self.network.feedforward(sample['input'])
            predicted_w1 = WordSortingDataset.vector_to_word(result['outputs'][:5])
            predicted_w2 = WordSortingDataset.vector_to_word(result['outputs'][5:])
            predicted = predicted_w1 + predicted_w2
            expected = ''.join(sample['sorted'])
            
            # Character-level accuracy
            total_chars += len(expected)
            for i, (pred_char, exp_char) in enumerate(zip(predicted, expected)):
                if pred_char == exp_char:
                    correct_chars += 1
            
            # Exact match accuracy
            if predicted == expected:
                exact_matches += 1
            
            # Debug first few predictions
            if debug_count < 3 and hasattr(self, '_debug_enabled'):
                print(f"  Debug: Input words: {sample['words']} -> Expected: {expected}")
                print(f"  Debug: Predicted: {predicted} (w1: {predicted_w1}, w2: {predicted_w2})")
                print(f"  Debug: Character accuracy: {sum(1 for p,e in zip(predicted, expected) if p==e)}/{len(expected)}")
                debug_count += 1
                
        # Return character-level accuracy (more informative during training)
        return correct_chars / total_chars if total_chars > 0 else 0.0
    
    def generate_random_unit_vector(self, dim: int) -> np.ndarray:
        """Generate random unit vector in high-dimensional space."""
        vec = np.random.randn(dim)
        return vec / np.linalg.norm(vec)
    
    def vector_space_jump_step(self, mini_batch: List[Dict], jump_factor: float,
                              num_candidates: int = 5) -> Tuple[float, bool, bool]:
        """
        Execute one vector space jump step with multi-candidate sampling.
        
        Returns:
            loss: Final loss after step
            jump_accepted: Whether the jump was accepted
            random_selected: Whether a random direction was selected
        """
        # V0 = current network
        v0 = self.network.to_vector()
        
        # V1 = network after backprop on mini-batch
        net_v1 = self.network.clone()
        for sample in mini_batch:
            net_v1.train_single(sample['input'], sample['output'])
        
        v1 = net_v1.to_vector()
        loss_v1 = net_v1.calculate_loss(mini_batch)
        
        # Calculate gradient direction and distance
        direction = v1 - v0
        distance = np.linalg.norm(direction) * jump_factor
        
        # Generate candidates
        candidates = []
        
        # Candidate 1: Gradient direction
        if np.linalg.norm(direction) > 1e-10:  # Avoid division by zero
            v2_gradient = v1 + jump_factor * direction
            candidates.append(('gradient', v2_gradient))
        
        # Candidates 2-N: Random directions on hypersphere
        for i in range(num_candidates - 1):
            random_dir = self.generate_random_unit_vector(len(v1))
            v2_random = v1 + distance * random_dir
            candidates.append((f'random_{i}', v2_random))
        
        # Evaluate all candidates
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
        
        # Update network
        self.network = best_network
        
        jump_accepted = best_loss < loss_v1
        random_selected = 'random' in best_label
        
        return best_loss, jump_accepted, random_selected
    
    def train_standard_backprop(self, epochs: int = 1000) -> List[TrainingMetrics]:
        """Train using standard backpropagation."""
        metrics = []
        start_time = time.time()
        
        for epoch in range(epochs):
            # Train on random mini-batch
            mini_batch = random.sample(self.training_data, 10)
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
                
                print(f"Standard Backprop - Epoch {epoch}, Loss: {avg_loss:.6f}, Accuracy: {accuracy:.3f}")
        
        return metrics
    
    def train_vector_space_jump(self, epochs: int = 1000, initial_jump_factor: float = 10.0,
                               num_candidates: int = 5) -> List[TrainingMetrics]:
        """Train using aggressive vector space jumps with multi-candidate sampling."""
        metrics = []
        jump_factor = initial_jump_factor
        jump_stats = {'accepted': 0, 'total': 0}
        random_stats = {'selected': 0, 'total': 0}
        start_time = time.time()
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # Execute vector space jump
            loss, jump_accepted, random_selected = self.vector_space_jump_step(
                mini_batch, jump_factor, num_candidates
            )
            
            # Update statistics
            jump_stats['total'] += 1
            random_stats['total'] += 1
            
            if jump_accepted:
                jump_stats['accepted'] += 1
            else:
                # Decay jump factor on failure (annealing)
                jump_factor = max(0.05, jump_factor * 0.99)
            
            if random_selected:
                random_stats['selected'] += 1
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                jump_rate = jump_stats['accepted'] / jump_stats['total'] if jump_stats['total'] > 0 else 0
                random_rate = random_stats['selected'] / random_stats['total'] if random_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed,
                    jump_accepted=jump_accepted,
                    random_selected=random_selected,
                    jump_factor=jump_factor
                ))
                
                print(f"Vector Jump - Epoch {epoch}, Loss: {loss:.6f}, Accuracy: {accuracy:.3f}, "
                      f"Jump Rate: {jump_rate:.3f}, Random Rate: {random_rate:.3f}, "
                      f"Jump Factor: {jump_factor:.3f}")
        
        return metrics
    
    def train_hypersphere_search(self, epochs: int = 1000, initial_radius: float = 1.0,
                                num_candidates: int = 8) -> List[TrainingMetrics]:
        """Train using hypersphere search including gradient direction."""
        metrics = []
        radius = initial_radius
        success_stats = {'accepted': 0, 'total': 0}
        gradient_stats = {'selected': 0, 'total': 0}
        start_time = time.time()
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # V0 = current network
            v0 = self.network.to_vector()
            current_loss = self.network.calculate_loss(mini_batch)
            
            # V1 = after backpropagation to get gradient direction
            net_v1 = self.network.clone()
            for sample in mini_batch:
                net_v1.train_single(sample['input'], sample['output'])
            v1 = net_v1.to_vector()
            
            # Generate candidates on hypersphere
            candidates = []
            labels = []
            
            # Candidate 1: Gradient direction (normalized to radius distance)
            gradient_dir = v1 - v0
            if np.linalg.norm(gradient_dir) > 1e-10:
                gradient_unit = gradient_dir / np.linalg.norm(gradient_dir)
                candidate_vec = v0 + radius * gradient_unit
                candidates.append(candidate_vec)
                labels.append('gradient')
            
            # Candidates 2-N: Random directions on hypersphere
            for i in range(num_candidates - 1):
                random_dir = self.generate_random_unit_vector(len(v0))
                candidate_vec = v0 + radius * random_dir
                candidates.append(candidate_vec)
                labels.append(f'random_{i}')
            
            # Evaluate all candidates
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
            
            # Update network and statistics
            success_stats['total'] += 1
            gradient_stats['total'] += 1
            
            if best_found:
                self.network = best_network
                success_stats['accepted'] += 1
                if best_label == 'gradient':
                    gradient_stats['selected'] += 1
            else:
                # Shrink radius on failure
                radius = max(0.01, radius * 0.995)
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                success_rate = success_stats['accepted'] / success_stats['total'] if success_stats['total'] > 0 else 0
                gradient_rate = gradient_stats['selected'] / gradient_stats['total'] if gradient_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=best_loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed,
                    jump_accepted=best_found,
                    jump_factor=radius,
                    random_selected=(best_label != 'gradient' if best_found else False)
                ))
                
                print(f"Hypersphere - Epoch {epoch}, Loss: {best_loss:.6f}, Accuracy: {accuracy:.3f}, "
                      f"Success Rate: {success_rate:.3f}, Gradient Rate: {gradient_rate:.3f}, "
                      f"Radius: {radius:.4f}")
        
        return metrics


class EnhancedVectorspaceTrainer:
    """Enhanced trainer with integrated step-by-step training methods."""
    
    def __init__(self, network):
        self.network = network
        self.training_data = WordSortingDataset.generate_training_data(100)
        self.test_data = WordSortingDataset.generate_test_data(100)
        
    def calculate_accuracy(self, data: List[Dict]) -> float:
        """Calculate character-level accuracy (more lenient than exact match)."""
        total_chars = 0
        correct_chars = 0
        
        for sample in data:
            result = self.network.feedforward(sample['input'])
            predicted_w1 = WordSortingDataset.vector_to_word(result['outputs'][:5])
            predicted_w2 = WordSortingDataset.vector_to_word(result['outputs'][5:])
            predicted = predicted_w1 + predicted_w2
            expected = ''.join(sample['sorted'])
            
            # Character-level accuracy
            total_chars += len(expected)
            for i, (pred_char, exp_char) in enumerate(zip(predicted, expected)):
                if pred_char == exp_char:
                    correct_chars += 1
                
        # Return character-level accuracy (more informative during training)
        return correct_chars / total_chars if total_chars > 0 else 0.0
    
    def generate_random_unit_vector(self, dim: int) -> np.ndarray:
        """Generate random unit vector in high-dimensional space."""
        vec = np.random.randn(dim)
        return vec / np.linalg.norm(vec)
    
    def vector_space_jump_step(self, mini_batch: List[Dict], jump_factor: float,
                              num_candidates: int = 5) -> Tuple[float, bool, bool]:
        """Execute one vector space jump step with multi-candidate sampling."""
        # V0 = current network
        v0 = self.network.to_vector()
        
        # V1 = network after backprop on mini-batch
        net_v1 = self.network.clone()
        for sample in mini_batch:
            net_v1.train_single(sample['input'], sample['output'])
        
        v1 = net_v1.to_vector()
        loss_v1 = net_v1.calculate_loss(mini_batch)
        
        # Calculate gradient direction and distance
        direction = v1 - v0
        distance = np.linalg.norm(direction) * jump_factor
        
        # Generate candidates
        candidates = []
        
        # Candidate 1: Gradient direction
        if np.linalg.norm(direction) > 1e-10:
            v2_gradient = v1 + jump_factor * direction
            candidates.append(('gradient', v2_gradient))
        
        # Candidates 2-N: Random directions on hypersphere
        for i in range(num_candidates - 1):
            random_dir = self.generate_random_unit_vector(len(v1))
            v2_random = v1 + distance * random_dir
            candidates.append((f'random_{i}', v2_random))
        
        # Evaluate all candidates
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
        
        # Update network
        self.network = best_network
        
        jump_accepted = best_loss < loss_v1
        random_selected = 'random' in best_label
        
        return best_loss, jump_accepted, random_selected
    
    def train_standard_backprop(self, epochs: int = 1000) -> List[TrainingMetrics]:
        """Train using standard backpropagation."""
        metrics = []
        start_time = time.time()
        
        for epoch in range(epochs):
            # Train on random mini-batch
            mini_batch = random.sample(self.training_data, 10)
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
                
                print(f"Standard Backprop - Epoch {epoch}, Loss: {avg_loss:.6f}, Accuracy: {accuracy:.3f}")
        
        return metrics
    
    def train_vector_space_jump(self, epochs: int = 1000, initial_jump_factor: float = 10.0,
                               num_candidates: int = 5) -> List[TrainingMetrics]:
        """Train using aggressive vector space jumps with multi-candidate sampling."""
        metrics = []
        jump_factor = initial_jump_factor
        jump_stats = {'accepted': 0, 'total': 0}
        random_stats = {'selected': 0, 'total': 0}
        start_time = time.time()
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # Execute vector space jump
            loss, jump_accepted, random_selected = self.vector_space_jump_step(
                mini_batch, jump_factor, num_candidates
            )
            
            # Update statistics
            jump_stats['total'] += 1
            random_stats['total'] += 1
            
            if jump_accepted:
                jump_stats['accepted'] += 1
            else:
                # Decay jump factor on failure (annealing)
                jump_factor = max(0.05, jump_factor * 0.99)
            
            if random_selected:
                random_stats['selected'] += 1
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                jump_rate = jump_stats['accepted'] / jump_stats['total'] if jump_stats['total'] > 0 else 0
                random_rate = random_stats['selected'] / random_stats['total'] if random_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed,
                    jump_accepted=jump_accepted,
                    random_selected=random_selected,
                    jump_factor=jump_factor
                ))
                
                print(f"Vector Jump - Epoch {epoch}, Loss: {loss:.6f}, Accuracy: {accuracy:.3f}, "
                      f"Jump Rate: {jump_rate:.3f}, Random Rate: {random_rate:.3f}, "
                      f"Jump Factor: {jump_factor:.3f}")
        
        return metrics
    
    def train_hypersphere_search(self, epochs: int = 1000, initial_radius: float = 1.0,
                                num_candidates: int = 8) -> List[TrainingMetrics]:
        """Train using hypersphere search including gradient direction."""
        metrics = []
        radius = initial_radius
        success_stats = {'accepted': 0, 'total': 0}
        gradient_stats = {'selected': 0, 'total': 0}
        start_time = time.time()
        
        for epoch in range(epochs):
            # Get mini-batch
            mini_batch = random.sample(self.training_data, 10)
            
            # V0 = current network
            v0 = self.network.to_vector()
            current_loss = self.network.calculate_loss(mini_batch)
            
            # V1 = after backpropagation to get gradient direction
            net_v1 = self.network.clone()
            for sample in mini_batch:
                net_v1.train_single(sample['input'], sample['output'])
            v1 = net_v1.to_vector()
            
            # Generate candidates on hypersphere
            candidates = []
            labels = []
            
            # Candidate 1: Gradient direction (normalized to radius distance)
            gradient_dir = v1 - v0
            if np.linalg.norm(gradient_dir) > 1e-10:
                gradient_unit = gradient_dir / np.linalg.norm(gradient_dir)
                candidate_vec = v0 + radius * gradient_unit
                candidates.append(candidate_vec)
                labels.append('gradient')
            
            # Candidates 2-N: Random directions on hypersphere
            for i in range(num_candidates - 1):
                random_dir = self.generate_random_unit_vector(len(v0))
                candidate_vec = v0 + radius * random_dir
                candidates.append(candidate_vec)
                labels.append(f'random_{i}')
            
            # Evaluate all candidates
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
            
            # Update network and statistics
            success_stats['total'] += 1
            gradient_stats['total'] += 1
            
            if best_found:
                self.network = best_network
                success_stats['accepted'] += 1
                if best_label == 'gradient':
                    gradient_stats['selected'] += 1
            else:
                # Shrink radius on failure
                radius = max(0.01, radius * 0.995)
            
            # Calculate metrics every 1000 epochs
            if epoch % 1000 == 0:
                accuracy = self.calculate_accuracy(self.test_data[:20])
                elapsed = time.time() - start_time
                success_rate = success_stats['accepted'] / success_stats['total'] if success_stats['total'] > 0 else 0
                gradient_rate = gradient_stats['selected'] / gradient_stats['total'] if gradient_stats['total'] > 0 else 0
                
                metrics.append(TrainingMetrics(
                    epoch=epoch,
                    loss=best_loss,
                    accuracy=accuracy,
                    time_elapsed=elapsed,
                    jump_accepted=best_found,
                    jump_factor=radius,
                    random_selected=(best_label != 'gradient' if best_found else False)
                ))
                
                print(f"Hypersphere - Epoch {epoch}, Loss: {best_loss:.6f}, Accuracy: {accuracy:.3f}, "
                      f"Success Rate: {success_rate:.3f}, Gradient Rate: {gradient_rate:.3f}, "
                      f"Radius: {radius:.4f}")
        
        return metrics


def save_svg_graph(standard_metrics: List[TrainingMetrics], 
                   vector_metrics: List[TrainingMetrics],
                   hypersphere_metrics: List[TrainingMetrics],
                   filename: str = "training_comparison.svg"):
    """Generate SVG graph comparing all three training methods."""
    
    # Extract data
    standard_epochs = [m.epoch for m in standard_metrics]
    standard_losses = [m.loss for m in standard_metrics]
    standard_acc = [m.accuracy for m in standard_metrics]
    standard_times = [m.time_elapsed for m in standard_metrics]
    
    vector_epochs = [m.epoch for m in vector_metrics]
    vector_losses = [m.loss for m in vector_metrics]
    vector_acc = [m.accuracy for m in vector_metrics]
    vector_times = [m.time_elapsed for m in vector_metrics]
    
    hyper_epochs = [m.epoch for m in hypersphere_metrics]
    hyper_losses = [m.loss for m in hypersphere_metrics]
    hyper_acc = [m.accuracy for m in hypersphere_metrics]
    hyper_times = [m.time_elapsed for m in hypersphere_metrics]
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Loss vs Epoch
    ax1.plot(standard_epochs, standard_losses, 'b-', label='Standard Backprop', linewidth=2)
    ax1.plot(vector_epochs, vector_losses, 'r-', label='Vector Space Jump', linewidth=2)
    ax1.plot(hyper_epochs, hyper_losses, 'g-', label='Hypersphere Search', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss vs Epoch')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss vs Time
    ax2.plot(standard_times, standard_losses, 'b-', label='Standard Backprop', linewidth=2)
    ax2.plot(vector_times, vector_losses, 'r-', label='Vector Space Jump', linewidth=2)
    ax2.plot(hyper_times, hyper_losses, 'g-', label='Hypersphere Search', linewidth=2)
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Loss')
    ax2.set_title('Loss vs Time (Computational Efficiency)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Accuracy comparison (main focus)
    ax3.plot(standard_epochs, standard_acc, 'b-', label='Standard Backprop', linewidth=2)
    ax3.plot(vector_epochs, vector_acc, 'r-', label='Vector Space Jump', linewidth=2)
    ax3.plot(hyper_epochs, hyper_acc, 'g-', label='Hypersphere Search', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Character-level Accuracy')
    ax3.set_title('Accuracy Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Parameter evolution
    vector_jump_factors = [m.jump_factor for m in vector_metrics if hasattr(m, 'jump_factor')]
    hyper_radii = [m.jump_factor for m in hypersphere_metrics if hasattr(m, 'jump_factor')]
    
    if vector_jump_factors:
        ax4.plot(vector_epochs[:len(vector_jump_factors)], vector_jump_factors, 'r-', 
                linewidth=2, label='Vector Jump Factor')
    if hyper_radii:
        ax4.plot(hyper_epochs[:len(hyper_radii)], hyper_radii, 'g-', 
                linewidth=2, label='Hypersphere Radius')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Parameter Value')
    ax4.set_title('Adaptive Parameter Evolution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, format='svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training comparison graph saved as {filename}")


def main():
    """Main training and comparison function - 100k epochs each."""
    print("Vectorspace Neural Network Training - 100k Epoch Benchmark")
    print("=" * 70)
    
    # Initialize enhanced large networks (50K parameters)
    from enhanced_network import EnhancedNeuralNetwork, create_large_config
    
    config = create_large_config()
    print(f"Using enhanced network: {' -> '.join(map(str, config.layer_sizes))}")
    
    standard_net = EnhancedNeuralNetwork(config)
    vector_net = EnhancedNeuralNetwork(config)
    hypersphere_net = EnhancedNeuralNetwork(config)
    
    # Ensure all start with identical weights
    initial_vector = standard_net.to_vector()
    vector_net.from_vector(initial_vector)
    hypersphere_net.from_vector(initial_vector)
    
    epochs = 100000
    
    # Train standard backprop
    print(f"\n[1/3] Training with Standard Backpropagation ({epochs:,} epochs)...")
    standard_trainer = EnhancedVectorspaceTrainer(standard_net)
    standard_metrics = standard_trainer.train_standard_backprop(epochs=epochs)
    
    # Train vector space jump
    print(f"\n[2/3] Training with Vector Space Jump ({epochs:,} epochs)...")
    vector_trainer = EnhancedVectorspaceTrainer(vector_net)
    vector_metrics = vector_trainer.train_vector_space_jump(epochs=epochs)
    
    # Train hypersphere search
    print(f"\n[3/3] Training with Hypersphere Search ({epochs:,} epochs)...")
    hypersphere_trainer = EnhancedVectorspaceTrainer(hypersphere_net)
    hypersphere_metrics = hypersphere_trainer.train_hypersphere_search(epochs=epochs)
    
    # Generate comparison graph
    save_svg_graph(standard_metrics, vector_metrics, hypersphere_metrics, "training_comparison.svg")
    
    # Final comparison
    print("\n" + "=" * 70)
    print("FINAL RESULTS:")
    print("=" * 70)
    
    if standard_metrics and vector_metrics and hypersphere_metrics:
        std_final = standard_metrics[-1]
        vec_final = vector_metrics[-1]
        hyper_final = hypersphere_metrics[-1]
        
        print(f"Standard Backprop:")
        print(f"  Final Loss: {std_final.loss:.6f}")
        print(f"  Final Accuracy: {std_final.accuracy:.3f}")
        print(f"  Total Time: {std_final.time_elapsed:.2f}s")
        
        print(f"\nVector Space Jump:")
        print(f"  Final Loss: {vec_final.loss:.6f}")
        print(f"  Final Accuracy: {vec_final.accuracy:.3f}")
        print(f"  Total Time: {vec_final.time_elapsed:.2f}s")
        
        print(f"\nHypersphere Search:")
        print(f"  Final Loss: {hyper_final.loss:.6f}")
        print(f"  Final Accuracy: {hyper_final.accuracy:.3f}")
        print(f"  Total Time: {hyper_final.time_elapsed:.2f}s")
        
        # Calculate improvements
        vec_loss_improvement = (std_final.loss - vec_final.loss) / std_final.loss * 100
        hyper_loss_improvement = (std_final.loss - hyper_final.loss) / std_final.loss * 100
        
        vec_acc_improvement = (vec_final.accuracy - std_final.accuracy) * 100
        hyper_acc_improvement = (hyper_final.accuracy - std_final.accuracy) * 100
        
        vec_time_ratio = vec_final.time_elapsed / std_final.time_elapsed
        hyper_time_ratio = hyper_final.time_elapsed / std_final.time_elapsed
        
        print(f"\nIMPROVEMENTS vs Standard Backprop:")
        print(f"Vector Space Jump:")
        print(f"  Loss reduction: {vec_loss_improvement:.1f}%")
        print(f"  Accuracy improvement: {vec_acc_improvement:.1f} percentage points")
        print(f"  Time overhead: {vec_time_ratio:.2f}x")
        
        print(f"Hypersphere Search:")
        print(f"  Loss reduction: {hyper_loss_improvement:.1f}%")
        print(f"  Accuracy improvement: {hyper_acc_improvement:.1f} percentage points")
        print(f"  Time overhead: {hyper_time_ratio:.2f}x")
        
        # Save detailed results
        results = {
            'standard': {
                'loss': float(std_final.loss),
                'accuracy': float(std_final.accuracy),
                'time': float(std_final.time_elapsed)
            },
            'vector_space_jump': {
                'loss': float(vec_final.loss),
                'accuracy': float(vec_final.accuracy), 
                'time': float(vec_final.time_elapsed)
            },
            'hypersphere_search': {
                'loss': float(hyper_final.loss),
                'accuracy': float(hyper_final.accuracy),
                'time': float(hyper_final.time_elapsed)
            },
            'improvements': {
                'vector_loss_reduction_percent': float(vec_loss_improvement),
                'vector_accuracy_improvement_points': float(vec_acc_improvement),
                'vector_time_overhead_ratio': float(vec_time_ratio),
                'hypersphere_loss_reduction_percent': float(hyper_loss_improvement),
                'hypersphere_accuracy_improvement_points': float(hyper_acc_improvement),
                'hypersphere_time_overhead_ratio': float(hyper_time_ratio)
            }
        }
        
        with open('training_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nDetailed results saved to training_results.json")
        print(f"Training visualization saved to training_comparison.svg")
        print(f"Total benchmark time: {max(std_final.time_elapsed, vec_final.time_elapsed, hyper_final.time_elapsed):.1f}s")


if __name__ == "__main__":
    main()