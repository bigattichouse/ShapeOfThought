#!/usr/bin/env python3
"""Debug test for vectorspace trainer."""

from vectorspace_trainer import NeuralNetwork, WordSortingDataset, VectorspaceTrainer

# Create a simple test
network = NeuralNetwork()
trainer = VectorspaceTrainer(network)

# Enable debug mode
trainer._debug_enabled = True

# Test a few samples
print("Testing initial network accuracy...")
accuracy = trainer.calculate_accuracy(trainer.test_data[:5])
print(f"Initial accuracy: {accuracy}")

# Test word encoding/decoding
print("\nTesting word encoding/decoding...")
test_words = ['apple', 'zebra']
print(f"Original words: {test_words}")

# Encode
vec1 = WordSortingDataset.word_to_vector(test_words[0])
vec2 = WordSortingDataset.word_to_vector(test_words[1])
print(f"Encoded vectors: {vec1}, {vec2}")

# Decode
decoded1 = WordSortingDataset.vector_to_word(vec1)
decoded2 = WordSortingDataset.vector_to_word(vec2)
print(f"Decoded words: {decoded1}, {decoded2}")

# Test sorting expectation
sorted_expected = sorted(test_words)
print(f"Expected sorted: {sorted_expected}")
expected_concat = ''.join(sorted_expected)
print(f"Expected concatenated: {expected_concat}")

# Test a training sample
sample = trainer.training_data[0]
print(f"\nSample input words: {sample['words']}")
print(f"Sample sorted words: {sample['sorted']}")
print(f"Sample expected output: {''.join(sample['sorted'])}")

result = network.feedforward(sample['input'])
pred_w1 = WordSortingDataset.vector_to_word(result['outputs'][:5])
pred_w2 = WordSortingDataset.vector_to_word(result['outputs'][5:])
print(f"Network prediction: {pred_w1 + pred_w2}")
print(f"Output vector range: [{result['outputs'].min():.3f}, {result['outputs'].max():.3f}]")