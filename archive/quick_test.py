#!/usr/bin/env python3
"""Quick test of the vectorspace trainer with shorter training."""

from vectorspace_trainer import NeuralNetwork, VectorspaceTrainer

print("Quick Vectorspace Training Test")
print("=" * 40)

# Test standard backprop (shorter)
standard_net = NeuralNetwork()
standard_trainer = VectorspaceTrainer(standard_net)
standard_trainer._debug_enabled = True

print("\nInitial accuracy:")
initial_acc = standard_trainer.calculate_accuracy(standard_trainer.test_data[:5])
print(f"Character-level accuracy: {initial_acc:.3f}")

print("\nTraining with Standard Backprop (500 epochs)...")
standard_metrics = standard_trainer.train_standard_backprop(epochs=500)

print("\nFinal accuracy after standard training:")
final_acc = standard_trainer.calculate_accuracy(standard_trainer.test_data[:5]) 
print(f"Character-level accuracy: {final_acc:.3f}")

# Test vector space jump (shorter)
print("\n" + "=" * 40)
vector_net = NeuralNetwork()
# Copy same initial weights as standard
vector_net.from_vector(standard_net.to_vector())
vector_trainer = VectorspaceTrainer(vector_net)

print("\nTraining with Vector Space Jump (500 epochs)...")
vector_metrics = vector_trainer.train_vector_space_jump(epochs=500)

print("\nFinal accuracy after vector training:")
final_vector_acc = vector_trainer.calculate_accuracy(vector_trainer.test_data[:5])
print(f"Character-level accuracy: {final_vector_acc:.3f}")

# Compare final losses
print("\n" + "=" * 40)
print("COMPARISON:")
if standard_metrics and vector_metrics:
    std_final = standard_metrics[-1]
    vec_final = vector_metrics[-1]
    
    print(f"Standard - Loss: {std_final.loss:.4f}, Accuracy: {final_acc:.3f}")
    print(f"Vector   - Loss: {vec_final.loss:.4f}, Accuracy: {final_vector_acc:.3f}")
    
    loss_improvement = (std_final.loss - vec_final.loss) / std_final.loss * 100
    print(f"Loss improvement: {loss_improvement:.1f}%")
else:
    print("No metrics available for comparison")