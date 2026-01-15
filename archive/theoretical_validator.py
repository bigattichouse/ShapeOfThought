#!/usr/bin/env python3
"""
Theoretical Validation Framework
===============================

Implementation of mathematical tools to validate the geometric optimization hypothesis.
Tests core assumptions about loss landscape geometry, functional interpolation, 
and gradient extrapolation effectiveness.

Based on theoretical_analysis.md framework.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
from vectorspace_trainer import NeuralNetwork, WordSortingDataset, VectorspaceTrainer


@dataclass
class LandscapeMetrics:
    """Container for loss landscape analysis metrics."""
    smoothness_coefficient: float
    local_convexity_score: float
    hessian_condition_number: float
    gradient_norm: float
    sample_variance: float


@dataclass
class InterpolationResult:
    """Results from weight interpolation experiments."""
    alpha_values: List[float]
    loss_values: List[float] 
    accuracy_values: List[float]
    convexity_score: float  # How "convex-like" is the interpolation path
    

@dataclass
class ExtrapolationResult:
    """Results from gradient extrapolation experiments."""
    jump_factors: List[float]
    loss_improvements: List[float]
    optimal_factor: float
    effectiveness_score: float


class TheoreticalValidator:
    """
    Validate core hypotheses of geometric neural network optimization.
    
    Tests:
    1. Functional interpolation validity
    2. Loss landscape smoothness and convexity
    3. Gradient extrapolation effectiveness
    4. Basin connectivity between good solutions
    """
    
    def __init__(self, base_network: NeuralNetwork, data_generator=None):
        self.base_network = base_network
        if data_generator is None:
            self.training_data = WordSortingDataset.generate_training_data(50)
            self.test_data = WordSortingDataset.generate_test_data(30)
        else:
            self.training_data, self.test_data = data_generator()
    
    def measure_loss_landscape_smoothness(self, network: NeuralNetwork, 
                                        data: List[Dict], 
                                        num_samples: int = 100,
                                        radius: float = 0.1) -> LandscapeMetrics:
        """
        Quantify local landscape curvature and smoothness around current point.
        
        Theory: If landscape is smooth, nearby points should have similar loss values.
        """
        current_vector = network.to_vector()
        current_loss = network.calculate_loss(data)
        
        # Sample random directions in parameter space
        sample_losses = []
        gradients = []
        
        for _ in range(num_samples):
            # Generate random unit direction
            random_dir = np.random.randn(len(current_vector))
            random_dir = random_dir / np.linalg.norm(random_dir)
            
            # Sample at fixed radius
            sample_vector = current_vector + radius * random_dir
            
            # Evaluate loss at sample point
            sample_network = network.clone()
            sample_network.from_vector(sample_vector)
            sample_loss = sample_network.calculate_loss(data)
            sample_losses.append(sample_loss)
            
            # Approximate gradient in this direction
            gradient_approx = (sample_loss - current_loss) / radius
            gradients.append(gradient_approx)
        
        # Compute smoothness metrics
        smoothness_coefficient = np.std(sample_losses) / np.mean(sample_losses) if np.mean(sample_losses) > 0 else float('inf')
        sample_variance = np.var(sample_losses)
        gradient_norm = np.mean(np.abs(gradients))
        
        # Estimate local convexity (simplified)
        # If most samples have higher loss, region is locally convex
        higher_loss_fraction = np.mean([l > current_loss for l in sample_losses])
        local_convexity_score = higher_loss_fraction
        
        return LandscapeMetrics(
            smoothness_coefficient=smoothness_coefficient,
            local_convexity_score=local_convexity_score,
            hessian_condition_number=0.0,  # TODO: Implement proper Hessian computation
            gradient_norm=gradient_norm,
            sample_variance=sample_variance
        )
    
    def test_functional_interpolation(self, net1: NeuralNetwork, net2: NeuralNetwork, 
                                    test_data: List[Dict],
                                    num_points: int = 20) -> InterpolationResult:
        """
        Test if weight interpolation yields functional interpolation.
        
        Theory: If αθ₁ + (1-α)θ₂ yields meaningful intermediate functions,
        then loss should vary smoothly with α.
        """
        alpha_values = np.linspace(0, 1, num_points)
        loss_values = []
        accuracy_values = []
        
        vec1 = net1.to_vector()
        vec2 = net2.to_vector()
        
        trainer = VectorspaceTrainer(net1.clone())
        
        for alpha in alpha_values:
            # Linear interpolation in weight space
            interpolated_vector = alpha * vec1 + (1 - alpha) * vec2
            
            # Create network with interpolated weights
            interp_network = net1.clone()
            interp_network.from_vector(interpolated_vector)
            
            # Evaluate performance
            loss = interp_network.calculate_loss(test_data)
            
            temp_trainer = VectorspaceTrainer(interp_network)
            accuracy = temp_trainer.calculate_accuracy(test_data)
            
            loss_values.append(loss)
            accuracy_values.append(accuracy)
        
        # Measure convexity-like behavior
        # A convex function should have at most one minimum
        loss_diff_2nd = np.diff(np.diff(loss_values))
        convexity_score = np.mean(loss_diff_2nd > 0) if len(loss_diff_2nd) > 0 else 0.0
        
        return InterpolationResult(
            alpha_values=list(alpha_values),
            loss_values=loss_values,
            accuracy_values=accuracy_values,
            convexity_score=convexity_score
        )
    
    def validate_gradient_extrapolation(self, network: NeuralNetwork,
                                      data: List[Dict],
                                      jump_factors: List[float] = None) -> ExtrapolationResult:
        """
        Test if extrapolating beyond gradient steps improves loss.
        
        Theory: If V₂ = V₁ + α(V₁ - V₀) with α > 1 yields better loss than V₁,
        then gradient extrapolation is effective.
        """
        if jump_factors is None:
            jump_factors = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
        
        # V₀ = current network
        v0 = network.to_vector()
        current_loss = network.calculate_loss(data)
        
        # V₁ = after gradient step
        net_v1 = network.clone()
        mini_batch = data[:10] if len(data) >= 10 else data
        for sample in mini_batch:
            net_v1.train_single(sample['input'], sample['output'])
        
        v1 = net_v1.to_vector()
        v1_loss = net_v1.calculate_loss(data)
        gradient_direction = v1 - v0
        
        loss_improvements = []
        
        for factor in jump_factors:
            # V₂ = V₁ + factor * (V₁ - V₀)
            v2 = v1 + factor * gradient_direction
            
            net_v2 = network.clone()
            net_v2.from_vector(v2)
            v2_loss = net_v2.calculate_loss(data)
            
            # Improvement relative to V₁
            improvement = (v1_loss - v2_loss) / v1_loss if v1_loss > 0 else 0.0
            loss_improvements.append(improvement)
        
        # Find optimal extrapolation factor
        best_idx = np.argmax(loss_improvements)
        optimal_factor = jump_factors[best_idx]
        
        # Overall effectiveness score (fraction of factors that improve upon V₁)
        effectiveness_score = np.mean([imp > 0 for imp in loss_improvements])
        
        return ExtrapolationResult(
            jump_factors=jump_factors,
            loss_improvements=loss_improvements,
            optimal_factor=optimal_factor,
            effectiveness_score=effectiveness_score
        )
    
    def analyze_basin_connectivity(self, good_networks: List[NeuralNetwork],
                                 test_data: List[Dict],
                                 num_interpolations: int = 10) -> Dict[str, float]:
        """
        Test if good solutions are connected by good interpolation paths.
        
        Theory: If geometric optimization is valid, interpolating between
        good solutions should yield intermediate good solutions.
        """
        if len(good_networks) < 2:
            return {"connectivity_score": 0.0, "mean_path_quality": 0.0}
        
        path_qualities = []
        connectivity_count = 0
        total_pairs = 0
        
        # Test pairwise interpolations
        for i in range(len(good_networks)):
            for j in range(i + 1, len(good_networks)):
                net1, net2 = good_networks[i], good_networks[j]
                
                # Get baseline performance of endpoints
                loss1 = net1.calculate_loss(test_data)
                loss2 = net2.calculate_loss(test_data)
                baseline_loss = min(loss1, loss2)
                
                # Test interpolation path
                interp_result = self.test_functional_interpolation(net1, net2, test_data, num_interpolations)
                
                # Check if path stays good (within 20% of baseline)
                path_quality = np.mean([l <= baseline_loss * 1.2 for l in interp_result.loss_values])
                path_qualities.append(path_quality)
                
                if path_quality > 0.8:  # 80% of path is good
                    connectivity_count += 1
                
                total_pairs += 1
        
        connectivity_score = connectivity_count / total_pairs if total_pairs > 0 else 0.0
        mean_path_quality = np.mean(path_qualities) if path_qualities else 0.0
        
        return {
            "connectivity_score": connectivity_score,
            "mean_path_quality": mean_path_quality,
            "num_pairs_tested": total_pairs,
            "paths_analyzed": len(path_qualities)
        }
    
    def comprehensive_landscape_analysis(self, network: NeuralNetwork,
                                       save_plots: bool = True) -> Dict[str, any]:
        """
        Perform comprehensive analysis of loss landscape around current point.
        """
        results = {}
        
        print("Analyzing loss landscape smoothness...")
        smoothness_metrics = self.measure_loss_landscape_smoothness(network, self.test_data)
        results['smoothness'] = smoothness_metrics
        
        print("Testing gradient extrapolation...")
        extrapolation_result = self.validate_gradient_extrapolation(network, self.test_data)
        results['extrapolation'] = extrapolation_result
        
        # Create visualization if requested
        if save_plots:
            self._create_analysis_plots(smoothness_metrics, extrapolation_result)
        
        return results
    
    def _create_analysis_plots(self, smoothness: LandscapeMetrics, 
                             extrapolation: ExtrapolationResult):
        """Create visualization plots for landscape analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Smoothness metrics
        metrics = ['Smoothness', 'Convexity', 'Grad Norm', 'Variance']
        values = [smoothness.smoothness_coefficient, smoothness.local_convexity_score,
                 smoothness.gradient_norm, smoothness.sample_variance]
        ax1.bar(metrics, values)
        ax1.set_title('Landscape Smoothness Metrics')
        ax1.set_ylabel('Metric Value')
        
        # Plot 2: Extrapolation effectiveness
        ax2.plot(extrapolation.jump_factors, extrapolation.loss_improvements, 'ro-')
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax2.axvline(x=extrapolation.optimal_factor, color='g', linestyle='--', 
                   label=f'Optimal: {extrapolation.optimal_factor:.1f}')
        ax2.set_xlabel('Jump Factor')
        ax2.set_ylabel('Loss Improvement')
        ax2.set_title('Gradient Extrapolation Effectiveness')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Theoretical predictions summary
        predictions = ['Local Convexity', 'Smoothness', 'Extrapolation', 'Overall']
        scores = [smoothness.local_convexity_score, 
                 1.0 / (1.0 + smoothness.smoothness_coefficient),  # Invert for better scale
                 extrapolation.effectiveness_score,
                 0.0]  # Placeholder for overall score
        scores[3] = np.mean(scores[:3])  # Overall = average
        
        colors = ['green' if s > 0.6 else 'orange' if s > 0.3 else 'red' for s in scores]
        bars = ax3.bar(predictions, scores, color=colors)
        ax3.set_ylabel('Validation Score')
        ax3.set_title('Theoretical Hypothesis Validation')
        ax3.set_ylim(0, 1)
        
        # Add score labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.2f}', ha='center', va='bottom')
        
        # Plot 4: Summary text
        ax4.axis('off')
        summary_text = f"""
Theoretical Validation Summary:

Smoothness Coefficient: {smoothness.smoothness_coefficient:.3f}
• Lower = smoother landscape

Local Convexity Score: {smoothness.local_convexity_score:.3f} 
• Higher = more locally convex

Extrapolation Effectiveness: {extrapolation.effectiveness_score:.3f}
• Fraction of jump factors that improve loss

Optimal Jump Factor: {extrapolation.optimal_factor:.1f}
• Best extrapolation distance found

Hypothesis Status:
{'✓ SUPPORTED' if np.mean(scores) > 0.5 else '✗ NOT SUPPORTED'}
        """
        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig('theoretical_validation.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Theoretical validation plots saved as theoretical_validation.svg")


def run_comprehensive_validation():
    """Run complete theoretical validation suite."""
    print("Theoretical Validation of Geometric Optimization")
    print("=" * 50)
    
    # Initialize test network
    network = NeuralNetwork()
    validator = TheoreticalValidator(network)
    
    # Run comprehensive analysis
    results = validator.comprehensive_landscape_analysis(network)
    
    # Print summary
    print("\nValidation Results:")
    print("-" * 30)
    
    smoothness = results['smoothness']
    print(f"Smoothness Coefficient: {smoothness.smoothness_coefficient:.4f}")
    print(f"Local Convexity Score: {smoothness.local_convexity_score:.4f}")
    print(f"Gradient Norm: {smoothness.gradient_norm:.4f}")
    
    extrapolation = results['extrapolation'] 
    print(f"Extrapolation Effectiveness: {extrapolation.effectiveness_score:.4f}")
    print(f"Optimal Jump Factor: {extrapolation.optimal_factor:.2f}")
    
    # Overall hypothesis assessment
    overall_score = np.mean([
        smoothness.local_convexity_score,
        1.0 / (1.0 + smoothness.smoothness_coefficient),
        extrapolation.effectiveness_score
    ])
    
    print(f"\nOverall Hypothesis Support: {overall_score:.3f}")
    if overall_score > 0.6:
        print("✓ STRONG SUPPORT for geometric optimization hypothesis")
    elif overall_score > 0.4:
        print("~ MODERATE SUPPORT for geometric optimization hypothesis") 
    else:
        print("✗ WEAK SUPPORT for geometric optimization hypothesis")
    
    return results


if __name__ == "__main__":
    run_comprehensive_validation()