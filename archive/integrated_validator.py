#!/usr/bin/env python3
"""
Integrated Theoretical Validation Framework
==========================================

Comprehensive validation suite that integrates all theoretical analysis tools
to provide a complete assessment of geometric optimization hypotheses.

This framework combines:
- Landscape smoothness analysis
- Functional interpolation testing  
- Gradient extrapolation validation
- Basin connectivity testing
- Hessian curvature analysis
- Optimization strategy recommendations

Produces a complete theoretical validation report with scientific rigor.
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import time

from enhanced_network import EnhancedNeuralNetwork, NetworkConfig, create_standard_config
from theoretical_validator import TheoreticalValidator, LandscapeMetrics, InterpolationResult, ExtrapolationResult
from hessian_analyzer import HessianAnalyzer, HessianMetrics, CurvatureAnalysis
from vectorspace_trainer import WordSortingDataset


@dataclass
class ValidationReport:
    """Complete theoretical validation report."""
    # Basic info
    network_config: Dict
    dataset_size: int
    validation_timestamp: str
    
    # Core hypothesis tests
    landscape_smoothness: LandscapeMetrics
    interpolation_result: InterpolationResult
    extrapolation_result: ExtrapolationResult
    basin_connectivity: Dict[str, float]
    hessian_metrics: HessianMetrics
    curvature_analysis: CurvatureAnalysis
    
    # Validation scores
    geometric_validity_scores: Dict[str, float]
    hypothesis_support_scores: Dict[str, float]
    
    # Recommendations
    optimization_recommendations: Dict[str, any]
    
    # Summary
    overall_score: float
    hypothesis_status: str
    confidence_level: str


class IntegratedValidator:
    """
    Master validation framework combining all theoretical analysis tools.
    
    Provides comprehensive assessment of geometric optimization hypotheses
    with scientific rigor and detailed reporting.
    """
    
    def __init__(self, network_config: NetworkConfig = None, 
                 dataset_size: int = 100, random_seed: int = 42):
        """
        Initialize integrated validation framework.
        
        Args:
            network_config: Configuration for test network
            dataset_size: Size of test dataset
            random_seed: Random seed for reproducibility
        """
        np.random.seed(random_seed)
        
        if network_config is None:
            network_config = create_standard_config()
        
        self.config = network_config
        self.dataset_size = dataset_size
        
        # Initialize components
        self.network = EnhancedNeuralNetwork(network_config)
        self.training_data = WordSortingDataset.generate_training_data(dataset_size // 2)
        self.test_data = WordSortingDataset.generate_test_data(dataset_size // 2)
        
        # Initialize analyzers
        self.theoretical_validator = TheoreticalValidator(self.network)
        self.hessian_analyzer = HessianAnalyzer(self.network)
        
        print(f"Initialized validation framework:")
        print(f"  Network: {' -> '.join(map(str, network_config.layer_sizes))}")
        print(f"  Parameters: {len(self.network.to_vector())}")
        print(f"  Dataset size: {dataset_size}")
    
    def run_comprehensive_validation(self) -> ValidationReport:
        """
        Run complete theoretical validation suite.
        
        Returns complete validation report with all analysis results.
        """
        print("\n" + "=" * 60)
        print("COMPREHENSIVE THEORETICAL VALIDATION")
        print("=" * 60)
        
        start_time = time.time()
        
        # Phase 1: Landscape Analysis
        print("\n[Phase 1/6] Loss Landscape Smoothness Analysis")
        print("-" * 45)
        landscape_metrics = self.theoretical_validator.measure_loss_landscape_smoothness(
            self.network, self.test_data, num_samples=100, radius=0.1
        )
        print(f"✓ Smoothness coefficient: {landscape_metrics.smoothness_coefficient:.4f}")
        print(f"✓ Local convexity score: {landscape_metrics.local_convexity_score:.4f}")
        
        # Phase 2: Functional Interpolation
        print("\n[Phase 2/6] Functional Interpolation Testing")
        print("-" * 45)
        # Create two different trained networks for interpolation
        net1 = self.network.clone()
        net2 = self.network.clone()
        
        # Train them slightly differently
        for _ in range(10):
            sample1 = self.training_data[np.random.randint(len(self.training_data))]
            sample2 = self.training_data[np.random.randint(len(self.training_data))]
            net1.train_single(sample1['input'], sample1['output'])
            net2.train_single(sample2['input'], sample2['output'])
        
        interpolation_result = self.theoretical_validator.test_functional_interpolation(
            net1, net2, self.test_data, num_points=20
        )
        print(f"✓ Convexity score: {interpolation_result.convexity_score:.4f}")
        print(f"✓ Loss variation range: {np.ptp(interpolation_result.loss_values):.4f}")
        
        # Phase 3: Gradient Extrapolation
        print("\n[Phase 3/6] Gradient Extrapolation Validation")
        print("-" * 45)
        extrapolation_result = self.theoretical_validator.validate_gradient_extrapolation(
            self.network, self.test_data
        )
        print(f"✓ Effectiveness score: {extrapolation_result.effectiveness_score:.4f}")
        print(f"✓ Optimal jump factor: {extrapolation_result.optimal_factor:.2f}")
        
        # Phase 4: Basin Connectivity
        print("\n[Phase 4/6] Basin Connectivity Analysis")
        print("-" * 45)
        # Generate multiple good networks
        good_networks = [net1, net2]
        for _ in range(3):
            temp_net = self.network.clone()
            for _ in range(20):
                sample = self.training_data[np.random.randint(len(self.training_data))]
                temp_net.train_single(sample['input'], sample['output'])
            good_networks.append(temp_net)
        
        basin_connectivity = self.theoretical_validator.analyze_basin_connectivity(
            good_networks, self.test_data
        )
        print(f"✓ Connectivity score: {basin_connectivity['connectivity_score']:.4f}")
        print(f"✓ Mean path quality: {basin_connectivity['mean_path_quality']:.4f}")
        
        # Phase 5: Hessian Analysis
        print("\n[Phase 5/6] Hessian Curvature Analysis")
        print("-" * 45)
        max_hessian_dim = min(50, len(self.network.to_vector()))  # Computational limit
        curvature_analysis_results = self.hessian_analyzer.analyze_loss_landscape_curvature(
            self.test_data, max_hessian_dim=max_hessian_dim
        )
        
        hessian_metrics = curvature_analysis_results['hessian_metrics']
        curvature_analysis = curvature_analysis_results['curvature_analysis']
        
        print(f"✓ Condition number: {hessian_metrics.condition_number:.2f}")
        print(f"✓ Convexity ratio: {hessian_metrics.convexity_ratio:.4f}")
        print(f"✓ Trust region radius: {curvature_analysis.trust_region_radius:.4f}")
        
        # Phase 6: Geometric Validation
        print("\n[Phase 6/6] Geometric Assumptions Validation")
        print("-" * 45)
        geometric_validity = self.hessian_analyzer.validate_geometric_assumptions(self.test_data)
        optimization_recommendations = self.hessian_analyzer.recommend_optimization_strategy(self.test_data)
        
        for assumption, score in geometric_validity.items():
            status = "✓" if score > 0.5 else "✗"
            print(f"{status} {assumption}: {score:.3f}")
        
        # Compute hypothesis support scores
        hypothesis_scores = self._compute_hypothesis_support_scores(
            landscape_metrics, interpolation_result, extrapolation_result,
            basin_connectivity, hessian_metrics, geometric_validity
        )
        
        # Generate overall assessment
        overall_score = np.mean(list(hypothesis_scores.values()))
        hypothesis_status, confidence = self._assess_hypothesis_status(overall_score, hypothesis_scores)
        
        # Create validation report
        report = ValidationReport(
            network_config=asdict(self.config),
            dataset_size=self.dataset_size,
            validation_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            landscape_smoothness=landscape_metrics,
            interpolation_result=interpolation_result,
            extrapolation_result=extrapolation_result,
            basin_connectivity=basin_connectivity,
            hessian_metrics=hessian_metrics,
            curvature_analysis=curvature_analysis,
            geometric_validity_scores=geometric_validity,
            hypothesis_support_scores=hypothesis_scores,
            optimization_recommendations=optimization_recommendations,
            overall_score=overall_score,
            hypothesis_status=hypothesis_status,
            confidence_level=confidence
        )
        
        total_time = time.time() - start_time
        print(f"\n✓ Validation completed in {total_time:.1f} seconds")
        
        return report
    
    def _compute_hypothesis_support_scores(self, landscape: LandscapeMetrics,
                                         interpolation: InterpolationResult,
                                         extrapolation: ExtrapolationResult,
                                         connectivity: Dict[str, float],
                                         hessian: HessianMetrics,
                                         geometric: Dict[str, float]) -> Dict[str, float]:
        """Compute support scores for each core hypothesis."""
        
        # Hypothesis 1: Functional interpolation validity
        interp_score = min(1.0, interpolation.convexity_score * 2)  # Scale to [0,1]
        
        # Hypothesis 2: Gradient extrapolation effectiveness  
        extrap_score = extrapolation.effectiveness_score
        
        # Hypothesis 3: Local landscape smoothness
        smoothness_score = 1.0 / (1.0 + landscape.smoothness_coefficient)  # Invert for better=higher
        
        # Hypothesis 4: Basin connectivity
        connectivity_score = connectivity['connectivity_score']
        
        # Hypothesis 5: Local convexity
        convexity_score = max(landscape.local_convexity_score, hessian.convexity_ratio)
        
        # Hypothesis 6: Well-conditioned geometry
        conditioning_score = geometric['conditioning']
        
        return {
            'functional_interpolation': interp_score,
            'gradient_extrapolation': extrap_score,
            'landscape_smoothness': smoothness_score,
            'basin_connectivity': connectivity_score,
            'local_convexity': convexity_score,
            'geometric_conditioning': conditioning_score
        }
    
    def _assess_hypothesis_status(self, overall_score: float, 
                                hypothesis_scores: Dict[str, float]) -> Tuple[str, str]:
        """Assess overall hypothesis status and confidence level."""
        
        # Count strong supporting evidence (score > 0.7)
        strong_support = sum(1 for score in hypothesis_scores.values() if score > 0.7)
        
        # Count weak/contradictory evidence (score < 0.3)
        weak_evidence = sum(1 for score in hypothesis_scores.values() if score < 0.3)
        
        total_hypotheses = len(hypothesis_scores)
        
        if overall_score > 0.75 and strong_support >= total_hypotheses // 2:
            status = "STRONGLY SUPPORTED"
            confidence = "HIGH"
        elif overall_score > 0.6 and weak_evidence <= 1:
            status = "MODERATELY SUPPORTED"
            confidence = "MEDIUM"
        elif overall_score > 0.4:
            status = "WEAKLY SUPPORTED"
            confidence = "LOW"
        else:
            status = "NOT SUPPORTED"
            confidence = "HIGH" if weak_evidence >= total_hypotheses // 2 else "MEDIUM"
        
        return status, confidence
    
    def generate_validation_visualization(self, report: ValidationReport, 
                                        filename: str = "theoretical_validation_report.svg"):
        """Generate comprehensive visualization of validation results."""
        
        fig = plt.figure(figsize=(16, 12))
        
        # Create custom layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Plot 1: Hypothesis support scores
        ax1 = fig.add_subplot(gs[0, :2])
        hypothesis_names = list(report.hypothesis_support_scores.keys())
        scores = list(report.hypothesis_support_scores.values())
        
        colors = ['green' if s > 0.6 else 'orange' if s > 0.3 else 'red' for s in scores]
        bars = ax1.barh(hypothesis_names, scores, color=colors, alpha=0.7)
        ax1.set_xlabel('Support Score')
        ax1.set_title('Hypothesis Support Analysis')
        ax1.set_xlim(0, 1)
        
        # Add score labels
        for bar, score in zip(bars, scores):
            width = bar.get_width()
            ax1.text(width + 0.02, bar.get_y() + bar.get_height()/2, 
                    f'{score:.3f}', ha='left', va='center')
        
        # Plot 2: Interpolation path
        ax2 = fig.add_subplot(gs[0, 2:])
        ax2.plot(report.interpolation_result.alpha_values, 
                report.interpolation_result.loss_values, 'b-o', markersize=4)
        ax2.set_xlabel('Interpolation Parameter α')
        ax2.set_ylabel('Loss')
        ax2.set_title('Functional Interpolation Path')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Extrapolation effectiveness
        ax3 = fig.add_subplot(gs[1, :2])
        ax3.plot(report.extrapolation_result.jump_factors, 
                report.extrapolation_result.loss_improvements, 'ro-')
        ax3.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax3.axvline(x=report.extrapolation_result.optimal_factor, color='g', 
                   linestyle='--', label=f'Optimal: {report.extrapolation_result.optimal_factor:.1f}')
        ax3.set_xlabel('Jump Factor')
        ax3.set_ylabel('Loss Improvement')
        ax3.set_title('Gradient Extrapolation Effectiveness')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Hessian eigenvalue spectrum
        ax4 = fig.add_subplot(gs[1, 2:])
        eigenvals = report.hessian_metrics.eigenvalues[:20]  # Show first 20
        ax4.plot(range(len(eigenvals)), eigenvals, 'ko-', markersize=4)
        ax4.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        ax4.set_xlabel('Eigenvalue Index')
        ax4.set_ylabel('Eigenvalue')
        ax4.set_title('Hessian Eigenvalue Spectrum')
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Overall summary
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')
        
        summary_text = f"""
THEORETICAL VALIDATION SUMMARY
{'='*50}

Overall Score: {report.overall_score:.3f}
Hypothesis Status: {report.hypothesis_status}
Confidence Level: {report.confidence_level}

Key Findings:
• Functional Interpolation: {report.hypothesis_support_scores['functional_interpolation']:.3f} ({'✓' if report.hypothesis_support_scores['functional_interpolation'] > 0.5 else '✗'})
• Gradient Extrapolation: {report.hypothesis_support_scores['gradient_extrapolation']:.3f} ({'✓' if report.hypothesis_support_scores['gradient_extrapolation'] > 0.5 else '✗'})
• Landscape Smoothness: {report.hypothesis_support_scores['landscape_smoothness']:.3f} ({'✓' if report.hypothesis_support_scores['landscape_smoothness'] > 0.5 else '✗'})
• Basin Connectivity: {report.hypothesis_support_scores['basin_connectivity']:.3f} ({'✓' if report.hypothesis_support_scores['basin_connectivity'] > 0.5 else '✗'})

Geometric Properties:
• Local Convexity Ratio: {report.hessian_metrics.convexity_ratio:.3f}
• Condition Number: {report.hessian_metrics.condition_number:.1f}
• Trust Region Radius: {report.curvature_analysis.trust_region_radius:.4f}

Optimization Recommendations:
• Use Geometric Methods: {report.optimization_recommendations['use_geometric_optimization']}
• Recommended Methods: {', '.join(report.optimization_recommendations['recommended_methods'])}

Network Configuration:
• Architecture: {' → '.join(map(str, report.network_config['layer_sizes']))}
• Total Parameters: {report.hessian_metrics.eigenvalues.size if hasattr(report.hessian_metrics, 'eigenvalues') else 'N/A'}
• Dataset Size: {report.dataset_size}

Validation Time: {report.validation_timestamp}
        """
        
        ax5.text(0.02, 0.98, summary_text, transform=ax5.transAxes, 
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.5))
        
        plt.suptitle(f'Theoretical Validation Report: {report.hypothesis_status}', 
                    fontsize=16, fontweight='bold')
        
        plt.savefig(filename, format='svg', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nValidation visualization saved as {filename}")
    
    def save_validation_report(self, report: ValidationReport, 
                             filename: str = "validation_report.json"):
        """Save validation report as JSON."""
        
        # Convert numpy arrays and complex objects to serializable format
        serializable_report = self._make_serializable(asdict(report))
        
        with open(filename, 'w') as f:
            json.dump(serializable_report, f, indent=2)
        
        print(f"Validation report saved as {filename}")
    
    def _make_serializable(self, obj):
        """Convert numpy arrays and other non-serializable objects to lists."""
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.number, np.bool_)):
            return float(obj)
        elif isinstance(obj, bool):
            return obj
        else:
            return obj


def run_integrated_validation():
    """Run the complete integrated validation suite."""
    print("Starting Integrated Theoretical Validation")
    print("=" * 50)
    
    # Configure validation
    config = create_standard_config()
    validator = IntegratedValidator(config, dataset_size=80)
    
    # Run validation
    report = validator.run_comprehensive_validation()
    
    # Generate outputs
    validator.generate_validation_visualization(report)
    validator.save_validation_report(report)
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL THEORETICAL ASSESSMENT")
    print("="*60)
    print(f"Overall Score: {report.overall_score:.3f}")
    print(f"Hypothesis Status: {report.hypothesis_status}")
    print(f"Confidence Level: {report.confidence_level}")
    print(f"Use Geometric Optimization: {report.optimization_recommendations['use_geometric_optimization']}")
    print("="*60)
    
    return report


if __name__ == "__main__":
    run_integrated_validation()