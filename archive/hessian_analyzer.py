#!/usr/bin/env python3
"""
Hessian Analysis and Curvature Measurement Tools
===============================================

Implementation of second-order analysis tools for neural network optimization.
Computes Hessian eigenvalues, condition numbers, and curvature-based metrics
to validate geometric optimization hypotheses.

Key capabilities:
- Approximate Hessian computation using finite differences
- Eigenvalue spectrum analysis
- Local curvature characterization
- Convexity/concavity detection
- Trust region radius estimation
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
import time
from enhanced_network import EnhancedNeuralNetwork, NetworkConfig
from vectorspace_trainer import WordSortingDataset


@dataclass
class HessianMetrics:
    """Container for Hessian analysis results."""
    eigenvalues: np.ndarray
    condition_number: float
    trace: float
    determinant: float
    rank: int
    positive_eigenvalues: int
    negative_eigenvalues: int
    zero_eigenvalues: int
    convexity_ratio: float  # fraction of positive eigenvalues


@dataclass
class CurvatureAnalysis:
    """Results from local curvature analysis."""
    principal_curvatures: np.ndarray
    mean_curvature: float
    gaussian_curvature: float
    max_curvature: float
    min_curvature: float
    curvature_directions: np.ndarray  # eigenvectors
    trust_region_radius: float


class HessianAnalyzer:
    """
    Advanced tools for analyzing loss landscape curvature through Hessian computation.
    
    Uses finite difference approximations for computational efficiency,
    with optional exact computation for small networks.
    """
    
    def __init__(self, network: EnhancedNeuralNetwork, epsilon: float = 1e-5):
        self.network = network
        self.epsilon = epsilon
        self.parameter_dim = len(network.to_vector())
    
    def approximate_hessian_finite_diff(self, loss_func: Callable[[np.ndarray], float],
                                      point: np.ndarray,
                                      max_dim: int = 100) -> np.ndarray:
        """
        Approximate Hessian using finite differences.
        
        For computational efficiency, only compute for reduced dimensionality
        if network is very large.
        """
        n = len(point)
        
        if n > max_dim:
            # Use random subspace approximation for large networks
            print(f"Large network ({n} params), using {max_dim}D subspace approximation")
            return self._subspace_hessian_approximation(loss_func, point, max_dim)
        
        # Full Hessian computation
        hessian = np.zeros((n, n))
        
        # Central difference formula: f''(x) ≈ [f(x+h) - 2f(x) + f(x-h)] / h²
        f_center = loss_func(point)
        
        print(f"Computing {n}×{n} Hessian matrix...")
        for i in range(n):
            if i % 10 == 0:
                print(f"  Row {i}/{n}")
            
            # Diagonal elements (second derivatives)
            point_plus = point.copy()
            point_minus = point.copy()
            point_plus[i] += self.epsilon
            point_minus[i] -= self.epsilon
            
            f_plus = loss_func(point_plus)
            f_minus = loss_func(point_minus)
            
            hessian[i, i] = (f_plus - 2 * f_center + f_minus) / (self.epsilon ** 2)
            
            # Off-diagonal elements (mixed derivatives)
            for j in range(i + 1, n):
                point_pp = point.copy()
                point_pm = point.copy()
                point_mp = point.copy()
                point_mm = point.copy()
                
                point_pp[i] += self.epsilon
                point_pp[j] += self.epsilon
                
                point_pm[i] += self.epsilon
                point_pm[j] -= self.epsilon
                
                point_mp[i] -= self.epsilon
                point_mp[j] += self.epsilon
                
                point_mm[i] -= self.epsilon
                point_mm[j] -= self.epsilon
                
                f_pp = loss_func(point_pp)
                f_pm = loss_func(point_pm)
                f_mp = loss_func(point_mp)
                f_mm = loss_func(point_mm)
                
                mixed_derivative = (f_pp - f_pm - f_mp + f_mm) / (4 * self.epsilon ** 2)
                hessian[i, j] = mixed_derivative
                hessian[j, i] = mixed_derivative  # Symmetry
        
        return hessian
    
    def _subspace_hessian_approximation(self, loss_func: Callable[[np.ndarray], float],
                                      point: np.ndarray, 
                                      subspace_dim: int) -> np.ndarray:
        """
        Approximate Hessian in a random subspace for computational efficiency.
        """
        n = len(point)
        
        # Generate random orthogonal basis for subspace
        random_matrix = np.random.randn(n, subspace_dim)
        Q, _ = np.linalg.qr(random_matrix)  # Orthogonal matrix
        
        # Project loss function to subspace
        def subspace_loss(subspace_coords):
            full_coords = point + Q @ subspace_coords
            return loss_func(full_coords)
        
        # Compute Hessian in subspace
        subspace_hessian = np.zeros((subspace_dim, subspace_dim))
        f_center = subspace_loss(np.zeros(subspace_dim))
        
        for i in range(subspace_dim):
            # Diagonal elements
            coords_plus = np.zeros(subspace_dim)
            coords_minus = np.zeros(subspace_dim)
            coords_plus[i] = self.epsilon
            coords_minus[i] = -self.epsilon
            
            f_plus = subspace_loss(coords_plus)
            f_minus = subspace_loss(coords_minus)
            
            subspace_hessian[i, i] = (f_plus - 2 * f_center + f_minus) / (self.epsilon ** 2)
            
            # Off-diagonal elements
            for j in range(i + 1, subspace_dim):
                coords_pp = np.zeros(subspace_dim)
                coords_pm = np.zeros(subspace_dim)
                coords_mp = np.zeros(subspace_dim)
                coords_mm = np.zeros(subspace_dim)
                
                coords_pp[i] = self.epsilon
                coords_pp[j] = self.epsilon
                coords_pm[i] = self.epsilon
                coords_pm[j] = -self.epsilon
                coords_mp[i] = -self.epsilon
                coords_mp[j] = self.epsilon
                coords_mm[i] = -self.epsilon
                coords_mm[j] = -self.epsilon
                
                f_pp = subspace_loss(coords_pp)
                f_pm = subspace_loss(coords_pm)
                f_mp = subspace_loss(coords_mp)
                f_mm = subspace_loss(coords_mm)
                
                mixed_derivative = (f_pp - f_pm - f_mp + f_mm) / (4 * self.epsilon ** 2)
                subspace_hessian[i, j] = mixed_derivative
                subspace_hessian[j, i] = mixed_derivative
        
        return subspace_hessian
    
    def analyze_hessian_spectrum(self, hessian: np.ndarray) -> HessianMetrics:
        """
        Analyze eigenvalue spectrum of Hessian matrix.
        """
        # Compute eigenvalues
        eigenvalues = np.linalg.eigvals(hessian)
        eigenvalues = np.real(eigenvalues)  # Should be real for symmetric matrix
        eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order
        
        # Basic properties
        condition_number = np.max(eigenvalues) / np.max(np.abs(eigenvalues)) if np.max(np.abs(eigenvalues)) > 1e-10 else float('inf')
        trace = np.trace(hessian)
        determinant = np.linalg.det(hessian)
        
        # Rank estimation
        tolerance = 1e-8 * np.max(np.abs(eigenvalues))
        rank = np.sum(np.abs(eigenvalues) > tolerance)
        
        # Eigenvalue classification
        positive_eigenvalues = np.sum(eigenvalues > tolerance)
        negative_eigenvalues = np.sum(eigenvalues < -tolerance)
        zero_eigenvalues = len(eigenvalues) - positive_eigenvalues - negative_eigenvalues
        
        convexity_ratio = positive_eigenvalues / len(eigenvalues)
        
        return HessianMetrics(
            eigenvalues=eigenvalues,
            condition_number=condition_number,
            trace=trace,
            determinant=determinant,
            rank=rank,
            positive_eigenvalues=positive_eigenvalues,
            negative_eigenvalues=negative_eigenvalues,
            zero_eigenvalues=zero_eigenvalues,
            convexity_ratio=convexity_ratio
        )
    
    def compute_principal_curvatures(self, hessian: np.ndarray) -> CurvatureAnalysis:
        """
        Compute principal curvatures and related geometric measures.
        """
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        eigenvalues = eigenvalues[::-1]  # Descending order
        eigenvectors = eigenvectors[:, ::-1]
        
        # Principal curvatures are the eigenvalues
        principal_curvatures = eigenvalues
        
        # Geometric measures
        mean_curvature = np.mean(eigenvalues)
        gaussian_curvature = np.prod(eigenvalues) if len(eigenvalues) <= 2 else np.prod(eigenvalues[:2])
        max_curvature = np.max(eigenvalues)
        min_curvature = np.min(eigenvalues)
        
        # Trust region radius estimation
        # Use inverse of largest eigenvalue magnitude as initial estimate
        max_abs_eigenvalue = np.max(np.abs(eigenvalues))
        trust_region_radius = 1.0 / max_abs_eigenvalue if max_abs_eigenvalue > 1e-10 else 1.0
        
        return CurvatureAnalysis(
            principal_curvatures=principal_curvatures,
            mean_curvature=mean_curvature,
            gaussian_curvature=gaussian_curvature,
            max_curvature=max_curvature,
            min_curvature=min_curvature,
            curvature_directions=eigenvectors,
            trust_region_radius=trust_region_radius
        )
    
    def analyze_loss_landscape_curvature(self, data: List[Dict],
                                       max_hessian_dim: int = 50) -> Dict[str, any]:
        """
        Comprehensive curvature analysis of loss landscape at current point.
        """
        print("Analyzing loss landscape curvature...")
        start_time = time.time()
        
        current_point = self.network.to_vector()
        
        def loss_function(params):
            temp_network = self.network.clone()
            temp_network.from_vector(params)
            return temp_network.calculate_loss(data)
        
        # Compute Hessian
        print("Computing Hessian approximation...")
        hessian = self.approximate_hessian_finite_diff(loss_function, current_point, max_hessian_dim)
        
        # Analyze spectrum
        print("Analyzing eigenvalue spectrum...")
        hessian_metrics = self.analyze_hessian_spectrum(hessian)
        
        # Compute curvatures
        print("Computing principal curvatures...")
        curvature_analysis = self.compute_principal_curvatures(hessian)
        
        computation_time = time.time() - start_time
        
        return {
            'hessian_matrix': hessian,
            'hessian_metrics': hessian_metrics,
            'curvature_analysis': curvature_analysis,
            'computation_time': computation_time,
            'hessian_dimension': hessian.shape[0]
        }
    
    def validate_geometric_assumptions(self, data: List[Dict]) -> Dict[str, float]:
        """
        Validate key geometric assumptions using curvature analysis.
        
        Returns scores (0-1) for different geometric properties.
        """
        analysis = self.analyze_loss_landscape_curvature(data)
        hessian_metrics = analysis['hessian_metrics']
        curvature = analysis['curvature_analysis']
        
        # Assumption 1: Local convexity
        # Score based on fraction of positive eigenvalues
        local_convexity_score = hessian_metrics.convexity_ratio
        
        # Assumption 2: Well-conditioned landscape
        # Score inversely related to condition number (capped at reasonable values)
        max_condition = 1000
        conditioning_score = max(0, 1 - hessian_metrics.condition_number / max_condition)
        
        # Assumption 3: Smoothness (moderate curvatures)
        # Score based on how moderate the curvatures are
        max_reasonable_curvature = 10.0
        curvature_magnitudes = np.abs(curvature.principal_curvatures)
        smoothness_score = np.mean(curvature_magnitudes < max_reasonable_curvature)
        
        # Assumption 4: Non-degeneracy (well-defined curvatures)
        # Score based on rank of Hessian relative to dimension
        nondegeneracy_score = hessian_metrics.rank / len(hessian_metrics.eigenvalues)
        
        # Overall geometric validity
        overall_score = np.mean([
            local_convexity_score,
            conditioning_score,
            smoothness_score,
            nondegeneracy_score
        ])
        
        return {
            'local_convexity': local_convexity_score,
            'conditioning': conditioning_score,
            'smoothness': smoothness_score,
            'nondegeneracy': nondegeneracy_score,
            'overall_geometric_validity': overall_score
        }
    
    def recommend_optimization_strategy(self, data: List[Dict]) -> Dict[str, any]:
        """
        Recommend optimization strategy based on curvature analysis.
        """
        validation_scores = self.validate_geometric_assumptions(data)
        analysis = self.analyze_loss_landscape_curvature(data)
        
        recommendations = {
            'use_geometric_optimization': validation_scores['overall_geometric_validity'] > 0.5,
            'recommended_methods': [],
            'trust_region_radius': analysis['curvature_analysis'].trust_region_radius,
            'conditioning_issues': validation_scores['conditioning'] < 0.3
        }
        
        # Method recommendations based on analysis
        if validation_scores['local_convexity'] > 0.7:
            recommendations['recommended_methods'].append('gradient_extrapolation')
        
        if validation_scores['smoothness'] > 0.6:
            recommendations['recommended_methods'].append('hypersphere_search')
        
        if validation_scores['conditioning'] > 0.5:
            recommendations['recommended_methods'].append('large_step_methods')
        else:
            recommendations['recommended_methods'].append('small_step_methods')
        
        if validation_scores['nondegeneracy'] > 0.8:
            recommendations['recommended_methods'].append('full_hessian_methods')
        
        return recommendations


def test_hessian_analyzer():
    """Test the Hessian analyzer implementation."""
    print("Testing Hessian Analyzer")
    print("=" * 40)
    
    # Create small test network
    config = NetworkConfig(
        layer_sizes=[10, 20, 10],
        activation='relu',
        learning_rate=0.01
    )
    
    network = EnhancedNeuralNetwork(config)
    
    # Generate test data
    data = WordSortingDataset.generate_training_data(20)
    
    # Create analyzer
    analyzer = HessianAnalyzer(network, epsilon=1e-4)
    
    print(f"Network parameters: {len(network.to_vector())}")
    
    # Test curvature analysis
    print("\nRunning curvature analysis...")
    analysis = analyzer.analyze_loss_landscape_curvature(data, max_hessian_dim=30)
    
    hessian_metrics = analysis['hessian_metrics']
    print(f"Hessian dimension: {analysis['hessian_dimension']}")
    print(f"Condition number: {hessian_metrics.condition_number:.2f}")
    print(f"Positive eigenvalues: {hessian_metrics.positive_eigenvalues}")
    print(f"Negative eigenvalues: {hessian_metrics.negative_eigenvalues}")
    print(f"Convexity ratio: {hessian_metrics.convexity_ratio:.3f}")
    
    curvature = analysis['curvature_analysis']
    print(f"Mean curvature: {curvature.mean_curvature:.4f}")
    print(f"Max curvature: {curvature.max_curvature:.4f}")
    print(f"Min curvature: {curvature.min_curvature:.4f}")
    print(f"Trust region radius: {curvature.trust_region_radius:.4f}")
    
    # Test geometric validation
    print("\nValidating geometric assumptions...")
    validation = analyzer.validate_geometric_assumptions(data)
    
    for assumption, score in validation.items():
        status = "✓" if score > 0.5 else "✗" 
        print(f"{assumption}: {score:.3f} {status}")
    
    # Test optimization recommendations
    print("\nOptimization recommendations...")
    recommendations = analyzer.recommend_optimization_strategy(data)
    
    print(f"Use geometric optimization: {recommendations['use_geometric_optimization']}")
    print(f"Recommended methods: {', '.join(recommendations['recommended_methods'])}")
    print(f"Trust region radius: {recommendations['trust_region_radius']:.4f}")
    
    print(f"\nAnalysis completed in {analysis['computation_time']:.2f} seconds")


if __name__ == "__main__":
    test_hessian_analyzer()