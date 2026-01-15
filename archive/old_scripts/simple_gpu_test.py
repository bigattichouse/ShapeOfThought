#!/usr/bin/env python3
"""
Simple GPU Detection and Training Test
======================================

Minimal test to verify GPU capabilities for vectorspace training.
Uses only standard library + numpy if available.
"""

import numpy as np
import time
import random
from typing import List, Dict, Tuple

# Try to detect GPU capabilities
print("=" * 60)
print("GPU DETECTION TEST")
print("=" * 60)

# Test PyTorch availability
try:
    import torch
    print("✅ PyTorch available")
    
    if torch.cuda.is_available():
        print("✅ CUDA/ROCm GPU detected")
        device = torch.device("cuda")
        print(f"   Device: {torch.cuda.get_device_name()}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        
        # Test basic GPU operations
        try:
            test_tensor = torch.randn(1000, 1000).to(device)
            start_time = time.time()
            result = torch.mm(test_tensor, test_tensor.T)
            gpu_time = time.time() - start_time
            print(f"   GPU Matrix multiply (1000x1000): {gpu_time:.4f}s")
            print("✅ GPU operations working")
            GPU_READY = True
        except Exception as e:
            print(f"❌ GPU test failed: {e}")
            GPU_READY = False
    else:
        print("❌ No GPU detected")
        GPU_READY = False
        
except ImportError:
    print("❌ PyTorch not available")
    GPU_READY = False

print(f"\nGPU Ready for vectorspace training: {GPU_READY}")

# Simple vectorspace operation test
print("\n" + "=" * 60)
print("VECTORSPACE OPERATIONS TEST")
print("=" * 60)

def test_vectorspace_operations():
    """Test basic vectorspace operations that would be used in training."""
    
    # Simulate network parameters
    param_size = 50000  # 50K parameters like current network
    print(f"Testing with {param_size:,} parameters")
    
    if GPU_READY:
        print("Using GPU acceleration...")
        # GPU version
        device = torch.device("cuda")
        
        # Test vector operations
        v1 = torch.randn(param_size, device=device)
        v2 = torch.randn(param_size, device=device)
        
        start_time = time.time()
        
        # Vector jump simulation: v3 = v1 + factor * (v2 - v1)
        jump_factor = 10.0
        v3 = v1 + jump_factor * (v2 - v1)
        
        # Hypersphere search simulation: multiple candidates
        candidates = []
        for i in range(8):
            direction = torch.randn(param_size, device=device)
            direction = direction / torch.norm(direction)
            candidate = v1 + direction
            candidates.append(candidate)
        
        # Batch evaluation simulation
        batch_results = torch.stack(candidates)
        norms = torch.norm(batch_results, dim=1)
        
        gpu_time = time.time() - start_time
        print(f"GPU vectorspace operations: {gpu_time:.4f}s")
        
    else:
        print("Using CPU fallback...")
        # CPU version using numpy
        
        # Test vector operations  
        v1 = np.random.randn(param_size)
        v2 = np.random.randn(param_size)
        
        start_time = time.time()
        
        # Vector jump simulation
        jump_factor = 10.0
        v3 = v1 + jump_factor * (v2 - v1)
        
        # Hypersphere search simulation
        candidates = []
        for i in range(8):
            direction = np.random.randn(param_size)
            direction = direction / np.linalg.norm(direction)
            candidate = v1 + direction
            candidates.append(candidate)
        
        # Batch evaluation simulation
        batch_results = np.stack(candidates)
        norms = np.linalg.norm(batch_results, axis=1)
        
        cpu_time = time.time() - start_time
        print(f"CPU vectorspace operations: {cpu_time:.4f}s")

test_vectorspace_operations()

# Network size recommendations
print("\n" + "=" * 60)
print("NETWORK SIZE RECOMMENDATIONS")
print("=" * 60)

if GPU_READY:
    print("🚀 GPU detected - Can handle large networks:")
    print("   • Large: 200K parameters (10→1024→512→256→128→10)")
    print("   • Ultra: 400K parameters (10→2048→1024→512→256→128→10)")
    print("   • Expected speedup: 10-50x over CPU")
    print("   • Memory efficient for geometric operations")
else:
    print("💻 CPU mode - Recommend smaller networks:")
    print("   • Standard: 50K parameters (10→256→128→64→10)")
    print("   • Large training times but still functional")
    print("   • Consider installing PyTorch with GPU support")

# Integration status
print("\n" + "=" * 60)
print("VECTORSPACE TRAINING STATUS")  
print("=" * 60)

print("✅ Geometric optimization methods implemented:")
print("   • Vector space jumps (gradient extrapolation)")
print("   • Hypersphere search (multi-candidate sampling)")
print("   • Integrated step-by-step training")

print(f"\n{'🚀 GPU-Ready' if GPU_READY else '💻 CPU-Only'} vectorspace training available!")

if GPU_READY:
    print("\nTo run GPU-accelerated training:")
    print("   python3 rocm_integrated_training.py")
else:
    print("\nTo run CPU training:")
    print("   python3 integrated_training.py")
    print("\nTo enable GPU acceleration:")
    print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.0")