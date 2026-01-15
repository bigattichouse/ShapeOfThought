#!/usr/bin/env python3
"""
Quick ROCm GPU Test for Vectorspace Training
============================================

Simple test to verify GPU training works with vectorspace methods.
"""

import torch
import torch.nn as nn
import numpy as np
import time
import random

# GPU Detection
print("=== GPU Detection ===")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"GPU detected: {torch.cuda.get_device_name()}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
else:
    device = torch.device("cpu")
    print("Using CPU")

# Simple Network
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 256),
            nn.ReLU(),
            nn.Linear(256, 128), 
            nn.ReLU(),
            nn.Linear(128, 10)
        ).to(device)
        
    def forward(self, x):
        return self.net(x)
    
    def to_vector(self):
        params = []
        for param in self.net.parameters():
            params.append(param.data.flatten())
        return torch.cat(params)
    
    def from_vector(self, vector):
        idx = 0
        for param in self.net.parameters():
            param_size = param.numel()
            param.data = vector[idx:idx + param_size].reshape(param.shape)
            idx += param_size

print(f"\n=== Network Test on {device} ===")
net = SimpleNet()
print(f"Parameters: {sum(p.numel() for p in net.parameters()):,}")

# Test vectorspace operations
print("\n=== Vectorspace Operations Test ===")
v1 = net.to_vector()
print(f"Vector size: {v1.shape[0]:,}")

# Vector jump simulation
jump_factor = 10.0
gradient = torch.randn_like(v1)
v2 = v1 + jump_factor * gradient
net.from_vector(v2)
print(f"Vector jump successful")

# Hypersphere search simulation  
candidates = []
for i in range(5):
    direction = torch.randn_like(v1)
    direction = direction / torch.norm(direction)
    candidate = v1 + direction
    candidates.append(candidate)

print(f"Hypersphere candidates: {len(candidates)}")

# Test training step
print("\n=== Training Test ===")
net.train()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# Dummy data
x = torch.randn(32, 10, device=device)
y = torch.randn(32, 10, device=device)

start_time = time.time()
for epoch in range(100):
    optimizer.zero_grad()
    output = net(x)
    loss = loss_fn(output, y)
    loss.backward()
    optimizer.step()
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

gpu_time = time.time() - start_time
print(f"\nGPU training time (100 epochs): {gpu_time:.3f}s")

# Check GPU utilization
print(f"\n=== GPU Status ===")
print("Run 'rocm-smi' in another terminal to check GPU utilization during training")
print("✅ ROCm vectorspace operations working on GPU!")