# ShapeOfMind: Geometric Neural Network Optimization

An experimental approach to neural network training that treats networks as points in parameter space and applies geometric operations for optimization.

Experiment details at https://bigattichouse.medium.com/shape-of-thought-part-2-llm-coding-assistance-speeding-up-scientific-exploration-94fddd9ce633

## Overview

This project implements and evaluates geometric optimization methods for neural networks. The approach treats the complete parameter vector as a point in high-dimensional space and applies geometric transformations:

- **Vector Space Jumps**: Extrapolation along gradient directions
- **Hypersphere Search**: Multi-directional candidate sampling around current position  
- **Integrated Training**: Sequential application of standard backpropagation followed by geometric methods

## Usage

### GPU Training
```bash
pip install -r requirements_rocm.txt
python working_rocm_training.py
```

### CPU Training  
```bash
pip install -r requirements.txt
python integrated_training.py
```

## Results

Preliminary results on word-sorting task:

| Method | Accuracy | Loss | 
|--------|----------|------|
| Standard Backprop | 64.5% | 0.132 |
| Geometric Integrated | 73.5% | 0.120 |

*2.8M parameter network, word-sorting task, AMD GPU*

## Output

The training scripts generate:

1. SVG visualization files comparing optimization methods
2. Word sorting examples (e.g., BRIEF,APPLE → APPLE,BRIEF)
3. JSON files with detailed performance metrics
4. Training progress statistics

## Project Structure

```
shapeOfMind/
├── Core Scripts
│   ├── working_rocm_training.py      # GPU training implementation
│   ├── integrated_training.py        # CPU training implementation
│   └── enhanced_network.py           # Network architectures
│
├── Documentation  
│   ├── docs/VECTORSPACE_OPTIMIZATION_TECHNIQUE.md
│   ├── docs/IMPLEMENTATION_SUMMARY.md
│   ├── docs/VECTORSPACE_OPTIMIZATION_WHITEPAPER.md
│   └── docs/theoretical_analysis.md
│
├── Results
│   ├── *.svg files                   # Training comparison charts
│   └── *.json files                  # Performance data
│
└── Archive
    └── archive/                      # Experimental validation tools
```

## Implementation

The integrated training algorithm applies three sequential steps per epoch:

```python
def integrated_training_epoch(network, mini_batch):
    # Step 1: Standard backpropagation
    θ_before = network.get_parameters()
    network.train_step(mini_batch)
    θ_after = network.get_parameters()
    gradient_direction = θ_after - θ_before
    
    # Step 2: Vector space jump
    candidates = generate_jump_candidates(θ_after, gradient_direction)
    best_jump = evaluate_candidates(candidates, mini_batch)
    
    # Step 3: Hypersphere search
    candidates = generate_sphere_candidates(best_jump, gradient_direction)
    best_final = evaluate_candidates(candidates, mini_batch)
    
    return best_final
```

### Mathematical Framework
```python
# Neural network as vector in R^n
θ = [w₁, w₂, ..., wₙ, b₁, b₂, ..., bₘ]

# Geometric operations
θ_jump = θ_current + λ × gradient_direction     # Vector jump
θ_sphere = θ_current + r × unit_vector          # Hypersphere search
```

### Approach
- Vector space jumps extrapolate along gradient directions with adaptive step sizes
- Hypersphere search samples multiple directions around current parameter position
- Jump factors and search radii adapt based on acceptance/rejection of candidates
- Each step attempts to improve upon the previous step's result

## Experimental Validation

The project includes theoretical validation tools that test:
- Loss landscape smoothness in parameter neighborhoods
- Gradient extrapolation effectiveness 
- Connectivity between parameter configurations
- Local convexity properties

Results from validation framework are included in the archive directory.

### Performance Characteristics
- Memory overhead: ~15-30% additional for candidate evaluation
- Compute overhead: ~10-20% per epoch
- Tested on networks ranging from 1K to 2.8M parameters

## Documentation

- [Core Technique](docs/VECTORSPACE_OPTIMIZATION_TECHNIQUE.md): Algorithm details and mathematical foundation
- [Implementation Summary](docs/IMPLEMENTATION_SUMMARY.md): Technical implementation overview
- [Theoretical Analysis](docs/theoretical_analysis.md): Mathematical framework and validation methodology
- [Future Directions](docs/VECTORSPACE_OPTIMIZATION_NEXT_STEPS.md): Research extensions and open questions

## Limitations

- Current validation limited to word-sorting task
- Performance improvements may be task and architecture dependent
- Computational overhead requires evaluation for practical applications
- Theoretical convergence guarantees not yet established

## Applications

Current testing focuses on character-level sequence tasks. Potential extensions include:
- Neural architecture search
- Transfer learning scenarios
- Other optimization landscapes where standard gradient descent struggles
