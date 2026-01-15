# Mathematical Formulas - SVG Format

## Vectorspace Optimization Formulas

### 1. Standard Backpropagation
![Standard Backpropagation](01_standard_backprop.svg)

**Context**: Method 1 - Traditional gradient descent update rule
**Variables**:
- θ = network parameters
- α = learning rate  
- ∇L(θ) = loss gradient with respect to parameters

### 2. Gradient Direction Capture
![Gradient Direction](02_gradient_direction.svg)

**Context**: Used in Methods 2 & 3 to capture gradient direction
**Variables**:
- Δθ = gradient direction vector
- θ_t = parameters at time t
- θ_{t-1} = parameters at previous time step

### 3. Vector Space Jump
![Vector Jump](03_vector_jump.svg)

**Context**: Method 2 - Gradient extrapolation technique
**Variables**:
- θ_candidate = candidate parameter position
- θ_current = current parameter position
- λ = jump factor (adaptive parameter)
- Δθ = captured gradient direction

### 4. Hypersphere Search
![Hypersphere Search](04_hypersphere_search.svg)

**Context**: Method 3 - Constrained search around current position
**Variables**:
- θ_sphere = hypersphere candidate position
- θ_current = current parameter position  
- r = sphere radius (adaptive parameter)
- û = unit vector (random or gradient direction)

## Usage in Whitepaper

These formulas correspond to the mathematical expressions found in:
- **Paragraph 2**: Formula 1 (Standard Backpropagation)
- **Paragraph 3**: Formulas 2 & 3 (Gradient Direction & Vector Jump)  
- **Paragraph 4**: Formula 4 (Hypersphere Search)
- **Paragraph 5**: References integrated use of all formulas

Each SVG can be embedded in documentation or presentations to illustrate the geometric optimization techniques.