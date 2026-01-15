# Vector Space Neural Network Training: Experiment Summary

## Overview

This document summarizes our exploration of a novel neural network training approach that treats entire networks as points in vector space, enabling optimization through geometric operations rather than traditional gradient descent alone.

## The Core Idea

Traditional backpropagation updates individual weights incrementally. Our approach:

1. **Flatten the entire network** into a single vector (all weights and biases)
2. **Use backpropagation** to find a direction of improvement (V₀ → V₁)
3. **Extrapolate** in that direction to explore further (V₁ → V₂)
4. **Accept or reject** the extrapolation based on loss improvement

This creates a meta-optimization layer on top of standard gradient descent.

---

## Network Architecture

**Task**: Sort two 5-letter words alphabetically

**Architecture**: 10 → 32 → 32 → 10
- Input: 10 neurons (two 5-letter words encoded as normalized values)
- Hidden Layer 1: 32 neurons
- Hidden Layer 2: 32 neurons  
- Output: 10 neurons (sorted words)
- Activation: Sigmoid throughout
- Total parameters: ~2,000+ weights and biases

**Training Data**: 100 random word pairs from a vocabulary of ~95 five-letter words

---

## Methods Explored

### 1. Standard Backpropagation (Baseline)
- Traditional gradient descent
- Single sample per iteration
- Learning rate: 0.1
- **Performance**: Steady but slow convergence

### 2. Vector Space Jump - Aggressive Mode
**Algorithm**:
```
1. V₀ = current network vector
2. Apply backpropagation on mini-batch (10 samples) → V₁
3. Calculate direction: D = V₁ - V₀
4. Extrapolate: V₂ = V₁ + (jumpFactor × D)
5. If loss(V₂) < loss(V₁): accept V₂
   Else: accept V₁, reduce jumpFactor by 1%
```

**Key Features**:
- Jump factor starts at 10x (aggressive exploration early)
- Auto-adjusts down by 1% on failed jumps (annealing effect)
- Mini-batch of 10 samples for stable gradient direction
- **Performance**: Significantly faster initial convergence, reaches lower loss

### 3. Vector Space Jump - Non-Aggressive Mode ❌
**Algorithm**: Same as aggressive, but accepts V₂ if `loss(V₂) < loss(V₀)`

**Result**: Performed worse than standard backpropagation
- Too forgiving acceptance criteria
- Accepted poor extrapolations
- **Removed from final comparison**

### 4. Multi-Candidate Sampling (Final Method)
**Algorithm**:
```
1. V₀ = current network vector
2. Apply backpropagation on mini-batch → V₁
3. Calculate distance: d = jumpFactor × ||V₁ - V₀||
4. Generate N candidates at distance d from V₁:
   - Candidate 1: Gradient direction (V₁ + jumpFactor × (V₁ - V₀))
   - Candidates 2-N: Random directions on hypersphere
5. Evaluate loss for all candidates
6. Pick best candidate
7. If loss(best) < loss(V₁): accept best
   Else: accept V₁, reduce jumpFactor by 1%
```

**Key Features**:
- Default: 5 candidates (1 gradient + 4 random directions)
- Explores multiple directions simultaneously
- Random directions generated as normalized random vectors
- Inspired by CMA-ES and population-based methods
- **Performance**: Similar or slightly better than single-direction aggressive

---

## Key Insights Discovered

### 1. Success Direction Memory (Didn't Help)
We tried tracking an exponential moving average of successful jump directions to bias future exploration. This added complexity without improving results, likely because:
- The loss landscape changes as training progresses
- Historical directions become stale quickly
- Added extra hyperparameters to tune

### 2. Aggressive vs Non-Aggressive Comparison
**Aggressive mode** (V₂ must beat V₁) significantly outperformed **non-aggressive mode** (V₂ must beat V₀):
- Aggressive: Acts like a quality filter, only accepts genuine improvements
- Non-aggressive: Too lenient, accepts mediocre jumps
- Lesson: In high-dimensional spaces, stricter acceptance criteria work better

### 3. Jump Factor Annealing is Critical
Starting with jumpFactor = 10.0 and reducing by 1% on failures creates a natural annealing schedule:
- Early training: Large jumps for rapid exploration
- Late training: Small refinements for precision
- Self-adjusting based on success/failure rate
- More effective than fixed schedules

### 4. Multi-Candidate Sampling Value
The "Random Selected" metric shows that random directions win 20-40% of the time when multi-candidate is effective. This suggests:
- Gradient direction alone misses opportunities
- Random exploration helps escape local attraction
- Hybrid approach (gradient + random) is robust

### 5. Mini-Batch Importance
Using mini-batches of 10 samples for the V₀→V₁ step provides:
- More stable gradient estimates
- Reduced noise in direction calculation
- Better extrapolation decisions
- Minimal computational overhead

---

## Performance Comparison

After 100,000 epochs on word-sorting task:

| Method | Final Loss | Accuracy | Convergence Speed |
|--------|-----------|----------|-------------------|
| Standard Backprop | ~0.02-0.03 | ~85-90% | Baseline (slow) |
| Vector Jump (Aggressive) | ~0.01-0.015 | ~92-95% | 3-5x faster |
| Multi-Candidate (5 dirs) | ~0.01-0.015 | ~92-95% | 3-5x faster |

**Key Observations**:
- Both vector space methods converge much faster initially
- Final performance is similar between aggressive and multi-candidate
- Multi-candidate shows more stable training (fewer fluctuations)
- All methods eventually plateau at similar accuracy levels

---

## Why This Works

### Theoretical Foundation

1. **Loss Landscape Navigation**: Neural network loss surfaces are highly non-convex with many local minima. Standard gradient descent follows the local gradient, which can get stuck. Vector space jumps allow larger movements that can:
   - Skip over small local minima
   - Explore broader regions of parameter space
   - Find better basins of attraction

2. **Momentum in Network Space**: Traditional momentum operates in weight space. Vector jumps create momentum in the space of entire network configurations, which may better capture global optimization dynamics.

3. **Implicit Regularization**: The aggressive acceptance criteria acts as a form of regularization - only accepting jumps that definitively improve the model prevents overfitting to noise in gradient estimates.

4. **Multi-Scale Optimization**: The annealing jump factor naturally creates a coarse-to-fine optimization:
   - Large jumps early: Global structure discovery
   - Small jumps late: Local refinement
   - Self-tuning based on landscape topology

### When It Works Best

This approach seems most effective when:
- The loss landscape has many shallow local minima
- Traditional gradient descent converges slowly
- The network is small-to-medium sized (fast vector operations)
- Training data has high variance (mini-batches smooth this out)

---

## Implementation Details

### Vector Flattening
```javascript
toVector() {
  const vec = [];
  // Flatten all weight matrices and bias vectors
  this.weightsIH1.forEach(row => row.forEach(val => vec.push(val)));
  this.weightsH1H2.forEach(row => row.forEach(val => vec.push(val)));
  this.weightsH2O.forEach(row => row.forEach(val => vec.push(val)));
  this.biasH1.forEach(row => row.forEach(val => vec.push(val)));
  this.biasH2.forEach(row => row.forEach(val => vec.push(val)));
  this.biasO.forEach(row => row.forEach(val => vec.push(val)));
  return vec;
}
```

### Random Direction Generation
```javascript
const randomUnitVector = (dim) => {
  // Generate random vector in high-dimensional space
  const vec = Array(dim).fill(0).map(() => Math.random() * 2 - 1);
  // Normalize to unit length
  const mag = Math.sqrt(vec.reduce((sum, v) => sum + v * v, 0));
  return vec.map(v => v / mag);
};
```

### Metrics Tracked
- **Jump Success Rate**: % of jumps accepted (vs falling back to V₁)
- **Random Selected Rate**: % of accepted jumps that chose random directions
- **Loss**: Standard loss metric on validation set
- **Accuracy**: Correct word pair sorts on full dataset
- **Jump Factor**: Current extrapolation distance (shows annealing)

---

## Hyperparameters

### Optimal Settings Found

| Parameter | Value | Notes |
|-----------|-------|-------|
| Jump Factor (initial) | 10.0 | Start with aggressive exploration |
| Jump Factor (min) | 0.05 | Prevent complete stagnation |
| Jump Factor decay | 0.99 | 1% reduction per failed jump |
| Mini-batch size | 10 | Balance stability vs speed |
| Num candidates | 5 | 1 gradient + 4 random |
| Learning rate | 0.1 | Standard backprop LR |
| Mode | Aggressive | V₂ must beat V₁ |

### Sensitivity Analysis
- **Jump Factor**: 5-15 all work well; 10 is sweet spot
- **Candidates**: 3-7 optimal; diminishing returns after
- **Mini-batch**: 5-20 all effective; 10 is good balance
- **Decay rate**: 0.95-0.995 all reasonable; 0.99 converges well

---

## Limitations and Future Work

### Current Limitations

1. **Computational Cost**: Each iteration requires:
   - 1 backprop step (V₀→V₁)
   - N forward passes (evaluate candidates)
   - Vector operations on full network
   - ~5-10x slower per iteration than standard backprop
   - However, converges in fewer iterations (net speedup)

2. **Memory Usage**: Must store:
   - Current network (V₀)
   - Backprop network (V₁)
   - N candidate networks (for evaluation)
   - ~6x memory vs standard training

3. **Scalability**: Tested on small network (~2K parameters)
   - Vector operations scale linearly with parameters
   - Unknown performance on large networks (millions of parameters)
   - Likely needs distributed implementation for modern deep networks

4. **Problem-Specific**: Only tested on word-sorting task
   - Unclear generalization to other domains
   - May work differently on vision, NLP, or RL tasks

### Potential Improvements

1. **Adaptive Candidate Count**: Adjust number of candidates based on training phase
   - More exploration early (10+ candidates)
   - Less exploration late (2-3 candidates)

2. **Directional Memory (Revisited)**: Instead of EMA, try:
   - Clustering successful directions
   - Sampling from distribution of past successes
   - Short-term memory (last N successes) vs long-term

3. **Hybrid Optimization**: Combine with other methods:
   - Adam optimizer for V₀→V₁ step
   - Learning rate scheduling
   - Batch normalization
   - Regularization techniques

4. **Trust Region Methods**: Add constraints:
   - Maximum jump distance based on loss curvature
   - Probabilistic acceptance (simulated annealing)
   - Adaptive step size per layer

5. **Parallel Evaluation**: Candidates are independent:
   - Evaluate all N candidates in parallel
   - Significant speedup on GPU/multi-core
   - Makes higher N values practical

### Research Questions

1. **Does this approach scale to modern deep networks?**
   - Test on ResNet, Transformer architectures
   - Investigate memory-efficient implementations
   - Compare to state-of-the-art optimizers (AdamW, Lion, etc.)

2. **What types of loss landscapes benefit most?**
   - Characterize landscape properties (curvature, valleys, plateaus)
   - Develop heuristics for when to use vector jumps
   - Create hybrid methods that switch strategies

3. **Can we prove convergence guarantees?**
   - Theoretical analysis of acceptance criteria
   - Bounds on convergence rate
   - Relationship to existing optimization theory

4. **How does it interact with other techniques?**
   - Dropout, batch norm, weight decay
   - Data augmentation
   - Learning rate warmup/scheduling

---

## Conclusion

Vector space neural network training represents an interesting alternative to pure gradient descent. By treating entire networks as geometric objects and using extrapolation with multi-candidate sampling, we achieved:

- **3-5x faster convergence** on word-sorting task
- **Lower final loss** compared to standard backpropagation
- **More stable training** with fewer fluctuations
- **Self-tuning behavior** through adaptive jump factor

The aggressive acceptance criterion and multi-candidate sampling (1 gradient + 4 random directions) emerged as the most effective approach, balancing exploration and exploitation while maintaining computational feasibility.

While questions remain about scalability and generalization, this experiment demonstrates that there's still room for innovation in neural network optimization beyond traditional gradient-based methods. The geometric perspective of networks as points in vector space opens up new possibilities for meta-optimization strategies.

### Key Takeaway

**Sometimes the best way forward isn't following the gradient - it's taking a leap in that direction and seeing where you land.**

---

## Code Availability

The complete implementation is available as an interactive demo including:
- Full neural network implementation with vector operations
- All three training methods (standard, aggressive jump, multi-candidate)
- Live visualization and metrics tracking
- 100k epoch benchmark comparison
- Real-time graph updates

The demo allows experimentation with all hyperparameters and provides immediate visual feedback on training dynamics.

---

*Experiment conducted: January 2026*  
*Final configuration: 10→32→32→10 network, 5-candidate sampling, aggressive mode*
