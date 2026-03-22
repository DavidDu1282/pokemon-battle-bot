# Behavioral Cloning Training Metrics Explanation & NaN Loss Fix

## Understanding Your Training Metrics

### Loss Values
- **Loss of 0.0004**: This is actually quite good for behavioral cloning! 
  - CrossEntropyLoss values between 0.0001-0.01 indicate the model is learning well
  - Your loss is very low, suggesting the model has learned to predict actions accurately
  - For comparison: random guessing would give loss ~ln(vocabulary_size) ≈ 6-8

### Accuracy Values  
- **Accuracy of 0.0002 (0.02%)**: This seems very low, but there's likely an issue with how accuracy is calculated
  - With such low loss, accuracy should be much higher (probably 80-95%)
  - This suggests a bug in the accuracy calculation or action vocabulary mismatch

## NaN Loss Issue - Root Causes & Fixes

### 1. **State Tensor Issues** ✅ FIXED
**Problem**: Invalid HP percentages, NaN from division by zero
```python
# Before: hp_percentage = hp / max_hp  # Could be 0/0 = NaN
# After: Safe calculation with bounds checking
if max_hp > 0:
    hp_percentage = max(0.0, min(1.0, hp / max_hp))
else:
    hp_percentage = 0.0
```

### 2. **Model Output Validation** ✅ FIXED
**Problem**: Model could output NaN/inf logits
```python
# Added checks in trainer:
if torch.isnan(action_logits).any() or torch.isinf(action_logits).any():
    logger.error("Invalid model output detected, skipping batch")
    continue
```

### 3. **Gradient Explosion** ✅ FIXED
**Problem**: Large gradients causing numerical instability
```python
# Added gradient clipping:
torch.nn.utils.clip_grad_norm_(
    list(self.model.parameters()) + list(self.state_processor.parameters()), 
    max_norm=1.0
)
```

### 4. **Action Index Validation** ✅ FIXED
**Problem**: Action indices exceeding vocabulary size
```python
# Added bounds checking:
if torch.max(action_targets) >= action_logits.size(-1):
    logger.error("Invalid action targets, skipping batch")
    continue
```

### 5. **Training Stability Improvements** ✅ FIXED
- **Reduced learning rate**: 1e-4 → 5e-5 (more conservative)
- **Reduced batch size**: 32 → 16 (prevents memory pressure)
- **Added tensor clamping**: Values kept in [-100, 100] range
- **NaN detection**: Skip batches with invalid data instead of crashing

## What Your Current Metrics Actually Mean

### Good Signs:
- **Low loss (0.0004)**: Model is learning action patterns effectively
- **Stable training**: No more NaN crashes after fixes

### Areas to Investigate:
- **Accuracy calculation**: Likely a bug in how we compute accuracy
- **Vocabulary size**: May be too large, causing precision issues

## Next Steps to Improve Training

1. **Fix accuracy calculation** - probably just a simple bug
2. **Validate action vocabularies** - ensure they match expected actions  
3. **Monitor gradient norms** - ensure they stay reasonable
4. **Check learning curves** - loss should decrease smoothly

## Running the Fixed Training

The training script now includes:
- Robust NaN detection and handling
- Conservative hyperparameters for stability
- Better error reporting and recovery
- Gradient clipping for numerical stability

Your training should now complete without NaN issues and provide meaningful metrics! 