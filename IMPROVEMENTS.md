# Improvement Roadmap: Football Table Anomaly Detection

This document outlines prioritized improvements to enhance model performance from current F1=11% to production-ready F1=50-70%.

---

## 📊 Current Performance Baseline

| Metric | Current Value | Target Value |
|--------|---------------|--------------|
| **Precision** | 19.1% | 50-70% |
| **Recall** | 7.7% | 60-80% |
| **F1 Score** | 11.0% | 55-75% |

---

## 🎯 Improvement Categories

### 1. Quick Wins (1-2 weeks, Low Effort)
### 2. Medium-Term (2-4 weeks, Medium Effort)
### 3. Long-Term (1-3 months, High Effort)

---

## 🚀 Phase 1: Quick Wins (Expected F1: 25-35%)

### 1.1 Use All 3 Axes Instead of Magnitude Only

**Current Limitation**: Only using magnitude loses directional information

**Improvement**:
```python
# Current: magnitude only (1 feature)
values = df['magnitude'].values  # Shape: (N,)

# Proposed: all 3 axes (3 features)
values = df[['x', 'y', 'z']].values  # Shape: (N, 3)
```

**Expected Gain**: +10-15% F1 score
**Effort**: Low (modify `train_football_model.py` line 88-94)
**Rationale**: Different axes capture different movement patterns (rotation vs translation)

**Implementation Steps**:
1. Change `n_feat = 1` to `n_feat = 3`
2. Modify `make_windows()` to handle 3D input
3. Retrain model (same architecture)
4. Compare performance

---

### 1.2 Experiment with Window Sizes

**Current Setting**: `seq_len = 100` (fixed)

**Proposed Experiments**:
| Window Size | Pros | Cons |
|-------------|------|------|
| 50 | Faster inference, more windows | May miss long patterns |
| 150 | Better long-term context | Slower, fewer windows |
| 200 | Captures complex dynamics | Significantly slower |

**Expected Gain**: +5-8% F1 score (optimal window)
**Effort**: Low (single parameter change)
**Rationale**: Current window size may be too short/long for actual anomaly patterns

**Implementation**:
```bash
# Test multiple window sizes
for seq_len in 50 100 150 200; do
    python train_football_model.py --seq-len $seq_len --output models/seq${seq_len}
done
```

---

### 1.3 Adaptive Threshold Calibration

**Current Method**: 99th percentile (fixed)

**Proposed Methods**:

**Option A: MAD-based Threshold**
```python
# Median Absolute Deviation (more robust to outliers)
median = np.median(val_errors)
mad = np.median(np.abs(val_errors - median))
threshold = median + k * mad  # k = 2-3
```

**Option B: Percentile Range**
```python
# Try multiple percentiles, pick best F1 on validation set
percentiles = [95, 96, 97, 98, 99, 99.5]
for q in percentiles:
    threshold = np.percentile(val_errors, q)
    f1 = evaluate(threshold)  # Track performance
```

**Expected Gain**: +3-5% F1 score
**Effort**: Low (modify `detector.py`)
**Rationale**: Current threshold may be too conservative

---

### 1.4 Stride Optimization

**Current**: `stride = 10`

**Proposed**:
- **stride = 1**: Maximum overlap, slowest, best accuracy
- **stride = 5**: Good balance
- **stride = 20**: Fast, may miss short anomalies

**Expected Gain**: +2-4% F1 score
**Effort**: Minimal (parameter tuning)

---

## 🔧 Phase 2: Medium-Term Improvements (Expected F1: 40-50%)

### 2.1 Add Temporal Features

**Current**: Only raw sensor values

**Proposed Features**:
```python
# Derivatives (velocity, acceleration)
df['velocity_x'] = df['x'].diff()
df['velocity_y'] = df['y'].diff()
df['velocity_z'] = df['z'].diff()
df['acceleration_x'] = df['velocity_x'].diff()

# Frequency domain (FFT)
from scipy.fft import fft
fft_features = np.abs(fft(window_data, axis=0))[:10]  # First 10 freq components
```

**Expected Gain**: +8-12% F1 score
**Effort**: Medium (feature engineering + model retraining)
**Rationale**: Anomalies often have distinct frequency/acceleration signatures

---

### 2.2 Ensemble Methods

**Approach**: Train multiple models, combine predictions

**Ensemble Strategies**:
```python
# Strategy 1: Different window sizes
models = [
    train_model(seq_len=50),
    train_model(seq_len=100),
    train_model(seq_len=150)
]
predictions = np.mean([m.predict(data) for m in models], axis=0)

# Strategy 2: Different features
models = [
    train_model(features=['magnitude']),
    train_model(features=['x', 'y', 'z']),
    train_model(features=['x', 'y', 'z', 'velocity'])
]
```

**Expected Gain**: +5-10% F1 score
**Effort**: Medium (train multiple models, combine logic)
**Rationale**: Different models capture different anomaly types

---

### 2.3 Bidirectional LSTM

**Current**: Unidirectional LSTM

**Proposed**:
```python
# In model.py, change:
encoder_units = (128, 64)
bidirectional = False  # Current

# To:
encoder_units = (128, 64)
bidirectional = True  # Proposed
```

**Expected Gain**: +4-8% F1 score
**Effort**: Low (configuration change + retraining)
**Rationale**: Bidirectional captures past + future context

---

### 2.4 Attention Mechanism

**Add attention layer** to focus on important time steps

```python
from tensorflow.keras.layers import Attention, Dense

# After LSTM encoder
attention_output = Attention()([lstm_output, lstm_output])
latent = Dense(latent_dim)(attention_output)
```

**Expected Gain**: +6-10% F1 score
**Effort**: Medium (architecture modification)
**Rationale**: Not all time steps equally important

---

### 2.5 Larger Model Capacity

**Current**:
- Encoder: 64 → 32 units
- Latent: 32 dim

**Proposed**:
- Encoder: 128 → 64 units
- Latent: 64 dim

**Expected Gain**: +3-6% F1 score
**Effort**: Low (hyperparameter change)
**Trade-off**: 2x slower inference, 3x more memory

---

## 🏗️ Phase 3: Long-Term Improvements (Expected F1: 55-75%)

### 3.1 Fully Supervised Training

**Current**: Semi-supervised (train on normal only)

**Proposed**: Supervised (train on both normal + labeled anomalies)

**Approach**:
```python
# Use binary cross-entropy loss with labels
model.compile(loss='binary_crossentropy')

# Train on labeled data
X_train, y_train = get_labeled_data()  # Normal=0, Anomaly=1
model.fit(X_train, y_train)
```

**Expected Gain**: +10-15% F1 score
**Effort**: High (architecture change, loss function redesign)
**Challenge**: Requires balanced dataset (equal normal/anomaly samples)

---

### 3.2 Variational Autoencoder (VAE)

**Current**: Standard Autoencoder

**Proposed**: VAE with learned uncertainty

```python
# Add KL divergence loss
# Learn distribution over latent space
# Better anomaly scoring via log-likelihood
```

**Expected Gain**: +8-12% F1 score
**Effort**: High (major architecture change)
**Benefit**: Probabilistic anomaly scores

---

### 3.3 Transformer Architecture

**Alternative to LSTM**: Self-attention based

```python
from tensorflow.keras.layers import MultiHeadAttention

# Replace LSTM with Transformer blocks
# Better at capturing long-range dependencies
```

**Expected Gain**: +10-15% F1 score
**Effort**: Very High (complete rewrite)
**Trade-off**: More data required, slower training

---

### 3.4 GAN-based Anomaly Detection

**Approach**: GAN learns to generate normal patterns

```python
# Generator: Creates synthetic normal data
# Discriminator: Distinguishes real vs synthetic
# Anomalies: Data that discriminator can't classify
```

**Expected Gain**: +12-18% F1 score
**Effort**: Very High (GAN training is difficult)

---

### 3.5 Active Learning Pipeline

**Iterative improvement** with human feedback

**Process**:
1. Model predicts on unlabeled data
2. Human labels uncertain predictions
3. Retrain with new labels
4. Repeat

**Expected Gain**: +5-10% F1 score per iteration
**Effort**: High (requires annotation pipeline)

---

## 📈 Cumulative Performance Projections

### Phase 1 (Quick Wins - 2 weeks)

| Improvement | F1 Gain | Cumulative F1 |
|-------------|---------|---------------|
| Baseline | - | 11% |
| + 3-axis features | +12% | 23% |
| + Optimal window size | +6% | 29% |
| + MAD threshold | +4% | 33% |

**Total Phase 1: F1 = 33% (3x improvement)**

### Phase 2 (Medium-Term - 1 month)

| Improvement | F1 Gain | Cumulative F1 |
|-------------|---------|---------------|
| Phase 1 Result | - | 33% |
| + Temporal features | +10% | 43% |
| + Ensemble (3 models) | +7% | 50% |
| + Bidirectional LSTM | +5% | 55% |

**Total Phase 2: F1 = 55% (5x improvement from baseline)**

### Phase 3 (Long-Term - 3 months)

| Improvement | F1 Gain | Cumulative F1 |
|-------------|---------|---------------|
| Phase 2 Result | - | 55% |
| + Supervised training | +12% | 67% |
| + VAE architecture | +8% | 75% |

**Total Phase 3: F1 = 75% (7x improvement from baseline)**

---

## 🛠️ Implementation Priority Matrix

| Improvement | Expected Gain | Effort | Priority | Timeline |
|-------------|---------------|--------|----------|----------|
| **3-axis features** | +12% | Low | 🔥 P0 | Week 1 |
| **Optimal window size** | +6% | Low | 🔥 P0 | Week 1 |
| **MAD threshold** | +4% | Low | 🔥 P0 | Week 1 |
| **Temporal features** | +10% | Medium | ⚡ P1 | Week 2-3 |
| **Ensemble models** | +7% | Medium | ⚡ P1 | Week 3-4 |
| **Bidirectional LSTM** | +5% | Low | ⚡ P1 | Week 2 |
| **Attention mechanism** | +8% | Medium | ⚡ P2 | Month 2 |
| **Supervised training** | +12% | High | ⚡ P2 | Month 2-3 |
| **VAE architecture** | +8% | High | 💡 P3 | Month 3+ |
| **Transformer** | +12% | Very High | 💡 P3 | Month 3+ |

---

## 🎯 Recommended Execution Plan

### Week 1: Quick Wins Blitz
- [ ] Modify model to use 3-axis input (x,y,z)
- [ ] Grid search window sizes (50, 100, 150, 200)
- [ ] Implement MAD-based threshold
- [ ] **Target**: F1 = 30-35%

### Week 2-3: Feature Engineering
- [ ] Add velocity and acceleration features
- [ ] Implement FFT frequency features
- [ ] Try bidirectional LSTM
- [ ] **Target**: F1 = 40-45%

### Week 4-6: Ensemble & Architecture
- [ ] Train ensemble of 3-5 models
- [ ] Add attention mechanism
- [ ] Larger model capacity experiments
- [ ] **Target**: F1 = 50-55%

### Month 2-3: Advanced Methods
- [ ] Collect more labeled data (active learning)
- [ ] Implement supervised VAE
- [ ] Experiment with Transformer
- [ ] **Target**: F1 = 65-75%

---

## 📚 Resources & References

### Papers to Read
1. "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection" (2016)
2. "A Deep Learning Framework for Unsupervised Anomaly Detection" (2018)
3. "Attention-based Recurrent Neural Networks for Time Series Anomaly Detection" (2019)

### Code Examples
- TensorFlow Keras LSTM examples
- Scikit-learn ensemble methods
- PyTorch Transformer tutorials

### Tools
- TensorBoard for visualization
- Weights & Biases for experiment tracking
- Optuna for hyperparameter optimization

---

## ✅ Success Metrics

Track these metrics for each improvement:

1. **Performance**
   - Precision, Recall, F1 score
   - ROC AUC, PR AUC
   - Confusion matrix

2. **Speed**
   - Training time
   - Inference latency
   - Throughput (samples/sec)

3. **Robustness**
   - Performance on different time windows
   - Generalization to different sensors
   - Stability across runs

---

## 🤝 How to Contribute

1. Fork the repository
2. Create a branch: `feature/3-axis-input`
3. Implement improvement
4. Run evaluation: `python evaluate.py --compare-baseline`
5. Submit PR with:
   - Code changes
   - Performance metrics
   - Visualization of improvements

---

**Ready to improve!** 🚀 Start with Phase 1 for quickest impact.
