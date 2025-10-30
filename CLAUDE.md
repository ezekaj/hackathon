# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LSTM Autoencoder-based anomaly detection system for industrial sensor data (torque measurements from extruder machines). The system trains on normal sensor readings, calibrates an anomaly threshold, and detects anomalies in test data.

**Tech Stack**: TensorFlow/Keras (LSTM), Pandas, NumPy, PostgreSQL, UV package manager
**Python Version**: 3.11+ required

## Essential Commands

### Dependency Management (UV)
```bash
# Install all dependencies
uv sync

# Add a new dependency
uv add <package-name>

# Update dependencies
uv lock --upgrade
```

### Running the Pipeline
```bash
# Main LSTM Autoencoder pipeline (requires data/good.csv and data/bad.csv)
cd app
python main.py

# Check ML framework versions and GPU availability
python test_ml_frameworks.py

# Database query example (requires network access to 10.164.0.4)
python simple_db_query.py
```

### Expected Data Format
- **Input CSV files**: `data/good.csv` (normal data), `data/bad.csv` (test data)
- **CSV format**: Semicolon-separated, must contain `value_dec` column
- **Database source**: PostgreSQL at `10.164.0.4/makeathon`, table `extruderlift`

## Architecture

### Module Structure

```
app/
├── main.py          # Pipeline orchestrator (data loading → training → detection)
├── model.py         # LSTMAutoencoder class and configuration
├── detector.py      # Anomaly detection logic (threshold calibration, error scoring)
└── simple_db_query.py  # PostgreSQL data connector
```

### Data Flow

```
1. Load normal data (good.csv) → make sliding windows (seq_len=100, stride=1)
2. Split train/val (60/40) → Z-score normalize (fit on train only)
3. Train LSTM Autoencoder with early stopping
4. Calibrate anomaly threshold using validation reconstruction errors
5. Load test data (bad.csv) → apply same normalization → detect anomalies
6. Save artifacts: model, threshold config, scaler
```

### LSTM Autoencoder Architecture

**Configuration** (`model.py:LSTMAEConfig`):
- `seq_len`: Sliding window length (default 100)
- `latent_dim`: Bottleneck dimension (default 64)
- `encoder_units`: LSTM layer sizes, e.g., [128, 64]
- `decoder_units`: Symmetric decoder, e.g., [64, 128]
- `bidirectional`: Use bidirectional LSTMs (default False)
- `dropout`: Regularization (default 0.1)
- `learning_rate`: Adam optimizer LR (default 1e-3)
- `loss`: Loss function ("mse", "mae", "huber")

**Structure**:
```
Input (batch, seq_len, 1)
  → Encoder LSTMs with dropout
  → Bottleneck Dense(latent_dim)
  → RepeatVector(seq_len)
  → Decoder LSTMs with dropout
  → TimeDistributed Dense(1)
Output (batch, seq_len, 1)
```

### Anomaly Detection System

**Threshold Calibration** (`detector.py`):
- **Percentile method**: `threshold = quantile(val_errors, q=0.99)` — expects 1% false positives
- **MAD method**: `threshold = median + k × 1.4826 × MAD` — robust to outliers (k=3.0)

**Error Aggregation**:
- Temporal: "mean", "max", "median" across time dimension
- Feature: "mean", "max", "median" across features

**Detection**: `is_anomaly = reconstruction_error > threshold`

## Key Configuration Points

### Pipeline Parameters (main.py)
```python
seq_len = 100          # Sliding window size
stride = 1             # Window step size
train_split = 0.6      # 60% train, 40% validation
epochs = 30
batch_size = 256
patience = 5           # Early stopping patience
threshold_method = "percentile"  # or "mad"
threshold_q = 0.99     # For percentile method
```

### Database Configuration (simple_db_query.py)
```python
HOST = "10.164.0.4"
DATABASE = "makeathon"
USER = "readonly"
PASSWORD = "..." # Hardcoded - consider moving to environment variables
TABLE = "extruderlift"
```

**Query Pattern**: Filters by `machine_number` and `tag` (e.g., "torque1", "torque2") with time range.

## Artifacts Directory

**Location**: `app/artifacts/` (created at runtime)

```
artifacts/
├── lstm_ae/
│   ├── model.keras      # TensorFlow model
│   └── config.json      # LSTMAEConfig
├── threshold.json       # ThresholdConfig (method, value, aggregation)
└── scaler.npz          # Z-score parameters (mu, sd)
```

**Loading Artifacts**:
```python
from model import LSTMAutoencoder
from detector import ThresholdConfig
import numpy as np

# Load model
model = LSTMAutoencoder.load("artifacts/lstm_ae")

# Load threshold config
with open("artifacts/threshold.json") as f:
    threshold_cfg = ThresholdConfig.from_json(json.load(f))

# Load scaler
scaler = np.load("artifacts/scaler.npz")
mu, sd = scaler["mu"], scaler["sd"]
```

## Development Workflow

### Modifying Model Architecture
1. Update `LSTMAEConfig` dataclass in `model.py:27-42`
2. If adding new layers, modify `_build_model()` in `model.py:78-131`
3. Ensure encoder/decoder symmetry for autoencoder structure

### Changing Threshold Strategy
1. Update `calibrate_threshold()` in `detector.py:43-64`
2. Modify `method` parameter in `main.py:105-112`
3. Options: "percentile" (with `q`), "mad" (with `k_mad`)

### Adjusting Preprocessing
1. Window creation: `make_windows()` in `main.py:11-24`
2. Normalization: `zscore_fit()`/`zscore_transform()` in `main.py:27-42`
3. Z-score fitted on training data only to prevent data leakage

### Database Queries
1. Modify `torque_over_time()` in `simple_db_query.py:11-35`
2. Update SQL query for different columns/filters
3. Timezone handling: `timezone("UTC+2", ...)`

## Important Notes

- **No data leakage**: Z-score normalization fitted on training set only, applied to validation/test
- **Early stopping**: Model training uses validation loss with patience=5 to prevent overfitting
- **Reconstruction errors**: Computed as MSE between input and output sequences
- **Type hints**: All code uses Python type annotations
- **German comments**: Some documentation in German (team/domain-specific)

## Known Limitations

- No test suite (only framework version checker)
- Hardcoded database credentials in source code
- Data files (`good.csv`, `bad.csv`) not in repository
- No CLI argument parsing (parameters hardcoded in main.py)
- Minimal error handling and logging
