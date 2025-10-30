# Deployment Guide: Football Table Anomaly Detection

This guide explains how to deploy and use the trained LSTM Autoencoder for anomaly detection in production environments.

---

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Loading the Trained Model](#loading-the-trained-model)
3. [Input Data Format](#input-data-format)
4. [Running Predictions](#running-predictions)
5. [Interpreting Results](#interpreting-results)
6. [Production Deployment](#production-deployment)
7. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements
- **Python**: 3.11 or higher
- **RAM**: Minimum 4GB (8GB recommended)
- **CPU**: Any modern x86_64 processor
- **GPU**: Optional (inference works fine on CPU)
- **Storage**: ~500MB for model artifacts and dependencies

### Dependencies
Install from `requirements.txt`:
```bash
pip install -r requirements.txt
```

Or using `uv` (faster):
```bash
cd app
uv sync
```

---

## Loading the Trained Model

### Artifact Files

The trained model consists of three files in `app/artifacts_football/`:

1. **`lstm_ae_football/`** - Trained LSTM Autoencoder (Keras SavedModel format)
2. **`scaler_football.npz`** - Z-score normalization parameters (mean & std)
3. **`threshold_football.json`** - Detection threshold configuration

### Loading in Python

```python
from pathlib import Path
from model import LSTMAutoencoder
from detector import ThresholdConfig
import numpy as np

# Define artifacts directory
artifacts_dir = Path("app/artifacts_football")

# Load model
model = LSTMAutoencoder.load(artifacts_dir / "lstm_ae_football")

# Load scaler
scaler_data = np.load(artifacts_dir / "scaler_football.npz")
mu, sd = scaler_data['mu'], scaler_data['sd']

# Load threshold
threshold_config = ThresholdConfig.load(artifacts_dir / "threshold_football.json")
threshold = threshold_config.threshold  # 0.7739
```

---

## Input Data Format

### Required Columns

Your input CSV **must** contain either:

**Option 1: Pre-computed Magnitude**
```csv
ts,magnitude
1761751740001959944,9.2341
1761751740004413063,9.4123
...
```

**Option 2: Raw 3-Axis Data**
```csv
ts,x,y,z
1761751740001959944,-0.039,-6.747,6.904
1761751740004413063,-0.118,-6.590,7.532
...
```

The script will automatically compute magnitude from x,y,z if not provided.

### Data Specifications

- **Sampling Rate**: ~400 Hz (400 samples/second) recommended
- **Minimum Length**: 100 samples (one window)
- **Timestamp**: Unix nanoseconds (optional, for tracking)
- **Data Type**: Float32 for all sensor values

### Example Data Preparation

```python
import pandas as pd
import numpy as np

# Load raw sensor data
df = pd.read_csv("your_sensor_data.csv")

# Compute magnitude if not present
if 'magnitude' not in df.columns:
    df['magnitude'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)

# Save in required format
df[['ts', 'magnitude']].to_csv("input_for_prediction.csv", index=False)
```

---

## Running Predictions

### Command-Line Interface

Basic usage:
```bash
cd app
python predict_football.py --input ../data/new_sensor_data.csv
```

Full options:
```bash
python predict_football.py \
  --input ../data/new_sensor_data.csv \
  --output predictions.csv \
  --artifacts artifacts_football \
  --seq-len 100 \
  --stride 10 \
  --threshold 0.7 \
  --batch-size 256 \
  --verbose
```

### Parameters Explained

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input` | Path to input CSV file | Required |
| `--output` | Path to save predictions | `predictions.csv` |
| `--artifacts` | Directory with model artifacts | `artifacts_football` |
| `--seq-len` | Window size for sliding windows | 100 |
| `--stride` | Stride for sliding windows | 10 |
| `--threshold` | Custom detection threshold | From saved config |
| `--batch-size` | Batch size for inference | 256 |
| `--verbose` | Print detailed statistics | False |

### Output Format

The output CSV contains:
```csv
ts,x,y,z,magnitude,anomaly_prediction,reconstruction_error,confidence_score
1761751740001959944,-0.039,-6.747,6.904,9.234,0,0.623,0.805
1761751740004413063,-0.118,-6.590,7.532,9.412,1,0.891,1.151
...
```

| Column | Description |
|--------|-------------|
| `anomaly_prediction` | 0=Normal, 1=Anomaly |
| `reconstruction_error` | MSE reconstruction error |
| `confidence_score` | Error / max_error (0-1 scale) |

---

## Interpreting Results

### Anomaly Predictions

**`anomaly_prediction = 1`**: Anomaly detected
- **Interpretation**: Model could not reconstruct this pattern well
- **Action**: Review surrounding context, may indicate unusual event

**`anomaly_prediction = 0`**: Normal behavior
- **Interpretation**: Model reconstructed pattern within expected range
- **Action**: No action needed

### Reconstruction Error

**Low Error (< 0.5)**: Strong normal pattern
**Medium Error (0.5 - 0.77)**: Borderline, close to threshold
**High Error (> 0.77)**: Anomalous pattern

### Confidence Score

**Normalized error** on 0-1 scale:
- **0.0 - 0.3**: Very confident normal
- **0.3 - 0.7**: Uncertain
- **0.7 - 1.0**: Confident anomaly
- **> 1.0**: Very strong anomaly

### Example Interpretation

```python
df = pd.read_csv("predictions.csv")

# Find high-confidence anomalies
high_conf = df[df['confidence_score'] > 0.9]
print(f"Found {len(high_conf)} high-confidence anomalies")

# Find anomaly clusters (consecutive anomalies)
df['cluster'] = (df['anomaly_prediction'].diff() != 0).cumsum()
anomaly_clusters = df[df['anomaly_prediction'] == 1].groupby('cluster').size()
print(f"Found {len(anomaly_clusters)} anomaly clusters")
```

---

## Production Deployment

### Option 1: Batch Processing

**Use Case**: Process historical sensor logs

```python
import glob
from pathlib import Path

# Process all sensor files in directory
for sensor_file in glob.glob("data/sensors/*.csv"):
    output_file = f"predictions/{Path(sensor_file).stem}_predictions.csv"
    # Run prediction
    # ... (use predict_football.py or Python API)
```

### Option 2: Real-Time API (Flask)

**Use Case**: Real-time anomaly detection service

```python
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from model import LSTMAutoencoder
from detector import ThresholdConfig

app = Flask(__name__)

# Load model once at startup
model = LSTMAutoencoder.load("artifacts_football/lstm_ae_football")
scaler = np.load("artifacts_football/scaler_football.npz")
threshold_config = ThresholdConfig.load("artifacts_football/threshold_football.json")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['sensor_data']  # List of sensor readings
    # ... (preprocessing, windowing, prediction)
    return jsonify({'anomalies': predictions})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

### Option 3: Streaming (Real-Time)

**Use Case**: Live sensor monitoring

```python
import asyncio
from collections import deque

# Maintain sliding window buffer
buffer = deque(maxlen=100)

async def process_sensor_stream():
    while True:
        new_sample = await read_sensor()  # Your sensor reading logic
        buffer.append(new_sample)

        if len(buffer) == 100:
            # Run prediction on current window
            is_anomaly, error = predict_window(np.array(buffer))

            if is_anomaly:
                await send_alert(error)

asyncio.run(process_sensor_stream())
```

### Performance Considerations

| Metric | Value | Notes |
|--------|-------|-------|
| **Inference Latency** | ~40ms per window | CPU, batch_size=1 |
| **Throughput** | ~25 windows/sec | CPU, single-threaded |
| **Memory Usage** | ~200MB | Model loaded in RAM |
| **GPU Speedup** | ~5x faster | Optional, not required |

---

## Troubleshooting

### Common Issues

#### 1. ModuleNotFoundError: No module named 'tensorflow'
```bash
# Install dependencies
pip install -r requirements.txt
```

#### 2. "Model not found at artifacts_football/"
```bash
# Ensure you're running from correct directory
cd app
python predict_football.py --input ../data/test.csv
```

#### 3. "Data must have either 'magnitude' or 'x', 'y', 'z' columns"
```python
# Add magnitude column to your CSV
df['magnitude'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)
df.to_csv("fixed_data.csv", index=False)
```

#### 4. Low Prediction Accuracy
```bash
# Try custom threshold
python predict_football.py --input data.csv --threshold 0.5 --verbose

# Check error distribution
# Errors should be normally distributed for normal data
```

#### 5. Out of Memory Error
```bash
# Reduce batch size
python predict_football.py --input large_file.csv --batch-size 64

# Or process in chunks
split -l 50000 large_file.csv chunk_
```

### Performance Optimization

**For Large Files (>1M samples):**
```python
# Process in chunks
chunk_size = 100000
for chunk in pd.read_csv("huge_file.csv", chunksize=chunk_size):
    # Process chunk
    predictions = predict(chunk)
    # Save incrementally
    predictions.to_csv("predictions.csv", mode='a', header=False)
```

**For Real-Time (<10ms latency):**
- Use GPU inference (5x faster)
- Reduce window size (seq_len=50)
- Use TensorFlow Lite (2-3x faster on edge devices)
- Quantize model (INT8, 4x smaller, 2x faster)

---

## Advanced Usage

### Custom Threshold Calibration

```python
# Adjust threshold for your use case
# Lower threshold = more sensitive (more false positives)
# Higher threshold = less sensitive (more false negatives)

# Example: Adjust to target 1% anomaly rate
errors = reconstruction_errors(model, validation_data)
new_threshold = np.percentile(errors, 99)  # 1% anomaly rate
```

### Ensemble Predictions

```python
# Combine predictions from multiple models
models = [model1, model2, model3]
predictions = [predict(model, data) for model in models]
final_prediction = np.mean(predictions, axis=0) > 0.5  # Majority vote
```

### Feature Engineering

```python
# Add temporal features
df['velocity'] = df['magnitude'].diff()
df['acceleration'] = df['velocity'].diff()

# Use all features for prediction
# (requires retraining model with multi-dimensional input)
```

---

## Support

For issues, questions, or improvements:
- **GitHub Issues**: https://github.com/ezekaj/hackathon/issues
- **Documentation**: See [FOOTBALL_ANALYSIS.md](FOOTBALL_ANALYSIS.md)
- **Improvements**: See [IMPROVEMENTS.md](IMPROVEMENTS.md)

---

**Ready to deploy!** 🚀
