# Football Table (Tischkicker) Anomaly Detection

**LSTM Autoencoder for detecting anomalies in foosball table game sensor data**

## Overview

This project uses a semi-supervised LSTM Autoencoder to detect anomalous movements during football table (foosball) gameplay using accelerometer data from top and bottom sensors.

## Dataset

- **Source**: PostgreSQL database (`tischkicker_oben`, `tischkicker_unten` tables)
- **Sensors**: 3-axis accelerometer data (x, y, z)
  - Top sensor (oben): 415,117 samples
  - Bottom sensor (unten): 415,149 samples
- **Sampling rate**: ~400 Hz
- **Time period**: 2025-10-29 16:29:00 - 16:46:00 (17 minutes)
- **Labeled anomalies**: 28 timeframes (15.39% of data)

## Model Architecture

**LSTM Autoencoder**
- **Input**: Sliding windows of 100 timesteps (magnitude of x,y,z vector)
- **Encoder**: LSTM layers (64 → 32 units)
- **Latent dimension**: 32
- **Decoder**: LSTM layers (32 → 64 units)
- **Training**: Semi-supervised (trained on normal data only)
- **Loss**: MSE reconstruction error

## Performance Metrics

- **Precision**: 0.191 (19.1%)
- **Recall**: 0.077 (7.7%)
- **F1 Score**: 0.110 (11.0%)
- **Threshold**: 0.774 (99th percentile of validation errors)
- **Training time**: 6.5 minutes (50 epochs, CPU)

## Project Structure

```
packaging-valley-makeathon-2025/
├── app/
│   ├── explore_football_db.py          # Database exploration script
│   ├── query_football_data.py          # Query sensor data from PostgreSQL
│   ├── label_football_data.py          # Label data with anomaly timeframes
│   ├── train_football_model.py         # Train LSTM Autoencoder
│   ├── visualize_football.py           # Generate visualizations
│   ├── model.py                        # LSTM Autoencoder implementation
│   ├── detector.py                     # Anomaly detection utilities
│   └── artifacts_football/             # Trained model & metrics
│       ├── lstm_ae_football/           # Saved LSTM model
│       ├── threshold_football.json     # Detection threshold
│       ├── scaler_football.npz         # Z-score normalization params
│       └── metrics_football.json       # Performance metrics
├── data/
│   ├── football_oben.csv               # Top sensor raw data
│   ├── football_unten.csv              # Bottom sensor raw data
│   ├── football_oben_labeled.csv       # Labeled top sensor data
│   ├── football_unten_labeled.csv      # Labeled bottom sensor data
│   ├── football_oben_labeled_downsampled.csv  # Downsampled (10x)
│   ├── football_unten_labeled_downsampled.csv
│   └── football_anomaly_labels.json    # Ground truth anomaly timeframes
└── outputs_football/                   # Visualizations
    ├── 01_training_history.png         # Training & validation loss
    ├── 02_error_distributions.png      # Error distributions by label
    ├── 03_confusion_matrix.png         # Confusion matrix
    ├── 04_roc_pr_curves.png            # ROC & Precision-Recall curves
    ├── 05_detection_timeline.png       # Time series with detections
    └── 06_performance_summary.png      # Metrics summary
```

## Visualizations

All visualizations are located in: **`outputs_football/`**

1. **Training History** (`01_training_history.png`)
   - Training and validation loss over 50 epochs
   - Shows convergence and early stopping behavior

2. **Error Distributions** (`02_error_distributions.png`)
   - Reconstruction error distributions for train/val/test
   - Separation between normal and anomaly samples
   - Boxplot comparison

3. **Confusion Matrix** (`03_confusion_matrix.png`)
   - True Positives, False Positives, True Negatives, False Negatives
   - Accuracy visualization

4. **ROC & PR Curves** (`04_roc_pr_curves.png`)
   - Receiver Operating Characteristic curve
   - Precision-Recall curve with AUC scores

5. **Detection Timeline** (`05_detection_timeline.png`)
   - Raw sensor magnitude time series
   - Ground truth anomalies overlaid
   - Detected anomalies overlaid
   - Reconstruction error timeline

6. **Performance Summary** (`06_performance_summary.png`)
   - Bar chart of precision, recall, F1 score
   - Dataset statistics and training summary

## Quick Start

### 1. Query Data from Database
```bash
cd app
.venv/Scripts/python.exe query_football_data.py
```

### 2. Label Data with Anomaly Timeframes
```bash
.venv/Scripts/python.exe label_football_data.py
```

### 3. Train LSTM Model
```bash
.venv/Scripts/python.exe train_football_model.py
```

## Database Configuration

```python
PG_CONFIG = {
    "host": "34.13.178.206",      # External host
    "password": "DigiRomMake",
    "user": "readonly",
    "dbname": "makeathon",
    "port": 5432
}
```

**Internal host alternative**: 10.164.0.4

## Key Features

- **Semi-supervised learning**: Trains only on normal data, tests on all labeled data
- **Sliding windows**: 100-sample windows with stride of 10 for efficient training
- **Z-score normalization**: Fitted on training data only (no leakage)
- **Early stopping**: Patience of 10 epochs to prevent overfitting
- **Gradient clipping**: Prevents exploding gradients (clipnorm=1.0)
- **Learning rate scheduling**: ReduceLROnPlateau for adaptive learning
- **Comprehensive evaluation**: Precision, Recall, F1, ROC, PR curves

## Observations & Next Steps

**Current Performance Issues:**
- Low recall (7.7%) - model misses most anomalies
- Moderate precision (19.1%) - high false positive rate
- Threshold may be too conservative (0.774)

**Potential Improvements:**
1. Use all 3 axes (x, y, z) instead of magnitude only
2. Experiment with different window sizes and strides
3. Try different threshold calibration methods (MAD, adaptive)
4. Ensemble multiple models or features
5. Investigate if labeled anomalies are truly distinguishable in sensor data
6. Add temporal features (derivatives, FFT components)

## Dependencies

- tensorflow >= 2.15
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- psycopg2

## Authors

Makeathon 2025 Team - Football Table Anomaly Detection Challenge
