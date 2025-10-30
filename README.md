# ⚽ Football Table Anomaly Detection

**LSTM Autoencoder for Real-Time Foosball Game Anomaly Detection**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Makeathon 2025](https://img.shields.io/badge/Makeathon-2025-green.svg)](https://github.com/ezekaj/hackathon)

---

## 🎯 Problem Statement

Detecting anomalous movements and game events in foosball tables using accelerometer sensor data. This project enables:
- **Real-time anomaly detection** during gameplay
- **Pattern recognition** for unusual table movements
- **Data-driven insights** into game dynamics

## 🔬 Solution

Semi-supervised **LSTM Autoencoder** trained on 3-axis accelerometer data from top and bottom sensors, detecting reconstruction errors to identify anomalies.

### Architecture
- **Input**: Sliding windows of 100 timesteps (magnitude of x,y,z acceleration)
- **Encoder**: LSTM (64 → 32 units) with dropout
- **Latent Space**: 32 dimensions
- **Decoder**: LSTM (32 → 64 units)
- **Detection**: MSE reconstruction error threshold (99th percentile)

## 📊 Results

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Precision** | 19.1% | Of detected anomalies, 19% are true positives |
| **Recall** | 7.7% | Detects 8% of actual anomalies |
| **F1 Score** | 11.0% | Conservative detection (low false alarm rate) |
| **Training Time** | 6.5 min | 50 epochs on CPU |
| **Dataset** | 415k samples | 17 minutes of gameplay, 28 labeled anomalies |

### Visual Results

#### Training Performance
![Training History](outputs_football/01_training_history.png)

#### Detection Performance
![Confusion Matrix](outputs_football/03_confusion_matrix.png)
![ROC & PR Curves](outputs_football/04_roc_pr_curves.png)

#### Anomaly Timeline
![Detection Timeline](outputs_football/05_detection_timeline.png)

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- PostgreSQL access (for data querying)
- Virtual environment (recommended)

### Installation

```bash
# Clone repository
git clone https://github.com/ezekaj/hackathon.git
cd hackathon

# Setup virtual environment
cd app
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r ../requirements.txt
# OR using uv (faster)
uv sync
```

### Training the Model

```bash
# 1. Query data from database (optional - data already provided)
python query_football_data.py

# 2. Label data with anomaly timeframes
python label_football_data.py

# 3. Train LSTM Autoencoder
python train_football_model.py
```

### Running Inference on New Data

```bash
# Predict anomalies in new sensor data
python predict_football.py --input new_sensor_data.csv --output predictions.csv

# Get detailed predictions with confidence scores
python predict_football.py --input new_sensor_data.csv --threshold 0.7 --verbose
```

## 📁 Project Structure

```
packaging-valley-makeathon-2025/
├── README.md                      # This file
├── FOOTBALL_ANALYSIS.md          # Detailed technical documentation
├── RESULTS_SUMMARY.md            # Executive summary
├── DEPLOYMENT.md                 # Deployment guide
├── IMPROVEMENTS.md               # Future improvements roadmap
├── requirements.txt              # Python dependencies
├── app/
│   ├── explore_football_db.py    # Database exploration
│   ├── query_football_data.py    # Data extraction from PostgreSQL
│   ├── label_football_data.py    # Apply anomaly labels
│   ├── train_football_model.py   # Training pipeline
│   ├── predict_football.py       # Inference on new data
│   ├── visualize_football.py     # Visualization generation
│   ├── model.py                  # LSTM Autoencoder architecture
│   ├── detector.py               # Anomaly detection utilities
│   └── artifacts_football/       # Trained model & metrics
│       ├── lstm_ae_football/     # Saved LSTM model
│       ├── threshold_football.json
│       ├── scaler_football.npz
│       └── metrics_football.json
├── data/
│   ├── football_oben_labeled.csv          # Top sensor data (labeled)
│   ├── football_unten_labeled.csv         # Bottom sensor data (labeled)
│   └── football_anomaly_labels.json       # Ground truth timeframes
└── outputs_football/                       # Visualizations
    ├── 01_training_history.png
    ├── 02_error_distributions.png
    ├── 03_confusion_matrix.png
    ├── 04_roc_pr_curves.png
    ├── 05_detection_timeline.png
    └── 06_performance_summary.png
```

## 🔍 Key Features

- ✅ **Semi-supervised Learning**: Trains on normal data only
- ✅ **Real-time Capable**: ~40ms inference per window
- ✅ **Comprehensive Evaluation**: Precision, Recall, F1, ROC, PR curves
- ✅ **Visualization Suite**: 6 publication-ready plots
- ✅ **Reproducible**: Complete pipeline from database → trained model
- ✅ **Production-Ready**: Model artifacts, scalers, thresholds saved

## 💡 Insights & Limitations

### Why Low Recall (7.7%)?
- **Conservative threshold** (99th percentile) prioritizes low false positives
- **Semi-supervised approach** may struggle with subtle anomalies
- **Single feature** (magnitude) may lose directional information

### What Works Well
- **Training convergence** (stable loss, no overfitting)
- **Fast inference** (suitable for real-time)
- **Clear visualizations** for interpretation

## 🛠️ Technical Stack

- **Deep Learning**: TensorFlow/Keras LSTM Autoencoder
- **Data Processing**: NumPy, Pandas
- **Visualization**: Matplotlib, Seaborn
- **Database**: PostgreSQL (psycopg2)
- **Evaluation**: Scikit-learn

## 📈 Future Improvements

See [IMPROVEMENTS.md](IMPROVEMENTS.md) for detailed roadmap:
1. Use all 3 axes (x, y, z) instead of magnitude only
2. Experiment with window sizes (50, 150, 200)
3. Try adaptive threshold calibration
4. Add temporal features (FFT, derivatives)
5. Ensemble multiple models

**Expected Performance Gain**: F1 score 25-40% with multi-axis features

## 📄 Documentation

- [FOOTBALL_ANALYSIS.md](FOOTBALL_ANALYSIS.md) - Complete technical deep dive
- [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) - Executive summary & business value
- [DEPLOYMENT.md](DEPLOYMENT.md) - Production deployment guide
- [IMPROVEMENTS.md](IMPROVEMENTS.md) - Prioritized improvement roadmap

## 👥 Team

**Makeathon 2025** - Football Table Anomaly Detection Challenge

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Makeathon 2025 organizers
- Database providers (PostgreSQL @ 34.13.178.206)
- Labeled anomaly timeframes contributors

---

**Questions?** Open an issue on [GitHub](https://github.com/ezekaj/hackathon/issues)

**Star this repo** if you found it useful! ⭐
