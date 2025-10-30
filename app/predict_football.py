"""
Inference Script for Football Table Anomaly Detection
Load trained LSTM Autoencoder and predict anomalies in new sensor data
"""
import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from model import LSTMAutoencoder
from detector import reconstruction_errors, ThresholdConfig
import json

def zscore_transform(X: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    """Apply z-score normalization using fitted parameters"""
    return (X - mu) / sd

def make_windows(values, seq_len, stride=1):
    """Create sliding windows from time series"""
    n_feat = 1
    n_total = (len(values) - seq_len) // stride + 1
    X = np.zeros((n_total, seq_len, n_feat), dtype="float32")

    for i in range(n_total):
        start = i * stride
        X[i, :, 0] = values[start:start+seq_len]

    return X

def load_artifacts(artifacts_dir: Path):
    """Load trained model, scaler, and threshold"""
    print(f"[Loading] Model artifacts from {artifacts_dir}")

    # Load model
    model_path = artifacts_dir / "lstm_ae_football"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    ae = LSTMAutoencoder.load(model_path)
    print(f"  [OK] Loaded LSTM Autoencoder from {model_path}")

    # Load scaler
    scaler_path = artifacts_dir / "scaler_football.npz"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found at {scaler_path}")

    scaler_data = np.load(scaler_path)
    mu, sd = scaler_data['mu'], scaler_data['sd']
    print(f"  [OK] Loaded scaler from {scaler_path}")

    # Load threshold
    threshold_path = artifacts_dir / "threshold_football.json"
    if not threshold_path.exists():
        raise FileNotFoundError(f"Threshold config not found at {threshold_path}")

    thr_conf = ThresholdConfig.load(threshold_path)
    print(f"  [OK] Loaded threshold: {thr_conf.threshold:.6f}")

    return ae, mu, sd, thr_conf

def load_sensor_data(file_path: Path, use_magnitude: bool = True):
    """Load sensor data from CSV"""
    print(f"\n[Loading] Sensor data from {file_path}")

    df = pd.read_csv(file_path)
    print(f"  [OK] Loaded {len(df):,} rows")
    print(f"  Columns: {list(df.columns)}")

    # Check required columns
    if use_magnitude:
        if 'magnitude' in df.columns:
            values = df['magnitude'].values.astype('float32')
            print(f"  Using 'magnitude' column")
        elif all(c in df.columns for c in ['x', 'y', 'z']):
            values = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2).values.astype('float32')
            print(f"  Computed magnitude from x, y, z")
        else:
            raise ValueError("Data must have either 'magnitude' or 'x', 'y', 'z' columns")
    else:
        # Future: support multi-axis prediction
        raise NotImplementedError("Multi-axis prediction not yet supported")

    return values, df

def predict_anomalies(ae, X, mu, sd, thr_conf, batch_size=256):
    """Run inference and detect anomalies"""
    print(f"\n[Inference] Running anomaly detection on {len(X):,} windows")

    # Normalize
    X_norm = zscore_transform(X, mu, sd)

    # Compute reconstruction errors
    errors = reconstruction_errors(ae, X_norm, agg_time=thr_conf.agg_time, batch_size=batch_size)

    # Apply threshold
    is_anomaly = (errors > thr_conf.threshold).astype(int)
    confidence_scores = errors / thr_conf.threshold  # Normalized confidence

    print(f"  [OK] Detected {is_anomaly.sum():,} anomalous windows ({is_anomaly.mean()*100:.2f}%)")

    return is_anomaly, errors, confidence_scores

def expand_window_predictions(is_anomaly, errors, seq_len, stride, total_samples):
    """Expand window-level predictions to sample-level"""
    sample_anomaly = np.zeros(total_samples, dtype=int)
    sample_error = np.full(total_samples, np.nan)

    for i in range(len(is_anomaly)):
        start_idx = i * stride
        end_idx = min(start_idx + seq_len, total_samples)

        if is_anomaly[i] == 1:
            sample_anomaly[start_idx:end_idx] = 1

        # Track maximum error for each sample
        sample_error[start_idx:end_idx] = np.maximum(
            sample_error[start_idx:end_idx],
            errors[i]
        )

    return sample_anomaly, sample_error

def save_predictions(df, sample_anomaly, sample_error, output_path: Path):
    """Save predictions to CSV"""
    df_out = df.copy()
    df_out['anomaly_prediction'] = sample_anomaly
    df_out['reconstruction_error'] = sample_error
    df_out['confidence_score'] = sample_error / sample_error.max()  # Normalized [0, 1]

    df_out.to_csv(output_path, index=False)
    print(f"\n[Saved] Predictions to {output_path}")
    print(f"  Total samples: {len(df_out):,}")
    print(f"  Anomalous samples: {sample_anomaly.sum():,} ({sample_anomaly.mean()*100:.2f}%)")

def main():
    parser = argparse.ArgumentParser(description="Football Table Anomaly Detection - Inference")

    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input CSV file with sensor data (must have x, y, z or magnitude columns)')
    parser.add_argument('--output', '-o', type=str, default='predictions.csv',
                        help='Output CSV file for predictions (default: predictions.csv)')
    parser.add_argument('--artifacts', '-a', type=str, default='artifacts_football',
                        help='Path to model artifacts directory (default: artifacts_football)')
    parser.add_argument('--seq-len', type=int, default=100,
                        help='Window size (default: 100)')
    parser.add_argument('--stride', type=int, default=10,
                        help='Stride for sliding windows (default: 10)')
    parser.add_argument('--threshold', type=float, default=None,
                        help='Custom threshold (default: use saved threshold)')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size for inference (default: 256)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Print detailed output')

    args = parser.parse_args()

    print("="*60)
    print("Football Table Anomaly Detection - Inference")
    print("="*60)

    # Load artifacts
    artifacts_dir = Path(args.artifacts)
    ae, mu, sd, thr_conf = load_artifacts(artifacts_dir)

    # Override threshold if specified
    if args.threshold is not None:
        print(f"\n[Override] Using custom threshold: {args.threshold:.6f} (saved: {thr_conf.threshold:.6f})")
        thr_conf.threshold = args.threshold

    # Load sensor data
    input_path = Path(args.input)
    values, df = load_sensor_data(input_path)

    # Create windows
    print(f"\n[Windowing] Creating windows (seq_len={args.seq_len}, stride={args.stride})")
    X = make_windows(values, args.seq_len, stride=args.stride)
    print(f"  [OK] Created {len(X):,} windows")

    # Predict anomalies
    is_anomaly, errors, confidence_scores = predict_anomalies(
        ae, X, mu, sd, thr_conf, batch_size=args.batch_size
    )

    # Expand to sample-level
    sample_anomaly, sample_error = expand_window_predictions(
        is_anomaly, errors, args.seq_len, args.stride, len(values)
    )

    # Save predictions
    output_path = Path(args.output)
    save_predictions(df, sample_anomaly, sample_error, output_path)

    # Print summary statistics
    if args.verbose:
        print("\n" + "="*60)
        print("Prediction Summary")
        print("="*60)
        print(f"Input file: {input_path}")
        print(f"Total samples: {len(df):,}")
        print(f"Windows analyzed: {len(X):,}")
        print(f"Anomaly windows: {is_anomaly.sum():,} ({is_anomaly.mean()*100:.2f}%)")
        print(f"Anomalous samples: {sample_anomaly.sum():,} ({sample_anomaly.mean()*100:.2f}%)")
        print(f"\nError Statistics:")
        print(f"  Mean error: {errors.mean():.6f}")
        print(f"  Std error: {errors.std():.6f}")
        print(f"  Max error: {errors.max():.6f}")
        print(f"  Threshold: {thr_conf.threshold:.6f}")
        print(f"\nOutput saved to: {output_path}")

    print("\n" + "="*60)
    print("Inference Complete!")
    print("="*60)

if __name__ == "__main__":
    main()
