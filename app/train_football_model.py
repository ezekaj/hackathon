"""
Train LSTM Autoencoder on Football Table Sensor Data
Semi-supervised anomaly detection with labeled evaluation
"""
import pandas as pd
import numpy as np
from pathlib import Path
from model import LSTMAEConfig, LSTMAutoencoder
from detector import reconstruction_errors, calibrate_threshold, apply_threshold, ThresholdConfig
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
import time

ART_DIR = Path("artifacts_football")
ART_DIR.mkdir(parents=True, exist_ok=True)

def zscore_fit(X: np.ndarray):
    mu = X.mean(axis=(0,1), keepdims=True)
    sd = X.std(axis=(0,1), keepdims=True) + 1e-8
    return mu, sd

def zscore_transform(X: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    return (X - mu) / sd

def make_windows(values, labels, seq_len, stride=1):
    """Create windows from multivariate time series with labels"""
    n_feat = values.shape[1] if len(values.shape) > 1 else 1
    n_total = (len(values) - seq_len) // stride + 1

    X = np.zeros((n_total, seq_len, n_feat), dtype="float32")
    y = np.zeros(n_total, dtype="int32")

    for i in range(n_total):
        start = i * stride
        end = start + seq_len
        if len(values.shape) == 1:
            X[i, :, 0] = values[start:end]
        else:
            X[i, :, :] = values[start:end, :]

        # Label window as anomaly if ANY point in window is anomaly
        y[i] = labels[start:end].max()

    return X, y

def main():
    print("="*60)
    print("Training LSTM Autoencoder on Football Table Data")
    print("="*60)

    # GPU configuration
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"\n[GPU] Enabled memory growth for {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"\n[GPU] Warning: {e}")
    else:
        print("\n[GPU] No GPU detected - using CPU")

    print("="*60)

    # Load labeled downsampled data
    print("\n[Loading Data]")
    data_dir = Path("../data")

    # Train on top sensor (oben) - you can also train on both separately
    df = pd.read_csv(data_dir / "football_oben_labeled_downsampled.csv")
    print(f"  Loaded {len(df):,} rows from football_oben_labeled_downsampled.csv")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Anomaly rate: {df['anomaly'].mean()*100:.2f}%")

    # Prepare features - use magnitude (simpler) or all x,y,z
    use_magnitude = True  # Set to False to use all 3 axes

    if use_magnitude:
        values = df['magnitude'].values.astype('float32')  # (N,)
        n_feat = 1
        print(f"\n[Features] Using magnitude (1 feature)")
    else:
        values = df[['x', 'y', 'z']].values.astype('float32')  # (N, 3)
        n_feat = 3
        print(f"\n[Features] Using x, y, z (3 features)")

    labels = df['anomaly'].values

    # Create sliding windows
    seq_len = 100
    stride = 10
    X, y = make_windows(values, labels, seq_len, stride=stride)
    print(f"\n[Windows] Created {len(X):,} windows (seq_len={seq_len}, stride={stride})")
    print(f"  Normal windows: {(y==0).sum():,} ({(y==0).mean()*100:.2f}%)")
    print(f"  Anomaly windows: {(y==1).sum():,} ({(y==1).mean()*100:.2f}%)")

    # Semi-supervised split: Train only on NORMAL data
    X_normal = X[y == 0]
    print(f"\n[Semi-Supervised] Training on {len(X_normal):,} NORMAL windows only")

    # Split normal data into train/val
    n_train = int(0.7 * len(X_normal))
    X_train, X_val = X_normal[:n_train], X_normal[n_train:]

    # Test set: ALL labeled data (both normal and anomaly)
    X_test, y_test = X, y

    print(f"[Splits]")
    print(f"  Train (normal only): {len(X_train):,} windows")
    print(f"  Val (normal only): {len(X_val):,} windows")
    print(f"  Test (all labeled): {len(X_test):,} windows ({(y_test==0).sum():,} normal, {(y_test==1).sum():,} anomaly)")

    # Z-score normalization fitted on training normal data
    mu, sd = zscore_fit(X_train)
    X_train = zscore_transform(X_train, mu, sd)
    X_val = zscore_transform(X_val, mu, sd)
    X_test = zscore_transform(X_test, mu, sd)

    # Configure and train model
    batch_size = min(256, max(32, len(X_train) // 20))
    print(f"\n[Model] Using batch_size={batch_size}")

    cfg = LSTMAEConfig(
        seq_len=seq_len, n_features=n_feat,
        latent_dim=32, encoder_units=(64, 32), decoder_units=(32, 64),
        dropout=0.1, bidirectional=False, learning_rate=1e-3, loss="mse"
    )
    ae = LSTMAutoencoder(cfg)
    ae.compile()

    # Train
    start_time = time.time()
    print(f"\n[Training] Starting training for 50 epochs...")
    history = ae.fit(X_train, X_val=X_val, epochs=50, batch_size=batch_size, patience=10, verbose=1)
    train_time = time.time() - start_time

    print(f"\n[Training] Completed in {train_time:.1f}s ({train_time/60:.2f} min)")
    print(f"[Training] Time per epoch: {train_time/len(history.history['loss']):.1f}s")
    print(f"[Training] Final train loss: {history.history['loss'][-1]:.6f}")
    print(f"[Training] Final val loss: {history.history['val_loss'][-1]:.6f}")

    # Calibrate threshold on validation normal data
    agg_time = "mean"
    val_err = reconstruction_errors(ae, X_val, agg_time=agg_time, batch_size=256)

    thr_conf = ThresholdConfig(agg_time=agg_time, method="percentile", q=0.99)
    thr = calibrate_threshold(val_err, method=thr_conf.method, q=thr_conf.q, k=thr_conf.k)
    thr_conf.threshold = float(thr)

    print(f"\n[Calibration] threshold={thr_conf.threshold:.6f} (method={thr_conf.method}, q={thr_conf.q})")

    # Evaluate on labeled test set
    print("\n" + "="*60)
    print("Evaluation on Labeled Data")
    print("="*60)

    test_err = reconstruction_errors(ae, X_test, agg_time=agg_time, batch_size=256)
    y_pred_binary, scores = apply_threshold(test_err, thr_conf.threshold)

    # Compute metrics
    precision = precision_score(y_test, y_pred_binary)
    recall = recall_score(y_test, y_pred_binary)
    f1 = f1_score(y_test, y_pred_binary)

    print(f"\n[Metrics]")
    print(f"  Precision: {precision:.4f} (of detected anomalies, how many are true?)")
    print(f"  Recall: {recall:.4f} (of true anomalies, how many were detected?)")
    print(f"  F1 Score: {f1:.4f} (harmonic mean of precision and recall)")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_binary)
    print(f"\n[Confusion Matrix]")
    print(f"                Predicted Normal  Predicted Anomaly")
    print(f"  Actual Normal       {cm[0,0]:6d}          {cm[0,1]:6d}")
    print(f"  Actual Anomaly      {cm[1,0]:6d}          {cm[1,1]:6d}")

    # Classification report
    print(f"\n[Classification Report]")
    print(classification_report(y_test, y_pred_binary, target_names=['Normal', 'Anomaly']))

    # Anomaly detection rate
    print(f"\n[Detection Rates]")
    print(f"  Overall anomaly detection rate: {y_pred_binary.mean()*100:.2f}%")
    print(f"  Ground truth anomaly rate: {y_test.mean()*100:.2f}%")

    # Save artifacts
    ae.save(ART_DIR / "lstm_ae_football")
    thr_conf.save(ART_DIR / "threshold_football.json")
    np.savez(ART_DIR / "scaler_football.npz", mu=mu, sd=sd)

    print(f"\n[Persistence]")
    print(f"  Model saved to {ART_DIR / 'lstm_ae_football'}")
    print(f"  Threshold saved to {ART_DIR / 'threshold_football.json'}")
    print(f"  Scaler saved to {ART_DIR / 'scaler_football.npz'}")

    # Save metrics
    metrics = {
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'threshold': float(thr_conf.threshold),
        'train_samples': int(len(X_train)),
        'val_samples': int(len(X_val)),
        'test_samples': int(len(X_test)),
        'test_anomalies': int(y_test.sum()),
        'train_time_sec': float(train_time),
        'final_train_loss': float(history.history['loss'][-1]),
        'final_val_loss': float(history.history['val_loss'][-1])
    }

    import json
    with open(ART_DIR / "metrics_football.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"  Metrics saved to {ART_DIR / 'metrics_football.json'}")

    # Generate visualizations
    print("\n" + "="*60)
    print("Generating Visualizations")
    print("="*60)

    from visualize_football import generate_football_visualizations

    generate_football_visualizations(
        history=history,
        ae=ae,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred_binary,
        test_errors=test_err,
        threshold=thr_conf.threshold,
        df_original=df,
        window_size=seq_len,
        stride=stride,
        output_dir="../outputs_football"
    )

    print("\n" + "="*60)
    print("Training and Evaluation Complete!")
    print("="*60)
    print(f"\nArtifacts: {ART_DIR}")
    print(f"Visualizations: ../outputs_football/")
    print(f"\nPerformance Summary:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1 Score: {f1:.4f}")

if __name__ == "__main__":
    main()
