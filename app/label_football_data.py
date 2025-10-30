"""
Label Football Table Sensor Data with Anomaly Timeframes
Creates binary labels for supervised LSTM training
"""
import pandas as pd
import numpy as np
import json
from datetime import datetime
from pathlib import Path

def timestamp_to_unix_ns(dt_str: str) -> int:
    """Convert ISO timestamp to Unix nanoseconds"""
    dt = datetime.fromisoformat(dt_str.replace('Z', '+00:00'))
    return int(dt.timestamp() * 1_000_000_000)

def label_data(df: pd.DataFrame, anomaly_intervals: list) -> pd.DataFrame:
    """Add binary anomaly labels to dataframe"""
    df = df.copy()
    df['anomaly'] = 0  # Default: normal

    # Mark anomalies
    for interval in anomaly_intervals:
        start_ns = timestamp_to_unix_ns(interval['start'])
        end_ns = timestamp_to_unix_ns(interval['end'])

        # Handle cases where end < start (data errors in labels)
        if end_ns < start_ns:
            print(f"  [WARNING] Invalid interval: {interval['start']} -> {interval['end']} (end < start), skipping")
            continue

        mask = (df['ts'] >= start_ns) & (df['ts'] <= end_ns)
        n_labeled = mask.sum()

        if n_labeled > 0:
            df.loc[mask, 'anomaly'] = 1
            print(f"  Labeled {n_labeled:,} points as anomaly: {interval['start']} -> {interval['end']}")
        else:
            print(f"  [WARNING] No data found for interval: {interval['start']} -> {interval['end']}")

    return df

def compute_magnitude(df: pd.DataFrame) -> pd.DataFrame:
    """Compute magnitude of x, y, z acceleration vector"""
    df = df.copy()
    df['magnitude'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)
    return df

def downsample_data(df: pd.DataFrame, factor: int = 10) -> pd.DataFrame:
    """Downsample by taking every Nth row"""
    print(f"  Downsampling by factor {factor} ({len(df):,} -> {len(df)//factor:,} rows)")
    return df.iloc[::factor].reset_index(drop=True)

def main():
    print("="*60)
    print("Labeling Football Table Sensor Data")
    print("="*60)

    data_dir = Path("../data")

    # Load anomaly labels
    with open(data_dir / "football_anomaly_labels.json", 'r') as f:
        anomaly_data = json.load(f)

    print(f"\n[Anomaly Labels]")
    print(f"  Description: {anomaly_data['description']}")
    print(f"  Date: {anomaly_data['date']}")
    print(f"  Time range: {anomaly_data['time_range']}")
    print(f"  Number of anomalies: {anomaly_data['num_anomalies']}")

    # Load sensor data
    print(f"\n[Loading Sensor Data]")
    df_oben = pd.read_csv(data_dir / "football_oben.csv")
    df_unten = pd.read_csv(data_dir / "football_unten.csv")

    print(f"  Top sensor (oben): {len(df_oben):,} rows")
    print(f"  Bottom sensor (unten): {len(df_unten):,} rows")

    # Compute magnitude for both sensors
    print(f"\n[Computing Magnitude]")
    df_oben = compute_magnitude(df_oben)
    df_unten = compute_magnitude(df_unten)

    # Label both datasets
    print(f"\n[Labeling Top Sensor (oben)]")
    df_oben_labeled = label_data(df_oben, anomaly_data['anomalies'])

    print(f"\n[Labeling Bottom Sensor (unten)]")
    df_unten_labeled = label_data(df_unten, anomaly_data['anomalies'])

    # Check label distribution
    print(f"\n[Label Distribution]")
    print(f"  Top sensor:")
    print(f"    Normal: {(df_oben_labeled['anomaly']==0).sum():,} ({(df_oben_labeled['anomaly']==0).mean()*100:.2f}%)")
    print(f"    Anomaly: {(df_oben_labeled['anomaly']==1).sum():,} ({(df_oben_labeled['anomaly']==1).mean()*100:.2f}%)")

    print(f"  Bottom sensor:")
    print(f"    Normal: {(df_unten_labeled['anomaly']==0).sum():,} ({(df_unten_labeled['anomaly']==0).mean()*100:.2f}%)")
    print(f"    Anomaly: {(df_unten_labeled['anomaly']==1).sum():,} ({(df_unten_labeled['anomaly']==1).mean()*100:.2f}%)")

    # Downsample for manageable training (optional)
    # High-frequency data (400Hz) might be too much - downsample to 40Hz
    print(f"\n[Downsampling]")
    downsample_factor = 10
    df_oben_ds = downsample_data(df_oben_labeled, factor=downsample_factor)
    df_unten_ds = downsample_data(df_unten_labeled, factor=downsample_factor)

    # Check label preservation after downsampling
    print(f"\n[Label Distribution After Downsampling]")
    print(f"  Top sensor:")
    print(f"    Normal: {(df_oben_ds['anomaly']==0).sum():,} ({(df_oben_ds['anomaly']==0).mean()*100:.2f}%)")
    print(f"    Anomaly: {(df_oben_ds['anomaly']==1).sum():,} ({(df_oben_ds['anomaly']==1).mean()*100:.2f}%)")

    print(f"  Bottom sensor:")
    print(f"    Normal: {(df_unten_ds['anomaly']==0).sum():,} ({(df_unten_ds['anomaly']==0).mean()*100:.2f}%)")
    print(f"    Anomaly: {(df_unten_ds['anomaly']==1).sum():,} ({(df_unten_ds['anomaly']==1).mean()*100:.2f}%)")

    # Save labeled data
    print(f"\n[Saving Labeled Data]")
    df_oben_labeled.to_csv(data_dir / "football_oben_labeled.csv", index=False)
    df_unten_labeled.to_csv(data_dir / "football_unten_labeled.csv", index=False)
    print(f"  Saved full resolution labeled data")

    df_oben_ds.to_csv(data_dir / "football_oben_labeled_downsampled.csv", index=False)
    df_unten_ds.to_csv(data_dir / "football_unten_labeled_downsampled.csv", index=False)
    print(f"  Saved downsampled labeled data")

    # Create combined dataset (optional - for multi-sensor training)
    print(f"\n[Creating Combined Dataset]")

    # Merge on timestamp (approximately - they may not align perfectly)
    # For now, just concatenate features as separate channels
    # We'll train separate models for each sensor

    print("\n" + "="*60)
    print("Labeling Complete!")
    print("="*60)
    print(f"\nData files created:")
    print(f"  - football_oben_labeled.csv (full resolution)")
    print(f"  - football_unten_labeled.csv (full resolution)")
    print(f"  - football_oben_labeled_downsampled.csv (10x downsampled)")
    print(f"  - football_unten_labeled_downsampled.csv (10x downsampled)")
    print(f"\nNext Steps:")
    print(f"  1. Train LSTM model on labeled data")
    print(f"  2. Use downsampled data for faster training")
    print(f"  3. Consider using magnitude or individual x/y/z axes")
    print(f"  4. Implement semi-supervised approach (train on normal, test on anomalies)")

if __name__ == "__main__":
    main()
