"""
Query Football Table (Tischkicker) Sensor Data
Extracts data from both top (oben) and bottom (unten) sensors
"""
import psycopg2
import pandas as pd
from datetime import datetime, timezone
import numpy as np
from pathlib import Path

# Database configuration
PG_CONFIG = {
    "host": "34.13.178.206",
    "password": "DigiRomMake",
    "user": "readonly",
    "dbname": "makeathon",
    "port": 5432,
    "connect_timeout": 10
}

def timestamp_to_unix_ms(dt_str: str) -> int:
    """Convert ISO timestamp to Unix milliseconds"""
    dt = datetime.fromisoformat(dt_str.replace('Z', '+00:00'))
    return int(dt.timestamp() * 1000)

def timestamp_to_unix_ns(dt_str: str) -> int:
    """Convert ISO timestamp to Unix nanoseconds"""
    dt = datetime.fromisoformat(dt_str.replace('Z', '+00:00'))
    return int(dt.timestamp() * 1_000_000_000)

def detect_timestamp_format(conn):
    """Detect whether ts is milliseconds or nanoseconds"""
    print("\n" + "="*60)
    print("Detecting Timestamp Format...")
    print("="*60)

    cur = conn.cursor()
    cur.execute("SELECT ts FROM tischkicker_oben LIMIT 5")
    samples = cur.fetchall()

    print("\nSample timestamps:")
    for (ts,) in samples:
        print(f"  {ts}")
        # Convert to datetime assuming nanoseconds
        try:
            dt_ns = datetime.fromtimestamp(ts / 1_000_000_000, tz=timezone.utc)
            print(f"    As nanoseconds: {dt_ns}")
        except Exception as e:
            print(f"    Nanoseconds failed: {e}")

    # Auto-detect based on timestamp magnitude
    sample_ts = samples[0][0]

    # Nanosecond timestamps are in the order of 10^18 for year 2025
    # Millisecond timestamps are in the order of 10^12 for year 2025
    if sample_ts > 10**15:  # Likely nanoseconds
        dt_ns = datetime.fromtimestamp(sample_ts / 1_000_000_000, tz=timezone.utc)
        print(f"\n[OK] Detected format: nanoseconds (timestamp={sample_ts}, date={dt_ns})")
        return 'ns'
    else:  # Likely milliseconds
        dt_ms = datetime.fromtimestamp(sample_ts / 1000, tz=timezone.utc)
        print(f"\n[OK] Detected format: milliseconds (timestamp={sample_ts}, date={dt_ms})")
        return 'ms'

def query_football_data(table_name: str, start_ts: int, end_ts: int, conn, limit: int = None):
    """Query football table data for given time range"""
    cur = conn.cursor()

    # Count total records first
    count_query = f"""
        SELECT COUNT(*)
        FROM {table_name}
        WHERE ts BETWEEN %s AND %s
    """
    cur.execute(count_query, (start_ts, end_ts))
    total_count = cur.fetchone()[0]

    print(f"\n[{table_name}] Found {total_count:,} records in timeframe")

    if total_count == 0:
        print(f"[WARNING] No data found for {table_name}")
        return None

    # Query data
    query = f"""
        SELECT ts, x, y, z
        FROM {table_name}
        WHERE ts BETWEEN %s AND %s
        ORDER BY ts
    """

    if limit:
        query += f" LIMIT {limit}"
        print(f"[INFO] Limiting to {limit:,} records for testing")

    cur.execute(query, (start_ts, end_ts))
    data = cur.fetchall()

    # Convert to DataFrame
    df = pd.DataFrame(data, columns=['ts', 'x', 'y', 'z'])
    print(f"[OK] Loaded {len(df):,} records")

    return df

def main():
    print("="*60)
    print("Querying Football Table (Tischkicker) Sensor Data")
    print("="*60)

    # Connect to database
    try:
        conn = psycopg2.connect(**PG_CONFIG)
        print(f"[OK] Connected to {PG_CONFIG['host']}:{PG_CONFIG['port']}")
    except Exception as e:
        print(f"[FAILED] Connection failed: {e}")
        return

    # Detect timestamp format
    ts_format = detect_timestamp_format(conn)

    # Define time range based on anomaly labels
    # First and last anomaly from football_anomaly_labels.json
    start_time = "2025-10-29T16:29:00"  # Slightly before first anomaly
    end_time = "2025-10-29T16:46:00"    # Slightly after last anomaly

    if ts_format == 'ms':
        start_ts = timestamp_to_unix_ms(start_time)
        end_ts = timestamp_to_unix_ms(end_time)
    else:
        start_ts = timestamp_to_unix_ns(start_time)
        end_ts = timestamp_to_unix_ns(end_time)

    print(f"\n[Query Range]")
    print(f"  Start: {start_time} -> {start_ts}")
    print(f"  End: {end_time} -> {end_ts}")

    # Query both tables
    print("\n" + "="*60)
    print("Querying Data...")
    print("="*60)

    # For initial testing, limit to 100k records per table
    # Remove limit for full query
    df_oben = query_football_data('tischkicker_oben', start_ts, end_ts, conn, limit=None)
    df_unten = query_football_data('tischkicker_unten', start_ts, end_ts, conn, limit=None)

    conn.close()

    # Save to CSV
    data_dir = Path("../data")
    data_dir.mkdir(exist_ok=True)

    if df_oben is not None:
        output_path = data_dir / "football_oben.csv"
        df_oben.to_csv(output_path, index=False)
        print(f"\n[OK] Saved top sensor data: {output_path}")
        print(f"     Shape: {df_oben.shape}")
        print(f"     Columns: {list(df_oben.columns)}")
        print(f"     Sample:\n{df_oben.head()}")

    if df_unten is not None:
        output_path = data_dir / "football_unten.csv"
        df_unten.to_csv(output_path, index=False)
        print(f"\n[OK] Saved bottom sensor data: {output_path}")
        print(f"     Shape: {df_unten.shape}")
        print(f"     Columns: {list(df_unten.columns)}")
        print(f"     Sample:\n{df_unten.head()}")

    print("\n" + "="*60)
    print("Query Complete!")
    print("="*60)
    print(f"\nNext Steps:")
    print("  1. Analyze sensor data (x, y, z axes)")
    print("  2. Label data with provided anomaly timeframes")
    print("  3. Train LSTM model on labeled data")

if __name__ == "__main__":
    main()
