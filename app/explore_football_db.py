"""
Database Explorer for Football Table Data
Connects to PostgreSQL and finds the football table torque sensors
"""
import psycopg2
from datetime import datetime, timezone, timedelta
from pprint import pprint

# Database configuration - try external host first
PG_CONFIG = {
    "host": "34.13.178.206",  # External host
    "password": "DigiRomMake",
    "user": "readonly",
    "dbname": "makeathon",
    "port": 5432,
    "connect_timeout": 10
}

def explore_database():
    """Explore database to find football table data"""
    print("="*60)
    print("Connecting to PostgreSQL Database...")
    print("="*60)

    try:
        conn = psycopg2.connect(**PG_CONFIG)
        print(f"[OK] Connected to {PG_CONFIG['host']}:{PG_CONFIG['port']}\n")
    except Exception as e:
        print(f"[FAILED] Connection failed: {e}")
        print("\nTrying internal host 10.164.0.4...")
        PG_CONFIG["host"] = "10.164.0.4"
        try:
            conn = psycopg2.connect(**PG_CONFIG)
            print(f"[OK] Connected to {PG_CONFIG['host']}:{PG_CONFIG['port']}\n")
        except Exception as e2:
            print(f"[FAILED] Internal connection also failed: {e2}")
            return

    cur = conn.cursor()

    # 1. List all tables
    print("="*60)
    print("Available Tables:")
    print("="*60)
    cur.execute("""
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
        ORDER BY table_name
    """)
    tables = cur.fetchall()
    for i, (table_name,) in enumerate(tables, 1):
        print(f"{i}. {table_name}")

    print(f"\nTotal tables: {len(tables)}\n")

    # 2. Examine each table for football/kicker related data
    print("="*60)
    print("Examining Tables for Football/Kicker Data:")
    print("="*60)

    for (table_name,) in tables:
        # Get column info
        cur.execute(f"""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            ORDER BY ordinal_position
        """)
        columns = cur.fetchall()

        # Get row count
        cur.execute(f"SELECT COUNT(*) FROM {table_name}")
        row_count = cur.fetchone()[0]

        print(f"\nTable: {table_name} ({row_count:,} rows)")
        print("Columns:")
        for col_name, col_type in columns:
            print(f"  - {col_name}: {col_type}")

        # Check if this might be the football table
        column_names = [col[0].lower() for col in columns]
        if any(keyword in table_name.lower() or any(keyword in col for col in column_names)
               for keyword in ['football', 'kicker', 'foosball', 'oben', 'unten', 'sensor']):
            print("  *** POTENTIAL FOOTBALL TABLE! ***")

    # 3. Look for data in the anomaly timeframe
    print("\n" + "="*60)
    print("Searching for Data in Anomaly Timeframe:")
    print("="*60)
    print("Time range: 2025-10-29 16:29:00 - 16:46:00\n")

    local_tz = timezone(timedelta(hours=2))  # Assuming UTC+2 like in simple_db_query.py
    start_time = datetime(2025, 10, 29, 16, 29, 0, tzinfo=local_tz)
    end_time = datetime(2025, 10, 29, 16, 46, 0, tzinfo=local_tz)

    for (table_name,) in tables:
        # Check if table has a timestamp column
        cur.execute(f"""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            AND data_type LIKE '%timestamp%'
        """)
        ts_columns = cur.fetchall()

        if ts_columns:
            ts_col = ts_columns[0][0]
            try:
                cur.execute(f"""
                    SELECT COUNT(*)
                    FROM {table_name}
                    WHERE {ts_col} BETWEEN %s AND %s
                """, (start_time, end_time))
                count = cur.fetchone()[0]
                if count > 0:
                    print(f"[OK] {table_name}: {count:,} records in timeframe (ts column: {ts_col})")

                    # Show sample row
                    cur.execute(f"SELECT * FROM {table_name} WHERE {ts_col} BETWEEN %s AND %s LIMIT 1",
                                (start_time, end_time))
                    sample = cur.fetchone()
                    if sample:
                        print(f"  Sample row: {sample[:5]}...")  # First 5 columns
            except Exception as e:
                pass  # Skip tables that fail

    cur.close()
    conn.close()
    print("\n" + "="*60)
    print("Exploration Complete!")
    print("="*60)

if __name__ == "__main__":
    explore_database()
