from pathlib import Path
import pandas as pd

from src.config import DATA_PATH

def save_df(df):
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        old_df = pd.read_csv(DATA_PATH, parse_dates=['time'])
        df = pd.concat([old_df, df], ignore_index=True)
    
    df = df.drop_duplicates(subset=['time', 'city'], keep='last').sort_values(["time", "city"])

    df.to_csv(DATA_PATH, index=False)
    return len(df)
 
def load_df():
    print(f"[INFO] Loading data from {DATA_PATH}")
    return pd.read_csv(DATA_PATH, parse_dates=['time'])

if __name__ == "__main__":
    from src.ingestion import fetch_all
    df = fetch_all("2026-01-01", "2026-11-27")
    save_df(df)
    df_2 = load_df()
    print(f"[INFO] Loaded {len(df_2)} rows from {DATA_PATH}")