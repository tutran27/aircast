from pathlib import Path
import pandas as pd

from src.config import settings

def save_df(df):
    settings.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if settings.DATA_PATH.exists():
        old_df = pd.read_csv(settings.DATA_PATH, parse_dates=['time'])
        df = pd.concat([old_df, df], ignore_index=True)
    
    df = df.drop_duplicates(subset=['time', 'city'], keep='last').sort_values(["time", "city"])

    df.to_csv(settings.DATA_PATH, index=False)
    return len(df)
 
def load_df(path: Path | str = settings.DATA_PATH):
    print(f"[INFO] Loading data from {path}")
    df = pd.read_csv(path, parse_dates=['time'])
    df = df.sort_values(["time", "city"])
    print(f"[INFO] Loaded {len(df)} rows from {path}")
    return df

if __name__ == "__main__":
    from src.ingestion import fetch_all
    df = fetch_all("2026-01-01", "2026-11-27")
    save_df(df)
    df_2 = load_df()
    print(f"[INFO] Loaded {len(df_2)} rows from {settings.DATA_PATH}")