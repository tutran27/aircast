import argparse
import pandas as pd

from src.ingestion import fetch_all
from src.storage import save_df 


def backfill(start_date: str, end_date: str) -> None:
    current = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    while current <= end:
        chunk_end = min(current + pd.Timedelta(days=29), end)

        start = current.strftime("%Y-%m-%d")
        stop = chunk_end.strftime("%Y-%m-%d")

        print(f"[INFO] Fetching {start} -> {stop}")
        df = fetch_all(start, stop)
        total = save_df(df)
        print(f"[INFO] Total records saved: {total}")

        current = chunk_end + pd.Timedelta(days=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill historical weather and air quality data.")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")

    args = parser.parse_args()
    backfill(args.start, args.end)
