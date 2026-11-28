import pandas as pd
import numpy as np

from src.config import ROLLING_WINDOWS, LAGS, HORIZON, TARGETS

def process_data(df):
    frames = []
    for city, group in df.groupby("city"):
        df = group.set_index("time").asfreq("h")  
        df = df.select_dtypes(include='number').interpolate(method="time", limit=3)
        df['city'] = city
        hour = df.index.hour
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24)    
        frames.append(df.reset_index())
    return pd.concat(frames)
    
def add_rolling_features(df):
    frames = []
    for city, group in df.groupby("city"):
        group = group.copy()
        for window in ROLLING_WINDOWS:
            col_name = f"rolling_mean_{window}"
            group[col_name] = group["pm2_5"].shift(1).rolling(window).mean()
        frames.append(group)
    return pd.concat(frames, ignore_index=True)

def add_lags(df):
    df_out = df.copy()
    for l in LAGS:
        col_name = f'lag_{l}'
        df_out[col_name] = df_out.groupby("city")["pm2_5"].shift(l)
    return df_out

def add_target(df):
    df_out = df.copy()
    for target in TARGETS:
        name_col = f"target_{target}"
        df_out[name_col] = df_out.groupby("city")[target].shift(-HORIZON)
    return df_out

def add_all_features(df):
    df = process_data(df)
    df = add_rolling_features(df)
    df = add_lags(df)
    df = add_target(df)
    df=df.dropna()
    return df

def split_xy(df):
    target_col = [f"target_{col}" for col in TARGETS]
    X = df.drop(columns=["time", "city"]+target_col)
    y = df[target_col]
    return X,y

if __name__ == "__main__":

    train_path = "data/air_quality.csv"
    df = pd.read_csv(train_path, parse_dates=["time"]).sort_values(["city", "time"])
    print("================== BEFORE =================")
    print(df.shape)
    print(df.iloc[65:85, :])
    df = add_all_features(df)
    print("================== AFTER =================")
    print(df.shape)
    print(df.iloc[65:85, :])

    X, y = split_xy(df)
    print(X.head())
    print(y.head())