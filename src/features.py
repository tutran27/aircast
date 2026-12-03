import pandas as pd
import numpy as np


from src.config import settings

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
        for window in settings.ROLLING_WINDOWS:
            col_name = f"rolling_mean_{window}"
            group[col_name] = group["pm2_5"].shift(1).rolling(window).mean()
        frames.append(group)
    return pd.concat(frames, ignore_index=True)

def add_lags(df):
    df_out = df.copy()
    for l in settings.LAGS:
        col_name = f'lag_{l}'
        df_out[col_name] = df_out.groupby("city")["pm2_5"].shift(l)
    return df_out

def add_target(df):
    df_out = df.copy()
    for target in settings.TARGETS:
        name_col = f"target_{target}"
        df_out[name_col] = df_out.groupby("city")[target].shift(-settings.HORIZON)
    return df_out

def add_all_features(df):
    df = process_data(df)
    df = add_rolling_features(df)
    df = add_lags(df)
    df = add_target(df)
    df=df.dropna()
    return df

def prepare_sequence_df(df):
    df = process_data(df)
    df = add_target(df)
    return df

def create_sequences(df, window_size=24, x_scaler=None, y_scaler=None):
    X = []
    y = []
    expected_span = pd.Timedelta(hours=window_size - 1) 
    for _, group in df.groupby('city'):
        times = group['time'].to_numpy()

        X_df, y_df = split_xy(group)
     
        X_df = (x_scaler.transform(X_df) if x_scaler is not None else X_df.to_numpy()).astype(np.float32)
        y_df = (y_scaler.transform(y_df) if y_scaler is not None else y_df.to_numpy()).astype(np.float32)
        for i in range(window_size, len(group)+1):
            if pd.Timestamp(times[i-1]) - pd.Timestamp(times[i - window_size]) != expected_span:
                continue
            xi = X_df[i-window_size:i]
            yi = y_df[i-1]
            if np.isnan(xi).any() or np.isnan(yi).any():
                continue
            X.append(xi)
            y.append(yi)
            
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def split_xy(df):
    target_col = [f"target_{col}" for col in settings.TARGETS]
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