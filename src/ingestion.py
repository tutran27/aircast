import __main__
import pandas as pd
import requests

from src.config import settings

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def fetch_data(url, lat, lon, start_date, end_date, features):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(features),
        "timezone": "Asia/Ho_Chi_Minh",
    }
    if url == WEATHER_URL:
        params["models"] = "era5"

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()

    df = pd.DataFrame(response.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def fetch_city(city, start_date, end_date):
    lat, lon = settings.CITIES[city]
    weather = fetch_data(WEATHER_URL, lat, lon, start_date, end_date, settings.WEATHER_FEATURES)
    air = fetch_data(AIR_URL, lat, lon, start_date, end_date, settings.AIR_FEATURES)

    df = weather.merge(air, on="time", how="inner", validate="one_to_one")
    df["city"] = city
    return df


def fetch_all(start_date, end_date):
    frames = []
    for city in settings.CITIES:
        frames.append(fetch_city(city, start_date, end_date))
    return pd.concat(frames, ignore_index=True)


if __name__=="__main__":
    df = fetch_all("2026-01-01","2026-11-27")
    print(f"=============== HEAD ==============")
    print(df.head(20))
    print("================ INFO ============")
    print(df.info())
    print("================ DESCRIBE ==============")
    print(df.describe())
    print("================ NULL ==============")
    print(df.isnull().sum())    
    print("================ SHAPE ==============")
    print(df.shape)
