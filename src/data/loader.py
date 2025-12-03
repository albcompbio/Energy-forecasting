import os
import requests
import zipfile
import io
import pandas as pd
import openmeteo_requests
import requests_cache
from retry_requests import retry

def download_uci_electricity(save_path="data/electricity"):
    """
    Downloads the UCI Electricity Load Dataset from the direct URL.
    """
    # New URL found via search
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip"
    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, "LD2011_2014.txt")
    
    if os.path.exists(file_path):
        print(f"File already exists at {file_path}")
        return file_path

    print(f"Downloading UCI Electricity Dataset from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            z.extractall(save_path)
        print("Download complete.")
        return file_path
    except Exception as e:
        print(f"Failed to download data: {e}")
        return None

def fetch_weather_data(latitude, longitude, start_date, end_date):
    """
    Fetches historical weather data from Open-Meteo API.
    """
    # Setup the Open-Meteo API client with cache and retry on error
    cache_session = requests_cache.CachedSession('.cache', expire_after = 3600)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["temperature_2m", "relative_humidity_2m", "cloud_cover", "direct_radiation", "diffuse_radiation", "precipitation"],
        "timezone": "UTC"
    }
    
    print(f"Fetching weather data for {latitude}, {longitude} from {start_date} to {end_date}...")
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]

    # Process hourly data
    hourly = response.Hourly()
    hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
    hourly_relative_humidity_2m = hourly.Variables(1).ValuesAsNumpy()
    hourly_cloud_cover = hourly.Variables(2).ValuesAsNumpy()
    hourly_direct_radiation = hourly.Variables(3).ValuesAsNumpy()
    hourly_diffuse_radiation = hourly.Variables(4).ValuesAsNumpy()
    hourly_precipitation = hourly.Variables(5).ValuesAsNumpy()

    hourly_data = {"date": pd.date_range(
        start = pd.to_datetime(hourly.Time(), unit = "s", utc = True),
        end = pd.to_datetime(hourly.TimeEnd(), unit = "s", utc = True),
        freq = pd.Timedelta(seconds = hourly.Interval()),
        inclusive = "left"
    )}
    hourly_data["temperature_2m"] = hourly_temperature_2m
    hourly_data["relative_humidity_2m"] = hourly_relative_humidity_2m
    hourly_data["cloud_cover"] = hourly_cloud_cover
    hourly_data["direct_radiation"] = hourly_direct_radiation
    hourly_data["diffuse_radiation"] = hourly_diffuse_radiation
    hourly_data["precipitation"] = hourly_precipitation

    weather_df = pd.DataFrame(data = hourly_data)
    return weather_df

def fetch_live_weather_forecast(latitude=38.72, longitude=-9.13, days=3):
    """
    Fetches weather forecast for the next 'days' from Open-Meteo API.
    Default location: Lisbon (approximate for UCI dataset).
    """
    print(f"Fetching live weather forecast for {days} days...")
    
    # Open-Meteo Forecast API endpoint
    url = "https://api.open-meteo.com/v1/forecast"
    
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ["temperature_2m", "relative_humidity_2m", "cloud_cover", "direct_radiation", "diffuse_radiation", "precipitation"],
        "forecast_days": days,
        "timezone": "UTC"
    }
    
    try:
        # We can use the same retry session logic or just simple requests for now
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Process hourly data
        hourly = data['hourly']
        df = pd.DataFrame(hourly)
        
        # Handle time
        df['date'] = pd.to_datetime(df['time'])
        df = df.set_index('date')
        df = df.drop(columns=['time'])
        
        # Ensure numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
        return df
        
    except Exception as e:
        print(f"Failed to fetch live forecast: {e}")
        return None

if __name__ == "__main__":
    # Test the loader
    download_uci_electricity()
    # Example: London coordinates, 2012
    df = fetch_weather_data(51.5074, -0.1278, "2012-01-01", "2012-01-05")
    print(df.head())
