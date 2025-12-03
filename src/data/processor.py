import pandas as pd
import numpy as np
import os

def load_and_process_electricity(file_path):
    """
    Loads the UCI Electricity dataset (txt format), converts to datetime, and resamples to hourly.
    """
    print("Loading electricity data...")
    # The dataset is separated by semi-colons, and commas are used for decimals
    try:
        df = pd.read_csv(file_path, sep=";", decimal=",", parse_dates=[0], index_col=0, low_memory=False)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return None

    # Rename index to 'date'
    df.index.names = ['date']
    
    # Ensure index is datetime
    df.index = pd.to_datetime(df.index)
    
    # Localize to UTC if naive
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    else:
        df.index = df.index.tz_convert('UTC')
    
    # Resample to hourly (summing consumption)
    print("Resampling to hourly...")
    df_hourly = df.resample('h').sum()
    
    return df_hourly

def merge_data(energy_df, weather_df):
    """
    Merges energy dataframe with weather dataframe on the index (date).
    """
    print("Merging energy and weather data...")
    # Ensure both have datetime index
    if 'date' in weather_df.columns:
        weather_df = weather_df.set_index('date')
    
    # Join (inner join to keep only matching timestamps)
    merged_df = energy_df.join(weather_df, how='inner')
    
    return merged_df

def preprocess_data(df):
    """
    Fills missing values and performs basic cleaning.
    """
    print("Preprocessing data...")
    # Forward fill missing values for time series
    df = df.ffill().bfill()
    
    # Check for any remaining NaNs
    if df.isnull().values.any():
        print("Warning: NaNs still present after filling.")
        df = df.fillna(0) # Fallback
        
    return df

if __name__ == "__main__":
    # Test stub
    pass
