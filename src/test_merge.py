import pandas as pd
import numpy as np
from src.data.processor import load_and_process_electricity, merge_data

def test_merge():
    print("Testing merge logic...")
    
    # Mock Electricity Data
    dates = pd.date_range(start='2011-01-01', periods=24, freq='h')
    elec_df = pd.DataFrame(np.random.rand(24, 1), index=dates, columns=['load'])
    # Simulate the fix: ensure it's UTC
    if elec_df.index.tz is None:
        elec_df.index = elec_df.index.tz_localize('UTC')
    
    print(f"Electricity Index TZ: {elec_df.index.tz}")
    
    # Mock Weather Data (Open-Meteo returns UTC)
    weather_dates = pd.date_range(start='2011-01-01', periods=24, freq='h', tz='UTC')
    weather_df = pd.DataFrame(np.random.rand(24, 1), index=weather_dates, columns=['temp'])
    
    print(f"Weather Index TZ: {weather_df.index.tz}")
    
    # Try Merge
    try:
        merged = merge_data(elec_df, weather_df)
        with open("test_output.txt", "w") as f:
            f.write("Merge successful!\n")
            f.write(str(merged.head()))
        print("Merge successful!")
    except Exception as e:
        with open("test_output.txt", "w") as f:
            f.write(f"Merge failed: {e}")
        print(f"Merge failed: {e}")

if __name__ == "__main__":
    test_merge()
