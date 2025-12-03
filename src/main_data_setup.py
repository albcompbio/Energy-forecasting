import os
import pandas as pd
from src.data.loader import download_uci_electricity, fetch_weather_data
from src.data.processor import load_and_process_electricity, merge_data, preprocess_data

def main():
    # 1. Download Electricity Data
    print("--- Step 1: Downloading Electricity Data ---")
    elec_file = download_uci_electricity()
    if not elec_file:
        print("Failed to download electricity data.")
        return

    # 2. Process Electricity Data
    print("\n--- Step 2: Processing Electricity Data ---")
    elec_df = load_and_process_electricity(elec_file)
    if elec_df is None:
        return
    
    print(f"Electricity data shape: {elec_df.shape}")
    print(f"Date range: {elec_df.index.min()} to {elec_df.index.max()}")

    # 3. Fetch Weather Data
    # Using Lisbon, Portugal coordinates as the dataset is likely Portuguese
    lat, lon = 38.7223, -9.1393
    start_date = elec_df.index.min().strftime('%Y-%m-%d')
    end_date = elec_df.index.max().strftime('%Y-%m-%d')
    
    print(f"\n--- Step 3: Fetching Weather Data ({start_date} to {end_date}) ---")
    weather_df = fetch_weather_data(lat, lon, start_date, end_date)
    print(f"Weather data shape: {weather_df.shape}")

    # 4. Merge and Preprocess
    print("\n--- Step 4: Merging and Preprocessing ---")
    merged_df = merge_data(elec_df, weather_df)
    final_df = preprocess_data(merged_df)
    
    print(f"Final merged data shape: {final_df.shape}")
    
    # 5. Save
    os.makedirs("data/processed", exist_ok=True)
    output_path = "data/processed/energy_weather_merged.csv"
    final_df.to_csv(output_path)
    print(f"\nData saved to {output_path}")

if __name__ == "__main__":
    main()
