import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

def analyze_extreme_weather(predictions_path="predictions.csv"):
    print("Loading predictions...")
    try:
        df = pd.read_csv(predictions_path, parse_dates=['date'], index_col='date')
    except FileNotFoundError:
        print("Predictions file not found. Please run training first.")
        return

    # Define extreme weather thresholds (e.g., top/bottom 10% of temperature)
    # Assuming 'temperature_2m' is in the dataframe (it was copied from test set in train.py)
    if 'temperature_2m' not in df.columns:
        print("Temperature data not found in predictions.")
        return

    temp = df['temperature_2m']
    high_temp_thresh = temp.quantile(0.90)
    low_temp_thresh = temp.quantile(0.10)
    
    print(f"High Temp Threshold (>90%): {high_temp_thresh:.2f}")
    print(f"Low Temp Threshold (<10%): {low_temp_thresh:.2f}")
    
    extreme_high = df[df['temperature_2m'] > high_temp_thresh]
    extreme_low = df[df['temperature_2m'] < low_temp_thresh]
    normal = df[(df['temperature_2m'] <= high_temp_thresh) & (df['temperature_2m'] >= low_temp_thresh)]
    
    print(f"Extreme High Days: {len(extreme_high)}")
    print(f"Extreme Low Days: {len(extreme_low)}")
    print(f"Normal Days: {len(normal)}")
    
    models = ['Prophet', 'LightGBM', 'Chronos']
    results = {}
    
    for model in models:
        if model not in df.columns:
            continue
            
        mae_high = mean_absolute_error(extreme_high['total_load'], extreme_high[model]) if not extreme_high.empty else np.nan
        mae_low = mean_absolute_error(extreme_low['total_load'], extreme_low[model]) if not extreme_low.empty else np.nan
        mae_normal = mean_absolute_error(normal['total_load'], normal[model]) if not normal.empty else np.nan
        
        results[model] = {
            'MAE_High_Temp': mae_high,
            'MAE_Low_Temp': mae_low,
            'MAE_Normal': mae_normal
        }
        
    results_df = pd.DataFrame(results).T
    print("\n--- Extreme Weather Analysis (MAE) ---")
    print(results_df)
    results_df.to_csv("extreme_weather_analysis.csv")
    
    # Plotting
    results_df.plot(kind='bar', figsize=(10, 6))
    plt.title("Model Error (MAE) by Weather Condition")
    plt.ylabel("MAE")
    plt.tight_layout()
    plt.savefig("extreme_weather_analysis.png")
    print("Plot saved to extreme_weather_analysis.png")

if __name__ == "__main__":
    analyze_extreme_weather()
