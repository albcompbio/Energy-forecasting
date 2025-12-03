import pandas as pd
import numpy as np
import torch
from src.models.baselines import ProphetModel, LightGBMModel
from src.models.foundation import ChronosWrapper
from src.evaluation.metrics import calculate_metrics
import matplotlib.pyplot as plt
import os

def load_data(filepath="data/processed/energy_weather_merged.csv"):
    df = pd.read_csv(filepath, parse_dates=['date'], index_col='date')
    return df

def run_training_and_evaluation():
    print("Loading data...")
    df = load_data()
    
    # We will forecast the total load (sum of all clients) or a specific client.
    # For simplicity, let's aggregate to total load first if it's not already.
    # The processed data has 370 columns (clients) + weather.
    # Let's pick one client or sum them up. 
    # The UCI dataset is usually client level. Let's sum them to get "Total Grid Load".
    
    # Identify energy columns (usually start with MT_)
    weather_cols = ['temperature_2m', 'relative_humidity_2m', 'cloud_cover', 'direct_radiation', 'diffuse_radiation', 'precipitation']
    energy_cols = [c for c in df.columns if c.startswith('MT_')]
    if not energy_cols:
        # Maybe the columns are just numbers or different names?
        # Let's assume all non-weather columns are energy
        energy_cols = [c for c in df.columns if c not in weather_cols]
    
    print(f"Aggregating {len(energy_cols)} clients to total load...")
    df['total_load'] = df[energy_cols].sum(axis=1)
    
    # Target series
    target_col = 'total_load'
    
    # Split Train/Test
    # Test on last 7 days (168 hours)
    test_horizon = 168
    train = df.iloc[:-test_horizon]
    test = df.iloc[-test_horizon:]
    
    print(f"Train size: {len(train)}, Test size: {len(test)}")
    
    results = {}
    
    # --- Baseline: Prophet ---
    print("\n--- Running Prophet Baseline ---")
    # Prophet requires 'ds' and 'y'
    prophet_train = train.reset_index()[['date', target_col]].rename(columns={'date': 'ds', target_col: 'y'})
    prophet_model = ProphetModel()
    prophet_model.fit(prophet_train)
    
    future = test.reset_index()[['date']].rename(columns={'date': 'ds'})
    prophet_pred = prophet_model.predict(future)
    
    metrics = calculate_metrics(test[target_col].values, prophet_pred)
    results['Prophet'] = metrics
    print(f"Prophet Metrics: {metrics}")
    
    # --- Baseline: LightGBM ---
    print("\n--- Running LightGBM Baseline ---")
    # Simple lag features for LightGBM
    def create_features(data, label=None):
        X = data.copy()
        X['hour'] = X.index.hour
        X['dayofweek'] = X.index.dayofweek
        X['month'] = X.index.month
        # Add weather features if available
        for wc in weather_cols:
            if wc in X.columns:
                X[wc] = X[wc]
        return X.drop(columns=[label] if label else [])
        
    X_train = create_features(train, target_col)
    y_train = train[target_col]
    X_test = create_features(test, target_col)
    # y_test = test[target_col]
    
    # Align columns
    X_test = X_test[X_train.columns]
    
    lgbm = LightGBMModel()
    lgbm.fit(X_train, y_train)
    lgbm_pred = lgbm.predict(X_test)
    
    metrics = calculate_metrics(test[target_col].values, lgbm_pred)
    results['LightGBM'] = metrics
    print(f"LightGBM Metrics: {metrics}")
    
    # --- Foundation: Chronos (Zero-Shot) ---
    print("\n--- Running Chronos (Zero-Shot) ---")
    try:
        chronos = ChronosWrapper(device="cpu") # Use CPU for safety
        # Chronos expects a 1D tensor of context
        context = torch.tensor(train[target_col].values[-512:]) # Use last 512 points as context
        prediction_length = test_horizon
        
        forecast = chronos.predict_zero_shot(context, prediction_length)
        
        # Forecast might be a distribution, we take median or mean
        # If wrapper returns numpy array, use it directly
        chronos_pred = forecast
        
        metrics = calculate_metrics(test[target_col].values, chronos_pred)
        results['Chronos_ZeroShot'] = metrics
        print(f"Chronos Zero-Shot Metrics: {metrics}")
    except Exception as e:
        print(f"Chronos failed: {e}")
        results['Chronos_ZeroShot'] = "Failed"

    # --- Save Results ---
    results_df = pd.DataFrame(results).T
    print("\n--- Final Results ---")
    print(results_df)
    results_df.to_csv("evaluation_results.csv")
    
    # Plot
    plt.figure(figsize=(15, 6))
    plt.plot(test.index, test[target_col], label='Actual', color='black')
    plt.plot(test.index, prophet_pred, label='Prophet', linestyle='--')
    plt.plot(test.index, lgbm_pred, label='LightGBM', linestyle='--')
    if 'Chronos_ZeroShot' in results and results['Chronos_ZeroShot'] != "Failed":
         plt.plot(test.index, chronos_pred, label='Chronos', linestyle='-')
    
    plt.legend()
    plt.title("Forecast Comparison")
    plt.savefig("forecast_comparison.png")
    print("Plot saved to forecast_comparison.png")
    
    # Save predictions for further analysis
    pred_df = test.copy()
    pred_df['Prophet'] = prophet_pred
    pred_df['LightGBM'] = lgbm_pred
    if 'Chronos_ZeroShot' in results and results['Chronos_ZeroShot'] != "Failed":
        pred_df['Chronos'] = chronos_pred
    
    pred_df.to_csv("predictions.csv")
    print("Predictions saved to predictions.csv")

if __name__ == "__main__":
    run_training_and_evaluation()
