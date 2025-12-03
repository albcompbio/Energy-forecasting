import pandas as pd
import numpy as np
from prophet import Prophet
import lightgbm as lgb
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class PersistenceModel:
    def fit(self, X, y):
        pass
    
    def predict(self, X):
        # Predicts the last known value (naive)
        # Assuming X is a dataframe and we just want to shift
        return X.iloc[:, 0] # Placeholder, needs proper lag implementation

class ProphetModel:
    def fit(self, df):
        # Expects df with 'ds' and 'y'
        # Prophet does not support timezones
        if df['ds'].dt.tz is not None:
            df = df.copy()
            df['ds'] = df['ds'].dt.tz_localize(None)
        
        self.model = Prophet()
        self.model.fit(df)
    
    def predict(self, future_df):
        if future_df['ds'].dt.tz is not None:
            future_df = future_df.copy()
            future_df['ds'] = future_df['ds'].dt.tz_localize(None)
            
        forecast = self.model.predict(future_df)
        return forecast['yhat'].values

class LightGBMModel:
    def fit(self, X_train, y_train):
        self.model = lgb.LGBMRegressor()
        self.model.fit(X_train, y_train)
    
    def predict(self, X_test):
        return self.model.predict(X_test)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(model, train_loader, epochs=10, lr=0.001):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
