"""
Deep Learning and Classification Models for AQI Prediction
Implements PyTorch LSTM for sequence forecasting and Random Forest Classifier for category prediction.
"""

import numpy as np
import pandas as pd
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score
from aqi_calculator import AQICalculator

class PyTorchLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x is (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

class AQIModelComparison:
    """Train and compare LSTM (regression) and RF (classification)."""

    POLLUTANTS = ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']
    WEATHER = ['temperature', 'humidity', 'pressure', 'wind_speed']

    def __init__(self, seq_length=7):
        self.seq_length = seq_length
        self.clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        self.scaler = MinMaxScaler()
        self.feature_cols = []
        self.metrics = {}
        self.best_model_name = "LSTM"  # Default for predictions
        self.aqi_calculator = AQICalculator()
        self.label_encoder = LabelEncoder()
        
        self.lstm_model = None
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lag, rolling, and temporal features."""
        df = df.copy()

        # Ensure all required columns exist
        for col in self.POLLUTANTS:
            if col not in df.columns:
                df[col] = 50 + np.random.normal(0, 10, len(df))
        for col in self.WEATHER:
            defaults = {'temperature': 25, 'humidity': 60, 'pressure': 1013, 'wind_speed': 2}
            if col not in df.columns:
                df[col] = defaults.get(col, 0) + np.random.normal(0, 2, len(df))

        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

        # Calculate AQI if missing
        if 'aqi' not in df.columns:
            df = self.aqi_calculator.add_aqi_to_dataframe(df)

        # Temporal features
        df['day_of_year'] = df['date'].dt.dayofyear
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Pollutant ratios
        df['pm_ratio'] = df['pm25'] / (df['pm10'] + 1)
        df['nox_sox_ratio'] = df['no2'] / (df['so2'] + 1)

        # Rolling averages
        for win in [3, 7]:
            df[f'aqi_roll_{win}'] = df['aqi'].rolling(window=win).mean()
            df[f'pm25_roll_{win}'] = df['pm25'].rolling(window=win).mean()

        # Fill NaNs from rolling
        df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)
        
        # Determine AQI categories
        cats = []
        for aqi in df['aqi']:
            cat, _ = self.aqi_calculator.get_aqi_category(aqi)
            cats.append(cat)
        df['aqi_category'] = cats
            
        return df

    def _get_feature_target(self, df: pd.DataFrame):
        """Extract feature matrix X and target vectors."""
        base_features = self.POLLUTANTS + self.WEATHER
        engineered = [
            'day_of_year', 'day_of_week', 'month', 'is_weekend',
            'pm_ratio', 'nox_sox_ratio',
            'aqi_roll_3', 'aqi_roll_7',
            'pm25_roll_3', 'pm25_roll_7',
        ]
        self.feature_cols = [c for c in base_features + engineered if c in df.columns]
        X = df[self.feature_cols].values.astype(np.float32)
        y_reg = df['aqi'].values.astype(np.float32)
        
        # Fit label encoder
        y_cat = self.label_encoder.fit_transform(df['aqi_category'].values)
        
        X = np.nan_to_num(X, nan=0.0)
        y_reg = np.nan_to_num(y_reg, nan=50.0)
        return X, y_reg, y_cat

    def create_sequences(self, data, targets, seq_length):
        xs = []
        ys = []
        for i in range(len(data)-seq_length):
            x = data[i:(i+seq_length)]
            y = targets[i+seq_length]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)

    # ------------------------------------------------------------------
    # Training & evaluation
    # ------------------------------------------------------------------
    def train_all(self, df: pd.DataFrame, test_size: float = 0.2):
        """Train both LSTM and Classifier models."""
        df = self._engineer_features(df)
        X, y_reg, y_cat = self._get_feature_target(df)
        X_scaled = self.scaler.fit_transform(X)

        results = {}

        # --- Train Classifier ---
        t0 = time.time()
        X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
            X_scaled, y_cat, test_size=test_size, shuffle=False
        )
        self.clf.fit(X_train_c, y_train_c)
        y_pred_c = self.clf.predict(X_test_c)
        acc = accuracy_score(y_test_c, y_pred_c)
        f1 = f1_score(y_test_c, y_pred_c, average='weighted')
        
        results['RF Classifier'] = {
            'accuracy': acc, 'f1': f1, 'train_time': time.time() - t0,
            'type': 'classification'
        }

        # --- Train LSTM ---
        t0 = time.time()
        X_seq, y_seq = self.create_sequences(X_scaled, y_reg, self.seq_length)
        if len(X_seq) > 0:
            self.lstm_model = PyTorchLSTM(input_size=X.shape[1], hidden_size=64, num_layers=2).to(self.device)
            criterion = nn.MSELoss()
            # Lowered learning rate to prevent exploding/diverging gradients
            optimizer = optim.Adam(self.lstm_model.parameters(), lr=0.001)

            # Scale Y labels down to a 0-1 range to prevent Massive loss calculations
            target_scaler = MinMaxScaler()
            y_scaled = target_scaler.fit_transform(y_seq.reshape(-1, 1)).flatten()
            
            split_idx = int(len(X_seq) * (1 - test_size))
            X_train_seq = torch.tensor(X_seq[:split_idx], dtype=torch.float32).to(self.device)
            y_train_seq = torch.tensor(y_scaled[:split_idx], dtype=torch.float32).unsqueeze(1).to(self.device)
            X_test_seq = torch.tensor(X_seq[split_idx:], dtype=torch.float32).to(self.device)
            y_test_seq = y_seq[split_idx:]  # original raw values to test against

            epochs = 80
            self.lstm_model.train()
            train_dataset = TensorDataset(X_train_seq, y_train_seq)
            train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
            
            for epoch in range(epochs):
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = self.lstm_model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

            # Evaluate LSTM
            self.lstm_model.eval()
            with torch.no_grad():
                # Predict and inverse transform back to normal AQI scales
                y_pred_scaled = self.lstm_model(X_test_seq).cpu().numpy()
                y_pred_seq = target_scaler.inverse_transform(y_pred_scaled).flatten()
                
            mae = mean_absolute_error(y_test_seq, y_pred_seq)
            rmse = np.sqrt(mean_squared_error(y_test_seq, y_pred_seq))
            r2 = r2_score(y_test_seq, y_pred_seq)
            
            results['PyTorch LSTM'] = {
                'mae': mae, 'rmse': rmse, 'r2': r2, 'train_time': time.time() - t0,
                'type': 'regression'
            }
        else:
            results['PyTorch LSTM'] = {'mae': 0, 'rmse': 0, 'r2': 0, 'train_time': 0, 'type': 'regression'}

        self.metrics = results
        return results

    def get_feature_importance(self, model_name: str = None):
        """Return feature importance for RF Classifier."""
        if hasattr(self.clf, 'feature_importances_'):
            return pd.DataFrame({
                'feature': self.feature_cols,
                'importance': self.clf.feature_importances_
            }).sort_values('importance', ascending=False)
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict_future(self, df: pd.DataFrame, days: int = 15, model_name: str = None):
        """Generate future AQI predictions using the LSTM model in an autoregressive way."""
        if self.lstm_model is None:
            raise ValueError("LSTM model not trained yet.")

        eng_df_initial = self._engineer_features(df)
        
        last_date = pd.to_datetime(eng_df_initial['date'].iloc[-1])
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days)
        
        future_rows = []
        current_base = eng_df_initial.iloc[-1].to_dict()
        
        for date in future_dates:
            new_row = current_base.copy()
            new_row['date'] = date
            doy = date.dayofyear
            seasonal_factor = 1.0 + 0.15 * np.sin(2 * np.pi * doy / 365.0)
            
            for p in self.POLLUTANTS:
                target = min(max(current_base[p], 20), 180) * seasonal_factor
                new_row[p] = current_base[p] * 0.6 + target * 0.4 + np.random.normal(0, 5)
                new_row[p] = max(1, new_row[p])
                current_base[p] = new_row[p]
                
            future_rows.append(new_row)
            
        future_df = pd.DataFrame(future_rows)
        combined_df = pd.concat([df, future_df], ignore_index=True)
        
        eng_df = self._engineer_features(combined_df)
        
        X, _, _ = self._get_feature_target(eng_df)
        X_scaled = self.scaler.transform(X)
        
        # We predict using sequences
        predictions = []
        self.lstm_model.eval()
        
        # We need to grab Y max/min to inverse scale using the engineered DF that has AQI calculated
        target_scaler = MinMaxScaler()
        target_scaler.fit(eng_df_initial['aqi'].values.reshape(-1, 1))

        with torch.no_grad():
            for i in range(len(X_scaled) - days, len(X_scaled)):
                seq = X_scaled[i-self.seq_length:i]
                seq_t = torch.tensor(np.array([seq]), dtype=torch.float32).to(self.device)
                pred_scaled = self.lstm_model(seq_t).cpu().numpy()
                pred = target_scaler.inverse_transform(pred_scaled).item()
                predictions.append(pred)
                
        predictions = np.clip(predictions, 0, 500)
        
        result = pd.DataFrame({'date': future_dates, 'predicted_aqi': predictions})
        
        # Assign categories natively using the classifier
        X_future = X_scaled[-days:]
        cat_preds = self.clf.predict(X_future)
        cat_labels = self.label_encoder.inverse_transform(cat_preds)
        
        color_map = {
            "Good": "#00E400", "Satisfactory": "#FFFF00", 
            "Moderate": "#FF7E00", "Poor": "#FF0000", 
            "Very Poor": "#8F3F97", "Severe": "#7E0023"
        }
        cats, colors = [], []
        for cat in cat_labels:
            color = color_map.get(cat, "#000000")
            cats.append(cat)
            colors.append(color)

        result['aqi_category'] = cats
        result['aqi_color'] = colors
        return result

    def get_comparison_df(self):
        """Return a tidy DataFrame comparing models."""
        rows = []
        for name, m in self.metrics.items():
            if m['type'] == 'regression':
                rows.append({
                    'Model': name,
                    'Metric 1': f"MAE: {m['mae']:.2f}",
                    'Metric 2': f"RMSE: {m['rmse']:.2f}",
                    'Metric 3': f"R²: {m['r2']:.4f}",
                    'Train Time (s)': round(m['train_time'], 3),
                })
            else:
                rows.append({
                    'Model': name,
                    'Metric 1': f"Accuracy: {m['accuracy']:.2f}",
                    'Metric 2': f"F1-Score: {m['f1']:.2f}",
                    'Metric 3': f"-",
                    'Train Time (s)': round(m['train_time'], 3),
                })
        return pd.DataFrame(rows)

if __name__ == '__main__':
    from multi_source_collector import MultiSourceDataCollector

    collector = MultiSourceDataCollector()
    data = collector.collect_all_data(days_back=120)

    comp = AQIModelComparison()
    results = comp.train_all(data)

    print("\n=== Model Comparison ===")
    print(comp.get_comparison_df().to_string(index=False))

    preds = comp.predict_future(data, days=15)
    print("\n=== 15-Day Predictions ===")
    print(preds.to_string(index=False))
