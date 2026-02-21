"""
Trend Analysis Module
Provides time-series trend analysis, seasonal decomposition,
city-wise clustering, and pollutant correlation analysis.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from aqi_calculator import AQICalculator


class TrendAnalyzer:
    """Analyse AQI trends, seasonal patterns, and perform city clustering."""

    POLLUTANTS = ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']

    def __init__(self):
        self.aqi_calculator = AQICalculator()

    # ------------------------------------------------------------------
    # Moving averages & trend detection
    # ------------------------------------------------------------------
    def add_moving_averages(self, df: pd.DataFrame, windows=(7, 14, 30)) -> pd.DataFrame:
        """Add rolling-mean columns for AQI."""
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        if 'aqi' not in df.columns:
            df = self.aqi_calculator.add_aqi_to_dataframe(df)
        for w in windows:
            df[f'aqi_ma_{w}'] = df['aqi'].rolling(window=w, min_periods=1).mean()
        return df

    def detect_trend(self, df: pd.DataFrame) -> dict:
        """Use linear regression to detect overall AQI trend (increasing / decreasing / stable)."""
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        if 'aqi' not in df.columns:
            df = self.aqi_calculator.add_aqi_to_dataframe(df)

        x = np.arange(len(df))
        y = df['aqi'].values.astype(float)
        mask = ~np.isnan(y)
        if mask.sum() < 3:
            return {'direction': 'insufficient data', 'slope': 0, 'p_value': 1}

        slope, intercept, r_value, p_value, std_err = stats.linregress(x[mask], y[mask])

        if p_value > 0.05:
            direction = 'Stable'
        elif slope > 0:
            direction = 'Increasing ↑'
        else:
            direction = 'Decreasing ↓'

        return {
            'direction': direction,
            'slope': round(slope, 4),
            'r_squared': round(r_value ** 2, 4),
            'p_value': round(p_value, 6),
            'avg_daily_change': round(slope, 2),
        }

    # ------------------------------------------------------------------
    # Seasonal decomposition (simplified)
    # ------------------------------------------------------------------
    def seasonal_decompose(self, df: pd.DataFrame, period: int = 7) -> dict:
        """Simple additive seasonal decomposition into trend, seasonal, and residual."""
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        if 'aqi' not in df.columns:
            df = self.aqi_calculator.add_aqi_to_dataframe(df)

        series = df['aqi'].values.astype(float)
        n = len(series)

        # Trend: centred moving average
        trend = pd.Series(series).rolling(window=period, center=True, min_periods=1).mean().values

        # Seasonal component
        detrended = series - trend
        seasonal = np.zeros(n)
        for i in range(period):
            indices = list(range(i, n, period))
            seasonal[indices] = np.nanmean(detrended[indices])

        # Residual
        residual = series - trend - seasonal

        return {
            'dates': df['date'].values,
            'observed': series,
            'trend': trend,
            'seasonal': seasonal,
            'residual': residual,
        }

    # ------------------------------------------------------------------
    # Pollutant correlation
    # ------------------------------------------------------------------
    def pollutant_correlation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return Pearson correlation matrix between pollutants and AQI."""
        cols = [c for c in self.POLLUTANTS + ['aqi'] if c in df.columns]
        if len(cols) < 2:
            return pd.DataFrame()
        return df[cols].corr()

    # ------------------------------------------------------------------
    # Monthly & weekly aggregation
    # ------------------------------------------------------------------
    def monthly_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return monthly mean, max, min AQI."""
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        if 'aqi' not in df.columns:
            df = self.aqi_calculator.add_aqi_to_dataframe(df)
        df['month'] = df['date'].dt.month
        return df.groupby('month')['aqi'].agg(['mean', 'max', 'min']).reset_index()

    def weekly_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return day-of-week mean AQI."""
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        if 'aqi' not in df.columns:
            df = self.aqi_calculator.add_aqi_to_dataframe(df)
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        df['day_name'] = pd.Categorical(df['date'].dt.day_name(), categories=day_order, ordered=True)
        return df.groupby('day_name')['aqi'].mean().reset_index()

    # ------------------------------------------------------------------
    # City-wise clustering
    # ------------------------------------------------------------------
    def cluster_cities(self, city_data: dict, n_clusters: int = 3) -> pd.DataFrame:
        """
        Cluster cities based on their average pollution profiles.

        Parameters
        ----------
        city_data : dict
            Mapping of city name → DataFrame with pollutant columns.
        n_clusters : int
            Number of clusters.

        Returns
        -------
        pd.DataFrame with columns: city, pm25, pm10, no2, so2, o3, co, avg_aqi, cluster
        """
        profiles = []
        for city, df in city_data.items():
            df = df.copy()
            if 'aqi' not in df.columns:
                df = self.aqi_calculator.add_aqi_to_dataframe(df)
            row = {'city': city}
            for p in self.POLLUTANTS:
                row[p] = df[p].mean() if p in df.columns else 0
            row['avg_aqi'] = df['aqi'].mean() if 'aqi' in df.columns else 0
            profiles.append(row)

        profiles_df = pd.DataFrame(profiles)
        if len(profiles_df) < n_clusters:
            n_clusters = max(1, len(profiles_df))

        feature_cols = self.POLLUTANTS
        X = profiles_df[feature_cols].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        profiles_df['cluster'] = km.fit_predict(X_scaled)
        return profiles_df

    # ------------------------------------------------------------------
    # Weather–AQI correlation
    # ------------------------------------------------------------------
    def weather_aqi_correlation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return correlation between weather parameters and AQI."""
        weather_cols = ['temperature', 'humidity', 'pressure', 'wind_speed']
        available = [c for c in weather_cols + ['aqi'] if c in df.columns]
        if len(available) < 2:
            return pd.DataFrame()
        return df[available].corr()


# ------------------------------------------------------------------
# Quick test
# ------------------------------------------------------------------
if __name__ == '__main__':
    from multi_source_collector import MultiSourceDataCollector

    collector = MultiSourceDataCollector()
    data = collector.collect_all_data(days_back=120)

    analyzer = TrendAnalyzer()

    # Moving averages
    data_ma = analyzer.add_moving_averages(data)
    print("Moving averages added:", [c for c in data_ma.columns if 'ma' in c])

    # Trend
    trend = analyzer.detect_trend(data)
    print(f"\nTrend: {trend['direction']} (slope={trend['slope']}, p={trend['p_value']})")

    # Correlation
    corr = analyzer.pollutant_correlation(data)
    print("\nPollutant correlation (top row, AQI):")
    if 'aqi' in corr.index:
        print(corr.loc['aqi'])

    # Monthly
    print("\nMonthly AQI stats:")
    print(analyzer.monthly_stats(data).to_string(index=False))
