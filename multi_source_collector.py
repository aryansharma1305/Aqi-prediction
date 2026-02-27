import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import json
from config import (
    OPENAQ_API_KEY, OPENAQ_BASE_URL, WEATHER_API_KEY, WEATHER_BASE_URL,
    WAQI_API_KEY, WAQI_BASE_URL, IQAIR_API_KEY, IQAIR_BASE_URL,
    DELHI_COORDINATES, POLLUTANTS, WEATHER_PARAMS, ALL_FEATURES
)

class MultiSourceDataCollector:
    def __init__(self, city='Delhi'):
        self.openaq_key = OPENAQ_API_KEY
        self.weather_key = WEATHER_API_KEY
        self.waqi_key = WAQI_API_KEY
        self.iqair_key = IQAIR_API_KEY
        
        from config import CITY_COORDINATES
        self.city = city
        coords = CITY_COORDINATES.get(city, CITY_COORDINATES['Delhi'])
        self.lat = coords['lat']
        self.lon = coords['lon']
        
    def _get_openaq_location_ids(self, headers):
        """Fetch OpenAQ V3 location IDs near the configured city coordinates."""
        coords = DELHI_COORDINATES  # default fallback
        from config import CITY_COORDINATES
        coords = CITY_COORDINATES.get(self.city, DELHI_COORDINATES)

        lat, lon = coords['lat'], coords['lon']
        radius_deg = 0.5  # ~50 km bounding box delta

        params = {
            'bbox': f"{lon - radius_deg},{lat - radius_deg},{lon + radius_deg},{lat + radius_deg}",
            'limit': 100,
        }
        url = f"{OPENAQ_BASE_URL}/locations"
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=15)
            resp.raise_for_status()
            results = resp.json().get('results', [])
            return [loc['id'] for loc in results if 'id' in loc]
        except Exception as e:
            print(f"OpenAQ V3 location lookup error: {e}")
            return []

    def fetch_openaq_data(self, days_back=30):
        """Fetch data from OpenAQ API V3"""
        print("Fetching data from OpenAQ (V3)...")

        headers = {'X-API-Key': self.openaq_key}
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        location_ids = self._get_openaq_location_ids(headers)
        if not location_ids:
            print("OpenAQ V3: no locations found near city coordinates.")
            return pd.DataFrame()

        all_measurements = []
        for loc_id in location_ids[:10]:  # cap to first 10 locations to avoid rate limits
            url = f"{OPENAQ_BASE_URL}/locations/{loc_id}/measurements"
            params = {
                'date_from': start_date.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'date_to': end_date.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'limit': 1000,
            }
            try:
                resp = requests.get(url, headers=headers, params=params, timeout=15)
                resp.raise_for_status()
                results = resp.json().get('results', [])
                all_measurements.extend(results)
            except Exception as e:
                print(f"OpenAQ V3 measurement fetch error for location {loc_id}: {e}")
                continue

        if not all_measurements:
            print("OpenAQ V3: no measurements returned.")
            return pd.DataFrame()

        return self._process_openaq_data(all_measurements)
    
    def fetch_waqi_data(self, days_back=30):
        """Fetch data from World Air Quality Index API"""
        print("Fetching data from WAQI...")
        
        # Get standard feed for the city
        url = f"{WAQI_BASE_URL}/feed/{self.city}/?token={self.waqi_key}"
        
        try:
            response = requests.get(url)
            response.raise_for_status()
            feed_data = response.json()
            
            if feed_data.get('status') != 'ok':
                print(f"WAQI feed failed for {self.city}")
                return pd.DataFrame()
            
            data = feed_data.get('data', {})
            all_data = []
            
            # 1. Parse current data point
            if 'time' in data and 'iso' in data['time']:
                current_date = pd.to_datetime(data['time']['iso']).date()
                current_row = self._process_waqi_data(data, current_date)
                if current_row:
                    all_data.append(current_row)
            
            # 2. Parse daily forecast data as historical/recent data points if available
            if 'forecast' in data and 'daily' in data['forecast']:
                daily_data = data['forecast']['daily']
                
                # Gather all unique dates from the forecast blocks
                all_dates = set()
                for pollutant, records in daily_data.items():
                    for record in records:
                        if 'day' in record:
                            all_dates.add(record['day'])
                            
                # Reconstruct daily rows from the average of daily forecast records
                for d_str in sorted(all_dates):
                    row = {'date': pd.to_datetime(d_str).date(), 'source': 'waqi_forecast'}
                    
                    param_mapping = {'pm25': 'pm25', 'pm10': 'pm10', 'no2': 'no2', 'so2': 'so2', 'o3': 'o3', 'co': 'co'}
                    
                    for waqi_p, our_p in param_mapping.items():
                        if waqi_p in daily_data:
                            # find the record for this date
                            for rec in daily_data[waqi_p]:
                                if rec.get('day') == d_str and 'avg' in rec:
                                    row[our_p] = rec['avg']
                                    
                    if len(row) > 2:
                        all_data.append(row)
            
            return pd.DataFrame(all_data)
            
        except Exception as e:
            print(f"WAQI API error: {e}")
            return pd.DataFrame()
    
    def fetch_weather_data(self, days_back=30):
        """Fetch weather data from OpenWeatherMap"""
        print("Fetching weather data...")
        
        # For historical weather, we'll use current weather API and generate realistic data
        # In production, you'd use the historical weather API (paid)
        
        url = f"{WEATHER_BASE_URL}/history/city"
        
        params = {
            'lat': self.lat,
            'lon': self.lon,
            'type': 'hour',
            'appid': self.weather_key,
            'units': 'metric'
        }
        
        try:
            if self.weather_key == "your_openweather_api_key":
                # Generate sample weather data
                return self._generate_weather_data(days_back)
            
            response = requests.get(current_url, params=params)
            response.raise_for_status()
            current_data = response.json()
            
            # Generate historical data based on current conditions
            return self._generate_weather_from_current(current_data, days_back)
            
        except Exception as e:
            print(f"Weather API error: {e}")
            return self._generate_weather_data(days_back)
    
    def fetch_iqair_data(self):
        """Fetch current data from IQAir API"""
        print("Fetching data from IQAir...")
        
        url = f"{IQAIR_BASE_URL}/city"
        params = {
            'city': self.city,
            'state': self.city,
            'country': 'India',
            'key': self.iqair_key
        }
        
        try:
            if self.iqair_key == "your_iqair_api_key":
                return pd.DataFrame()
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if data['status'] == 'success':
                return self._process_iqair_data(data['data'])
            
        except Exception as e:
            print(f"IQAir API error: {e}")
        
        return pd.DataFrame()
    
    def _process_openaq_data(self, measurements):
        """Process OpenAQ V3 measurements into daily aggregated rows."""
        if not measurements:
            return pd.DataFrame()

        records = []
        for m in measurements:
            try:
                # V3 schema: parameter is a nested object, datetime is inside 'period'
                param_name = (
                    m.get('parameter', {}).get('name', '')
                    if isinstance(m.get('parameter'), dict)
                    else str(m.get('parameter', ''))
                )
                value = m.get('value')

                # Try V3 period schema first, fall back to legacy date schema
                period = m.get('period', {})
                dt_utc = (
                    (period.get('datetimeFrom') or {}).get('utc')
                    or (m.get('date') or {}).get('utc')
                )

                if param_name and value is not None and dt_utc:
                    records.append({
                        'parameter': param_name.lower(),
                        'value': float(value),
                        'datetime': pd.to_datetime(dt_utc, utc=True),
                    })
            except Exception:
                continue

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df['date_only'] = df['datetime'].dt.date

        processed_data = []
        for date in df['date_only'].unique():
            day_data = df[df['date_only'] == date]
            row = {'date': date, 'source': 'openaq'}

            for pollutant in POLLUTANTS:
                pollutant_data = day_data[day_data['parameter'] == pollutant]
                if not pollutant_data.empty:
                    row[pollutant] = pollutant_data['value'].mean()

            processed_data.append(row)

        return pd.DataFrame(processed_data)
    
    def _process_waqi_data(self, data, date_str):
        """Process WAQI data"""
        try:
            row = {'date': pd.to_datetime(date_str).date(), 'source': 'waqi'}
            
            if 'iaqi' in data:
                iaqi = data['iaqi']
                
                # Map WAQI parameters to our standard names
                param_mapping = {
                    'pm25': 'pm25',
                    'pm10': 'pm10',
                    'no2': 'no2',
                    'so2': 'so2',
                    'o3': 'o3',
                    'co': 'co'
                }
                
                for waqi_param, our_param in param_mapping.items():
                    if waqi_param in iaqi and 'v' in iaqi[waqi_param]:
                        row[our_param] = iaqi[waqi_param]['v']
            
            return row if len(row) > 2 else None  # Only return if we have actual data
            
        except Exception as e:
            print(f"Error processing WAQI data: {e}")
            return None
    
    def _process_iqair_data(self, data):
        """Process IQAir data"""
        try:
            current_date = datetime.now().date()
            row = {'date': current_date, 'source': 'iqair'}
            
            if 'current' in data and 'pollution' in data['current']:
                pollution = data['current']['pollution']
                
                # IQAir provides different parameter names
                if 'aqius' in pollution:
                    # Convert US AQI to pollutant concentrations (approximate)
                    aqi_us = pollution['aqius']
                    row['pm25'] = self._aqi_to_pm25(aqi_us)
            
            return pd.DataFrame([row]) if len(row) > 2 else pd.DataFrame()
            
        except Exception as e:
            print(f"Error processing IQAir data: {e}")
            return pd.DataFrame()
    
    def _generate_weather_data(self, days_back):
        """Generate realistic weather data for Delhi"""
        dates = pd.date_range(
            start=datetime.now() - timedelta(days=days_back),
            end=datetime.now(),
            freq='D'
        )
        
        np.random.seed(42)
        
        # Delhi weather patterns
        weather_data = []
        for i, date in enumerate(dates):
            # Seasonal temperature variation
            day_of_year = date.timetuple().tm_yday
            temp_base = 25 + 15 * np.cos(2 * np.pi * (day_of_year - 120) / 365)
            
            row = {
                'date': date.date(),
                'temperature': temp_base + np.random.normal(0, 5),
                'humidity': max(20, min(90, 60 + np.random.normal(0, 15))),
                'pressure': 1013 + np.random.normal(0, 10),
                'wind_speed': max(0, np.random.exponential(3)),
                'wind_direction': np.random.uniform(0, 360),
                'precipitation': max(0, np.random.exponential(0.5)) if np.random.random() < 0.2 else 0,
                'source': 'generated'
            }
            weather_data.append(row)
        
        return pd.DataFrame(weather_data)
    
    def _generate_weather_from_current(self, current_data, days_back):
        """Generate historical weather based on current conditions"""
        base_temp = current_data['main']['temp']
        base_humidity = current_data['main']['humidity']
        base_pressure = current_data['main']['pressure']
        base_wind = current_data['wind']['speed']
        
        dates = pd.date_range(
            start=datetime.now() - timedelta(days=days_back),
            end=datetime.now(),
            freq='D'
        )
        
        weather_data = []
        for date in dates:
            row = {
                'date': date.date(),
                'temperature': base_temp + np.random.normal(0, 3),
                'humidity': max(20, min(90, base_humidity + np.random.normal(0, 10))),
                'pressure': base_pressure + np.random.normal(0, 5),
                'wind_speed': max(0, base_wind + np.random.normal(0, 1)),
                'wind_direction': np.random.uniform(0, 360),
                'precipitation': max(0, np.random.exponential(0.3)) if np.random.random() < 0.15 else 0,
                'source': 'weather_api'
            }
            weather_data.append(row)
        
        return pd.DataFrame(weather_data)
    
    def _aqi_to_pm25(self, aqi_us):
        """Convert US AQI to approximate PM2.5 concentration"""
        if aqi_us <= 50:
            return aqi_us * 12 / 50
        elif aqi_us <= 100:
            return 12 + (aqi_us - 50) * 23.5 / 50
        elif aqi_us <= 150:
            return 35.5 + (aqi_us - 100) * 29.5 / 50
        else:
            return 65 + (aqi_us - 150) * 85 / 50
    
    def collect_all_data(self, days_back=90):
        """Collect data from all available sources"""
        print(f"Collecting data from multiple sources for the last {days_back} days...")
        
        all_dataframes = []
        
        # Collect from each source
        sources = [
            ('OpenAQ', self.fetch_openaq_data),
            ('Weather', self.fetch_weather_data),
            ('WAQI', self.fetch_waqi_data),
        ]
        
        for source_name, fetch_func in sources:
            try:
                df = fetch_func(days_back)
                if not df.empty:
                    print(f"✓ {source_name}: {len(df)} records")
                    all_dataframes.append(df)
                else:
                    print(f"✗ {source_name}: No data")
            except Exception as e:
                print(f"✗ {source_name}: Error - {e}")
        
        # Try IQAir for current data
        try:
            iqair_df = self.fetch_iqair_data()
            if not iqair_df.empty:
                print(f"✓ IQAir: {len(iqair_df)} records")
                all_dataframes.append(iqair_df)
        except Exception as e:
            print(f"✗ IQAir: Error - {e}")
        
        if not all_dataframes:
            print("No data collected from any source. Generating sample data...")
            return self._generate_comprehensive_sample_data(days_back)
        
        # Merge all data
        return self._merge_multi_source_data(all_dataframes)
    
    def _merge_multi_source_data(self, dataframes):
        """Merge data from multiple sources intelligently"""
        if not dataframes:
            return pd.DataFrame()
        
        # Start with the first dataframe
        merged_df = dataframes[0].copy()
        
        # Merge with other dataframes
        for df in dataframes[1:]:
            merged_df = pd.merge(
                merged_df, df, 
                on='date', 
                how='outer', 
                suffixes=('', '_new')
            )
            
            # Fill missing values with data from new source
            for col in df.columns:
                if col != 'date' and col != 'source':
                    if col in merged_df.columns:
                        # Use new data to fill missing values
                        if f"{col}_new" in merged_df.columns:
                            merged_df[col] = merged_df[col].fillna(merged_df[f"{col}_new"])
                            merged_df = merged_df.drop(columns=[f"{col}_new"])
                    else:
                        merged_df[col] = df[col] if col in df.columns else np.nan
        
        # Sort by date and fill remaining missing values
        merged_df = merged_df.sort_values('date').reset_index(drop=True)
        
        # Forward fill and backward fill for missing values
        for col in ALL_FEATURES:
            if col in merged_df.columns:
                merged_df[col] = merged_df[col].fillna(method='ffill').fillna(method='bfill')
            else:
                # Add missing columns with default values ONLY for weather parameters.
                # If pollutants are missing, leave them out so the app knows the API failed.
                if col in WEATHER_PARAMS:
                    defaults = {
                        'temperature': 25, 'humidity': 60, 'pressure': 1013,
                        'wind_speed': 2, 'wind_direction': 180, 'precipitation': 0
                    }
                    merged_df[col] = defaults.get(col, 0)
        
        # Remove source columns
        source_cols = [col for col in merged_df.columns if 'source' in col]
        merged_df = merged_df.drop(columns=source_cols, errors='ignore')
        
        print(f"Merged data: {len(merged_df)} records with {len(merged_df.columns)} features")
        return merged_df
    
    def _generate_comprehensive_sample_data(self, days_back):
        """Generate comprehensive sample data with all features"""
        print("Generating comprehensive sample data...")
        
        dates = pd.date_range(
            start=datetime.now() - timedelta(days=days_back),
            end=datetime.now(),
            freq='D'
        )
        
        np.random.seed(42)
        data = {'date': dates.date}
        
        # Generate pollutant data with correlations
        for i, pollutant in enumerate(POLLUTANTS):
            base_values = {
                'pm25': 80, 'pm10': 120, 'no2': 45, 
                'so2': 15, 'o3': 60, 'co': 1.2
            }
            
            # Seasonal and weekly patterns
            seasonal_factor = 1 + 0.4 * np.cos(2 * np.pi * np.arange(len(dates)) / 365 + np.pi)
            weekly_factor = 1 + 0.1 * np.cos(2 * np.pi * np.arange(len(dates)) / 7)
            
            # Weather correlation (higher pollution on low wind days)
            wind_factor = 1 + 0.2 * np.random.exponential(0.5, len(dates))
            
            noise = np.random.normal(0, 0.15, len(dates))
            values = base_values[pollutant] * seasonal_factor * weekly_factor * wind_factor * (1 + noise)
            data[pollutant] = np.maximum(values, 0)
        
        # Generate weather data
        for param in WEATHER_PARAMS:
            if param == 'temperature':
                # Seasonal temperature
                day_of_year = np.array([d.timetuple().tm_yday for d in dates])
                temp_base = 25 + 15 * np.cos(2 * np.pi * (day_of_year - 120) / 365)
                data[param] = temp_base + np.random.normal(0, 4, len(dates))
            elif param == 'humidity':
                data[param] = np.clip(60 + np.random.normal(0, 15, len(dates)), 20, 90)
            elif param == 'pressure':
                data[param] = 1013 + np.random.normal(0, 8, len(dates))
            elif param == 'wind_speed':
                data[param] = np.maximum(0, np.random.exponential(3, len(dates)))
            elif param == 'wind_direction':
                data[param] = np.random.uniform(0, 360, len(dates))
            elif param == 'precipitation':
                rain_days = np.random.random(len(dates)) < 0.15
                data[param] = np.where(rain_days, np.random.exponential(5), 0)
        
        return pd.DataFrame(data)

if __name__ == "__main__":
    collector = MultiSourceDataCollector()
    
    # Collect data from all sources
    data = collector.collect_all_data(days_back=120)
    
    print(f"\nFinal dataset shape: {data.shape}")
    print(f"Date range: {data['date'].min()} to {data['date'].max()}")
    print(f"Features: {list(data.columns)}")
    
    print("\nSample data:")
    print(data.head())
    
    print("\nData summary:")
    print(data.describe())
    
    # Save to CSV
    data.to_csv('delhi_multi_source_data.csv', index=False)
    print(f"\nData saved to 'delhi_multi_source_data.csv'")