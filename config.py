# Configuration file for AQI Prediction Project
import os
from dotenv import load_dotenv

load_dotenv()

# API Configuration - Your OpenAQ API Key (ACTIVE)
OPENAQ_API_KEY = "05d0580f5c9eb52f0fbdea5b96a7b60dea29e1ebe15d880330a3c2bd527832a1"
OPENAQ_BASE_URL = "https://api.openaq.org/v2"

# Weather API (OpenWeatherMap - Get free key from openweathermap.org)
WEATHER_API_KEY = "your_openweather_api_key"  # Replace with your key for enhanced data
WEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"

# WAQI API (World Air Quality Index - Get token from aqicn.org)
WAQI_API_KEY = "your_waqi_token"  # Replace with your token for additional data
WAQI_BASE_URL = "https://api.waqi.info"

# IQAir API (Get key from iqair.com)
IQAIR_API_KEY = "your_iqair_api_key"  # Replace with your key for more data sources
IQAIR_BASE_URL = "https://api.airvisual.com/v2"

# Delhi coordinates for location filtering
DELHI_COORDINATES = {
    'lat': 28.6139,
    'lon': 77.2090,
    'radius': 50000  # 50km radius
}

# Model parameters
MODEL_CONFIG = {
    'sequence_length': 30,  # Use 30 days of data to predict next 15 days
    'prediction_days': 15,
    'lstm_units': 50,
    'dropout_rate': 0.2,
    'epochs': 100,
    'batch_size': 32,
    'validation_split': 0.2
}

# Pollutant parameters mapping
POLLUTANTS = ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']

# Weather parameters that affect AQI
WEATHER_PARAMS = ['temperature', 'humidity', 'pressure', 'wind_speed', 'wind_direction', 'precipitation']

# Combined features for model training
ALL_FEATURES = POLLUTANTS + WEATHER_PARAMS

# AQI breakpoints (Indian standards)
AQI_BREAKPOINTS = {
    'pm25': [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300), (120, 250, 301, 400), (250, float('inf'), 401, 500)],
    'pm10': [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300), (350, 430, 301, 400), (430, float('inf'), 401, 500)],
    'no2': [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300), (280, 400, 301, 400), (400, float('inf'), 401, 500)],
    'so2': [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200), (380, 800, 201, 300), (800, 1600, 301, 400), (1600, float('inf'), 401, 500)],
    'o3': [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200), (168, 208, 201, 300), (208, 748, 301, 400), (748, float('inf'), 401, 500)],
    'co': [(0, 1, 0, 50), (1, 2, 51, 100), (2, 10, 101, 200), (10, 17, 201, 300), (17, 34, 301, 400), (34, float('inf'), 401, 500)]
}