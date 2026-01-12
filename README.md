# Delhi AQI Prediction System 🌫️

A comprehensive machine learning system for predicting Air Quality Index (AQI) in Delhi using LSTM neural networks and multiple data sources.

## 🎯 Project Overview

This project implements an advanced deep learning solution to predict Delhi's Air Quality Index for the next 15 days. The system combines:

- **LSTM Neural Networks** for time-series forecasting
- **Random Forest** for ensemble predictions
- **Multiple Data Sources** for reliability
- **Weather Integration** for enhanced accuracy
- **Real-time Visualization** and reporting

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run the Complete System
```bash
python main.py
```

This will:
1. ✅ Collect data from multiple APIs
2. 🧠 Train the LSTM model
3. 📈 Generate 15-day predictions
4. 📊 Create visualizations
5. 📋 Generate detailed report

## 📁 Project Structure

```
delhi-aqi-prediction/
├── main.py                    # Main application runner
├── config.py                  # Configuration and API keys
├── multi_source_collector.py  # Data collection from multiple APIs
├── enhanced_predictor.py      # Advanced LSTM + Random Forest model
├── aqi_calculator.py         # AQI calculation utilities
├── lstm_model.py             # Basic LSTM implementation
├── data_collector.py         # OpenAQ data collector
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🔧 Configuration

### API Keys Setup

1. **OpenAQ API** (Already configured):
   - Key: `05d0580f5c9eb52f0fbdea5b96a7b60dea29e1ebe15d880330a3c2bd527832a1`

2. **Optional APIs** (for enhanced data):
   - OpenWeatherMap: Get free key from [openweathermap.org](https://openweathermap.org/api)
   - WAQI: Get token from [aqicn.org](https://aqicn.org/data-platform/token/)
   - IQAir: Get key from [iqair.com](https://www.iqair.com/air-pollution-data-api)

Update `config.py` with your API keys for enhanced functionality.

## 🧠 Model Architecture

### Enhanced LSTM Network
- **3 LSTM layers** (100, 75, 50 units)
- **Batch Normalization** for stable training
- **Dropout layers** (0.3, 0.3, 0.3) for regularization
- **Dense layers** with ReLU activation
- **Huber loss** for robustness to outliers

### Ensemble Approach
- **70% LSTM** + **30% Random Forest**
- **Feature Engineering**: Lag features, moving averages, seasonal patterns
- **Weather Integration**: Temperature, humidity, wind, pressure

### Features Used
- **Pollutants**: PM2.5, PM10, NO2, SO2, O3, CO
- **Weather**: Temperature, humidity, pressure, wind speed, precipitation
- **Engineered**: Lag features, moving averages, seasonal indicators

## 📊 Model Performance

Expected performance metrics:
- **MAE**: ~15-25 AQI points
- **RMSE**: ~20-35 AQI points
- **R²**: ~0.75-0.85

## 🎨 Visualizations

The system generates:
1. **Historical AQI trends** with category backgrounds
2. **Seasonal patterns** analysis
3. **Pollutant correlations** heatmap
4. **Weather-AQI relationships**
5. **15-day predictions** with confidence intervals

## 📈 Usage Examples

### Basic Prediction
```python
from enhanced_predictor import EnhancedAQIPredictor
import pandas as pd

# Load your data
df = pd.read_csv('delhi_multi_source_data.csv')

# Initialize and train
predictor = EnhancedAQIPredictor()
history, metrics = predictor.train_ensemble(df)

# Make predictions
predictions = predictor.predict_future_ensemble(df, days=15)
print(predictions)
```

### Data Collection
```python
from multi_source_collector import MultiSourceDataCollector

collector = MultiSourceDataCollector()
data = collector.collect_all_data(days_back=120)
data.to_csv('my_aqi_data.csv', index=False)
```

## 🔍 Key Features

### Multi-Source Data Collection
- **OpenAQ**: Global air quality measurements
- **WAQI**: World Air Quality Index data
- **Weather APIs**: Meteorological data
- **Fallback**: Generated realistic data when APIs fail

### Advanced Preprocessing
- **Data cleaning** and outlier handling
- **Feature engineering** with lag and moving averages
- **Seasonal decomposition**
- **Missing value imputation**

### Robust Predictions
- **Ensemble modeling** for better accuracy
- **Confidence intervals** for uncertainty quantification
- **Category predictions** (Good, Moderate, Poor, etc.)
- **Health recommendations** based on predicted AQI

## 📋 Output Files

After running the system:
- `delhi_multi_source_data.csv` - Collected training data
- `enhanced_aqi_model_*` - Trained model files
- `aqi_analysis_dashboard.png` - Visualization dashboard
- `aqi_prediction_report.txt` - Detailed analysis report

## 🎓 For Academic Presentation

### Key Points to Highlight:
1. **Problem Statement**: Predicting AQI in dynamic urban environment
2. **Technical Innovation**: LSTM + Random Forest ensemble
3. **Data Integration**: Multiple APIs for reliability
4. **Feature Engineering**: Weather correlation and temporal patterns
5. **Practical Impact**: 15-day forecasting for public health planning

### Demo Flow:
1. Show data collection from multiple sources
2. Explain LSTM architecture and ensemble approach
3. Display model training and performance metrics
4. Present 15-day predictions with visualizations
5. Discuss practical applications and health implications

## 🚨 Troubleshooting

### Common Issues:
1. **API Limits**: System falls back to generated data
2. **Memory Issues**: Reduce sequence length in `config.py`
3. **Training Time**: Use smaller dataset or fewer epochs
4. **Dependencies**: Ensure TensorFlow 2.x is installed

### Quick Fixes:
```bash
# If TensorFlow issues
pip install tensorflow==2.13.0

# If memory issues
# Edit config.py: MODEL_CONFIG['sequence_length'] = 15

# If API issues
# System automatically uses fallback data
```

## 📚 Technical Details

### LSTM Architecture Rationale:
- **Long-term dependencies**: Captures seasonal and weekly patterns
- **Sequential nature**: Perfect for time-series AQI data
- **Non-linear relationships**: Handles complex pollutant interactions

### Ensemble Benefits:
- **Reduced overfitting**: RF complements LSTM
- **Better generalization**: Multiple model perspectives
- **Improved accuracy**: Weighted combination of predictions

### Feature Engineering Impact:
- **Lag features**: Capture temporal dependencies
- **Weather integration**: Physical correlation with pollution
- **Seasonal patterns**: Account for Delhi's climate variations

## 🏆 Project Achievements

✅ **Multi-source data integration**  
✅ **Advanced LSTM architecture**  
✅ **Ensemble modeling approach**  
✅ **15-day prediction capability**  
✅ **Comprehensive visualization**  
✅ **Automated report generation**  
✅ **Health recommendation system**  
✅ **Production-ready code structure**  

## 📞 Support

For questions or issues:
1. Check the troubleshooting section
2. Review the code comments
3. Test with smaller datasets first
4. Ensure all dependencies are installed

---

**Built for B.Tech CSE Major Project** 🎓  
*Predicting Delhi's Air Quality with Deep Learning*