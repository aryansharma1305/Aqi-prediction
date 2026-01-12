import numpy as np
import pandas as pd
from config import AQI_BREAKPOINTS

class AQICalculator:
    def __init__(self):
        self.breakpoints = AQI_BREAKPOINTS
    
    def calculate_sub_aqi(self, pollutant, concentration):
        """Calculate sub-AQI for a specific pollutant"""
        if pollutant not in self.breakpoints:
            return np.nan
        
        if pd.isna(concentration) or concentration < 0:
            return np.nan
        
        breakpoints = self.breakpoints[pollutant]
        
        for bp_low, bp_high, aqi_low, aqi_high in breakpoints:
            if bp_low <= concentration <= bp_high:
                # Linear interpolation formula
                aqi = ((aqi_high - aqi_low) / (bp_high - bp_low)) * (concentration - bp_low) + aqi_low
                return round(aqi)
        
        # If concentration exceeds all breakpoints, return maximum AQI
        return 500
    
    def calculate_aqi(self, pollutant_data):
        """Calculate overall AQI from pollutant concentrations"""
        sub_aqis = []
        
        for pollutant in ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']:
            if pollutant in pollutant_data and not pd.isna(pollutant_data[pollutant]):
                sub_aqi = self.calculate_sub_aqi(pollutant, pollutant_data[pollutant])
                if not pd.isna(sub_aqi):
                    sub_aqis.append(sub_aqi)
        
        if not sub_aqis:
            return np.nan
        
        # Overall AQI is the maximum of all sub-AQIs
        return max(sub_aqis)
    
    def get_aqi_category(self, aqi):
        """Get AQI category and color"""
        if pd.isna(aqi):
            return "Unknown", "#808080"
        
        if aqi <= 50:
            return "Good", "#00E400"
        elif aqi <= 100:
            return "Satisfactory", "#FFFF00"
        elif aqi <= 200:
            return "Moderate", "#FF7E00"
        elif aqi <= 300:
            return "Poor", "#FF0000"
        elif aqi <= 400:
            return "Very Poor", "#8F3F97"
        else:
            return "Severe", "#7E0023"
    
    def add_aqi_to_dataframe(self, df):
        """Add AQI calculations to dataframe"""
        df = df.copy()
        
        # Calculate AQI for each row
        aqi_values = []
        categories = []
        colors = []
        
        for _, row in df.iterrows():
            aqi = self.calculate_aqi(row.to_dict())
            category, color = self.get_aqi_category(aqi)
            
            aqi_values.append(aqi)
            categories.append(category)
            colors.append(color)
        
        df['aqi'] = aqi_values
        df['aqi_category'] = categories
        df['aqi_color'] = colors
        
        return df

if __name__ == "__main__":
    # Test the AQI calculator
    calculator = AQICalculator()
    
    # Test with sample data
    test_data = {
        'pm25': 75,
        'pm10': 150,
        'no2': 60,
        'so2': 20,
        'o3': 80,
        'co': 1.5
    }
    
    aqi = calculator.calculate_aqi(test_data)
    category, color = calculator.get_aqi_category(aqi)
    
    print(f"Test pollutant concentrations: {test_data}")
    print(f"Calculated AQI: {aqi}")
    print(f"AQI Category: {category}")
    print(f"Color: {color}")