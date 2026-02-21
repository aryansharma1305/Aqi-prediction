"""
Health Risk Classification Module
Maps AQI values to health risk categories with advisories,
sensitive-group warnings, and dominant pollutant identification.
"""

import pandas as pd
import numpy as np
from aqi_calculator import AQICalculator


# Indian National AQI health risk bands
HEALTH_RISK_TABLE = {
    'Good': {
        'aqi_range': (0, 50),
        'color': '#00E400',
        'emoji': '🟢',
        'impact': 'Minimal impact on health.',
        'advisory': 'Air quality is satisfactory. Enjoy outdoor activities.',
        'sensitive_groups': 'No precautions needed.',
        'outdoor_activity': 'All outdoor activities are safe.',
        'mask_required': False,
    },
    'Satisfactory': {
        'aqi_range': (51, 100),
        'color': '#FFFF00',
        'emoji': '🟡',
        'impact': 'Minor breathing discomfort to sensitive people.',
        'advisory': 'Air quality is acceptable. Sensitive individuals should limit prolonged outdoor exertion.',
        'sensitive_groups': 'People with respiratory issues may experience slight discomfort.',
        'outdoor_activity': 'Most outdoor activities are fine; sensitive groups should monitor.',
        'mask_required': False,
    },
    'Moderate': {
        'aqi_range': (101, 200),
        'color': '#FF7E00',
        'emoji': '🟠',
        'impact': 'Breathing discomfort to people with lung/heart disease, children, and older adults.',
        'advisory': 'Reduce prolonged outdoor exertion. Keep windows closed.',
        'sensitive_groups': 'Children, elderly, and those with respiratory/cardiac conditions should limit outdoor time.',
        'outdoor_activity': 'Limit strenuous outdoor activities. Short walks are acceptable.',
        'mask_required': True,
    },
    'Poor': {
        'aqi_range': (201, 300),
        'color': '#FF0000',
        'emoji': '🔴',
        'impact': 'Breathing discomfort on prolonged exposure. Heart disease worsening.',
        'advisory': 'Avoid outdoor activities. Use air purifiers indoors. Wear N95 mask if going out.',
        'sensitive_groups': 'Everyone may begin to experience health effects; sensitive groups face serious risk.',
        'outdoor_activity': 'Avoid outdoor exercise. Work from home if possible.',
        'mask_required': True,
    },
    'Very Poor': {
        'aqi_range': (301, 400),
        'color': '#8F3F97',
        'emoji': '🟣',
        'impact': 'Respiratory illness on prolonged exposure. Significant aggravation of heart/lung disease.',
        'advisory': 'Stay indoors. Use air purifiers. Avoid all outdoor physical activity.',
        'sensitive_groups': 'Everyone should avoid outdoor exertion. Sensitive groups at severe risk.',
        'outdoor_activity': 'No outdoor activities recommended.',
        'mask_required': True,
    },
    'Severe': {
        'aqi_range': (401, 500),
        'color': '#7E0023',
        'emoji': '⛔',
        'impact': 'Serious health effects. Premature death of seriously ill people. Emergency conditions.',
        'advisory': 'Stay indoors with air purification. Seek medical attention if feeling unwell. Avoid all outdoor exposure.',
        'sensitive_groups': 'Health emergency for all groups. Hospitalisations may increase.',
        'outdoor_activity': 'Outdoor activities prohibited. Schools and offices should consider closure.',
        'mask_required': True,
    },
}


class HealthRiskClassifier:
    """Classify AQI values into health risk categories with detailed advisories."""

    def __init__(self):
        self.aqi_calculator = AQICalculator()
        self.risk_table = HEALTH_RISK_TABLE

    def classify(self, aqi_value: float) -> dict:
        """Return full risk info dict for a given AQI value."""
        if pd.isna(aqi_value) or aqi_value < 0:
            return {'category': 'Unknown', 'color': '#808080', 'emoji': '⚪',
                    'impact': 'Insufficient data', 'advisory': 'Data unavailable.',
                    'sensitive_groups': 'N/A', 'outdoor_activity': 'N/A', 'mask_required': False}

        for category, info in self.risk_table.items():
            lo, hi = info['aqi_range']
            if lo <= aqi_value <= hi:
                return {'category': category, **info}

        # Beyond 500
        severe = self.risk_table['Severe'].copy()
        severe['category'] = 'Severe'
        return severe

    def classify_series(self, aqi_series: pd.Series) -> pd.DataFrame:
        """Classify a pandas Series of AQI values."""
        records = [self.classify(v) for v in aqi_series]
        return pd.DataFrame(records)

    def get_dominant_pollutant(self, row: dict) -> str:
        """Identify the pollutant contributing most to AQI."""
        pollutants = ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']
        sub_aqis = {}
        for p in pollutants:
            if p in row and not pd.isna(row[p]):
                sub = self.aqi_calculator.calculate_sub_aqi(p, row[p])
                if not pd.isna(sub):
                    sub_aqis[p] = sub
        if not sub_aqis:
            return 'Unknown'
        return max(sub_aqis, key=sub_aqis.get).upper()

    def add_health_risk_to_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add health risk columns to a dataframe that has an 'aqi' column."""
        df = df.copy()
        if 'aqi' not in df.columns:
            df = self.aqi_calculator.add_aqi_to_dataframe(df)

        risk_info = self.classify_series(df['aqi'])
        df['risk_category'] = risk_info['category'].values
        df['risk_color'] = risk_info['color'].values
        df['risk_emoji'] = risk_info['emoji'].values
        df['health_advisory'] = risk_info['advisory'].values
        df['mask_required'] = risk_info['mask_required'].values

        # Dominant pollutant
        dom = []
        for _, row in df.iterrows():
            dom.append(self.get_dominant_pollutant(row.to_dict()))
        df['dominant_pollutant'] = dom
        return df

    @staticmethod
    def get_risk_summary_table() -> pd.DataFrame:
        """Return a summary table of all risk categories for display."""
        rows = []
        for cat, info in HEALTH_RISK_TABLE.items():
            rows.append({
                'Category': f"{info['emoji']} {cat}",
                'AQI Range': f"{info['aqi_range'][0]}–{info['aqi_range'][1]}",
                'Health Impact': info['impact'],
                'Advisory': info['advisory'],
                'Mask': '✅ Yes' if info['mask_required'] else '❌ No',
            })
        return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Quick test
# ------------------------------------------------------------------
if __name__ == '__main__':
    clf = HealthRiskClassifier()

    for test_aqi in [25, 75, 150, 250, 350, 450]:
        info = clf.classify(test_aqi)
        print(f"AQI {test_aqi:>3d} → {info['emoji']} {info['category']:>10s}  |  {info['advisory'][:60]}...")

    print("\n=== Risk Summary Table ===")
    print(clf.get_risk_summary_table().to_string(index=False))
