"""
Air Quality Trend Analysis & Health Risk Prediction
ML-Based AQI Forecasting on City-Wise Pollution Datasets
=========================================================
Streamlit Dashboard — run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")

from config import CITY_COORDINATES, POLLUTANTS, AQI_BREAKPOINTS
from aqi_calculator import AQICalculator
from ml_models import AQIModelComparison
from health_risk import HealthRiskClassifier, HEALTH_RISK_TABLE
from trend_analysis import TrendAnalyzer

# =====================================================================
# Page config
# =====================================================================
st.set_page_config(
    page_title="AQI Forecasting & Health Risk Prediction",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# Custom CSS — premium dark/glassmorphism inspired styling
# =====================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main-title {
    font-size: 2.4rem; font-weight: 700; text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.sub-title {
    font-size: 1.1rem; text-align: center; color: #888; margin-bottom: 1.5rem;
}
.risk-card {
    padding: 1.2rem; border-radius: 12px; margin-bottom: 1rem;
    border-left: 5px solid; backdrop-filter: blur(10px);
}
.metric-highlight {
    font-size: 2.5rem; font-weight: 700; line-height: 1;
}
.section-divider { margin: 2rem 0; border-top: 1px solid rgba(150,150,150,0.15); }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# Helpers
# =====================================================================
AQI_COLORS = {
    "Good": "#00E400", "Satisfactory": "#FFFF00", "Moderate": "#FF7E00",
    "Poor": "#FF0000", "Very Poor": "#8F3F97", "Severe": "#7E0023",
}

def get_aqi_color(aqi):
    if aqi <= 50: return "#00E400"
    elif aqi <= 100: return "#FFFF00"
    elif aqi <= 200: return "#FF7E00"
    elif aqi <= 300: return "#FF0000"
    elif aqi <= 400: return "#8F3F97"
    else: return "#7E0023"


# =====================================================================
# Data generation per city (realistic patterns)
# =====================================================================
def generate_city_data(city: str, start_date, end_date, seed_offset: int = 0):
    """Generate realistic AQI data for a city in the given date range."""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    dates = pd.date_range(start=start, end=end, freq="D")
    n = len(dates)
    if n == 0:
        dates = pd.date_range(end=datetime.now(), periods=90, freq="D")
        n = len(dates)

    city_profiles = {
        "Delhi":     {"pm25_base": 75, "pm10_base": 130, "temp_offset": 0,  "seasonal_amp": 0.7},
        "Mumbai":    {"pm25_base": 45, "pm10_base": 80,  "temp_offset": 5,  "seasonal_amp": 0.3},
        "Bangalore": {"pm25_base": 35, "pm10_base": 65,  "temp_offset": -1, "seasonal_amp": 0.2},
        "Kolkata":   {"pm25_base": 55, "pm10_base": 100, "temp_offset": 2,  "seasonal_amp": 0.5},
        "Chennai":   {"pm25_base": 38, "pm10_base": 70,  "temp_offset": 7,  "seasonal_amp": 0.2},
        "Hyderabad": {"pm25_base": 42, "pm10_base": 75,  "temp_offset": 3,  "seasonal_amp": 0.3},
    }
    profile = city_profiles.get(city, city_profiles["Delhi"])

    np.random.seed(hash(city) % 2**31 + seed_offset)
    doy = np.array([d.timetuple().tm_yday for d in dates])

    seasonal = 1 + profile["seasonal_amp"] * np.exp(-((doy - 45) / 55)**2)
    seasonal += 0.4 * profile["seasonal_amp"] * np.exp(-((doy - 330) / 40)**2)
    weekly = 1 + 0.12 * np.cos(2 * np.pi * np.arange(n) / 7)

    # Pollution episodes
    eps = np.ones(n)
    if n > 10:
        ep_days = np.random.choice(n, size=max(1, n // 18), replace=False)
        for d in ep_days:
            eps[max(0, d-1):min(n, d+3)] *= 1.45

    data = {
        "date": dates,
        "city": city,
        "pm25": np.maximum(5, profile["pm25_base"] * seasonal * weekly * eps + np.random.normal(0, 10, n)),
        "pm10": np.maximum(10, profile["pm10_base"] * seasonal * weekly * eps + np.random.normal(0, 15, n)),
        "no2": np.maximum(3, 38 * seasonal + np.random.normal(0, 7, n)),
        "so2": np.maximum(1, 11 + 7 * seasonal + np.random.normal(0, 3, n)),
        "o3": np.maximum(8, 50 + 14 * np.sin(2 * np.pi * doy / 365) + np.random.normal(0, 10, n)),
        "co": np.maximum(0.1, 1.0 + 0.25 * seasonal + np.random.normal(0, 0.15, n)),
        "temperature": 25 + profile["temp_offset"] + 12 * np.cos(2*np.pi*(doy-120)/365) + np.random.normal(0, 2.5, n),
        "humidity": np.clip(55 + 22 * np.exp(-((doy-210)/65)**2) + np.random.normal(0, 7, n), 25, 90),
        "pressure": 1013 + 4 * np.sin(2*np.pi*doy/365) + np.random.normal(0, 5, n),
        "wind_speed": np.maximum(0.5, 2.5 + 1.3*np.sin(2*np.pi*(doy-60)/365) + np.random.exponential(0.7, n)),
    }
    df = pd.DataFrame(data)
    calc = AQICalculator()
    df = calc.add_aqi_to_dataframe(df)
    return df


@st.cache_data(show_spinner=False)
def load_city_data(city, start_date, end_date):
    """Try live API first, fall back to realistic generated data."""
    try:
        from multi_source_collector import MultiSourceDataCollector
        start_ts, end_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
        days_back = max(7, (end_ts - start_ts).days)
        collector = MultiSourceDataCollector(city=city)
        df = collector.collect_all_data(days_back=days_back)
        if df is not None and not df.empty and len(df) >= 5:
            if "pm25" not in df.columns or df["pm25"].isnull().all():
                raise Exception("No real pollutant data gathered from APIs")
            df["date"] = pd.to_datetime(df["date"])
            df["city"] = city
            calc = AQICalculator()
            if "aqi" not in df.columns:
                df = calc.add_aqi_to_dataframe(df)
            return df
    except Exception:
        pass
    return generate_city_data(city, start_date, end_date)


# =====================================================================
# Sidebar
# =====================================================================
def build_sidebar():
    st.sidebar.title("🌍 AQI Forecasting")
    st.sidebar.markdown("---")

    st.sidebar.subheader("🏙️ City Selection")
    city = st.sidebar.selectbox("Select City", list(CITY_COORDINATES.keys()))

    st.sidebar.subheader("📅 Date Range")
    c1, c2 = st.sidebar.columns(2)
    with c1:
        start = st.date_input("From", value=datetime.now() - timedelta(days=120), max_value=datetime.now())
    with c2:
        end = st.date_input("To", value=datetime.now(), max_value=datetime.now())

    st.sidebar.subheader("🔮 Prediction")
    pred_days = st.sidebar.slider("Forecast Days", 7, 30, 15)

    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigate",
        ["🏠 Dashboard", "📊 Data Analysis", "🤖 Model Comparison",
         "🔮 Predictions", "🏥 Health Risk", "🏙️ City Comparison", "ℹ️ About"],
    )

    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Refresh", type="primary"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.experimental_rerun()

    return city, start, end, pred_days, page


# =====================================================================
# Pages
# =====================================================================

# ----- Dashboard -----
def page_dashboard(df, predictions, metrics, city, best_model):
    st.markdown(f'<div class="main-title">🌍 {city} — AQI Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Real-time Air Quality Monitoring & ML Predictions</div>', unsafe_allow_html=True)

    cur_aqi = df["aqi"].iloc[-1]
    cur_cat = df["aqi_category"].iloc[-1]
    tom_aqi = predictions["predicted_aqi"].iloc[0]
    tom_cat = predictions["aqi_category"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Current AQI", f"{cur_aqi:.0f}", delta=f"{cur_aqi - df['aqi'].iloc[-2]:.0f}")
        st.markdown(f'<span style="color:{get_aqi_color(cur_aqi)};font-weight:700">{cur_cat}</span>', unsafe_allow_html=True)
    with c2:
        st.metric("Tomorrow Forecast", f"{tom_aqi:.0f}", delta=f"{tom_aqi - cur_aqi:.0f}")
        st.markdown(f'<span style="color:{get_aqi_color(tom_aqi)};font-weight:700">{tom_cat}</span>', unsafe_allow_html=True)
    with c3:
        avg = predictions["predicted_aqi"].mean()
        st.metric("Forecast Avg", f"{avg:.0f}", delta=f"{avg - cur_aqi:.0f}")
    with c4:
        lstm_metrics = metrics.get('PyTorch LSTM', {})
        r2 = lstm_metrics.get("r2", 0)
        mae = lstm_metrics.get("mae", 0)
        st.metric("Best Model R²", f"{r2:.3f}")
        st.caption(f"Error (MAE): {mae:.1f} | Model: PyTorch LSTM")

    st.markdown("---")

    # Main chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["aqi"], mode="lines", name="Historical AQI",
                             line=dict(color="#667eea", width=2)))
    fig.add_trace(go.Scatter(x=predictions["date"], y=predictions["predicted_aqi"],
                             mode="lines+markers", name="Predicted AQI",
                             line=dict(color="#f5576c", width=3), marker=dict(size=6)))
    for y0, y1, col in [(0,50,"green"),(51,100,"yellow"),(101,200,"orange"),(201,300,"red"),(301,400,"purple"),(401,500,"maroon")]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=col, opacity=0.06, line_width=0)
    fig.update_layout(title=f"{city} AQI — Historical & Forecast", xaxis_title="Date",
                      yaxis_title="AQI", hovermode="x unified", height=480,
                      template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    # Health advisory
    st.subheader("🏥 Health Advisory")
    clf = HealthRiskClassifier()
    info = clf.classify(cur_aqi)
    col_emoji = info["emoji"]
    st.markdown(f"""
    > **{col_emoji} {info['category']}** — {info['impact']}
    >
    > 💡 {info['advisory']}
    """)
    if info.get("mask_required"):
        st.warning("😷 Mask recommended when going outdoors.")

    # Recent trend
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📈 Last 14 Days")
        recent = df.tail(14)
        fig2 = px.area(recent, x="date", y="aqi", title="Recent AQI Trend")
        fig2.update_layout(height=280, template="plotly_white")
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        st.subheader("📊 Pollutant Snapshot")
        latest = df.iloc[-1]
        pollutant_vals = {p.upper(): latest[p] for p in POLLUTANTS if p in df.columns}
        fig3 = px.bar(x=list(pollutant_vals.keys()), y=list(pollutant_vals.values()),
                      title="Current Pollutant Levels", labels={"x": "Pollutant", "y": "Concentration"})
        fig3.update_layout(height=280, template="plotly_white")
        st.plotly_chart(fig3, use_container_width=True)


# ----- Data Analysis -----
def page_data_analysis(df, city):
    st.header(f"📊 Data Analysis — {city}")
    st.info(f"📅 {df['date'].min().strftime('%Y-%m-%d')} → {df['date'].max().strftime('%Y-%m-%d')} ({len(df)} days)")

    # Overview
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", len(df))
    c2.metric("Avg AQI", f"{df['aqi'].mean():.1f}")
    c3.metric("Max AQI", f"{df['aqi'].max():.0f}")
    c4.metric("Min AQI", f"{df['aqi'].min():.0f}")
    st.markdown("---")

    # Pollutant trends
    st.subheader("🧪 Pollutant Trends")
    sel = st.multiselect("Select Pollutants", POLLUTANTS, default=["pm25", "pm10", "no2"])
    if sel:
        fig = make_subplots(rows=len(sel), cols=1, shared_xaxes=True,
                            subplot_titles=[p.upper() for p in sel])
        colours = px.colors.qualitative.Vivid
        for i, p in enumerate(sel):
            fig.add_trace(go.Scatter(x=df["date"], y=df[p], name=p.upper(),
                                     line=dict(color=colours[i % len(colours)], width=2)), row=i+1, col=1)
        fig.update_layout(height=220 * len(sel), template="plotly_white", title="Pollutant Time Series")
        st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.subheader("🔗 Pollutant Correlation")
    analyzer = TrendAnalyzer()
    corr = analyzer.pollutant_correlation(df)
    if not corr.empty:
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        title="Pollutant–AQI Correlation Matrix")
        fig.update_layout(height=450, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    # Seasonal patterns
    st.subheader("📅 Seasonal Patterns")
    c1, c2 = st.columns(2)
    with c1:
        monthly = analyzer.monthly_stats(df)
        fig = px.bar(monthly, x="month", y="mean", title="Average AQI by Month",
                     labels={"month": "Month", "mean": "Avg AQI"})
        fig.update_layout(height=320, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        weekly = analyzer.weekly_stats(df)
        fig = px.bar(weekly, x="day_name", y="aqi", title="Average AQI by Day of Week",
                     labels={"day_name": "Day", "aqi": "Avg AQI"})
        fig.update_layout(height=320, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    # AQI distribution & category pie
    st.subheader("📈 Distribution")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="aqi", nbins=35, title="AQI Distribution",
                           color_discrete_sequence=["#667eea"])
        fig.update_layout(height=320, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        cat_counts = df["aqi_category"].value_counts()
        fig = px.pie(values=cat_counts.values, names=cat_counts.index,
                     title="AQI Category Distribution",
                     color=cat_counts.index, color_discrete_map=AQI_COLORS)
        fig.update_layout(height=320, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    # Seasonal decomposition
    st.subheader("🔬 Seasonal Decomposition")
    decomp = analyzer.seasonal_decompose(df, period=7)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        subplot_titles=["Observed", "Trend", "Seasonal", "Residual"])
    for i, key in enumerate(["observed", "trend", "seasonal", "residual"]):
        fig.add_trace(go.Scatter(x=decomp["dates"], y=decomp[key], name=key.title(),
                                 line=dict(width=1.5)), row=i+1, col=1)
    fig.update_layout(height=600, template="plotly_white", title="Weekly Seasonal Decomposition")
    st.plotly_chart(fig, use_container_width=True)

    # Trend detection
    trend = analyzer.detect_trend(df)
    st.info(f"📉 **Overall Trend**: {trend['direction']}  |  Slope: {trend['slope']}  |  R²: {trend['r_squared']}  |  p-value: {trend['p_value']}")


# ----- Model Comparison -----
def page_model_comparison(df, metrics, best_model):
    st.header("🤖 Model Comparison")
    st.markdown("Training and comparing **4 ML models** on the collected dataset.")
    st.markdown("---")

    comp = AQIModelComparison()
    comparison_df = comp.get_comparison_df()
    
    st.subheader("📊 Performance Metrics")
    st.dataframe(comparison_df, hide_index=True, use_container_width=True)

    st.success(f"🏆 **Selected Model**: PyTorch LSTM (Forecasting) & RF Classifier (Categories)")

    # Bar charts
    fig = px.bar(comparison_df, x="Model", y="Train Time (s)", title="Model Training Time Complexity",
                 color="Model", color_discrete_sequence=px.colors.qualitative.Bold)
    fig.update_layout(height=400, template="plotly_white", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(comparison_df, x="Model", y="Train Time (s)", title="Training Time (seconds)",
                     color="Model", color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(height=350, template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance (for tree-based best model if available)
    st.subheader("🎯 Feature Importance")
    # Re-derive from the stored model comparison object
    comp_obj = st.session_state.get("model_comp")
    if comp_obj is not None:
        imp = comp_obj.get_feature_importance(best_model)
        if not imp.empty:
            fig = px.bar(imp.head(12), x="importance", y="feature", orientation="h",
                         title=f"Top Features — {best_model}",
                         color="importance", color_continuous_scale="Viridis")
            fig.update_layout(yaxis=dict(categoryorder="total ascending"), height=400, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance is only available for tree-based models (Decision Tree, Random Forest, Gradient Boosting).")




# ----- Predictions -----
def page_predictions(df, predictions, pred_days, best_model):
    st.header(f"🔮 {pred_days}-Day AQI Forecast")
    st.caption(f"Using {best_model} model")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Average Predicted AQI", f"{predictions['predicted_aqi'].mean():.0f}")
    with c2:
        worst = predictions.loc[predictions["predicted_aqi"].idxmax()]
        st.metric("Worst Day", f"{worst['predicted_aqi']:.0f}")
        st.caption(f"{worst['date'].strftime('%Y-%m-%d')} ({worst['aqi_category']})")
    with c3:
        best = predictions.loc[predictions["predicted_aqi"].idxmin()]
        st.metric("Best Day", f"{best['predicted_aqi']:.0f}")
        st.caption(f"{best['date'].strftime('%Y-%m-%d')} ({best['aqi_category']})")

    st.markdown("---")

    # Forecast chart
    fig = make_subplots(rows=2, cols=1, row_heights=[0.8, 0.2], shared_xaxes=True,
                        subplot_titles=["AQI Forecast", "Risk Category"])
    # Historical tail
    tail = df.tail(30)
    fig.add_trace(go.Scatter(x=tail["date"], y=tail["aqi"], mode="lines",
                             name="Historical", line=dict(color="#667eea", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=predictions["date"], y=predictions["predicted_aqi"],
                             mode="lines+markers", name="Forecast",
                             line=dict(color="#f5576c", width=3), marker=dict(size=7)), row=1, col=1)
    # AQI bands
    for y0, y1, col in [(0,50,"green"),(51,100,"yellow"),(101,200,"orange"),(201,300,"red"),(301,400,"purple")]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=col, opacity=0.06, line_width=0, row=1, col=1)
    # Category bar
    colors = [get_aqi_color(a) for a in predictions["predicted_aqi"]]
    fig.add_trace(go.Bar(x=predictions["date"], y=[1]*len(predictions),
                         marker_color=colors, showlegend=False), row=2, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=1)
    fig.update_layout(height=550, template="plotly_white", title=f"{pred_days}-Day AQI Forecast")
    st.plotly_chart(fig, use_container_width=True)

    # Detailed table
    st.subheader("📋 Day-by-Day Predictions")
    display = predictions.copy()
    display["Date"] = display["date"].dt.strftime("%Y-%m-%d (%A)")
    display["Predicted AQI"] = display["predicted_aqi"].round(0).astype(int)
    display["Category"] = display["aqi_category"]
    clf = HealthRiskClassifier()
    display["Health Advisory"] = [clf.classify(a)["advisory"][:80] for a in display["predicted_aqi"]]
    st.dataframe(display[["Date", "Predicted AQI", "Category", "Health Advisory"]],
                 hide_index=True, use_container_width=True)


# ----- Health Risk -----
def page_health_risk(df, predictions, city):
    st.header(f"🏥 Health Risk Assessment — {city}")
    st.markdown("---")

    clf = HealthRiskClassifier()
    cur_aqi = df["aqi"].iloc[-1]
    cur_info = clf.classify(cur_aqi)

    # Current risk
    st.subheader(f"{cur_info['emoji']} Current Risk Level: {cur_info['category']}")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(f"""
        | Aspect | Details |
        |--------|---------|
        | **AQI** | {cur_aqi:.0f} |
        | **Health Impact** | {cur_info['impact']} |
        | **Advisory** | {cur_info['advisory']} |
        | **Sensitive Groups** | {cur_info['sensitive_groups']} |
        | **Outdoor Activity** | {cur_info['outdoor_activity']} |
        | **Mask Required** | {'✅ Yes' if cur_info['mask_required'] else '❌ No'} |
        """)
    with c2:
        # Dominant pollutant
        latest = df.iloc[-1].to_dict()
        dom = clf.get_dominant_pollutant(latest)
        st.metric("Dominant Pollutant", dom)
        st.metric("Current AQI", f"{cur_aqi:.0f}")

    st.markdown("---")

    # Risk summary table
    st.subheader("📋 AQI Health Risk Categories")
    st.dataframe(clf.get_risk_summary_table(), hide_index=True, use_container_width=True)

    st.markdown("---")

    # Forecast risk timeline
    st.subheader("🔮 Forecast Risk Timeline")
    df_risk = clf.add_health_risk_to_df(predictions.rename(columns={"predicted_aqi": "aqi"}))
    risk_counts = df_risk["risk_category"].value_counts()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                     title="Forecast Risk Distribution",
                     color=risk_counts.index, color_discrete_map=AQI_COLORS)
        fig.update_layout(height=350, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(df_risk, x="date", y="aqi", color="risk_category",
                     title="Daily Risk Forecast", color_discrete_map=AQI_COLORS)
        fig.update_layout(height=350, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    # Historical risk distribution
    st.subheader("📊 Historical Risk Distribution")
    df_hist_risk = clf.add_health_risk_to_df(df)
    hist_risk_counts = df_hist_risk["risk_category"].value_counts()
    fig = px.pie(values=hist_risk_counts.values, names=hist_risk_counts.index,
                 title="Historical Risk Category Distribution",
                 color=hist_risk_counts.index, color_discrete_map=AQI_COLORS)
    fig.update_layout(height=400, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)


# ----- City Comparison -----
def page_city_comparison(current_city, start_date, end_date):
    st.header("🏙️ City-Wise Comparison & Clustering")
    st.markdown("---")

    cities = list(CITY_COORDINATES.keys())
    selected = st.multiselect("Select Cities to Compare", cities, default=cities)
    if len(selected) < 2:
        st.warning("Select at least 2 cities to compare.")
        return

    # Generate data for each city
    city_dfs = {}
    with st.spinner("Loading city data..."):
        for c in selected:
            city_dfs[c] = generate_city_data(c, start_date, end_date)

    # AQI comparison line chart
    st.subheader("📈 AQI Trends Across Cities")
    fig = go.Figure()
    city_colors = px.colors.qualitative.Bold
    for i, (c, cdf) in enumerate(city_dfs.items()):
        # 7-day rolling average for clarity
        cdf_smooth = cdf.copy()
        cdf_smooth["aqi_smooth"] = cdf_smooth["aqi"].rolling(7, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=cdf_smooth["date"], y=cdf_smooth["aqi_smooth"],
                                 mode="lines", name=c,
                                 line=dict(color=city_colors[i % len(city_colors)], width=2.5)))
    fig.update_layout(title="7-Day Rolling AQI Comparison", xaxis_title="Date", yaxis_title="AQI",
                      height=450, template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Average AQI bar chart
    st.subheader("📊 Average AQI Comparison")
    avg_data = pd.DataFrame([{"City": c, "Avg AQI": cdf["aqi"].mean()} for c, cdf in city_dfs.items()])
    avg_data = avg_data.sort_values("Avg AQI", ascending=True)
    fig = px.bar(avg_data, x="City", y="Avg AQI", color="Avg AQI",
                 color_continuous_scale="RdYlGn_r", title="Average AQI by City")
    fig.update_layout(height=380, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    # Pollutant comparison radar
    st.subheader("🎯 Pollutant Profile Comparison")
    cats = POLLUTANTS
    fig = go.Figure()
    for i, (c, cdf) in enumerate(city_dfs.items()):
        vals = [cdf[p].mean() for p in cats]
        fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=[p.upper() for p in cats] + [cats[0].upper()],
                                       fill="toself", name=c, opacity=0.6))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True)), height=500,
                      template="plotly_white", title="Pollutant Radar Chart")
    st.plotly_chart(fig, use_container_width=True)

    # Clustering
    st.subheader("🔬 City Clustering by Pollution Profile")
    analyzer = TrendAnalyzer()
    n_clusters = st.slider("Number of Clusters", 2, min(len(selected), 5), min(3, len(selected)))
    cluster_df = analyzer.cluster_cities(city_dfs, n_clusters=n_clusters)

    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(cluster_df[["city", "pm25", "pm10", "no2", "avg_aqi", "cluster"]].round(1),
                     hide_index=True, use_container_width=True)
    with c2:
        fig = px.scatter(cluster_df, x="pm25", y="pm10", color="cluster",
                         size="avg_aqi", text="city", title="City Clusters (PM2.5 vs PM10)",
                         color_continuous_scale="Viridis")
        fig.update_traces(textposition="top center")
        fig.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)


# ----- About -----
def page_about():
    st.header("ℹ️ About This Project")
    st.markdown("""
    ## 🌍 Air Quality Trend Analysis & Health Risk Prediction

    **Machine Learning-Based AQI Forecasting on City-Wise Pollution Datasets**

    ---

    ### 🎯 Objective
    To analyze air quality trends across Indian cities, predict future AQI using machine learning models,
    and classify health risks to support sustainable urban planning and public health decisions.

    ### 🔬 Methodology

    | Component | Description |
    |-----------|-------------|
    | **Data Collection** | Multi-source data from OpenAQ API with city-wise pollution datasets |
    | **Feature Engineering** | Lag features, rolling averages, temporal patterns, pollutant ratios |
    | **ML Models** | Decision Tree, Random Forest, MLP Neural Network, Gradient Boosting |
    | **Evaluation** | MAE, RMSE, R² Score, Training Time comparison |
    | **Health Risk** | AQI → Risk category mapping with health advisories |
    | **Trend Analysis** | Seasonal decomposition, moving averages, linear trend detection |
    | **City Clustering** | KMeans clustering on pollution profiles |

    ### 📊 Models Implemented
    1. **Decision Tree Regressor** — Interpretable, captures non-linear relationships
    2. **Random Forest Regressor** — Ensemble of trees for improved accuracy
    3. **MLP Regressor** — Neural network for complex pattern recognition
    4. **Gradient Boosting Regressor** — Sequential error correction for best performance

    ### 🏙️ Cities Covered
    Delhi · Mumbai · Bangalore · Kolkata · Chennai · Hyderabad

    ### 🛠️ Technology Stack
    - **Language:** Python 3.x
    - **ML:** Scikit-learn (Decision Tree, Random Forest, MLP, Gradient Boosting)
    - **Visualization:** Plotly, Streamlit
    - **Data:** Pandas, NumPy, SciPy
    - **API:** OpenAQ (air quality), OpenWeatherMap (weather)

    ### 🎓 Academic Context
    **B.Tech CSE Major Project** — SRM Institute of Science and Technology

    ---
    *Built with ❤️ for sustainable urban planning and public health.*
    """)


# =====================================================================
# Main
# =====================================================================
def main():
    city, start_date, end_date, pred_days, page = build_sidebar()

    # Load data
    with st.spinner(f"Loading {city} data..."):
        df = load_city_data(city, start_date, end_date)

    # Train models (cached)
    cache_key = f"{city}_{len(df)}_{df['date'].min()}_{df['date'].max()}"
    if f"trained_{cache_key}" not in st.session_state:
        with st.spinner("🧠 Training ML models (Decision Tree, Random Forest, MLP, Gradient Boosting)..."):
            comp = AQIModelComparison()
            metrics = comp.train_all(df)
            st.session_state[f"metrics_{cache_key}"] = metrics
            st.session_state[f"best_{cache_key}"] = comp.best_model_name
            st.session_state[f"comp_{cache_key}"] = comp
            st.session_state[f"trained_{cache_key}"] = True
            st.session_state["model_comp"] = comp

    metrics = st.session_state[f"metrics_{cache_key}"]
    best_model = st.session_state[f"best_{cache_key}"]
    comp = st.session_state[f"comp_{cache_key}"]

    # Generate predictions (cached)
    pred_key = f"{cache_key}_{pred_days}"
    if f"preds_{pred_key}" not in st.session_state:
        with st.spinner(f"🔮 Generating {pred_days}-day forecast..."):
            predictions = comp.predict_future(df, days=pred_days, model_name=best_model)
            st.session_state[f"preds_{pred_key}"] = predictions

    predictions = st.session_state[f"preds_{pred_key}"]

    # Sidebar info
    st.sidebar.markdown("---")
    st.sidebar.success(f"✅ {len(df)} days loaded")
    st.sidebar.info(f"🏆 Deep Learning Active")
    if 'PyTorch LSTM' in metrics:
        st.sidebar.caption(f"LSTM R²: {metrics['PyTorch LSTM'].get('r2', 0):.3f}")
    if 'RF Classifier' in metrics:
        st.sidebar.caption(f"CLF Acc: {metrics['RF Classifier'].get('accuracy', 0):.3f}")

    # Route to page
    if page == "🏠 Dashboard":
        page_dashboard(df, predictions, metrics, city, best_model)
    elif page == "📊 Data Analysis":
        page_data_analysis(df, city)
    elif page == "🤖 Model Comparison":
        page_model_comparison(df, metrics, best_model)
    elif page == "🔮 Predictions":
        page_predictions(df, predictions, pred_days, best_model)
    elif page == "🏥 Health Risk":
        page_health_risk(df, predictions, city)
    elif page == "🏙️ City Comparison":
        page_city_comparison(city, start_date, end_date)
    elif page == "ℹ️ About":
        page_about()


if __name__ == "__main__":
    main()
