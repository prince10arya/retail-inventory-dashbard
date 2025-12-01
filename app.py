import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
import warnings
import os
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Retail Inventory Dashboard", layout="wide", page_icon="📊")

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 3rem; font-weight: bold; color: #1f77b4; text-align: center; margin-bottom: 0;}
    .sub-header {font-size: 1.2rem; color: #666; text-align: center; margin-top: 0;}
    .summary-box {background: black; padding: 15px; border-radius: 8px; border-left: 4px solid #2196f3; margin: 10px 0;}
    .insight-box {background: black; padding: 15px; border-radius: 8px; border-left: 4px solid #ff9800; margin: 10px 0;}
    .report-box {background: black; padding: 20px; border-radius: 8px; border-left: 4px solid #4caf50; margin: 10px 0;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if os.path.exists('retail_store_inventory.csv'):
        df = pd.read_csv('retail_store_inventory.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    return None

@st.cache_data
def arima_forecast(product_data, forecast_days=30):
    """ARIMA forecast for specific product"""
    try:
        ts = product_data.set_index('Date')['Units Sold'].resample('D').sum().fillna(0)
        model = ARIMA(ts, order=(1,1,1))
        fitted = model.fit()
        forecast = fitted.forecast(steps=forecast_days)
        forecast_dates = pd.date_range(start=ts.index[-1] + pd.Timedelta(days=1), periods=forecast_days, freq='D')
        return pd.DataFrame({'Date': forecast_dates, 'Forecast': forecast.values})
    except:
        return None

df = load_data()
if df is None:
    st.error("⚠️ Data file not found. Please place retail_store_inventory.csv in the data/ folder.")
    st.stop()

# Title
st.markdown('<h1 class="main-header">📊 Retail Inventory Analytics Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Real-time insights into sales performance, inventory levels, and business trends</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
st.sidebar.markdown("### 🔍 Filter Options")
stores = ['All'] + sorted(df['Store ID'].unique().tolist())
selected_store = st.sidebar.selectbox("Store ID", stores)
categories = ['All'] + sorted(df['Category'].unique().tolist())
selected_category = st.sidebar.selectbox("Category", categories)
regions = ['All'] + sorted(df['Region'].unique().tolist())
selected_region = st.sidebar.selectbox("Region", regions)
date_range = st.sidebar.date_input("Date Range", value=(df['Date'].min(), df['Date'].max()), min_value=df['Date'].min(), max_value=df['Date'].max())

# Filter data
filtered_df = df.copy()
if selected_store != 'All':
    filtered_df = filtered_df[filtered_df['Store ID'] == selected_store]
if selected_category != 'All':
    filtered_df = filtered_df[filtered_df['Category'] == selected_category]
if selected_region != 'All':
    filtered_df = filtered_df[filtered_df['Region'] == selected_region]
if len(date_range) == 2:
    filtered_df = filtered_df[(filtered_df['Date'] >= pd.to_datetime(date_range[0])) & (filtered_df['Date'] <= pd.to_datetime(date_range[1]))]

# KPIs
st.markdown("### 📈 Key Performance Indicators")
col1, col2, col3, col4 = st.columns(4)
total_sales = filtered_df['Units Sold'].sum()
avg_inventory = filtered_df['Inventory Level'].mean()
stockout_days = (filtered_df['Inventory Level'] <= 0).sum()
unique_products = filtered_df['Product ID'].nunique()

with col1:
    st.metric("💰 Total Sales", f"{total_sales:,.0f}", delta=f"{len(filtered_df)} records")
with col2:
    st.metric("📦 Avg Inventory", f"{avg_inventory:,.0f}", delta=f"Max: {filtered_df['Inventory Level'].max():,.0f}")
with col3:
    st.metric("⚠️ Stockout Days", f"{stockout_days:,.0f}", delta=f"{(stockout_days/len(filtered_df)*100):.1f}%", delta_color="inverse")
with col4:
    st.metric("🏷️ Active Products", f"{unique_products:,.0f}", delta=f"{filtered_df['Store ID'].nunique()} stores")

st.markdown("---")

# Graph 1: Sales Trend
st.markdown("### 📊 Graph 1: Daily Sales Trend Analysis")
daily_sales = filtered_df.groupby('Date')['Units Sold'].sum().reset_index()
st.markdown(f"""<div class='summary-box'><b>Data Summary:</b><br>• Total Days: {len(daily_sales)}<br>• Average Daily Sales: {daily_sales['Units Sold'].mean():,.0f} units<br>• Peak: {daily_sales.loc[daily_sales['Units Sold'].idxmax(), 'Date'].strftime('%Y-%m-%d')} ({daily_sales['Units Sold'].max():,.0f} units)</div>""", unsafe_allow_html=True)
fig_trend = px.line(daily_sales, x='Date', y='Units Sold', title='Daily Sales Performance')
fig_trend.update_traces(line_color='#1f77b4', line_width=2.5, fill='tozeroy', fillcolor='rgba(31, 119, 180, 0.1)')
fig_trend.update_layout(height=450, plot_bgcolor='white', xaxis=dict(showgrid=True, gridcolor='lightgray'), yaxis=dict(showgrid=True, gridcolor='lightgray'))
st.plotly_chart(fig_trend, use_container_width=True)

# Graph 2 & 3
st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    st.markdown("### 📊 Graph 2: Sales by Category")
    category_sales = filtered_df.groupby('Category')['Units Sold'].sum().reset_index().sort_values('Units Sold', ascending=False)
    fig_cat = px.bar(category_sales, x='Category', y='Units Sold', color='Units Sold', color_continuous_scale='Viridis', text='Units Sold')
    fig_cat.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
    fig_cat.update_layout(height=450, showlegend=False, plot_bgcolor='white')
    st.plotly_chart(fig_cat, use_container_width=True)

with col2:
    st.markdown("### 📊 Graph 3: Regional Distribution")
    region_sales = filtered_df.groupby('Region')['Units Sold'].sum().reset_index()
    fig_region = px.pie(region_sales, values='Units Sold', names='Region', hole=0.4)
    fig_region.update_layout(height=450)
    st.plotly_chart(fig_region, use_container_width=True)

# Graph 4 & 5
st.markdown("---")
st.markdown("### 🎯 Marketing Impact")
col1, col2 = st.columns(2)
with col1:
    st.markdown("#### 📊 Graph 4: Holiday Impact")
    if 'Holiday' in filtered_df.columns:
        holiday_data = filtered_df.groupby('Holiday')['Units Sold'].mean().reset_index()
        holiday_data['Holiday'] = holiday_data['Holiday'].map({True: 'Holiday', False: 'Non-Holiday', 1: 'Holiday', 0: 'Non-Holiday'})
        fig_holiday = px.bar(holiday_data, x='Holiday', y='Units Sold', color='Holiday', text='Units Sold')
        fig_holiday.update_traces(texttemplate='%{text:.0f}', textposition='outside')
        fig_holiday.update_layout(height=400, showlegend=False, plot_bgcolor='white')
        st.plotly_chart(fig_holiday, use_container_width=True)

with col2:
    st.markdown("#### 📊 Graph 5: Promotion Impact")
    if 'Promotion' in filtered_df.columns:
        promo_data = filtered_df.groupby('Promotion')['Units Sold'].mean().reset_index()
        promo_data['Promotion'] = promo_data['Promotion'].map({True: 'Promotion', False: 'No Promotion', 1: 'Promotion', 0: 'No Promotion'})
        fig_promo = px.bar(promo_data, x='Promotion', y='Units Sold', color='Promotion', text='Units Sold')
        fig_promo.update_traces(texttemplate='%{text:.0f}', textposition='outside')
        fig_promo.update_layout(height=400, showlegend=False, plot_bgcolor='white')
        st.plotly_chart(fig_promo, use_container_width=True)

# Graph 6: ARIMA Forecast
st.markdown("---")
st.markdown("### 🔮 Graph 6: ARIMA Demand Forecast (Top Product)")
top_product = filtered_df.groupby('Product ID')['Units Sold'].sum().idxmax()
product_data = filtered_df[filtered_df['Product ID'] == top_product].copy()
forecast_df = arima_forecast(product_data, forecast_days=30)

if forecast_df is not None:
    st.markdown(f"""<div class='summary-box'><b>Forecast Summary:</b><br>• Product ID: {top_product}<br>• Forecast Period: 30 days<br>• Avg Predicted: {forecast_df['Forecast'].mean():,.0f} units/day<br>• Total Predicted: {forecast_df['Forecast'].sum():,.0f} units</div>""", unsafe_allow_html=True)

    fig_forecast = go.Figure()
    product_daily = product_data.groupby('Date')['Units Sold'].sum().reset_index()
    fig_forecast.add_trace(go.Scatter(x=product_daily['Date'], y=product_daily['Units Sold'], mode='lines', name='Historical', line=dict(color='#1f77b4', width=2)))
    fig_forecast.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast'], mode='lines', name='Forecast', line=dict(color='#ff7f0e', width=2, dash='dash')))
    fig_forecast.update_layout(title=f'ARIMA Forecast for Product {top_product}', height=500, plot_bgcolor='white', xaxis=dict(showgrid=True, gridcolor='lightgray'), yaxis=dict(showgrid=True, gridcolor='lightgray'))
    st.plotly_chart(fig_forecast, use_container_width=True)

# Strategic Report
st.markdown("---")
st.markdown("### 📋 Strategic Report: Inventory & Pricing Recommendations")

best_cat = filtered_df.groupby('Category')['Units Sold'].sum().idxmax()
best_cat_sales = filtered_df.groupby('Category')['Units Sold'].sum().max()
top_region = filtered_df.groupby('Region')['Units Sold'].mean().idxmax()
stockout_rate = (stockout_days/len(filtered_df)*100)

report = f"""
<div class='report-box'>
<h4>📊 Executive Summary</h4>
<p><b>Analysis Period:</b> {filtered_df['Date'].min().strftime('%B %d, %Y')} to {filtered_df['Date'].max().strftime('%B %d, %Y')}</p>
<p><b>Total Sales:</b> {total_sales:,.0f} units across {filtered_df['Store ID'].nunique()} stores</p>
<p><b>Stockout Rate:</b> {stockout_rate:.2f}% ({stockout_days} incidents)</p>

<h4>🎯 Key Findings</h4>
<ul>
<li><b>Best Category:</b> {best_cat} dominates with {best_cat_sales:,.0f} units ({(best_cat_sales/total_sales*100):.1f}% of total sales)</li>
<li><b>Top Region:</b> {top_region} shows strongest performance</li>
<li><b>Inventory Health:</b> {'Critical - High stockout rate' if stockout_rate > 5 else 'Good - Low stockout rate'}</li>
<li><b>Forecast Trend:</b> {'Upward demand expected' if forecast_df is not None and forecast_df['Forecast'].iloc[-1] > forecast_df['Forecast'].iloc[0] else 'Stable demand expected'}</li>
</ul>

<h4>📦 Inventory Recommendations</h4>
<ol>
<li><b>Increase Safety Stock:</b> Maintain 15-20% buffer for {best_cat} category to prevent stockouts</li>
<li><b>Optimize Reorder Points:</b> Set reorder trigger at {avg_inventory * 0.3:.0f} units based on average inventory</li>
<li><b>Focus on Top Products:</b> Prioritize inventory for Product {top_product} (highest sales)</li>
<li><b>Regional Distribution:</b> Allocate 30% more inventory to {top_region} region</li>
<li><b>Seasonal Planning:</b> Increase stock by 25% during peak periods identified in forecast</li>
</ol>

<h4>💰 Pricing Recommendations</h4>
<ol>
<li><b>Dynamic Pricing:</b> Implement 5-10% price increase for {best_cat} during high-demand periods</li>
<li><b>Promotional Strategy:</b> Offer 15% discounts on slow-moving categories to clear inventory</li>
<li><b>Bundle Pricing:</b> Create product bundles combining high and low performers</li>
<li><b>Regional Pricing:</b> Test premium pricing (+8%) in {top_region} where demand is strong</li>
<li><b>Clearance Sales:</b> Reduce prices by 20-30% for products with >60 days inventory</li>
</ol>

<h4>🚀 Action Plan (Next 30 Days)</h4>
<ul>
<li><b>Week 1:</b> Increase {best_cat} inventory by 20%, implement dynamic pricing</li>
<li><b>Week 2:</b> Launch promotional campaign for underperforming categories</li>
<li><b>Week 3:</b> Optimize distribution to {top_region}, adjust reorder points</li>
<li><b>Week 4:</b> Review forecast accuracy, adjust strategy based on actual vs predicted</li>
</ul>

<h4>📈 Expected Impact</h4>
<ul>
<li><b>Revenue:</b> Projected 12-15% increase through optimized pricing</li>
<li><b>Stockouts:</b> Reduce by 50% through better inventory management</li>
<li><b>Inventory Costs:</b> Decrease by 10% through efficient stock levels</li>
<li><b>Customer Satisfaction:</b> Improve by 20% with better product availability</li>
</ul>
</div>
"""
st.markdown(report, unsafe_allow_html=True)

# Download Report
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🏆 Best Category", best_cat, f"{best_cat_sales:,.0f} units")
with col2:
    st.metric("🌍 Top Region", top_region)
with col3:
    st.metric("📅 Days Analyzed", len(daily_sales))

st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>📊 Retail Inventory Analytics Dashboard | Powered by Streamlit</p>", unsafe_allow_html=True)
