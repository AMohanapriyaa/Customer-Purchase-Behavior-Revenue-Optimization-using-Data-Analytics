# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import timedelta

st.set_page_config(page_title="Customer Purchase Behavior Dashboard",
                   layout="wide",
                   initial_sidebar_state="expanded")

# ---------- Helpers ----------
@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, encoding='latin1')
    else:
        # fallback to uploaded file path if available in /mnt/data
        try:
            df = pd.read_csv('/mnt/data/online_retail.csv', encoding='latin1')
        except Exception:
            df = pd.DataFrame()
    return df

def clean_data(df):
    df = df.copy()
    # basic sanitization
    df = df.dropna(how='all')
    if 'InvoiceDate' in df.columns:
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    # drop rows with missing customer id for customer-level analysis
    if 'CustomerID' in df.columns:
        df = df.dropna(subset=['CustomerID'])
        df['CustomerID'] = df['CustomerID'].astype(str).str.strip()
    # remove duplicates, invalid quantities/prices
    if 'Quantity' in df.columns:
        df = df[df['Quantity'] > 0]
    if 'UnitPrice' in df.columns:
        df = df[df['UnitPrice'] > 0]
    # create TotalPrice
    if ('Quantity' in df.columns) and ('UnitPrice' in df.columns):
        df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    return df

@st.cache_data
def compute_rfm(df):
    snapshot_date = df['InvoiceDate'].max() + timedelta(days=1)
    rfm = df.groupby('CustomerID').agg(
        Recency = ('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
        Frequency = ('InvoiceNo', 'nunique'),
        Monetary = ('TotalPrice', 'sum')
    ).reset_index()
    # add simple RFM scores (1-5)
    rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1]).astype(int)
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
    rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1,2,3,4,5]).astype(int)
    rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']
    # segment
    def seg(x):
        if x >= 13: return 'Champion'
        elif x >= 10: return 'Loyal'
        elif x >= 7: return 'Potential'
        else: return 'At Risk'
    rfm['Segment'] = rfm['RFM_Score'].apply(seg)
    return rfm

@st.cache_data
def compute_clv(rfm, period_years=3, gross_margin=0.3):
    # AOV = Monetary / Frequency
    clv = rfm.copy()
    clv['AOV'] = clv.apply(lambda r: r['Monetary'] / r['Frequency'] if r['Frequency']>0 else 0, axis=1)
    clv['PurchaseFreq'] = clv['Frequency']  # per snapshot period (raw count)
    clv['CLV'] = clv['AOV'] * clv['PurchaseFreq'] * gross_margin * period_years
    return clv

# ---------- Sidebar ----------
st.sidebar.title("Data & Filters")
uploaded_file = st.sidebar.file_uploader("Upload CSV (optional)", type=['csv'])
df_raw = load_data(uploaded_file)

if df_raw.empty:
    st.sidebar.error("No data loaded. Upload a CSV or place 'online_retail.csv' in /mnt/data.")
    st.stop()

df = clean_data(df_raw)

# Date filter
if 'InvoiceDate' in df.columns:
    min_date = df['InvoiceDate'].min().date()
    max_date = df['InvoiceDate'].max().date()
    date_range = st.sidebar.date_input("Invoice Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        df = df[(df['InvoiceDate'] >= start_date) & (df['InvoiceDate'] <= end_date)]

# Top N selector
top_n = st.sidebar.slider("Top N (Products / Customers)", min_value=5, max_value=50, value=10)

# Region/Country filter
if 'Country' in df.columns:
    countries = ['All'] + sorted(df['Country'].unique().tolist())
    sel_country = st.sidebar.selectbox("Country Filter", countries)
    if sel_country != 'All':
        df = df[df['Country'] == sel_country]

st.sidebar.markdown("---")
if st.sidebar.button("Download cleaned CSV"):
    st.sidebar.write("Click the download link in main page.")

# ---------- Main page ----------
st.title("Customer Purchase Behavior — Interactive Dashboard")
st.markdown("**Dataset:** interactive retail analytics (RFM, CLV, revenue trends) — ready for Fractal-style demos.")

# KPI row
col1, col2, col3, col4 = st.columns(4)
total_revenue = df['TotalPrice'].sum()
num_customers = df['CustomerID'].nunique()
num_orders = df['InvoiceNo'].nunique()
avg_order = df['TotalPrice'].mean()

col1.metric("Total Revenue", f"₹ {total_revenue:,.2f}")
col2.metric("Unique Customers", f"{num_customers:,}")
col3.metric("Total Orders", f"{num_orders:,}")
col4.metric("Avg Order Value", f"₹ {avg_order:,.2f}")

# Time series - Monthly revenue
st.subheader("Revenue Over Time")
if 'InvoiceDate' in df.columns:
    monthly = df.set_index('InvoiceDate').resample('M')['TotalPrice'].sum().reset_index()
    monthly['InvoiceDate'] = monthly['InvoiceDate'].dt.to_period('M').astype(str)
    fig_ts = px.line(monthly, x='InvoiceDate', y='TotalPrice', markers=True, title='Monthly Revenue')
    fig_ts.update_layout(xaxis_title='Month', yaxis_title='Revenue')
    st.plotly_chart(fig_ts, use_container_width=True)

# Top Products & Customers + Country
st.subheader("Top Products / Customers / Countries")
colp, colc = st.columns([2,1])
with colp:
    st.markdown("**Top Products by Revenue**")
    top_products = df.groupby('Description', as_index=False)['TotalPrice'].sum().sort_values('TotalPrice', ascending=False).head(top_n)
    fig_p = px.bar(top_products, x='TotalPrice', y='Description', orientation='h', title=f"Top {top_n} Products", height=450)
    st.plotly_chart(fig_p, use_container_width=True)
with colc:
    st.markdown("**Top Customers by Revenue**")
    top_customers = df.groupby('CustomerID', as_index=False)['TotalPrice'].sum().sort_values('TotalPrice', ascending=False).head(top_n)
    fig_c = px.bar(top_customers, x='TotalPrice', y='CustomerID', orientation='h', title=f"Top {top_n} Customers", height=220)
    st.plotly_chart(fig_c, use_container_width=True)
    st.markdown("**Top Countries by Revenue**")
    top_countries = df.groupby('Country', as_index=False)['TotalPrice'].sum().sort_values('TotalPrice', ascending=False).head(top_n)
    fig_country = px.bar(top_countries, x='TotalPrice', y='Country', orientation='h', height=220)
    st.plotly_chart(fig_country, use_container_width=True)

# RFM
st.subheader("RFM Customer Segmentation")
rfm = compute_rfm(df)
seg_counts = rfm['Segment'].value_counts().reset_index()
seg_counts.columns = ['Segment', 'Count']
fig_seg = px.pie(seg_counts, names='Segment', values='Count', title='RFM Segments')
st.plotly_chart(fig_seg, use_container_width=True)

st.markdown("RFM Table (sample)")
st.dataframe(rfm.sort_values('Monetary', ascending=False).reset_index(drop=True).head(50))

# CLV
st.subheader("Customer Lifetime Value (simple estimate)")
clv = compute_clv(rfm)
fig_clv = px.histogram(clv, x='CLV', nbins=30, title='CLV Distribution')
st.plotly_chart(fig_clv, use_container_width=True)
st.dataframe(clv.sort_values('CLV', ascending=False).head(20))

# Filters & downloads
st.subheader("Filtered Data & Download")
st.dataframe(df.head(200))
csv = df.to_csv(index=False).encode('utf-8')
st.download_button("Download cleaned CSV", data=csv, file_name="cleaned_online_retail.csv", mime='text/csv')

st.markdown("---")
st.caption("Built for preparation: Fractal Analytics style. Tips: annotate plots, call out top 3 insights, and add recommended actions for stakeholders.")
