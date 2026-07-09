# ==========================================================
# Retail Sales Forecasting Dashboard
# app.py (Part 1)
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import plotly.express as px

# ==========================================================
# Streamlit Configuration
# ==========================================================

st.set_page_config(
    page_title="Retail Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Retail Sales Forecasting Dashboard")

# ==========================================================
# Load Dataset
# ==========================================================

@st.cache_data
def load_data():

    df = pd.read_csv("train.csv")

    df["Order Date"] = pd.to_datetime(df["Order Date"])

    df = df.sort_values("Order Date")

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month_name()
    df["Quarter"] = df["Order Date"].dt.quarter

    return df


df = load_data()

# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(

    "Select Page",

    [

        "Sales Overview Dashboard",

        "Forecast Explorer",

        "Anomaly Report",

        "Product Demand Segments"

    ]

)

# ==========================================================
# PAGE 1
# ==========================================================

if page == "Sales Overview Dashboard":

    st.header("📊 Sales Overview Dashboard")

    # ======================================================
    # KPI
    # ======================================================

    total_sales = df["Sales"].sum()

    total_orders = len(df)

    avg_order = df["Sales"].mean()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Sales", f"${total_sales:,.0f}")

    c2.metric("Total Orders", total_orders)

    c3.metric("Average Order Value", f"${avg_order:.2f}")

    st.divider()

    # ======================================================
    # Sales By Year
    # ======================================================

    yearly = (

        df.groupby("Year")["Sales"]

        .sum()

        .reset_index()

    )

    fig = px.bar(

        yearly,

        x="Year",

        y="Sales",

        title="Total Sales by Year",

        color="Sales"

    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================================================
    # Monthly Trend
    # ======================================================

    monthly = (

        df.groupby(

            pd.Grouper(

                key="Order Date",

                freq="ME"

            )

        )["Sales"]

        .sum()

        .reset_index()

    )

    fig = px.line(

        monthly,

        x="Order Date",

        y="Sales",

        markers=True,

        title="Monthly Sales Trend"

    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================================================
    # Filters
    # ======================================================

    st.subheader("Interactive Filters")

    region = st.selectbox(

        "Select Region",

        ["All"] + sorted(df["Region"].unique())

    )

    category = st.selectbox(

        "Select Category",

        ["All"] + sorted(df["Category"].unique())

    )

    filtered = df.copy()

    if region != "All":

        filtered = filtered[

            filtered["Region"] == region

        ]

    if category != "All":

        filtered = filtered[

            filtered["Category"] == category

        ]

    st.write("Filtered Records:", len(filtered))

    # ======================================================
    # Sales by Region
    # ======================================================

    region_sales = (

        filtered.groupby("Region")["Sales"]

        .sum()

        .reset_index()

    )

    fig = px.bar(

        region_sales,

        x="Region",

        y="Sales",

        color="Region",

        title="Sales by Region"

    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================================================
    # Sales by Category
    # ======================================================

    category_sales = (

        filtered.groupby("Category")["Sales"]

        .sum()

        .reset_index()

    )

    fig = px.pie(

        category_sales,

        values="Sales",

        names="Category",

        title="Sales by Category"

    )

    st.plotly_chart(fig, use_container_width=True)

    # ======================================================
    # Data Table
    # ======================================================

    st.subheader("Filtered Data")

    st.dataframe(filtered)

    # ==========================================================
# PAGE 2 - Forecast Explorer (Part 2A)
# ==========================================================

from statsmodels.tsa.statespace.sarimax import SARIMAX

if page == "Forecast Explorer":

    st.header("📈 Forecast Explorer")

    st.write("Forecast monthly sales using the best-performing model (SARIMA).")

    # ------------------------------------------------------
    # Forecast Type
    # ------------------------------------------------------

    forecast_type = st.selectbox(
        "Forecast Based On",
        ["Category", "Region"]
    )

    # ------------------------------------------------------
    # Select Category or Region
    # ------------------------------------------------------

    if forecast_type == "Category":

        selected = st.selectbox(
            "Select Category",
            sorted(df["Category"].unique())
        )

        filtered = df[df["Category"] == selected]

    else:

        selected = st.selectbox(
            "Select Region",
            sorted(df["Region"].unique())
        )

        filtered = df[df["Region"] == selected]

    # ------------------------------------------------------
    # Forecast Horizon
    # ------------------------------------------------------

    horizon = st.slider(
        "Forecast Horizon (Months)",
        min_value=1,
        max_value=3,
        value=3
    )

    # ------------------------------------------------------
    # Monthly Sales
    # ------------------------------------------------------

    monthly_sales = (
        filtered.groupby(
            pd.Grouper(
                key="Order Date",
                freq="ME"
            )
        )["Sales"]
        .sum()
    )

    if len(monthly_sales) < 24:

        st.warning(
            "Not enough monthly data to train a reliable SARIMA model."
        )

    else:

        # --------------------------------------------------
        # Train/Test Split
        # --------------------------------------------------

        train = monthly_sales[:-3]

        test = monthly_sales[-3:]

        # --------------------------------------------------
        # Build SARIMA Model
        # --------------------------------------------------

        model = SARIMAX(

            train,

            order=(1,1,1),

            seasonal_order=(1,1,1,12),

            enforce_stationarity=False,

            enforce_invertibility=False

        )

        model_fit = model.fit(disp=False)

        # --------------------------------------------------
        # Forecast Test Set
        # --------------------------------------------------

        prediction = model_fit.get_forecast(
            steps=3
        )

        predicted = prediction.predicted_mean

        confidence = prediction.conf_int()

        # --------------------------------------------------
        # Retrain Using Full Dataset
        # --------------------------------------------------

        final_model = SARIMAX(

            monthly_sales,

            order=(1,1,1),

            seasonal_order=(1,1,1,12),

            enforce_stationarity=False,

            enforce_invertibility=False

        )

        final_fit = final_model.fit(disp=False)

        future = final_fit.get_forecast(
            steps=horizon
        )

        future_sales = future.predicted_mean

        future_ci = future.conf_int()
                # --------------------------------------------------
        # Evaluation Metrics
        # --------------------------------------------------

        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error
        )

        import numpy as np

        mae = mean_absolute_error(
            test,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                test,
                predicted
            )
        )

        mape = np.mean(
            np.abs(
                (test - predicted) / test
            )
        ) * 100

        # --------------------------------------------------
        # Performance Metrics
        # --------------------------------------------------

        st.subheader("📊 Model Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAE",
            f"{mae:,.2f}"
        )

        c2.metric(
            "RMSE",
            f"{rmse:,.2f}"
        )

        c3.metric(
            "MAPE",
            f"{mape:.2f}%"
        )

        st.divider()

        # --------------------------------------------------
        # Actual vs Predicted
        # --------------------------------------------------

        st.subheader("Actual vs Predicted")

        import plotly.graph_objects as go

        fig = go.Figure()

        fig.add_trace(

            go.Scatter(

                x=train.index,

                y=train.values,

                mode="lines",

                name="Training"

            )

        )

        fig.add_trace(

            go.Scatter(

                x=test.index,

                y=test.values,

                mode="lines+markers",

                name="Actual"

            )

        )

        fig.add_trace(

            go.Scatter(

                x=predicted.index,

                y=predicted.values,

                mode="lines+markers",

                name="Forecast"

            )

        )

        fig.update_layout(

            title="Actual vs Forecast",

            xaxis_title="Date",

            yaxis_title="Sales"

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------
        # Future Forecast
        # --------------------------------------------------

        st.subheader("Future Forecast")

        fig2 = go.Figure()

        fig2.add_trace(

            go.Scatter(

                x=monthly_sales.index,

                y=monthly_sales.values,

                mode="lines",

                name="Historical"

            )

        )

        fig2.add_trace(

            go.Scatter(

                x=future_sales.index,

                y=future_sales.values,

                mode="lines+markers",

                name="Forecast"

            )

        )

        fig2.update_layout(

            title=f"Next {horizon} Month Forecast",

            xaxis_title="Date",

            yaxis_title="Sales"

        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        # --------------------------------------------------
        # Forecast Table
        # --------------------------------------------------

        forecast_table = pd.DataFrame({

            "Forecast Date":
                future_sales.index,

            "Forecast Sales":
                np.round(
                    future_sales.values,
                    2
                ),

            "Lower CI":
                np.round(
                    future_ci.iloc[:,0].values,
                    2
                ),

            "Upper CI":
                np.round(
                    future_ci.iloc[:,1].values,
                    2
                )

        })

        st.subheader("Forecast Values")

        st.dataframe(
            forecast_table,
            use_container_width=True
        )

        # --------------------------------------------------
        # Download Forecast
        # --------------------------------------------------

        csv = forecast_table.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            "📥 Download Forecast CSV",

            csv,

            file_name="forecast.csv",

            mime="text/csv"

        )

        st.divider()

        # --------------------------------------------------
        # Summary
        # --------------------------------------------------

        st.success(
            f"""
            Forecast generated successfully.

            Model Used : SARIMA

            Selected {forecast_type} : {selected}

            Forecast Horizon : {horizon} Month(s)

            MAE : {mae:.2f}

            RMSE : {rmse:.2f}
            """
        )

        # ==========================================================
# PAGE 3 - Anomaly Report
# ==========================================================

from sklearn.ensemble import IsolationForest

if page == "Anomaly Report":

    st.header("🚨 Sales Anomaly Report")

    st.write(
        "Isolation Forest is used to detect unusual weekly sales."
    )

    # ------------------------------------------------------
    # Weekly Sales
    # ------------------------------------------------------

    weekly_sales = (

        df.groupby(

            pd.Grouper(

                key="Order Date",

                freq="W"

            )

        )["Sales"]

        .sum()

        .reset_index()

    )

    weekly_sales.columns = [

        "Date",

        "Sales"

    ]

    # ------------------------------------------------------
    # Isolation Forest
    # ------------------------------------------------------

    model = IsolationForest(

        contamination=0.05,

        random_state=42

    )

    weekly_sales["Prediction"] = model.fit_predict(

        weekly_sales[["Sales"]]

    )

    anomalies = weekly_sales[

        weekly_sales["Prediction"] == -1

    ]

    # ------------------------------------------------------
    # Summary Metrics
    # ------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Total Weeks",

        len(weekly_sales)

    )

    c2.metric(

        "Detected Anomalies",

        len(anomalies)

    )

    c3.metric(

        "Normal Weeks",

        len(weekly_sales)-len(anomalies)

    )

    st.divider()

    # ------------------------------------------------------
    # Plot
    # ------------------------------------------------------

    import plotly.graph_objects as go

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=weekly_sales["Date"],

            y=weekly_sales["Sales"],

            mode="lines",

            name="Weekly Sales"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=anomalies["Date"],

            y=anomalies["Sales"],

            mode="markers",

            marker=dict(

                color="red",

                size=10

            ),

            name="Anomaly"

        )

    )

    fig.update_layout(

        title="Weekly Sales with Anomalies",

        xaxis_title="Week",

        yaxis_title="Sales"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    # ------------------------------------------------------
    # Table
    # ------------------------------------------------------

    st.subheader("Detected Anomalies")

    anomaly_table = anomalies[

        [

            "Date",

            "Sales"

        ]

    ].copy()

    anomaly_table["Sales"] = anomaly_table["Sales"].round(2)

    st.dataframe(

        anomaly_table,

        use_container_width=True

    )

    # ------------------------------------------------------
    # Possible Explanation
    # ------------------------------------------------------

    st.subheader("Possible Business Explanation")

    explanation = []

    for _, row in anomalies.iterrows():

        month = row["Date"].month

        if month in [11,12]:

            reason = "Holiday / Festive Season Sales"

        elif month == 1:

            reason = "Post-Holiday Sales Drop"

        elif month in [6,7]:

            reason = "Seasonal Promotion"

        else:

            reason = "Unexpected Demand or Marketing Campaign"

        explanation.append(

            [

                row["Date"].date(),

                round(row["Sales"],2),

                reason

            ]

        )

    explanation_df = pd.DataFrame(

        explanation,

        columns=[

            "Date",

            "Sales",

            "Possible Reason"

        ]

    )

    st.dataframe(

        explanation_df,

        use_container_width=True

    )

    # ------------------------------------------------------
    # Download
    # ------------------------------------------------------

    csv = explanation_df.to_csv(

        index=False

    ).encode("utf-8")

    st.download_button(

        "📥 Download Anomaly Report",

        csv,

        "anomaly_report.csv",

        "text/csv"

    )

    # ==========================================================
# PAGE 4 - Product Demand Segments
# ==========================================================

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

if page == "Product Demand Segments":

    st.header("📦 Product Demand Segmentation")

    st.write(
        "K-Means clustering groups product sub-categories based on demand characteristics."
    )

    # ------------------------------------------------------
    # Feature Engineering
    # ------------------------------------------------------

    temp = df.copy()

    temp["Year"] = temp["Order Date"].dt.year

    monthly = (
        temp.groupby(
            ["Sub-Category",
             pd.Grouper(key="Order Date", freq="ME")]
        )["Sales"]
        .sum()
        .reset_index()
    )

    yearly = (
        temp.groupby(
            ["Sub-Category", "Year"]
        )["Sales"]
        .sum()
        .reset_index()
    )

    total_sales = (
        temp.groupby("Sub-Category")["Sales"]
        .sum()
    )

    avg_order = (
        temp.groupby("Sub-Category")["Sales"]
        .mean()
    )

    volatility = (
        monthly.groupby("Sub-Category")["Sales"]
        .std()
    )

    yearly_growth = (
        yearly.pivot(
            index="Sub-Category",
            columns="Year",
            values="Sales"
        )
        .fillna(0)
    )

    growth = (
        yearly_growth.pct_change(axis=1)
        .iloc[:, -1]
        .fillna(0)
    )

    features = pd.DataFrame({

        "Total Sales": total_sales,

        "Growth Rate": growth,

        "Volatility": volatility,

        "Average Order": avg_order

    }).fillna(0)

    # ------------------------------------------------------
    # Scale Features
    # ------------------------------------------------------

    scaler = StandardScaler()

    X = scaler.fit_transform(features)

    # ------------------------------------------------------
    # KMeans
    # ------------------------------------------------------

    kmeans = KMeans(

        n_clusters=4,

        random_state=42,

        n_init=10

    )

    features["Cluster"] = kmeans.fit_predict(X)

    # ------------------------------------------------------
    # Cluster Names
    # ------------------------------------------------------

    cluster_names = {

        0: "High Volume Stable Demand",

        1: "Growing Demand",

        2: "Low Volume High Volatility",

        3: "Declining Demand"

    }

    features["Demand Segment"] = (
        features["Cluster"]
        .map(cluster_names)
    )

    # ------------------------------------------------------
    # PCA
    # ------------------------------------------------------

    pca = PCA(n_components=2)

    points = pca.fit_transform(X)

    features["PC1"] = points[:, 0]

    features["PC2"] = points[:, 1]

    # ------------------------------------------------------
    # Scatter Plot
    # ------------------------------------------------------

    fig = px.scatter(

        features,

        x="PC1",

        y="PC2",

        color="Demand Segment",

        hover_name=features.index,

        title="Demand Segmentation (PCA)",

        height=600

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------------------
    # Cluster Table
    # ------------------------------------------------------

    st.subheader("Sub-Categories by Demand Cluster")

    table = features.reset_index()[

        [

            "Sub-Category",

            "Demand Segment",

            "Total Sales",

            "Growth Rate",

            "Volatility",

            "Average Order"

        ]

    ]

    st.dataframe(
        table,
        use_container_width=True
    )

    # ------------------------------------------------------
    # Cluster Counts
    # ------------------------------------------------------

    st.subheader("Products per Cluster")

    cluster_count = (
        table["Demand Segment"]
        .value_counts()
        .reset_index()
    )

    cluster_count.columns = [

        "Demand Segment",

        "Count"

    ]

    fig2 = px.bar(

        cluster_count,

        x="Demand Segment",

        y="Count",

        color="Demand Segment",

        title="Number of Sub-Categories per Cluster"

    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # ------------------------------------------------------
    # Stocking Strategy
    # ------------------------------------------------------

    st.subheader("Recommended Stocking Strategy")

    strategy = pd.DataFrame({

        "Demand Segment":[

            "High Volume Stable Demand",

            "Growing Demand",

            "Low Volume High Volatility",

            "Declining Demand"

        ],

        "Recommended Strategy":[

            "Maintain high inventory with regular replenishment.",

            "Increase inventory gradually and monitor demand closely.",

            "Keep low safety stock and replenish based on demand.",

            "Reduce inventory levels and avoid overstocking."

        ]

    })

    st.table(strategy)

    # ------------------------------------------------------
    # Download Cluster Report
    # ------------------------------------------------------

    csv = table.to_csv(index=False).encode("utf-8")

    st.download_button(

        "📥 Download Cluster Report",

        csv,

        file_name="product_demand_segments.csv",

        mime="text/csv"

    )