import streamlit as st
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

st.set_page_config(page_title="Sales Forecast Dashboard | OmahTech", layout="wide")

# Branding
st.markdown("### OmahTech")
st.title("Sales Forecast Dashboard")
st.write("Upload your sales data and get a 12-month forecast instantly.")

uploaded_file = st.file_uploader("Upload your sales CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, encoding="latin1")
    st.success("File uploaded successfully!")
    st.write("Here is a preview of your data:")
    st.dataframe(df.head())

    st.subheader("Select Your Columns")
    st.write("Tell us which columns contain your date and sales figures.")

    all_columns = df.columns.tolist()

    date_col = st.selectbox(
        "Which column contains the date?",
        options=all_columns,
        index=0
    )

    sales_col = st.selectbox(
        "Which column contains the sales amount?",
        options=all_columns,
        index=1
    )

    if st.button("Generate Forecast"):
        try:
            df[date_col] = pd.to_datetime(df[date_col])
            df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce")
            df = df.dropna(subset=[date_col, sales_col])

            monthly = df.groupby(pd.Grouper(key=date_col, freq="ME"))[sales_col].sum().reset_index()
            monthly.columns = ["Date", "Sales"]

            # Check if the last month is incomplete and drop it if so
            last_month = monthly["Date"].iloc[-1]
            last_month_data = df[pd.to_datetime(df[date_col]).dt.to_period("M") == last_month.to_period("M")]
            expected_days = last_month.days_in_month
            actual_days = last_month_data[date_col].dt.day.nunique()

            if actual_days < expected_days * 0.7:
                monthly = monthly.iloc[:-1]

            # Monthly sales trend - now uses clean trimmed data
            st.subheader("Monthly Sales Trend")
            fig1, ax1 = plt.subplots(figsize=(12, 4))
            ax1.plot(monthly["Date"], monthly["Sales"], color="green", linewidth=2)
            ax1.set_title("Monthly Sales Over Time")
            ax1.set_xlabel("Date")
            ax1.set_ylabel("Sales")
            fig1.patch.set_facecolor("#0e1117")
            ax1.set_facecolor("#0e1117")
            ax1.tick_params(colors="white")
            ax1.xaxis.label.set_color("white")
            ax1.yaxis.label.set_color("white")
            ax1.title.set_color("white")
            st.pyplot(fig1)

            # Prophet forecast
            st.subheader("12 Month Sales Forecast")
            prophet_df = monthly.rename(columns={"Date": "ds", "Sales": "y"})
            # Check if the last month is incomplete and drop it if so
            last_month = monthly["Date"].iloc[-1]
            last_month_data = df[pd.to_datetime(df[date_col]).dt.to_period("M") == last_month.to_period("M")]
            expected_days = last_month.days_in_month
            actual_days = last_month_data[date_col].dt.day.nunique()

            if actual_days < expected_days * 0.7:
                monthly = monthly.iloc[:-1]

            prophet_df = monthly.rename(columns={"Date": "ds", "Sales": "y"})
            model = Prophet()
            model.fit(prophet_df)
            future = model.make_future_dataframe(periods=12, freq="ME")
            forecast = model.predict(future)

            fig2, ax2 = plt.subplots(figsize=(12, 4))
            ax2.plot(monthly["Date"], monthly["Sales"],
                     color="green", linewidth=2, label="Actual Sales")
            ax2.plot(forecast["ds"], forecast["yhat"],
                     color="blue", linewidth=2, label="Forecast")
            ax2.fill_between(forecast["ds"],
                             forecast["yhat_lower"],
                             forecast["yhat_upper"],
                             color="blue", alpha=0.1, label="Confidence Range")
            ax2.set_title("Sales Forecast: Next 12 Months")
            ax2.set_xlabel("Date")
            ax2.set_ylabel("Sales")
            ax2.legend()
            fig2.patch.set_facecolor("#0e1117")
            ax2.set_facecolor("#0e1117")
            ax2.tick_params(colors="white")
            ax2.xaxis.label.set_color("white")
            ax2.yaxis.label.set_color("white")
            ax2.title.set_color("white")
            ax2.legend(facecolor="#0e1117", labelcolor="white")
            st.pyplot(fig2)

            # Forecast summary table
            st.subheader("Forecast Summary")
            future_only = forecast[forecast["ds"] > monthly["Date"].max()].copy()
            future_only = future_only[["ds", "yhat", "yhat_lower", "yhat_upper"]].reset_index(drop=True)
            future_only.columns = ["Month", "Predicted Sales", "Low Estimate", "High Estimate"]
            future_only["Month"] = future_only["Month"].dt.strftime("%B %Y")
            future_only["Predicted Sales"] = future_only["Predicted Sales"].round(2)
            future_only["Low Estimate"] = future_only["Low Estimate"].round(2)
            future_only["High Estimate"] = future_only["High Estimate"].round(2)
            st.dataframe(future_only)

            # ---- INTERPRETATION SUMMARY ----
            st.subheader("What This Means for Your Business")

            # Trend direction
            first_half = monthly["Sales"].iloc[:len(monthly)//2].mean()
            second_half = monthly["Sales"].iloc[len(monthly)//2:].mean()
            if second_half > first_half * 1.05:
                trend = "growing"
                trend_detail = "Your sales have been on an upward trajectory. The forecast reflects continued momentum if current conditions hold."
            elif second_half < first_half * 0.95:
                trend = "declining"
                trend_detail = "Your sales have been trending downward. The forecast accounts for this and projects continued pressure unless conditions change."
            else:
                trend = "stable"
                trend_detail = "Your sales have been relatively stable with no strong growth or decline trend detected."

            # Best and worst forecast months
            future_forecast = forecast[forecast["ds"] > monthly["Date"].max()].copy()
            best_month = future_forecast.loc[future_forecast["yhat"].idxmax()]
            worst_month = future_forecast.loc[future_forecast["yhat"].idxmin()]

            best_month_name = best_month["ds"].strftime("%B %Y")
            worst_month_name = worst_month["ds"].strftime("%B %Y")
            best_month_value = round(best_month["yhat"], 2)
            worst_month_value = round(worst_month["yhat"], 2)

            # Seasonal pattern
            monthly["Month_Num"] = pd.to_datetime(monthly["Date"]).dt.month
            seasonal = monthly.groupby("Month_Num")["Sales"].mean()
            peak_month_num = seasonal.idxmax()
            peak_month_name = pd.Timestamp(2024, peak_month_num, 1).strftime("%B")

            # Total forecast range
            total_low = round(future_forecast["yhat_lower"].sum(), 2)
            total_high = round(future_forecast["yhat_upper"].sum(), 2)
            total_predicted = round(future_forecast["yhat"].sum(), 2)

            # Display metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Overall Trend", trend.capitalize())
            with col2:
                st.metric("Strongest Month Ahead", best_month_name, f"{best_month_value:,.2f}")
            with col3:
                st.metric("Weakest Month Ahead", worst_month_name, f"{worst_month_value:,.2f}")

            col4, col5 = st.columns(2)
            with col4:
                st.metric("Projected 12-Month Revenue", f"{total_predicted:,.2f}")
            with col5:
                st.metric("Revenue Range (Low to High)", f"{total_low:,.2f} to {total_high:,.2f}")

            # Plain English summary
            st.markdown("#### Summary")
            summary = f"""
Based on your historical sales data, your business is currently **{trend}**. {trend_detail}

Looking at the next 12 months, your strongest projected month is **{best_month_name}** 
with expected sales of **{best_month_value:,.2f}**. Your weakest projected month is 
**{worst_month_name}** with expected sales of **{worst_month_value:,.2f}**. 
This is a good period to plan promotions, reduce discretionary spend, or build up inventory ahead of the stronger months.

Historically, **{peak_month_name}** tends to be your strongest month of the year based on past performance. 
If this pattern holds, you should plan your peak inventory, staffing, and marketing activity ahead of this period.

In total, your business is projected to generate between **{total_low:,.2f}** and **{total_high:,.2f}** 
over the next 12 months, with a central estimate of **{total_predicted:,.2f}**. 
Use the lower estimate for conservative planning and the higher estimate to understand your upside potential.
            """
            st.markdown(summary)

            st.markdown("---")
            st.markdown("Built by **OmahTech** · [omahtech.co](https://omahtech.co)")

        except Exception as e:
            st.error(f"Something went wrong: {e}. Please check that you selected the correct columns.")