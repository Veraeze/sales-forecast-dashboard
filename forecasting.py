import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# Load the dataset
df = pd.read_csv("Sample - Superstore.csv", encoding="latin1")

# # Take a first look
# print("Shape of the data:")
# print(df.shape)

# print("\nColumn names:")
# print(df.columns.tolist())

# print("\nFirst 5 rows:")
# print(df.head())

# select the columns  we need for forecasting
df = df[["Order Date", "Sales"]]

#convert order date to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])

# group sales by month and add them up
df = df.groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"].sum().reset_index()

# rename columns
df.columns = ["Date", "Sales"]

# # Plot the monthly sales
# plt.figure(figsize=(12, 5))
# plt.plot(df["Date"], df["Sales"], color="green", linewidth=2)
# plt.title("Monthly Sales Over Time")
# plt.xlabel("Date")
# plt.ylabel("Sales ($)")
# plt.tight_layout()
# plt.show()

# Prepare the data for Prophet
prophet_df = df.rename(columns={"Date": "ds", "Sales": "y"})

# Create and fit the Prophet model
model = Prophet()
model.fit(prophet_df)

# Create a future dataframe for the next 12 months
future = model.make_future_dataframe(periods=12, freq="ME")

# generate the forecast
forecast = model.predict(future)

# # show the forecasted values
# print("\nForecasted Sales for the next 12 months:")
# print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(12))

# Plot the forecast
fig = model.plot(forecast)
plt.title("Sales Forecast: Next 12 Months")
plt.xlabel("Date")
plt.ylabel("Sales ($)")
plt.tight_layout()
plt.show()