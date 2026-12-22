import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create graphs folder if it does not exist
os.makedirs("graphs", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_air_quality.csv")

print("Dataset Shape:", df.shape)

# Display basic statistical information
print("\nStatistical Summary:")
print(df.describe())

# Display AQI distribution
print("\nAQI Statistics:")
print(df["AQI"].describe())


# 1. AQI Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["AQI"], bins=50, kde=True)

plt.title("Distribution of Air Quality Index (AQI)")
plt.xlabel("AQI")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("graphs/aqi_distribution.png")
plt.show()


# 2. City-wise Average AQI
city_aqi = df.groupby("City")["AQI"].mean().sort_values(ascending=False)

plt.figure(figsize=(12, 7))
city_aqi.plot(kind="bar")

plt.title("Average AQI by City")
plt.xlabel("City")
plt.ylabel("Average AQI")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/city_wise_aqi.png")
plt.show()


# 3. Correlation Heatmap
numeric_df = df.select_dtypes(include=["number"])
correlation = numeric_df.corr()

plt.figure(figsize=(14, 10))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Heatmap of Air Quality Features")
plt.tight_layout()
plt.savefig("graphs/correlation_heatmap.png")
plt.show()


# 4. PM2.5 vs AQI
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="PM2.5", y="AQI", alpha=0.4)

plt.title("Relationship Between PM2.5 and AQI")
plt.xlabel("PM2.5")
plt.ylabel("AQI")
plt.tight_layout()
plt.savefig("graphs/pm25_vs_aqi.png")
plt.show()


# 5. Year-wise Average AQI
year_aqi = df.groupby("Year")["AQI"].mean()

plt.figure(figsize=(10, 6))
year_aqi.plot(kind="line", marker="o")

plt.title("Year-wise Average AQI Trend")
plt.xlabel("Year")
plt.ylabel("Average AQI")
plt.grid(True)
plt.tight_layout()
plt.savefig("graphs/yearly_aqi_trend.png")
plt.show()


# Display city-wise AQI
print("\nCity-wise Average AQI:")
print(city_aqi)

# Display yearly AQI
print("\nYear-wise Average AQI:")
print(year_aqi)

print("\nEDA Completed Successfully!")
print("All graphs saved in the graphs folder.")