
import pandas as pd

# Define file paths
DATA_PATH = "dataset/city_day.csv"
OUTPUT_PATH = "dataset/cleaned_air_quality.csv"

# Load the original dataset
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

# Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Extract date-related features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Remove records where target AQI is missing
df = df.dropna(subset=["AQI"])

# Remove AQI_Bucket to prevent data leakage
df = df.drop(columns=["AQI_Bucket"])

# Remove the original Date column
df = df.drop(columns=["Date"])

# Fill missing City values
df["City"] = df["City"].fillna("Unknown")

# Save the dataset without imputing numerical missing values
df.to_csv(OUTPUT_PATH, index=False)

# Display dataset information
print("\nMissing Values:")
print(df.isnull().sum())

print("\nPreprocessing Completed Successfully!")
print("Final Dataset Shape:", df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nCleaned Dataset Saved At:", OUTPUT_PATH)
