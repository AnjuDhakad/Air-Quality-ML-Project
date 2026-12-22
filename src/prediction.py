import pandas as pd
import numpy as np
import joblib
import os

# Load the trained model
MODEL_PATH = "models/best_air_quality_model.pkl"

if not os.path.exists(MODEL_PATH):
    print("Trained model not found. Please train the models first.")
    exit()

model = joblib.load(MODEL_PATH)


# Function to get numerical input
def get_value(feature_name):
    while True:
        value = input(f"Enter {feature_name} (press Enter if unknown): ")

        if value.strip() == "":
            return np.nan

        try:
            number = float(value)

            if number < 0:
                print("Please enter a non-negative value.")
                continue

            return number

        except ValueError:
            print("Invalid input. Please enter a numeric value.")


# Function to classify AQI
def get_aqi_category(aqi):

    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"


# Display application heading
print("\n" + "=" * 45)
print("       AIR QUALITY INDEX PREDICTION")
print("=" * 45)

# Get city input
city = input("\nEnter City Name: ").strip()

if not city:
    city = "Unknown"


# Get pollutant values
print("\nEnter Air Pollutant Values:")

pm25 = get_value("PM2.5")
pm10 = get_value("PM10")
no = get_value("NO")
no2 = get_value("NO2")
nox = get_value("NOx")
nh3 = get_value("NH3")
co = get_value("CO")
so2 = get_value("SO2")
o3 = get_value("O3")
benzene = get_value("Benzene")
toluene = get_value("Toluene")
xylene = get_value("Xylene")


# Get date information
print("\nEnter Date Information:")

year = get_value("Year")
month = get_value("Month")
day = get_value("Day")


# Create input DataFrame
input_data = pd.DataFrame([{
    "City": city,
    "PM2.5": pm25,
    "PM10": pm10,
    "NO": no,
    "NO2": no2,
    "NOx": nox,
    "NH3": nh3,
    "CO": co,
    "SO2": so2,
    "O3": o3,
    "Benzene": benzene,
    "Toluene": toluene,
    "Xylene": xylene,
    "Year": year,
    "Month": month,
    "Day": day
}])


# Predict AQI
predicted_aqi = model.predict(input_data)[0]

# Display prediction
category = get_aqi_category(predicted_aqi)

print("\n" + "=" * 45)
print("          AQI PREDICTION RESULT")
print("=" * 45)

print("City:", city)
print("Predicted AQI:", round(predicted_aqi, 2))
print("Air Quality Category:", category)

print("=" * 45)
print("\nPrediction Completed Successfully!")