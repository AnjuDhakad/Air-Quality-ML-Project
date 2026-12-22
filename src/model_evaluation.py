
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create graphs folder
os.makedirs("graphs", exist_ok=True)

# Load model comparison results
results = pd.read_csv("results/model_comparison.csv")

print("\nMODEL PERFORMANCE COMPARISON")
print(results.to_string(index=False))


# 1. R2 Score Comparison
plt.figure(figsize=(12, 6))
sns.barplot(data=results, x="Model", y="R2 Score")

plt.title("R2 Score Comparison of Regression Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/r2_comparison.png")
plt.close()


# 2. MAE and RMSE Comparison
metrics = results.melt(
    id_vars="Model",
    value_vars=["MAE", "RMSE"],
    var_name="Metric",
    value_name="Error Value"
)

plt.figure(figsize=(13, 6))
sns.barplot(
    data=metrics,
    x="Model",
    y="Error Value",
    hue="Metric"
)

plt.title("MAE and RMSE Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/error_comparison.png")
plt.close()


# 3. Training R2 vs Testing R2
overfitting_data = results.melt(
    id_vars="Model",
    value_vars=["Training R2", "R2 Score"],
    var_name="Dataset",
    value_name="Score"
)

plt.figure(figsize=(13, 6))
sns.barplot(
    data=overfitting_data,
    x="Model",
    y="Score",
    hue="Dataset"
)

plt.title("Training vs Testing Performance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/overfitting_comparison.png")
plt.close()


# 4. Training Time Comparison
plt.figure(figsize=(12, 6))
sns.barplot(data=results, x="Model", y="Training Time")

plt.title("Training Time Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Training Time (Seconds)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/training_time_comparison.png")
plt.close()


# 5. Actual vs Predicted AQI
df = pd.read_csv("dataset/cleaned_air_quality.csv")

X = df.drop(columns=["AQI"])
y = df["AQI"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Load saved best model
best_model = joblib.load("models/best_air_quality_model.pkl")

# Generate predictions
y_pred = best_model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nBEST MODEL EVALUATION")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))


# Actual vs Predicted Plot
plt.figure(figsize=(9, 7))

plt.scatter(y_test, y_pred, alpha=0.4)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.title("Actual vs Predicted AQI")
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")
plt.tight_layout()
plt.savefig("graphs/actual_vs_predicted.png")
plt.close()


# Save prediction results
prediction_results = pd.DataFrame({
    "Actual AQI": y_test.values,
    "Predicted AQI": y_pred
})

prediction_results.to_csv(
    "results/prediction_results.csv",
    index=False
)

print("\nModel Evaluation Completed Successfully!")
print("All evaluation graphs saved in graphs folder.")
