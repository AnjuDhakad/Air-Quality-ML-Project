
import pandas as pd
import numpy as np
import os
import time
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# Create required folders
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# Load dataset
df = pd.read_csv("dataset/cleaned_air_quality.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# Separate input features and target
X = df.drop(columns=["AQI"])
y = df["AQI"]


# Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# Create preprocessing pipeline
def create_preprocessor(scale=True, polynomial=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if polynomial:
        numerical_steps.append(
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False))
        )

    if scale:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# Define all regression models
models = {

    "Linear Regression": Pipeline([
        ("preprocessor", create_preprocessor(scale=True)),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("preprocessor", create_preprocessor(scale=True)),
        ("model", Ridge(alpha=1.0))
    ]),

    "Lasso Regression": Pipeline([
        ("preprocessor", create_preprocessor(scale=True)),
        ("model", Lasso(alpha=0.01, max_iter=10000))
    ]),

    "Polynomial Regression": Pipeline([
        ("preprocessor", create_preprocessor(
            scale=True,
            polynomial=True
        )),
        ("model", Ridge(alpha=1.0))
    ]),

    "SVR": Pipeline([
        ("preprocessor", create_preprocessor(scale=True)),
        ("model", LinearSVR(
            C=1.0,
            max_iter=10000,
            random_state=42
        ))
    ]),

    "Decision Tree": Pipeline([
        ("preprocessor", create_preprocessor(scale=False)),
        ("model", DecisionTreeRegressor(
            max_depth=15,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", create_preprocessor(scale=False)),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "AdaBoost": Pipeline([
        ("preprocessor", create_preprocessor(scale=False)),
        ("model", AdaBoostRegressor(
            n_estimators=100,
            learning_rate=0.05,
            random_state=42
        ))
    ]),

    "XGBoost": Pipeline([
        ("preprocessor", create_preprocessor(scale=False)),
        ("model", XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
            objective="reg:squarederror"
        ))
    ]),

    "Gradient Boosting": Pipeline([
        ("preprocessor", create_preprocessor(scale=False)),
        ("model", GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ])
}


# Store model evaluation results
results = []

best_model = None
best_model_name = None
best_r2 = float("-inf")


# Train and evaluate every model
for name, pipeline in models.items():

    print("\n" + "=" * 55)
    print("Training:", name)

    try:
        # Calculate training time
        start_time = time.time()

        pipeline.fit(X_train, y_train)

        training_time = time.time() - start_time

        # Calculate prediction time
        prediction_start = time.time()

        y_pred = pipeline.predict(X_test)

        prediction_time = time.time() - prediction_start

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # Calculate training R2 to check overfitting
        train_r2 = pipeline.score(X_train, y_train)

        # Calculate adjusted R2
        transformed_features = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        p = len(transformed_features)
        n = len(y_test)

        if n > p + 1:
            adjusted_r2 = 1 - (
                (1 - r2) * (n - 1) / (n - p - 1)
            )
        else:
            adjusted_r2 = np.nan

        # Store results
        results.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2,
            "Adjusted R2": adjusted_r2,
            "Training R2": train_r2,
            "Training Time": training_time,
            "Prediction Time": prediction_time
        })

        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2 Score:", round(r2, 4))
        print("Adjusted R2:", round(adjusted_r2, 4))
        print("Training R2:", round(train_r2, 4))
        print("Training Time:", round(training_time, 2), "seconds")

        # Select best model based on test R2
        if r2 > best_r2:
            best_r2 = r2
            best_model = pipeline
            best_model_name = name

    except Exception as error:
        print("Error while training", name, ":", error)


# Convert results into DataFrame
results_df = pd.DataFrame(results)

# Sort models by R2 score
results_df = results_df.sort_values(
    by="R2 Score",
    ascending=False
)

# Save comparison results
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# Save the best model
if best_model is not None:

    joblib.dump(
        best_model,
        "models/best_air_quality_model.pkl"
    )

    print("\n" + "=" * 55)
    print("BEST MODEL:", best_model_name)
    print("BEST R2 SCORE:", round(best_r2, 4))
    print("Best model saved successfully!")

else:
    print("No model was trained successfully.")


# Display final comparison
print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nModel Training Completed!")
print("Results saved in results/model_comparison.csv")
