# Air Quality Prediction Using Machine Learning

## 1. Project Overview

Air Quality Prediction Using Machine Learning is a machine learning-based project designed to predict the Air Quality Index (AQI) using different air pollutant concentrations and environmental information.

The project analyzes historical air quality data and applies multiple machine learning regression algorithms to identify the most suitable model for AQI prediction.

The system also provides an interactive prediction interface where users can enter pollutant values and receive an estimated AQI along with its air quality category.

## 2. Project Objectives

- Analyze historical air quality data.
- Perform data cleaning and preprocessing.
- Explore relationships between air pollutants and AQI.
- Implement and compare multiple machine learning algorithms.
- Identify the best-performing prediction model.
- Develop an interactive AQI prediction system.

## 3. Dataset Description

**Dataset:** Air Quality Data in India

**Original Dataset:** `city_day.csv`

**Original Dataset Shape:** 29,531 rows × 16 columns

**Cleaned Dataset Shape:** 24,850 rows × 17 columns

The dataset contains information about:

- City
- Date
- PM2.5
- PM10
- NO
- NO2
- NOx
- NH3
- CO
- SO2
- O3
- Benzene
- Toluene
- Xylene
- AQI
- AQI_Bucket

The target variable is **AQI (Air Quality Index)**.

The AQI_Bucket column is removed during preprocessing to prevent target leakage.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- VS Code

## 5. Machine Learning Algorithms

The following 10 regression algorithms were implemented and evaluated:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Polynomial Regression
5. Support Vector Regression (SVR)
6. Decision Tree Regressor
7. Random Forest Regressor
8. AdaBoost Regressor
9. XGBoost Regressor
10. Gradient Boosting Regressor

## 6. Project Methodology

### Step 1: Data Preprocessing
- Removed duplicate records.
- Handled missing AQI values.
- Extracted Year, Month, and Day from the Date column.
- Removed unnecessary columns.
- Prepared numerical and categorical features.
- Applied missing-value imputation inside the training pipeline.

### Step 2: Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand:
- AQI distribution.
- City-wise AQI patterns.
- Correlation between pollutants.
- Relationship between PM2.5 and AQI.
- Yearly AQI trends.

### Step 3: Model Training

- Divided the dataset into 80% training and 20% testing data.
- Trained 10 different regression algorithms.
- Used preprocessing pipelines for numerical and categorical features.
- Evaluated models using multiple performance metrics.

### Step 4: Model Evaluation

The following evaluation metrics were used:

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score
- Adjusted R² Score
- Training R² Score
- Training Time
- Prediction Time

### Step 5: AQI Prediction

Developed an interactive Python-based prediction system.

Users can enter:
- City name
- Air pollutant concentrations
- Year, Month, and Day

The trained model predicts AQI and displays the corresponding air quality category.

## 7. Model Performance Comparison

The following table shows the performance of the implemented algorithms:

| Model | R² Score |
|---|---:|
| Random Forest | 91.36% |
| XGBoost | 90.30% |
| Gradient Boosting | 89.67% |
| Polynomial Regression | 87.48% |
| Decision Tree | 83.71% |
| Linear Regression | 82.44% |
| Ridge Regression | 82.44% |
| Lasso Regression | 82.43% |
| SVR | 80.86% |
| AdaBoost | 77.30% |

## 8. Best Model

**Selected Model:** Random Forest Regressor

The Random Forest Regressor achieved the highest test R² score among the evaluated models.

Performance:

- R² Score: 0.9136
- MAE: 20.33
- MSE: 1582.34
- RMSE: 39.78
- Training R² Score: 0.9835

The trained model is saved as:

`models/best_air_quality_model.pkl`

## 9. Sample Prediction

The prediction system was tested using sample pollutant values for Ahmedabad.

**Prediction Output:**

- City: Ahmedabad
- Predicted AQI: 212.64
- Air Quality Category: Poor
- Status: Prediction Completed Successfully

This is an illustrative model prediction based on the entered sample values, not a live air-quality measurement.

## 10. Project Structure

```text
Air_Quality_ML_Project/
│
├── dataset/
│   ├── city_day.csv
│   └── cleaned_air_quality.csv
│
├── notebooks/
│
├── models/
│   └── best_air_quality_model.pkl
│
├── graphs/
│   ├── aqi_distribution.png
│   ├── city_wise_aqi.png
│   ├── correlation_heatmap.png
│   ├── pm25_vs_aqi.png
│   ├── yearly_aqi_trend.png
│   ├── r2_comparison.png
│   ├── error_comparison.png
│   ├── overfitting_comparison.png
│   ├── training_time_comparison.png
│   └── actual_vs_predicted.png
│
├── results/
│   ├── model_comparison.csv
│   └── prediction_results.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_models.py
│   ├── model_evaluation.py
│   └── prediction.py
│
├── main.py
├── requirements.txt
└── README.md
```

## 11. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
```

### Step 2: Navigate to the Project Folder

```bash
cd Air_Quality_ML_Project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run Data Preprocessing

```bash
python src/data_preprocessing.py
```

### Step 7: Perform Exploratory Data Analysis

```bash
python src/eda.py
```

### Step 8: Train Machine Learning Models

```bash
python src/train_models.py
```

### Step 9: Evaluate Model Performance

```bash
python src/model_evaluation.py
```

### Step 10: Run AQI Prediction

```bash
python src/prediction.py
```

## 12. Conclusion

This project demonstrates how machine learning techniques can be used to estimate air quality based on pollutant concentrations and related environmental information.

After implementing and comparing 10 regression algorithms, the Random Forest Regressor achieved the best performance with an R² score of approximately 91.36%.

The project combines data preprocessing, exploratory data analysis, machine learning model development, performance evaluation, and interactive prediction into a single workflow.

It provides a practical demonstration of applying machine learning to an environmental data analysis problem.

**Note:** The predictions are estimates based on historical training data and should not be treated as official AQI readings or used as a substitute for real-time monitoring.

## 13. Future Scope

- Integrate real-time air quality data through APIs.
- Develop a web-based AQI prediction application.
- Add interactive dashboards and visualizations.
- Explore additional environmental and weather-related features.
- Deploy the trained model for public access.