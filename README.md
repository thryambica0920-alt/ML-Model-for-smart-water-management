# ML-Model-for-smart-water-management
This study employs a Linear Regression model for long-term water demand forecasting. The model is trained using historical population and demand data (2010–2024), where demand includes inefficiencies due to water losses. Linear Regression establishes a deterministic relationship between population growth and water demand
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# STEP 1: CREATE DATASET (Sample realistic Bangalore data)
# -----------------------------
data = pd.DataFrame({
'year': np.arange(2010, 2024),
'population_million': [8.5, 8.7, 8.9, 9.2, 9.5, 9.8, 10.2, 10.6, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5],
'temperature': [28, 29, 30, 29, 30, 31, 30, 29, 30, 31, 32, 31, 30, 31],
'humidity': [60, 62, 58, 61, 59, 57, 60, 62, 58, 57, 55, 56, 58, 57],
'water_flow': [120, 125, 130, 140, 150, 155, 160, 170, 180, 190, 200, 210, 220, 230],
'pressure': [50, 52, 48, 49, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38],
'demand_MLD': [900, 920, 950, 1000, 1050, 1100, 1150, 1200, 1300, 1400, 1500, 1600, 1700, 1800]
})

# -----------------------------
# STEP 2: DEMAND FORECAST MODEL (AI)
# -----------------------------
X = data[['year', 'population_million', 'temperature', 'humidity']]
y = data['demand_MLD']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor()
model.fit(X_train, y_train)

# Predict test accuracy
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# -----------------------------
# STEP 3: FUTURE PREDICTION (2024–2040)
# -----------------------------
future_years = np.arange(2024, 2041)

future_data = pd.DataFrame({
'year': future_years,
'population_million': np.linspace(14, 20, len(future_years)),
'temperature': np.random.randint(29, 33, len(future_years)),
'humidity': np.random.randint(55, 65, len(future_years))
})

future_predictions = model.predict(future_data)

# -----------------------------
# STEP 4: LEAKAGE DETECTION (AI)
# -----------------------------
leak_features = data[['water_flow', 'pressure']]

iso_forest = IsolationForest(contamination=0.2)
data['anomaly'] = iso_forest.fit_predict(leak_features)

# -----------------------------
# STEP 5: PLOTTING RESULTS
# -----------------------------

# Demand Forecast Graph
plt.figure()
plt.plot(data['year'], data['demand_MLD'], label="Actual Demand")
plt.plot(future_years, future_predictions, linestyle='dashed', label="Predicted Demand")
plt.xlabel("Year")
plt.ylabel("Water Demand (MLD)")
plt.title("Bangalore Water Demand Forecast till 2040")
plt.legend()
plt.show()

# Leakage Detection Graph
plt.figure()
plt.scatter(data['water_flow'], data['pressure'], c=data['anomaly'])
plt.xlabel("Water Flow")
plt.ylabel("Pressure")
plt.title("Leakage Detection using AI (Anomalies Highlighted)")
plt.show()
