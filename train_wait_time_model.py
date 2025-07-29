import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import joblib
from lightgbm import plot_importance
import matplotlib.pyplot as plt
import random

# Load the persistent dataset
df = pd.read_csv('walmart_acc_bookings.csv')

# Feature engineering
# Combine booking_date and start_time for datetime features
if 'booking_datetime' not in df.columns:
    df['booking_datetime'] = pd.to_datetime(df['booking_date'].astype(str) + ' ' + df['start_time'])
df['hour_of_day'] = df['booking_datetime'].dt.hour
df['day_of_week'] = df['booking_datetime'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

# Service encoding (label encoding)
le_service = LabelEncoder()
df['service_encoded'] = le_service.fit_transform(df['service'])

# Technician encoding (optional, for tech-specific effects)
le_tech = LabelEncoder()
df['technician_encoded'] = le_tech.fit_transform(df['technician'])

# Features and target
target = 'wait_time'
features = [
    'hour_of_day',
    'day_of_week',
    'is_weekend',
    'service_encoded',
    'service_rating',
    'duration',
    'technician_encoded'
]

X = df[features]
y = df[target]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("[INFO] Training LightGBM model, please wait...")

# Train LightGBM regressor
param_grid = {
    'num_leaves': [20, 31, 50],
    'learning_rate': [0.05, 0.1, 0.2],
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'min_child_samples': [5, 10, 20]
}

base_model = lgb.LGBMRegressor(random_state=42, verbose=-1)
grid = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring='neg_mean_absolute_error',
    cv=3,
    n_jobs=-1,
    verbose=0  # Suppress GridSearchCV output as well
)
grid.fit(X_train, y_train)

model = grid.best_estimator_
print("Best params:", grid.best_params_)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"MAE: {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")

# Cross-validation
scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_absolute_error')
mean_score = -scores.mean()
print(f"Cross-validated MAE: {mean_score:.2f} minutes")

# Save the model and encoders
joblib.dump(model, 'wait_time_lgbm_model.joblib')
joblib.dump(le_service, 'service_label_encoder.joblib')
joblib.dump(le_tech, 'technician_label_encoder.joblib')
print("Model and encoders saved.")

plot_importance(model, max_num_features=10)
plt.show()

df_test = X_test.copy()
df_test['y_true'] = y_test
df_test['y_pred'] = model.predict(X_test)
df_test['error'] = abs(df_test['y_true'] - df_test['y_pred'])

# Error vs hour
df_test.groupby('hour_of_day')['error'].mean().plot(kind='bar', title='Error vs Hour')
plt.show()

# Error vs service
df_test['service'] = le_service.inverse_transform(df_test['service_encoded'])
df_test.groupby('service')['error'].mean().plot(kind='bar', title='Error vs Service')
plt.show()

# Error histogram
df_test['error'].hist(bins=20)
plt.title('Prediction Error Histogram')
plt.xlabel('Absolute Error (minutes)')
plt.ylabel('Frequency')
plt.show()

def estimate_wait_time(start_time, service, is_weekend):
    """
    Estimate wait time based on time, service, and weekend flag.
    start_time: datetime.time or datetime.datetime
    service: str
    is_weekend: bool
    """
    base_wait = 3  # Lower base

    hourly_load_map = {
        8: 0.1, 9: 0.3,
        10: 1.0, 11: 1.2, 12: 1.1,
        13: 0.9, 14: 0.6, 15: 0.4
    }

    service_complexity_map = {
        "Fluid Check": 0.3,
        "Air Filter Replacement": 0.4,
        "Oil Change": 0.5,
        "Battery Replacement": 0.8,
        "Brake Inspection": 1.2
    }

    hour = start_time.hour
    base_load = hourly_load_map.get(hour, 0.2)
    complexity = service_complexity_map.get(service, 0.5)
    tech_load = random.randint(0, 3) * 0.1
    weekend_penalty = 0.2 if is_weekend else 0

    wait_time = int(
        base_wait +
        (base_load * 10) +
        (complexity * 6) +
        (tech_load * 2) +
        (weekend_penalty * 10) +
        random.uniform(-1, 2)
    )
    return wait_time

# Example usage:
# import datetime
# wait = estimate_wait_time(datetime.datetime.now(), "Oil Change", False)
# print("Estimated wait time:", wait)