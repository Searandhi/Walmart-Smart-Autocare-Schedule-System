import joblib
import pandas as pd

# Load the model and encoders
model = joblib.load("wait_time_lgbm_model.joblib")
service_encoder = joblib.load("service_label_encoder.joblib")
technician_encoder = joblib.load("technician_label_encoder.joblib")

def predict_wait_time(hour, day_of_week, is_weekend, service, rating, duration, technician):
    service_enc = service_encoder.transform([service])[0]
    technician_enc = technician_encoder.transform([technician])[0]
    features = pd.DataFrame(
        [[hour, day_of_week, is_weekend, service_enc, rating, duration, technician_enc]],
        columns=[
            'hour_of_day', 'day_of_week', 'is_weekend',
            'service_encoded', 'service_rating', 'duration', 'technician_encoded'
        ]
    )
    prediction = model.predict(features)
    return round(prediction[0], 2)

# Example test cases (peak/complex)
test_1 = predict_wait_time(11, 2, 0, "Brake Inspection", 4.5, 60, "Alice")
test_2 = predict_wait_time(9, 5, 1, "Oil Change", 4.2, 40, "Charlie")
test_3 = predict_wait_time(14, 0, 0, "Battery Replacement", 4.8, 55, "Bob")

print("Brake Inspection at 11AM (weekday):", test_1, "min")
print("Oil Change at 9AM (Saturday):", test_2, "min")
print("Battery Replacement at 2PM (Monday):", test_3, "min")

# Low-load scenario test cases (easy services, early hours, weekday)
low_1 = predict_wait_time(8, 1, 0, "Oil Change", 5.0, 35, "Alice")
low_2 = predict_wait_time(8, 3, 0, "Air Filter Replacement", 4.9, 20, "Bob")
low_3 = predict_wait_time(9, 4, 0, "Fluid Check", 5.0, 15, "Charlie")

print("Oil Change at 8AM (Tuesday):", low_1, "min")
print("Air Filter Replacement at 8AM (Thursday):", low_2, "min")
print("Fluid Check at 9AM (Friday):", low_3, "min") 