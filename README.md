# Walmart ACC Smart Scheduler

## Overview
A technical MVP for AI-powered appointment and technician scheduling at Walmart Auto Care Centers. The system uses synthetic data, LightGBM regression, and a modern Streamlit UI for real-time wait time prediction and booking.

---

## Features Implemented
- **Synthetic Data Generation:**
  - Realistic booking data with service, date, time, duration, and wait time logic.
- **AI Wait Time Prediction:**
  - LightGBM model trained on engineered features (hour, day, service, duration, etc.).
  - Model and encoders saved as .joblib files.
- **Booking UI (Streamlit):**
  - Multi-service selection
  - Date picker
  - "Get Slots" button triggers AI prediction for all available slots (8AM–5PM)
  - Slots displayed as color-coded cards (green/yellow/orange/red by wait time)
  - User selects a slot, confirms booking, and sees a professional confirmation alert
  - Best slot (lowest wait) is highlighted
- **Technician Assignment:**
  - Technician is randomly assigned and shown in confirmation
- **Analytics Tabs:**
  - Demand forecast, technician schedule, and notifications (demo)

---

## Technical Flow
1. **Generate Data:**
   - On first run, `walmart_acc_bookings.csv` is created with realistic logic
2. **Train Model:**
   - Run `python train_wait_time_model.py` to train and save the LightGBM model
3. **Test Model:**
   - Run `python test_model.py` to verify predictions for various scenarios
4. **Run App:**
   - Run `streamlit run smart_acc.py` to launch the UI
5. **Book a Service:**
   - Select services and date, click "Get Slots", review/pick a slot, confirm booking

---

## How to Run
1. **Create and activate a virtual environment:**
   - On Windows:
     ```bash
     python -m venv venv
     .\venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **(Optional) Generate data:**
   ```bash
   python -c "from data_generator import WalmartACCDataGenerator; WalmartACCDataGenerator().generate_and_save_persistent_data()"
   ```
4. **Train the model:**
   ```bash
   python train_wait_time_model.py
   ```
5. **Test the model:**
   ```bash
   python test_model.py
   ```
6. **Run the Streamlit app:**
   ```bash
   streamlit run smart_acc.py
   ```

---

## Current Limitations
- No real database or user authentication
- No real-time backend (all logic is local and demo/MVP)
- Wait time prediction is only as good as the synthetic data logic
- Technician assignment is random (not optimized)

---

## Next Steps (for future dev)
- Optimize technician assignment
- Add user accounts and persistent bookings
