import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import random
from datetime import datetime, timedelta
from data_generator import WalmartACCDataGenerator
import os
import joblib

# Persistent data file name
DATA_FILE = 'walmart_acc_bookings.csv'

# Load the trained model and encoders
model = joblib.load("wait_time_lgbm_model.joblib")
service_encoder = joblib.load("service_label_encoder.joblib")
technician_encoder = joblib.load("technician_label_encoder.joblib")

# Service duration map for all services
service_duration_map = {
    "Oil Change": 45,
    "Battery Replacement": 50,
    "Brake Inspection": 60,
    "Tire Rotation": 35,
    "Air Filter Replacement": 20,
    "Fluid Check": 15
}

# Prediction function for wait time
def predict_wait_time(hour, day_of_week, is_weekend, service, rating, duration, technician):
    service_enc = service_encoder.transform([service])[0]
    technician_enc = technician_encoder.transform([technician])[0]
    features = pd.DataFrame(
        [[hour, day_of_week, is_weekend, service_enc, rating, duration, technician_enc]],
        columns=pd.Index([
            'hour_of_day', 'day_of_week', 'is_weekend',
            'service_encoded', 'service_rating', 'duration', 'technician_encoded'
        ])
    )
    prediction = model.predict(features)
    return round(prediction[0], 1)

# Initialize the data generator and load persistent data
@st.cache_resource
def get_data_and_generator():
    """
    Create or retrieve a cached instance of WalmartACCDataGenerator and persistent data.
    """
    generator = WalmartACCDataGenerator()
    df = generator.generate_and_save_persistent_data(filename=DATA_FILE)
    # After loading persistent_data
    # Feature engineering for AI modeling
    df['booking_datetime'] = pd.to_datetime(df['booking_date'].astype(str) + ' ' + df['start_time'])
    df['hour'] = df['booking_datetime'].dt.hour
    df['day_of_week'] = df['booking_datetime'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    service_complexity_map = {
        'Oil Change': 1,
        'Tire Rotation': 1,
        'Battery Replacement': 2,
        'Brake Inspection': 2,
        'Air Filter Replacement': 1,
        'Fluid Check': 1
    }
    df['service_complexity'] = df['service'].replace(service_complexity_map)
    return generator, df

generator, persistent_data = get_data_and_generator()

st.set_page_config(page_title="Walmart ACC Smart Scheduler", layout="wide")

st.markdown("""
# Welcome to the Walmart Auto Care Center Smart Scheduler

We're here to make your car service experience smooth, quick, and hassle-free. Book your service, check your status, and see what's happening in the shop—all in one place. If you have any questions, just ask a team member at the desk!
""")

tab1, tab2, tab3, tab4 = st.tabs(["📅 Booking", "📈 Demand Forecast", "👨‍🔧 Technician Assignment", "�� Notifications"])

# Mock service details and pricing
service_details = {
    "Oil Change": {"desc": "Replace engine oil and filter.", "price": 39.99},
    "Battery Replacement": {"desc": "Install new battery and test charging system.", "price": 89.99},
    "Brake Inspection": {"desc": "Inspect brake pads, rotors, and fluid.", "price": 49.99},
    "Tire Rotation": {"desc": "Rotate tires for even wear.", "price": 29.99},
    "Air Filter Replacement": {"desc": "Replace engine air filter.", "price": 19.99},
    "Fluid Check": {"desc": "Check and top off all fluids.", "price": 14.99},
    "Diagnostics": {"desc": "Computerized vehicle diagnostics.", "price": 59.99},
    "Engine Repair": {"desc": "Advanced engine diagnostics and repair.", "price": 199.99},
}

# Mock inventory system
mock_inventory = {
    "Oil Filter": 10,
    "Engine Oil": 20,
    "Battery": 5,
    "Brake Pads": 8,
    "Tires": 12,
    "Air Filter": 7,
    "Coolant": 15,
}

# Mock booking and service history storage (in-memory for demo)
if "booking_history" not in st.session_state:
    st.session_state.booking_history = []
if "service_status" not in st.session_state:
    st.session_state.service_status = {}

# Add new tabs
new_tabs = st.tabs([
    "Service Status", "My Service History", "Shop Dashboard", "Technician Portal"
])

def get_time_slots(selected_date):
    slots = []
    start_time = datetime.combine(selected_date, datetime.min.time()).replace(hour=8)
    for i in range(10):  # 8 AM to 5 PM
        slots.append(start_time + timedelta(hours=i))
    return slots

def booking_tab_enhanced():
    st.markdown("## Book Your Service Appointment")
    st.markdown("---")
    services = [s for s in service_details.keys() if s in service_encoder.classes_]
    selected_services = st.multiselect("What can we help you with today?", services, key="service_select_enhanced")
    st.session_state.selected_services = selected_services

    # Show service details and pricing
    if selected_services:
        for s in selected_services:
            st.markdown(f"**{s}**: {service_details[s]['desc']}  ")
            st.markdown(f"<span style='color:green;'>Price: ${service_details[s]['price']:.2f}</span>", unsafe_allow_html=True)
    st.markdown("---")

    # Booking date input
    selected_date = st.date_input("When would you like to come in?", min_value=datetime.today().date(), key="date_select_enhanced")

    # Show estimated total duration and price
    if selected_services:
        total_duration = sum([service_duration_map.get(s, 45) for s in selected_services])
        total_price = sum([service_details[s]["price"] for s in selected_services])
        service_for_model = max(selected_services, key=lambda s: service_duration_map.get(s, 45))
        st.info(f"Your visit will take about {total_duration} minutes. Total: ${total_price:.2f}")
    else:
        total_duration = 45
        total_price = 39.99
        service_for_model = "Oil Change"

    st.markdown("---")

    # Inventory check
    if selected_services:
        st.subheader("Parts Inventory Check (for your info)")
        for s in selected_services:
            if s == "Oil Change":
                needed = ["Oil Filter", "Engine Oil"]
            elif s == "Battery Replacement":
                needed = ["Battery"]
            elif s == "Brake Inspection":
                needed = ["Brake Pads"]
            elif s == "Tire Rotation":
                needed = ["Tires"]
            elif s == "Air Filter Replacement":
                needed = ["Air Filter"]
            elif s == "Fluid Check":
                needed = ["Coolant"]
            else:
                needed = []
            for part in needed:
                qty = mock_inventory.get(part, 0)
                if qty <= 2:
                    st.warning(f"Heads up: {part} is running low ({qty} left)")
                else:
                    st.success(f"{part}: {qty} in stock")

    # Get Slots button
    if 'show_slots_enhanced' not in st.session_state:
        st.session_state.show_slots_enhanced = False
    if st.button("Show Available Times", key="get_slots_btn_enhanced"):
        st.session_state.show_slots_enhanced = True
        st.session_state.selected_slot_enhanced = None

    # Only show slots after clicking Get Slots
    if st.session_state.show_slots_enhanced and selected_services:
        st.subheader("Pick a Time That Works for You")
        time_slots = get_time_slots(selected_date)
        wait_times = []
        day_of_week = selected_date.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0
        techs = ["Alice", "Bob", "Charlie"]
        tech = random.choice(techs)
        for t in time_slots:
            hour = t.hour
            rating = 4.5
            pred = predict_wait_time(hour, day_of_week, is_weekend, service_for_model, rating, total_duration, tech)
            wait_times.append(pred)
        best_index = int(np.argmin(wait_times))
        best_slot = time_slots[best_index]
        best_wait = wait_times[best_index]
        st.info(f" Best Slot: {best_slot.strftime('%I:%M %p')} with estimated wait: {best_wait} mins", icon="💡")
        for i in range(0, len(time_slots), 3):
            cols = st.columns(3)
            for j, col in enumerate(cols):
                if i + j < len(time_slots):
                    slot = time_slots[i + j]
                    wait = wait_times[i + j]
                    end_time = (slot + timedelta(minutes=total_duration)).strftime('%I:%M %p')
                    color = "#4CAF50" if wait <= 8 else ("#FFD600" if wait <= 14 else ("#FFA500" if wait <= 18 else "#F44336"))
                    is_best = (i + j) == best_index
                    is_selected = (
                        'selected_slot_enhanced' in st.session_state and st.session_state.selected_slot_enhanced == slot.strftime('%H:%M')
                    )
                    btn_label = f"""<div style=\"padding:12px 8px;border-radius:10px;background:{color};color:{'white' if color in ['#4CAF50','#F44336','#FFA500'] else 'black'};font-weight:bold;text-align:center;box-shadow:0 2px 6px #0001;min-height:90px;border:2px solid {'#2196F3' if is_selected else 'transparent'};cursor:pointer;\">"""
                    btn_label += f"{'⭐ ' if is_best else ''}<span style='font-size:1.2em;'>⏰ {slot.strftime('%I:%M %p')}</span><br>"
                    btn_label += f"<span style='font-size:1.3em;'>Estimated Wait: <b>{wait} min</b></span><br>"
                    btn_label += f"<span style='font-size:0.95em;'>Est. Finish: {end_time}</span>"
                    btn_label += "</div>"
                    if col.button("Select", key=f"slot_btn_enhanced_{i+j}"):
                        st.session_state.selected_slot_enhanced = slot.strftime('%H:%M')
                    col.markdown(btn_label, unsafe_allow_html=True)
        st.markdown("---")
        if 'selected_slot_enhanced' in st.session_state and st.session_state.selected_slot_enhanced:
            slot_time = st.session_state.selected_slot_enhanced
            slot_dt = datetime.combine(selected_date, datetime.strptime(slot_time, '%H:%M').time())
            if st.button("✅ Confirm Booking", key="confirm_booking_btn_enhanced"):
                assigned_tech = random.choice(["Alice", "Bob", "Charlie"])
                # Decrement inventory for demo
                for s in selected_services:
                    if s == "Oil Change":
                        mock_inventory["Oil Filter"] -= 1
                        mock_inventory["Engine Oil"] -= 1
                    elif s == "Battery Replacement":
                        mock_inventory["Battery"] -= 1
                    elif s == "Brake Inspection":
                        mock_inventory["Brake Pads"] -= 1
                    elif s == "Tire Rotation":
                        mock_inventory["Tires"] -= 1
                    elif s == "Air Filter Replacement":
                        mock_inventory["Air Filter"] -= 1
                    elif s == "Fluid Check":
                        mock_inventory["Coolant"] -= 1
                # Save booking to history
                booking_id = f"B{random.randint(1000,9999)}"
                booking = {
                    "booking_id": booking_id,
                    "date": str(selected_date),
                    "time": slot_dt.strftime('%I:%M %p'),
                    "services": ', '.join(selected_services),
                    "technician": assigned_tech,
                    "duration": total_duration,
                    "price": total_price,
                    "status": "Booked",
                }
                st.session_state.booking_history.append(booking)
                st.session_state.service_status[booking_id] = "Booked"
                st.balloons()
                st.success(f'''🎉 Booking Confirmed!\n\n**Booking ID:** {booking_id}\n**Date:** {selected_date}\n**Time:** {slot_dt.strftime('%I:%M %p')}\n**Services:** {', '.join(selected_services)}\n**Technician:** {assigned_tech}\n**Estimated Duration:** {total_duration} min\n**Estimated Finish:** {(slot_dt + timedelta(minutes=total_duration)).strftime('%I:%M %p')}\n**Total Price:** ${total_price:.2f}''', icon="✅")

def demand_forecast_tab():
    """
    Render the Demand Forecast tab UI for Walmart ACC Smart Scheduler.
    Displays demand patterns using real booking data.
    """
    st.header("Demand Forecast and Analytics")
    
    # Date selection
    col1, col2 = st.columns([2, 1])
    with col1:
        # Get min and max dates from persistent data
        min_date = pd.to_datetime(persistent_data['booking_date']).min().date()
        max_date = pd.to_datetime(persistent_data['booking_date']).max().date()
        
        # Set default range within bounds
        default_start = datetime.now().date()
        if default_start < min_date:
            default_start = min_date
        if default_start > max_date:
            default_start = max_date
            
        default_end = min(default_start + timedelta(days=7), max_date)
            
        date_range = st.date_input(
            "Select Date Range",
            value=(default_start, default_end),
            min_value=min_date,
            max_value=max_date
        )
    
    with col2:
        view_type = st.selectbox(
            "View Type",
            ["Daily Demand", "Service Distribution", "Wait Time Analysis"]
        )
    
    # Filter persistent data for the selected date range
    if len(date_range) == 2:
        start_date, end_date = date_range
        # Ensure booking_date is datetime64[ns] and start/end are Timestamps
        data = persistent_data.copy()
        data['booking_date'] = pd.to_datetime(data['booking_date'])
        start_ts = pd.to_datetime(start_date)
        end_ts = pd.to_datetime(end_date)
        mask = (data['booking_date'] >= start_ts) & (data['booking_date'] <= end_ts)
        data = data.loc[mask].copy()
        
        if view_type == "Daily Demand":
            # Aggregate bookings by hour
            hourly_data = data.copy()
            hourly_data['hour'] = pd.to_datetime(hourly_data['start_time'], format='%H:%M').dt.hour
            hourly_counts = hourly_data.groupby('hour').size().reset_index(name='count')
            
            fig = px.line(hourly_counts, x='hour', y='count',
                         title='Hourly Demand Pattern',
                         labels={'hour': 'Hour of Day', 'count': 'Number of Bookings'},
                         markers=True)
            fig.update_layout(xaxis=dict(tickmode='array', 
                                       ticktext=[f'{i:02d}:00' for i in range(8, 18)],
                                       tickvals=list(range(8, 18))))
            st.plotly_chart(fig, use_container_width=True)
            
        elif view_type == "Service Distribution":
            service_counts = data['service'].value_counts()
            fig = px.pie(values=service_counts.values, 
                        names=service_counts.index,
                        title='Service Type Distribution')
            st.plotly_chart(fig, use_container_width=True)
            
        elif view_type == "Wait Time Analysis":
            fig = px.box(data, x='service', y='wait_time',
                        title='Wait Time Distribution by Service',
                        labels={'service': 'Service Type', 
                               'wait_time': 'Wait Time (minutes)'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Display summary metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Bookings", len(data))
        with col2:
            st.metric("Avg Wait Time", f"{data['wait_time'].mean():.0f} mins")
        with col3:
            st.metric("Most Popular Service", 
                     data['service'].mode()[0] if not data.empty else "-")
        with col4:
            st.metric("Avg Service Rating", 
                     f"{data['service_rating'].mean():.1f}★" if not data.empty else "-")
        
        # Show raw data with a download button
        st.subheader("Raw Booking Data")
        st.download_button(
            "Download Data as CSV",
            data.to_csv(index=False).encode('utf-8'),
            "walmart_acc_bookings_filtered.csv",
            "text/csv",
            key='download-csv'
        )
        st.dataframe(data, use_container_width=True)
        
def technician_assignment_tab():
    """
    Render the Technician Assignment tab UI for Walmart ACC Smart Scheduler.
    Displays the daily technician schedule using booking data.
    """
    st.header("Technician Assignment and Daily Schedule")

    # Date selector for the schedule
    # ...existing code...
    # Date selector for the schedule
    min_date = pd.to_datetime(persistent_data['booking_date']).min().date()
    max_date = pd.to_datetime(persistent_data['booking_date']).max().date()
    today = datetime.now().date()
    # Ensure default value is within min/max
    if today < min_date:
        default_date = min_date
    elif today > max_date:
        default_date = max_date
    else:
        default_date = today

    selected_date = st.date_input(
        "Select Date to View Schedule",
        value=default_date,
        min_value=min_date,
        max_value=max_date,
        key="tech_assign_date"
    )
# ...existing code...

    # Filter bookings for the selected date
    data = persistent_data.copy()
    data['booking_date'] = pd.to_datetime(data['booking_date'])
    day_mask = data['booking_date'].dt.date == pd.to_datetime(selected_date).date()
    day_data = data.loc[day_mask].copy()

    if day_data.empty:
        st.info("No bookings found for this date.")
        return

    # Prepare data for Gantt chart
    gantt_df = day_data.copy()
    gantt_df['Start'] = pd.to_datetime(gantt_df['booking_date'].astype(str) + ' ' + gantt_df['start_time'])
    gantt_df['Finish'] = pd.to_datetime(gantt_df['booking_date'].astype(str) + ' ' + gantt_df['end_time'])

    fig = px.timeline(
        gantt_df,
        x_start="Start",
        x_end="Finish",
        y="technician",
        color="service",
        hover_data=["customer_id", "service", "wait_time", "service_rating"],
        title="Technician Gantt Schedule"
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Technician",
        legend_title="Service",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Show detailed table
    st.subheader("Detailed Technician Assignments")
    st.dataframe(
        day_data[[
            "technician", "customer_id", "service", "start_time", "end_time", "wait_time", "service_rating"
        ]].sort_values(["technician", "start_time"]),
        use_container_width=True
    )

def notifications_tab():
    """
    Render the Real-Time Notifications tab UI for Walmart ACC Smart Scheduler.
    Simulates real-time service status updates for the user.
    """
    st.header("Real-Time Notifications")
    steps = ["We're starting your service!", "Just a little wait: about 15 mins", "Almost done...", "All set! Your car is ready."]
    if "step" not in st.session_state:
        st.session_state.step = 0
    if st.button("Next Update"):
        if st.session_state.step < len(steps):
            st.info(steps[st.session_state.step])
            st.session_state.step += 1
        else:
            st.success("That's all the updates for now. See you soon!")

# --- Service Status Tab ---
def service_status_tab():
    st.header("Track Your Service Status")
    booking_id = st.text_input("Enter your Booking ID to check on your car:")
    if booking_id:
        status = st.session_state.service_status.get(booking_id, None)
        if status:
            st.info(f"Current Status: {status}")
            if st.button("Update Status", key=f"next_status_{booking_id}"):
                next_status = {
                    "Booked": "Service Started",
                    "Service Started": "Waiting for Parts",
                    "Waiting for Parts": "Service Completed",
                    "Service Completed": "Ready for Pickup",
                    "Ready for Pickup": "Picked Up",
                    "Picked Up": "Completed"
                }
                st.session_state.service_status[booking_id] = next_status.get(status, "Completed")
                st.success(f"Status updated to: {st.session_state.service_status[booking_id]}")
        else:
            st.warning("Sorry, we couldn't find that Booking ID. Double-check and try again!")

# --- My Service History Tab ---
def my_service_history_tab():
    st.header("Your Service History")
    if st.session_state.booking_history:
        df = pd.DataFrame(st.session_state.booking_history)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download My Service History as CSV",
            df.to_csv(index=False).encode('utf-8'),
            "my_service_history.csv",
            "text/csv",
            key='download-history-csv'
        )
    else:
        st.info("No service history yet. Book your first appointment above!")

# --- Shop Dashboard Tab ---
def shop_dashboard_tab():
    st.header("Shop Dashboard (For Staff)")
    # Simulate car flow
    queue = [b for b in st.session_state.booking_history if st.session_state.service_status.get(b["booking_id"]) == "Booked"]
    in_service = [b for b in st.session_state.booking_history if st.session_state.service_status.get(b["booking_id"]) == "Service Started"]
    completed = [b for b in st.session_state.booking_history if st.session_state.service_status.get(b["booking_id"]) in ["Service Completed", "Ready for Pickup", "Picked Up", "Completed"]]
    st.subheader("Car Flow Today")
    st.write(f"Waiting: {len(queue)} | In Service: {len(in_service)} | Done: {len(completed)}")
    st.markdown("---")
    st.subheader("Current Inventory")
    for part, qty in mock_inventory.items():
        if qty <= 2:
            st.warning(f"Low stock: {part} ({qty} left)")
        else:
            st.success(f"{part}: {qty} in stock")

# --- Technician Portal Tab ---
def technician_portal_tab():
    st.header("Technician Portal")
    # Show all jobs
    jobs = [b for b in st.session_state.booking_history if st.session_state.service_status.get(b["booking_id"]) not in ["Completed", "Picked Up"]]
    if jobs:
        for job in jobs:
            st.markdown(f"**Booking ID:** {job['booking_id']} | **Service:** {job['services']} | **Status:** {st.session_state.service_status[job['booking_id']]}")
            if st.button(f"Start Service {job['booking_id']}", key=f"start_{job['booking_id']}"):
                st.session_state.service_status[job['booking_id']] = "Service Started"
                st.rerun()
            if st.button(f"Complete Service {job['booking_id']}", key=f"complete_{job['booking_id']}"):
                st.session_state.service_status[job['booking_id']] = "Service Completed"
                st.rerun()
            st.markdown("---")
    else:
        st.info("No active jobs at the moment. Enjoy your break!")

# --- Tab Routing ---
with tab1:
    booking_tab_enhanced()
with tab2:
    demand_forecast_tab()
with tab3:
    technician_assignment_tab()
with tab4:
    notifications_tab()

# New tabs
with new_tabs[0]:
    service_status_tab()
with new_tabs[1]:
    my_service_history_tab()
with new_tabs[2]:
    shop_dashboard_tab()
with new_tabs[3]:
    technician_portal_tab()
