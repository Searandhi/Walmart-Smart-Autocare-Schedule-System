import os
import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random

class WalmartACCDataGenerator:
    """
    A professional data generator for Walmart Auto Care Center booking data.
    Generates realistic synthetic data for testing and development purposes.
    """

    def __init__(self, seed=42):
        """
        Initialize the data generator with consistent seed for reproducibility.
        
        Args:
            seed (int): Random seed for reproducible data generation
        """
        self.fake = Faker()
        Faker.seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        
        self.services = [
            "Oil Change",
            "Tire Rotation",
            "Battery Replacement",
            "Brake Inspection",
            "Air Filter Replacement",
            "Fluid Check"
        ]
        
        self.technicians = ["Alice", "Bob", "Charlie"]
        
        # Service duration in minutes for each service type
        self.service_durations = {
            "Oil Change": 45,
            "Tire Rotation": 30,
            "Battery Replacement": 60,
            "Brake Inspection": 40,
            "Air Filter Replacement": 20,
            "Fluid Check": 15
        }

    def generate_customer_id(self):
        """Generate a formatted customer ID."""
        return f"WACC-{self.fake.unique.random_number(digits=6)}"

    def generate_booking_data(self, num_records, start_date=None, end_date=None):
        """
        Generate synthetic booking data for Walmart Auto Care Center.
        
        Args:
            num_records (int): Number of booking records to generate
            start_date (datetime, optional): Start date for bookings
            end_date (datetime, optional): End date for bookings
            
        Returns:
            pandas.DataFrame: DataFrame containing synthetic booking data
        """
        if start_date is None:
            start_date = datetime.now() - timedelta(days=30)
        if end_date is None:
            end_date = datetime.now()

        # Improved wait time logic
        base_wait = 3  # Lower base
        hourly_load_map = {
            8: 0.1, 9: 0.3,
            10: 1.0, 11: 1.2, 12: 1.1,
            13: 0.9, 14: 0.6, 15: 0.4, 16: 0.3, 17: 0.2
        }
        service_complexity_map = {
            "Fluid Check": 0.3,
            "Air Filter Replacement": 0.4,
            "Oil Change": 0.5,
            "Tire Rotation": 0.6,
            "Battery Replacement": 0.8,
            "Brake Inspection": 1.2
        }

        data = []
        for _ in range(num_records):
            # Generate booking date and time
            booking_date = self.fake.date_time_between(start_date=start_date, end_date=end_date)
            service = random.choice(self.services)
            duration = self.service_durations[service]
            
            # Generate start and end times between 8 AM and 6 PM
            start_time = booking_date.replace(
                hour=random.randint(8, 17),
                minute=random.choice([0, 15, 30, 45])
            )
            end_time = start_time + timedelta(minutes=duration)
            
            # Feature engineering for wait_time
            hour = start_time.hour
            day = booking_date.weekday()
            is_weekend = 1 if day >= 5 else 0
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
            wait_time = max(3, wait_time)  # Ensure no negative wait times
            
            service_rating = random.choices([3, 4, 5], weights=[0.1, 0.3, 0.6])[0]
            
            data.append({
                'customer_id': self.generate_customer_id(),
                'booking_date': booking_date.date(),
                'service': service,
                'technician': random.choice(self.technicians),
                'start_time': start_time.strftime('%H:%M'),
                'end_time': end_time.strftime('%H:%M'),
                'wait_time': wait_time,
                'service_rating': service_rating,
                'duration': duration
            })
        
        return pd.DataFrame(data)

    def generate_and_save_persistent_data(self, filename='walmart_acc_bookings.csv', days=60, total_bookings=1500):
        """
        Generate and save a persistent synthetic dataset as CSV if it doesn't exist.
        Args:
            filename (str): CSV file name
            days (int): Number of days to cover
            total_bookings (int): Total number of bookings to generate
        Returns:
            pandas.DataFrame: The generated or loaded DataFrame
        """
        if os.path.exists(filename):
            return pd.read_csv(filename, parse_dates=['booking_date'])
        start_date = datetime.now().date() - timedelta(days=30)
        end_date = datetime.now().date() + timedelta(days=30)
        df = self.generate_booking_data(
            num_records=total_bookings,
            start_date=datetime.combine(start_date, datetime.min.time()),
            end_date=datetime.combine(end_date, datetime.max.time())
        )
        df.to_csv(filename, index=False)
        return df

    def load_persistent_data(self, filename='walmart_acc_bookings.csv'):
        """
        Load the persistent synthetic dataset from CSV.
        Args:
            filename (str): CSV file name
        Returns:
            pandas.DataFrame: The loaded DataFrame
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"{filename} not found. Please generate the data first.")
        return pd.read_csv(filename, parse_dates=['booking_date'])

    def generate_daily_bookings(self, date=None):
        """
        Generate a full day's worth of realistic bookings.
        
        Args:
            date (datetime, optional): Specific date to generate bookings for
            
        Returns:
            pandas.DataFrame: DataFrame containing a day's booking data
        """
        if date is None:
            date = datetime.now()
            
        # Generate between 15-25 bookings for the day
        num_bookings = random.randint(15, 25)
        return self.generate_booking_data(num_bookings, 
                                       start_date=date, 
                                       end_date=date + timedelta(days=1))

# Example usage
if __name__ == "__main__":
    generator = WalmartACCDataGenerator()
    df = generator.generate_and_save_persistent_data()
    print("\nPersistent synthetic data sample:")
    print(df.head())

    # Generate sample data
    sample_data = generator.generate_booking_data(num_records=10)
    print("\nSample Booking Data:")
    print(sample_data)
    
    # Generate a full day's bookings
    daily_bookings = generator.generate_daily_bookings()
    print("\nFull Day's Bookings:")
    print(daily_bookings) 