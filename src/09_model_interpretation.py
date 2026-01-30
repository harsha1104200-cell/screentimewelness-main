import pandas as pd
import numpy as np
import joblib
import os

MODEL_PATH = "models/final/final_model.pkl"
SCALER_PATH = "data/processed/scaler.pkl"

# Expected Feature Order for the Model
FEATURE_ORDER = [
    'Age', 'Gender', 'Work_Screen_Time', 'Social_Media_Hours', 'Gaming_Hours',
    'Total_Screen_Time', 'Sleep_Hours', 'Physical_Activity_Hours',
    'Mental_Wellness_Score', 'Weekend_Screen_Hours', 'Blue_Light_Filter',
    'Eye_Strain_Rating', 'Stress_Level', 'Productivity_Score',
    'Social_Interaction_Rating',
    'Primary_Device_Laptop', 'Primary_Device_Mobile', 'Primary_Device_Tablet',
    'Screen_Age_Interaction', 'Digital_Physical_Social_Interaction'
]

def get_user_input_raw():
    print("\nEnter User Details:")

    try:
        age = int(input("Age: "))
        gender = 1 if input("Gender (Male/Female): ").strip().lower() == "male" else 0
        work_screen = float(input("Work Screen Time (hours): "))
        social_media = float(input("Social Media Hours: "))
        gaming = float(input("Gaming Hours: "))
        
        # Auto-calculate Total Screen Time
        total_screen = work_screen + social_media + gaming
        print(f"Total Screen Time (Auto-calculated): {total_screen:.1f} hours")

        sleep = float(input("Sleep Hours: "))
        physical = float(input("Physical Activity Hours: "))
        mental = float(input("Mental Wellness Score (0–100): "))
        
        # Smart Default for Weekend Screen Hours
        weekend_input = input(f"Weekend Screen Hours (Press Enter for avg {total_screen:.1f}): ")
        weekend = float(weekend_input) if weekend_input.strip() else total_screen
        
        blue_light = 1 if input("Blue Light Filter (Yes/No): ").strip().lower() == "yes" else 0
        eye_strain = float(input("Eye Strain Rating (1–10): "))
        stress = float(input("Stress Level (1–10): "))
        productivity = float(input("Productivity Score (1–10): "))
        social_interaction = float(input("Social Interaction Rating (1–10): "))

        # Smart Inference for Primary Device
        inferred_device = "laptop" if work_screen >= social_media else "mobile"
        device_input = input(f"Primary Device (Mobile/Laptop/Tablet) [Default: {inferred_device}]: ").strip().lower()
        device = device_input if device_input else inferred_device
        
        device_laptop = 1 if device == "laptop" else 0
        device_mobile = 1 if device == "mobile" else 0
        device_tablet = 1 if device == "tablet" else 0

        # Return as a dictionary
        return {
            'Age': age, 'Gender': gender, 'Work_Screen_Time': work_screen,
            'Social_Media_Hours': social_media, 'Gaming_Hours': gaming,
            'Total_Screen_Time': total_screen, 'Sleep_Hours': sleep,
            'Physical_Activity_Hours': physical, 'Mental_Wellness_Score': mental,
            'Weekend_Screen_Hours': weekend, 'Blue_Light_Filter': blue_light,
            'Eye_Strain_Rating': eye_strain, 'Stress_Level': stress,
            'Productivity_Score': productivity, 'Social_Interaction_Rating': social_interaction,
            'Primary_Device_Laptop': device_laptop,
            'Primary_Device_Mobile': device_mobile,
            'Primary_Device_Tablet': device_tablet
        }
    except ValueError as e:
        print(f"Invalid input: {e}")
        return None

def process_input(raw_data, scaler):
    # Convert to DataFrame
    df = pd.DataFrame([raw_data])

    # 1. Scale specific columns
    # We assume scaler has 'feature_names_in_' attribute (sklearn > 1.0)
    # The columns to scale are those present in scaler.feature_names_in_
    if hasattr(scaler, 'feature_names_in_'):
        cols_to_scale = scaler.feature_names_in_
        # Ensure all cols exist (they should if input logic is correct)
        # Handle potential binary cols mismatch or such:
        # In this project, binary cols (Gender, etc) might NOT be in scaler ifnunique<=2
        # So we only scale what the scaler expects.
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    else:
        print("Warning: Scaler does not have feature names! Skipping scaling (this may cause errors).")

    # 2. Feature Engineering (ON SCALED DATA)
    # Rationale: The model was trained on interaction of SCALED features.
    
    # Screen_Age_Interaction = Total_Screen_Time * Age
    df['Screen_Age_Interaction'] = df['Total_Screen_Time'] * df['Age']
    
    # Digital_Physical_Social_Interaction = Social_Media_Hours * Social_Interaction_Rating
    df['Digital_Physical_Social_Interaction'] = df['Social_Media_Hours'] * df['Social_Interaction_Rating']

    # 3. Reorder to match model expectation
    # Check if we are missing any columns
    missing_cols = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns: {missing_cols}")
        for c in missing_cols:
            df[c] = 0 # Fill with 0 or handle appropriately
    
    return df[FEATURE_ORDER]

def main():
    print("🔹 Screen Time Wellness Prediction System (Fixed) 🔹")

    # Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return
    
    print(f"Loading model from {MODEL_PATH}...")
    bundle = joblib.load(MODEL_PATH)

    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
    else:
        model = bundle

    # Load Scaler
    if not os.path.exists(SCALER_PATH):
        print(f"Error: Scaler not found at {SCALER_PATH}")
        return

    print(f"Loading scaler from {SCALER_PATH}...")
    scaler = joblib.load(SCALER_PATH)

    while True:
        raw_data = get_user_input_raw()
        if raw_data is None:
            continue
        
        # Process data (Scale -> Engineer)
        final_df = process_input(raw_data, scaler)

        # Debug: show what model sees
        print("\nDEBUG: Final Input Features for Model (Scaled)")
        # Transpose for easier reading
        print(final_df.T)

        try:
            prediction = model.predict(final_df)[0]
            
            risk_map = {
                0: "LOW RISK",
                1: "MODERATE RISK",
                2: "HIGH RISK"
            }

            print("\n📊 Prediction Result")
            print("----------------------------")
            print(f"Risk Category: {risk_map.get(prediction, 'UNKNOWN')}")
            print("----------------------------")

        except Exception as e:
            print(f"Error during prediction: {e}")

        cont = input("\nDo you want to enter another user? (yes/no): ").strip().lower()
        if cont != "yes":
            print("✅ Program Ended.")
            break

if __name__ == "__main__":
    main()
