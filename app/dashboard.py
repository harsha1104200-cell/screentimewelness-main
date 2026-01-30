import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Set page configuration
st.set_page_config(
    page_title="Screen Time Wellness Analysis",
    page_icon="🧠",
    layout="wide"
)

# Function to load data
@st.cache_data
def load_data():
    # Construct absolute path to dataset
    # Assuming app/dashboard.py is running, data is in ../data/raw/dataset.csv
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'raw', 'dataset.csv')
    
    try:
        df = pd.read_csv(data_path)
        return df
    except FileNotFoundError:
        st.error(f"Dataset not found at path: {data_path}")
        return None

def main():
    # Custom CSS for better aesthetics
    st.markdown("""
        <style>
        .stApp {
            background-color: #0e1117;
            color: #FAFAFA;
        }
        h1, h2, h3 {
            color: #00ADB5 !important;
            font-family: 'Helvetica Neue', sans-serif;
        }
        .stMetric {
            background-color: #222831;
            padding: 10px;
            border-radius: 10px;
            border: 1px solid #393E46;
        }
        .stMetricLabel {
            color: #EEEEEE !important;
        }
        .stMetricValue {
            color: #00FFF5 !important;
        }
        </style>
    """, unsafe_allow_html=True)
    
    st.title("🧠 Screen Time & Mental Wellness Analysis")
    st.markdown("""
    This application analyzes the relationship between screen time habits and mental wellness scores.
    Explore the data, visualize trends, and understand the impact of digital consumption on well-being.
    """)

    df = load_data()

    if df is not None:
        # Set Plot Style
        plt.style.use('dark_background')
        sns.set_palette("bright")

        # Create Tabs to separate Global Insights from the Risk Calculator
        tab1, tab2 = st.tabs(["📊 Global Data Insights", "🧠 Risk Analysis Calculator"])

        with tab1:
            st.markdown("### Historical Data Analysis")
            # No filters, use full dataframe
            filtered_df = df

            # KPIS
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Average Wellness Score", f"{filtered_df['Mental_Wellness_Score'].mean():.2f}")
            col2.metric("Avg Total Screen Time", f"{filtered_df['Total_Screen_Time'].mean():.2f} h")
            col3.metric("Avg Sleep Hours", f"{filtered_df['Sleep_Hours'].mean():.2f} h")
            col4.metric("Total Participants", len(filtered_df))

            # Dataset Preview
            with st.expander("Values Data Preview"):
                st.dataframe(filtered_df.head())

            # Visualizations
            st.subheader("Data Visualizations")
            
            row1_col1, row1_col2 = st.columns(2)
            
            with row1_col1:
                st.markdown("### Total Screen Time Distribution")
                fig, ax = plt.subplots()
                sns.histplot(filtered_df['Total_Screen_Time'], kde=True, ax=ax, color='skyblue')
                ax.set_title("Distribution of Total Screen Time")
                st.pyplot(fig)

            with row1_col2:
                st.markdown("### Mental Wellness Score vs Screen Time")
                fig, ax = plt.subplots()
                sns.scatterplot(data=filtered_df, x='Total_Screen_Time', y='Mental_Wellness_Score', ax=ax)
                ax.set_title("Wellness Score vs. Screen Time")
                st.pyplot(fig)

            row2_col1, row2_col2 = st.columns(2)
            
            with row2_col1:
                 st.markdown("### Screen Time by Gender")
                 fig, ax = plt.subplots()
                 sns.boxplot(data=filtered_df, x='Gender', y='Total_Screen_Time', ax=ax)
                 ax.set_title("Total Screen Time by Gender")
                 st.pyplot(fig)

            row3_col1, row3_col2 = st.columns(2)
            
            with row3_col1:
                st.markdown("### Sleep Hours Distribution")
                fig, ax = plt.subplots()
                sns.histplot(filtered_df['Sleep_Hours'], kde=True, ax=ax, color='purple')
                ax.set_title("Distribution of Sleep Hours")
                st.pyplot(fig)

            with row3_col2:
                st.markdown("### Sleep vs. Screen Time")
                fig, ax = plt.subplots()
                sns.scatterplot(data=filtered_df, x='Total_Screen_Time', y='Sleep_Hours', ax=ax, color='purple')
                ax.set_title("Sleep Hours vs. Total Screen Time")
                st.pyplot(fig)

            # Correlation Heatmap
            st.subheader("Correlation Heatmap")
            # Select numeric columns only
            numeric_df = filtered_df.select_dtypes(include=['float64', 'int64'])
            if not numeric_df.empty:
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
                st.pyplot(fig)
            else:
                 st.info("Not enough numeric data for correlation heatmap.")

        with tab2:
            # User Data Entry Section
            st.header("📝 Enter Your Details for Analysis")
            
            with st.container():
                with st.form("risk_analysis_form"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("#### Personal Info")
                        age = st.number_input("Age", min_value=10, max_value=100, value=20)
                        gender = st.selectbox("Gender", ["Male", "Female"])
                        primary_device = st.selectbox("Primary Device", ["Laptop", "Mobile", "Tablet"], index=0)
                        
                    with col2:
                        st.markdown("#### Screen Habits")
                        work_hours = st.number_input("Work Screen Time (hours)", 0.0, 24.0, 3.0, step=1.0)
                        social_hours = st.number_input("Social Media Hours", 0.0, 24.0, 2.0, step=1.0)
                        gaming_hours = st.number_input("Gaming Hours", 0.0, 24.0, 1.0, step=1.0)
                        
                    with col3:
                        st.markdown("#### Health & Activities")
                        sleep_hours = st.number_input("Sleep Hours", 0.0, 24.0, 9.0, step=1.0)
                        physical_hours = st.number_input("Physical Activity Hours", 0.0, 24.0, 7.0, step=1.0)
                        weekend_hours = st.number_input("Weekend Screen Hours", 0.0, 24.0, 6.0, step=1.0)

                    st.divider()
                    st.markdown("#### Wellness Indicators")
                    
                    wc1, wc2, wc3 = st.columns(3)
                    with wc1:
                        wellness_score = st.slider("Mental Wellness Score (0-100)", 0, 100, 90)
                        blue_light = st.selectbox("Blue Light Filter", ["Yes", "No"], index=0)
                        
                    with wc2:
                        eye_strain = st.slider("Eye Strain Rating (1-10)", 1, 10, 2)
                        stress_level = st.slider("Stress Level (1-10)", 1, 10, 2)
                        
                    with wc3:
                        productivity = st.slider("Productivity Score (1-10)", 1, 10, 9)
                        social_rating = st.slider("Social Interaction Rating (1-10)", 1, 10, 8)

                    submitted = st.form_submit_button("Calculate Risk Analysis", type="primary")

                if submitted:
                    # Auto-calculate Total Screen Time
                    total_st = work_hours + social_hours + gaming_hours
                    import joblib
                    import numpy as np

                    # Path to your saved model
                    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'final_model.pkl')
                    scaler_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'processed', 'scaler.pkl')
                    
                    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
                        st.error("Model or Scaler not found. Please train the model first.")
                    else:
                        try:
                            # Load Model and Scaler
                            loaded_model_data = joblib.load(model_path)
                            model = loaded_model_data['model']
                            scaler = joblib.load(scaler_path)

                            # Prepare Input Data (Must match training features order and processing)
                            # Features: Age, Gender, Work, Social, Gaming, Total ST, Sleep, Physical, Wellness, Weekend, BlueLight, Eye, Stress, Prod, SocialRating, Device_Laptop, Device_Mobile, Device_Tablet
                            
                            # 1. Base Features Mapping
                            input_data = {
                                'Age': age,
                                'Gender': 0 if gender == 'Male' else 1,
                                'Work_Screen_Time': work_hours,
                                'Social_Media_Hours': social_hours,
                                'Gaming_Hours': gaming_hours,
                                'Total_Screen_Time': total_st,
                                'Sleep_Hours': sleep_hours,
                                'Physical_Activity_Hours': physical_hours,
                                'Mental_Wellness_Score': wellness_score,
                                'Weekend_Screen_Hours': weekend_hours,
                                'Blue_Light_Filter': 1 if blue_light == "Yes" else 0,
                                'Eye_Strain_Rating': eye_strain,
                                'Stress_Level': stress_level,
                                'Productivity_Score': productivity,
                                'Social_Interaction_Rating': social_rating,
                                # Primary Device OHE
                                'Primary_Device_Laptop': 1 if primary_device == "Laptop" else 0,
                                'Primary_Device_Mobile': 1 if primary_device == "Mobile" else 0,
                                'Primary_Device_Tablet': 1 if primary_device == "Tablet" else 0,
                            }

                            # Create DataFrame
                            input_df = pd.DataFrame([input_data])
                            
                            # 2. Re-order columns to match scaler expectation
                            # Scaler was trained ONLY on continuous features (nunique > 2).
                            # Binary features (Gender, Blue_Light, OHE) were NOT scaled.
                            
                            scale_cols = [
                                'Age', 'Work_Screen_Time', 'Social_Media_Hours', 'Gaming_Hours', 
                                'Total_Screen_Time', 'Sleep_Hours', 'Physical_Activity_Hours', 
                                'Mental_Wellness_Score', 'Weekend_Screen_Hours', 
                                'Eye_Strain_Rating', 'Stress_Level', 'Productivity_Score', 
                                'Social_Interaction_Rating'
                            ]
                            
                            # Full feature list expected by the model (including binary ones)
                            model_cols = [
                                'Age', 'Gender', 'Work_Screen_Time', 'Social_Media_Hours', 'Gaming_Hours', 
                                'Total_Screen_Time', 'Sleep_Hours', 'Physical_Activity_Hours', 
                                'Mental_Wellness_Score', 'Weekend_Screen_Hours', 'Blue_Light_Filter', 
                                'Eye_Strain_Rating', 'Stress_Level', 'Productivity_Score', 
                                'Social_Interaction_Rating', 'Primary_Device_Laptop', 
                                'Primary_Device_Mobile', 'Primary_Device_Tablet'
                            ]

                            # Ensure DataFrame has all necessary columns for the model
                            for col in model_cols:
                                if col not in input_df.columns:
                                    input_df[col] = 0
                            
                            # Reorder to match model expectation eventually, but first scale specific cols
                            input_final = input_df.copy()

                            # 3. Scaling
                            try:
                                # Transform only the continuous columns
                                scaled_values = scaler.transform(input_df[scale_cols])
                                input_final[scale_cols] = scaled_values
                            except Exception as e:
                                st.warning(f"Scaling adjustment warning: {e}. Using raw values (accuracy might be affected).")

                            # Order columns to match the model's feature_names_in_ if possible, or use the manual list
                            input_final = input_final[model_cols]

                            # 4. Feature Engineering (Interactive features used in advanced/final model)
                            # Same as 04_advanced_models.py
                            if 'Total_Screen_Time' in input_final.columns and 'Age' in input_final.columns:
                                input_final['Screen_Age_Interaction'] = input_final['Total_Screen_Time'] * input_final['Age']
                            
                            if 'Social_Media_Hours' in input_final.columns and 'Social_Interaction_Rating' in input_final.columns:
                                input_final['Digital_Physical_Social_Interaction'] = input_final['Social_Media_Hours'] * input_final['Social_Interaction_Rating']

                            # 3. Component: Tech Fatigue (Eye Strain + Stress)
                            if 'Eye_Strain_Rating' in input_final.columns and 'Stress_Level' in input_final.columns:
                                input_final['Tech_Fatigue_Score'] = input_final['Eye_Strain_Rating'] + input_final['Stress_Level']

                            # 4. Interaction: Wellness * Sleep
                            if 'Mental_Wellness_Score' in input_final.columns and 'Sleep_Hours' in input_final.columns:
                                input_final['Wellness_Sleep_Interaction'] = input_final['Mental_Wellness_Score'] * input_final['Sleep_Hours']

                            # 5. Difference: Leisure vs Work (Total - Work)
                            if 'Total_Screen_Time' in input_final.columns and 'Work_Screen_Time' in input_final.columns:
                                input_final['Leisure_Screen_Time'] = input_final['Total_Screen_Time'] - input_final['Work_Screen_Time']

                            # 5. Prediction
                            prediction = model.predict(input_final)[0]
                            
                            # Map Prediction to Label
                            # Mapped in process_data: 'Low Risk': 0, 'Moderate Risk': 1, 'High Risk': 2
                            risk_map = {0: 'Low Risk', 1: 'Moderate Risk', 2: 'High Risk'}
                            risk_label = risk_map.get(prediction, "Unknown")
                            
                            # Create Report Text for Download
                            report_text = f"""Screen Time Wellness Assessment Report
----------------------------------------
Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Risk Level: {risk_label}
Total Screen Time: {total_st:.2f} hours

Input Details:
- Age: {age}
- Gender: {gender}
- Primary Device: {primary_device}
- Work Screen Time: {work_hours} h
- Social Media Hours: {social_hours} h
- Gaming Hours: {gaming_hours} h
- Sleep Hours: {sleep_hours} h
- Physical Activity: {physical_hours} h
- Weekend Screen Hours: {weekend_hours} h
- Mental Wellness Score: {wellness_score}
- Blue Light Filter: {blue_light}
- Eye Strain Rating: {eye_strain}/10
- Stress Level: {stress_level}/10
- Productivity Score: {productivity}/10
- Social Interaction: {social_rating}/10
"""
                            # Save to Session State
                            st.session_state['assessment_result'] = {
                                'risk_label': risk_label,
                                'total_st': total_st,
                                'report_text': report_text
                            }
                                
                        except Exception as e:
                            st.error(f"Error during prediction: {e}")

                # Display Results from Session State
                if 'assessment_result' in st.session_state:
                    result = st.session_state['assessment_result']
                    res_label = result['risk_label']
                    res_total_st = result['total_st']
                    
                    st.divider()
                    st.subheader(f"📊 Assessment Result: {res_label}")
                    st.info(f"**Calculated Total Screen Time used for analysis:** {res_total_st:.1f} hours")
                    
                    if res_label == 'High Risk':
                        st.error("⚠️ **High Risk Detected:** Your digital habits may be significantly impacting your mental wellness. Consider reducing screen time and improving sleep.")
                    elif res_label == 'Moderate Risk':
                        st.warning("⚖️ **Moderate Risk:** You have a balance, but there is room for improvement. Watch your screen hours.")
                    else:
                        st.success("✅ **Low Risk:** Great job! Your habits seem healthy and balanced.")
                    
                    # Download Button
                    st.download_button(
                        label="📥 Download Assessment Report",
                        data=result['report_text'],
                        file_name="wellness_assessment.txt",
                        mime="text/plain"
                    )

if __name__ == '__main__':
    main()
