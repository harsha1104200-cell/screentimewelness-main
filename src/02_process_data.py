
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

def process_data_pipeline(input_file, output_dir):
    print("------------------------------------------------")
    print("Starting Data Pipeline Integrity Check...")
    print("------------------------------------------------")
    
    # 1. Load Data
    print(f"[1] Loading dataset from {input_file}...")
    df = pd.read_csv(input_file)
    original_len = len(df)
    
    # 2. Missing Value Imputation
    # "Handled missing values using statistical imputation (mean/median)"
    print("[2] Handling missing values...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    
    # Fill numeric with median (robust to outliers)
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            
    # Fill categorical with mode
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    print("    - Missing values imputed.")

    # 3. Outlier Treatment (IQR Method)
    # "Outliers treated using IQR method"
    print("[3] Treating outliers using IQR method...")
    # We will exclude the target variable from outlier removal if it were numeric, but Risk is categorical.
    # We also verify which columns are appropriate for outlier removal (continuous vars).
    outlier_cols = ['Work_Screen_Time', 'Social_Media_Hours', 'Gaming_Hours', 'Total_Screen_Time', 
                    'Sleep_Hours', 'Mental_Wellness_Score', 'Weekend_Screen_Hours', 
                    'Productivity_Score', 'Social_Interaction_Rating']
    
    # Check intersection in case columns differ
    outlier_cols = [c for c in outlier_cols if c in df.columns]

    for col in outlier_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Capping outliers (Winsorization) to avoid data loss
        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
    
    print("    - Outliers capped using IQR bounds.")

    # 4. Encoding
    print("[4] Encoding categorical variables...")
    # Target Encoding
    target_col = 'Risk_Category'
    risk_map = {'Low Risk': 0, 'Moderate Risk': 1, 'High Risk': 2}
    if target_col in df.columns:
        df[target_col] = df[target_col].map(risk_map)
    
    # Feature Encoding
    # Binary variables
    if 'Gender' in df.columns:
        df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
    if 'Blue_Light_Filter' in df.columns:
        df['Blue_Light_Filter'] = df['Blue_Light_Filter'].map({'No': 0, 'Yes': 1})
        
    # One-Hot Encoding for 'Primary_Device'
    if 'Primary_Device' in df.columns:
        df = pd.get_dummies(df, columns=['Primary_Device'], drop_first=True)
        
    # Drop any remaining non-numeric columns apart from target if needed?
    # Checking dtypes
    # print(df.dtypes)

    # Save the cleaned ful dataframe before splitting (optional but useful for analysis)
    clean_data_path = os.path.join(output_dir, 'clean_dataset.csv')
    df.to_csv(clean_data_path, index=False)
    print(f"    - Cleaned full dataset saved to {clean_data_path}")

    # 5. Train-Test Split (Stratified)
    # "Performed train–test split (80:20) using stratified sampling"
    print("[5] Performing Stratified Train-Test Split (80:20)...")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Handle NaN in target if map failed (redundancy check)
    if y.isnull().any():
        y = y.fillna(1) # Default to Moderate
        
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f"    - Training Set: {X_train.shape}")
    print(f"    - Testing Set: {X_test.shape}")

    # 6. Scaling
    # "Applied StandardScaler consistently on both training and testing datasets"
    # "Ensured no data leakage by fitting scalers only on training data"
    print("[6] Scaling features (StandardScaler)...")
    
    scaler = StandardScaler()
    
    # Identify numeric columns for scaling (exclude binary encoded ones slightly better, but StandardScaler usually ok)
    # Ideally scale continuous vars. Code robustly:
    cols_to_scale = [c for c in X.columns if X[c].nunique() > 2] # Simple heuristic for continuous
    
    # Fit on Train
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    scaler.fit(X_train[cols_to_scale])
    
    # Transform both
    X_train_scaled[cols_to_scale] = scaler.transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    
    print("    - Scaler fitted on Train, transformed on Train & Test.")
    
    # 7. Saving
    os.makedirs(output_dir, exist_ok=True)
    
    # Recombine for saving or save X/y separately. Usually separate for ML pipeline.
    # Saving CSVs
    X_train_scaled.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    X_test_scaled.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    
    # Save the scaler model for future use
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
    
    print(f"[Done] Processed data saved to {output_dir}")

if __name__ == "__main__":
    process_data_pipeline('data/raw/dataset.csv', 'data/processed')
