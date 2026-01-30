
import pandas as pd
import numpy as np

def modify_and_extend_data(input_path, output_path):
    print(f"Loading data from {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print("File not found.")
        return

    np.random.seed(42)
    
    # EXPANSION TO 1000 ROWS
    target_rows = 1000
    current_rows = len(df)
    
    if current_rows < target_rows:
        print(f"Expanding dataset from {current_rows} to {target_rows} rows...")
        # Sample with replacement
        df = df.sample(n=target_rows, replace=True).reset_index(drop=True)
        
        # Add noise to numeric columns to avoid identical duplicates
        # Identify numeric columns (excluding ID-like or categorical if encoded)
        numeric_cols = ['Age', 'Work_Screen_Time', 'Social_Media_Hours', 'Gaming_Hours', 
                        'Sleep_Hours', 'Physical_Activity_Hours', 'Mental_Wellness_Score',
                        'Weekend_Screen_Hours', 'Productivity_Score', 'Social_Interaction_Rating',
                        'Eye_Strain_Rating', 'Stress_Level']
        
        # Only add noise to columns that exist
        cols_to_noisy = [c for c in numeric_cols if c in df.columns]
        
        for col in cols_to_noisy:
            # Add normally distributed noise with mean 0 and small std (e.g., 5% of std of original)
            std_dev = df[col].std()
            noise = np.random.normal(0, std_dev * 0.1, target_rows)
            df[col] = df[col] + noise
            
            # Clean up: rounding and clipping
            if col == 'Age':
                df[col] = df[col].round().clip(18, 80)
            elif 'Rating' in col or 'Score' in col or 'Level' in col:
                 # 1-10 scales
                 if 'Mental_Wellness' in col: # 0-100 usually? Based on data it looks 0-100
                     df[col] = df[col].clip(0, 100).round(1)
                 else:
                     df[col] = df[col].clip(1, 10).round(1)
            else:
                # Hours, keep positive
                df[col] = df[col].clip(0).round(1)

    n_rows = len(df)

    # 1. Modify Gender to be binary (Male/Female)
    print("Standardizing Gender to Male/Female...")
    df['Gender'] = np.where(df['Gender'].isin(['Male', 'Female']), df['Gender'], np.random.choice(['Male', 'Female'], n_rows))
    # Double check
    mask = ~df['Gender'].isin(['Male', 'Female'])
    if mask.any():
        df.loc[mask, 'Gender'] = np.random.choice(['Male', 'Female'], mask.sum())

    # Recalculate Total Screen Time to maintain consistency
    if 'Work_Screen_Time' in df.columns and 'Social_Media_Hours' in df.columns and 'Gaming_Hours' in df.columns:
        df['Total_Screen_Time'] = df['Work_Screen_Time'] + df['Social_Media_Hours'] + df['Gaming_Hours']
        df['Total_Screen_Time'] = df['Total_Screen_Time'].round(1)

    # Re-apply or Update New Columns logic (will overwrite previous values with consistent ones for 1000 rows)
    # 16. Productivity Score
    df['Productivity_Score'] = (5 + (df['Work_Screen_Time'] / 2) - (df['Social_Media_Hours'] / 2) + np.random.normal(0, 1.5, n_rows)).clip(1, 10).round(1)

    # 17. Social Interaction Rating
    df['Social_Interaction_Rating'] = (8 - (df['Total_Screen_Time'] / 3) + np.random.normal(0, 2, n_rows)).clip(1, 10).round(1)
    
    # UPDATE RISK CATEGORY
    # Define logic for High Risk to ensure it exists in the dataset
    # High Risk: Wellness Score < 65 OR Total Screen Time > 9.5
    # Low Risk: Wellness Score > 75 AND Total Screen Time < 7
    # Moderate: Everything else
    
    conditions = [
        (df['Mental_Wellness_Score'] < 65) | (df['Total_Screen_Time'] > 9.5),
        (df['Mental_Wellness_Score'] > 75) & (df['Total_Screen_Time'] < 7)
    ]
    choices = ['High Risk', 'Low Risk']
    df['Risk_Category'] = np.select(conditions, choices, default='Moderate Risk')
    
    # Ensure Age is integer
    df['Age'] = df['Age'].astype(int)
    
    print(f"Risk Category Distribution:\n{df['Risk_Category'].value_counts()}")
    
    print(f"Final column count: {len(df.columns)}")
    print(f"Columns: {df.columns.tolist()}")

    df.to_csv(output_path, index=False)
    print(f"Modified dataset saved to {output_path}")

if __name__ == "__main__":
    input_csv = 'data/raw/dataset.csv'
    # We read and write to the same file to update it
    modify_and_extend_data(input_csv, input_csv)
