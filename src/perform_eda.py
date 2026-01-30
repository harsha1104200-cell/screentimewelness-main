import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")

def run_eda(input_file, output_dir):
    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Create output directory for figures
    figures_dir = os.path.join(output_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    print("Generating visualizations...")

    # 1. Distribution of Target Variable (Risk Category)
    plt.figure(figsize=(10, 6))
    if 'Risk_Category' in df.columns:
        # Check if mapped (0,1,2) or original strings. The csv has 0,1,2
        # map back for visualization if numeric
        if pd.api.types.is_numeric_dtype(df['Risk_Category']):
            risk_labels = {0: 'Low', 1: 'Moderate', 2: 'High'}
            df['Risk_Label'] = df['Risk_Category'].map(risk_labels)
            sns.countplot(x='Risk_Label', data=df, order=['Low', 'Moderate', 'High'])
        else:
            sns.countplot(x='Risk_Category', data=df)
        plt.title('Distribution of Risk Categories')
        plt.xlabel('Risk Category')
        plt.ylabel('Count')
        plt.savefig(os.path.join(figures_dir, 'risk_distribution.png'))
        plt.close()
    
    # 2. Correlation Heatmap
    plt.figure(figsize=(15, 12))
    # Select numerical columns
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'correlation_heatmap.png'))
    plt.close()
    
    # 3. Pairplot of Key Variables
    key_vars = ['Total_Screen_Time', 'Sleep_Hours', 'Mental_Wellness_Score', 'Physical_Activity_Hours']
    if all(col in df.columns for col in key_vars):
        # Add Risk Category for hue
        plot_vars = key_vars + ['Risk_Category']
        sns.pairplot(df[plot_vars], hue='Risk_Category', palette='viridis', diag_kind='kde')
        plt.savefig(os.path.join(figures_dir, 'key_vars_pairplot.png'))
        plt.close()

    # 4. Screen Time Breakdown
    # Work vs Social vs Gaming
    st_cols = ['Work_Screen_Time', 'Social_Media_Hours', 'Gaming_Hours']
    if all(col in df.columns for col in st_cols):
        plt.figure(figsize=(12, 6))
        df[st_cols].boxplot()
        plt.title('Distribution of Screen Time Components')
        plt.ylabel('Hours')
        plt.savefig(os.path.join(figures_dir, 'screen_time_breakdown_box.png'))
        plt.close()

    # 5. Mental Wellness vs Total Screen Time
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Total_Screen_Time', y='Mental_Wellness_Score', hue='Risk_Category', data=df, palette='deep', alpha=0.6)
    plt.title('Mental Wellness Score vs Total Screen Time')
    plt.savefig(os.path.join(figures_dir, 'wellness_vs_screentime.png'))
    plt.close()
    
    # 6. Sleep vs Stress
    plt.figure(figsize=(10, 6))
    sns.regplot(x='Sleep_Hours', y='Stress_Level', data=df, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
    plt.title('Sleep Hours vs Stress Level')
    plt.savefig(os.path.join(figures_dir, 'sleep_vs_stress.png'))
    plt.close()

    print(f"EDA Completed. Figures saved to {figures_dir}")

if __name__ == "__main__":
    # Ensure paths are correct based on project structure
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_csv = os.path.join(base_dir, 'data', 'processed', 'clean_dataset.csv')
    output_report_dir = os.path.join(base_dir, 'reports')
    
    run_eda(input_csv, output_report_dir)
