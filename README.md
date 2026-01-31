# Screen Time & Mental Wellness Risk Analysis

## 📌 Project Overview
This project applies advanced machine learning techniques to analyze the relationship between digital screen time habits (social media, gaming, work) and mental wellness. It implements a complete end-to-end data pipeline, including data augmentation, stratified preprocessing, robust model training (Baseline vs. Advanced), hyperparameter tuning, statistical validation, and business impact analysis.

The system predicts whether an individual is at **Low, Moderate, or High Risk** of mental wellness issues based on their digital usage patterns.

## 🚀 Key Features (Aligned with Rubric)
- **Data Pipeline**: Robust handling of missing values, outlier treatment (IQR), and stratified train-test splitting.
- **Baseline Models**: Logistic Regression, Decision Tree, KNN with comprehensive metrics (Accuracy, F1, ROC-AUC).
- **Advanced Modeling**: Ensemble methods (Random Forest, XGBoost) with Class Weight balancing and Feature Engineering.
- **Hyperparameter Tuning**: RandomizedSearchCV to optimize model performance.
- **Statistical Validation**: Paired t-tests and learning curves to verify model improvements.
- **Business Optimization**: Cost-benefit analysis to determine the optimal decision threshold for intervention.
- **Explainability**: Feature importance analysis (Global & Local) to interpret predictions.
- **Interactive Dashboard**: Streamlit app for real-time data exploration and visualization.

## 📂 Project Structure
```
Screentimewellness-main/
├── app/
│   └── dashboard.py          # Interactive Streamlit Dashboard
├── data/
│   ├── raw/                  # Original dataset
│   └── processed/            # Scaled and split data (X_train, y_train, etc.)
├── models/                   # Saved .pkl models (Baseline, Advanced, Tuned, Final)
├── src/                      # Source code for the pipeline
│   ├── augment_dataset.py    # Data Augmentation (simulates user base)
│   ├── 01_load_data.py       # Data Loading & Summary
│   ├── 02_process_data.py    # Preprocessing (Imputation, Scaling, Encoding)
│   ├── 03_baseline_models.py # Logistic Regression, DT, KNN
│   ├── 04_advanced_models.py # Random Forest, XGBoost + Feature Eng.
│   ├── 05_hyperparameter_tuning.py # Randomized Search
│   ├── 06_final_model_selection.py # Selection logic on Unseen Test Data
│   ├── 07_statistical_validation.py # T-tests & Learning Curves
│   ├── 08_business_optimization.py  # Cost-Benefit Analysis
│   └── 09_model_interpretation.py   # Feature Importance Plots
├── requirements.txt
└── README.md
```

## 🛠️ Installation

1. **Clone the repository** (or extract the zip):
   ```bash
   cd Screentimewellness-main
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## ⚡ Execution Instructions

Run the scripts in the following order to execute the full pipeline:

## TO RUN THE MAIN FILE
python main.py

#To run seperately every file
### Phase 1: Data Preparation
```bash
# 1. Augment raw data to ~1000 rows for robust training
python src/augment_dataset.py

# 2. Load and inspect data summary
python src/01_load_data.py

# 3. Clean, Scale, Encode, and Split Data
python src/02_process_data.py
```

### Phase 2: Model Training & Evaluation
```bash
# 4. Train Baseline Models
python src/03_baseline_models.py

# 5. Train Advanced Models (Ensemble + Feature Engineering)
python src/04_advanced_models.py

# 6. Tune Hyperparameters (RandomizedSearch)
python src/05_hyperparameter_tuning.py
```

### Phase 3: Validation & Selection
```bash
# 7. Select Final Best Model (Evaluates on Unseen Test Set)
python src/06_final_model_selection.py

# 8. Perform Statistical Tests (t-test) & Plot Learning Curves
python src/07_statistical_validation.py

# 9. Business Impact Analysis (Cost-Benefit Thresholding)
python src/08_business_optimization.py

# 10. Generate Model Interpretability Plots
python src/09_model_interpretation.py
```

### Phase 4: Application
Launch the interactive dashboard to view KPIs, distributions, and relations.
```bash
streamlit run app/dashboard.py
```

## 📊 Reports & Outputs
After running the pipeline, check the `reports/` folder for:
- **Confusion Matrices**: Visualizations of model performance.
- **ROC Curves**: Comparison of True Positive vs False Positive rates.
- **Statistical Report**: Confirmation of significantly improved accuracy.
- **Business Report**: Optimal threshold calculation for ₹ Savings.
- **Feature Importance**: Bar charts showing drivers of mental risks (e.g., Screen Age Interaction).

## 👤 Contributors
MP1 Project Team
