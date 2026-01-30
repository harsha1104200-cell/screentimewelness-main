
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, f1_score
from scipy.stats import randint

def load_data(data_dir):
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    return X_train, X_test, y_train, y_test

def feature_engineering(X):
    X_eng = X.copy()
    if 'Total_Screen_Time' in X.columns and 'Age' in X.columns:
        X_eng['Screen_Age_Interaction'] = X['Total_Screen_Time'] * X['Age']
    if 'Social_Media_Hours' in X.columns and 'Social_Interaction_Rating' in X.columns:
        X_eng['Digital_Physical_Social_Interaction'] = X['Social_Media_Hours'] * X['Social_Interaction_Rating']
        
    # 3. Component: Tech Fatigue (Eye Strain + Stress)
    if 'Eye_Strain_Rating' in X.columns and 'Stress_Level' in X.columns:
        X_eng['Tech_Fatigue_Score'] = X['Eye_Strain_Rating'] + X['Stress_Level']

    # 4. Interaction: Wellness * Sleep
    if 'Mental_Wellness_Score' in X.columns and 'Sleep_Hours' in X.columns:
        X_eng['Wellness_Sleep_Interaction'] = X['Mental_Wellness_Score'] * X['Sleep_Hours']

    # 5. Difference: Leisure vs Work (Total - Work)
    if 'Total_Screen_Time' in X.columns and 'Work_Screen_Time' in X.columns:
        X_eng['Leisure_Screen_Time'] = X['Total_Screen_Time'] - X['Work_Screen_Time']
        
    return X_eng

def hyperparameter_tuning(data_dir='data/processed', output_dir='reports/tuning_results'):
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data(data_dir)
    
    # Feature Engineering
    X_train_eng = feature_engineering(X_train)
    X_test_eng = feature_engineering(X_test)
    
    print("Initializing Randomized Search for Random Forest...")
    
    # Define Parameter Distribution
    param_dist = {
        'n_estimators': randint(50, 300),
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': randint(2, 10),
        'min_samples_leaf': randint(1, 5),
        'bootstrap': [True, False],
        'criterion': ['gini', 'entropy']
    }
    
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')
    
    # Cross-Validation Strategy
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Randomized Search
    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=20, # Number of parameter settings that are sampled
        cv=cv,
        scoring='f1_weighted',
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    
    print("Fitting Randomized Search (this may take a moment)...")
    random_search.fit(X_train_eng, y_train)
    
    best_params = random_search.best_params_
    best_score = random_search.best_score_
    
    print(f"\nBest CV F1-Score: {best_score:.4f}")
    print(f"Best Parameters: {best_params}")
    
    # Train Best Model and Evaluate on Test
    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test_eng)
    
    print("\n--- Test Set Performance of Best Model ---")
    print(classification_report(y_test, y_pred))
    
    # Document Best Parameters
    with open(os.path.join(output_dir, 'best_params_rf.txt'), 'w') as f:
        f.write(f"Best CV Score (F1 Weighted): {best_score}\n")
        f.write("Best Parameters:\n")
        for k, v in best_params.items():
            f.write(f"{k}: {v}\n")
            
    # Save Best Model
    models_dir = 'models/tuned'
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(best_model, os.path.join(models_dir, 'best_rf_model.pkl'))
    
    print(f"\nBest model saved to {models_dir}")
    print(f"Tuning report saved to {output_dir}")

if __name__ == "__main__":
    hyperparameter_tuning()
