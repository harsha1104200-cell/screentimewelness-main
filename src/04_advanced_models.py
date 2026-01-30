
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import label_binarize

def load_data(data_dir):
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    return X_train, X_test, y_train, y_test



def feature_engineering(X):
    # Create interaction features typical for "Advanced" analysis
    # Need to handle potential NaN if div by zero, though scaling handles some.
    # Since X is already scaled, adding features here carefully.
    
    X_eng = X.copy()
    
    # NOTE: Since X is scaled (centered around 0), multiplying/dividing can be tricky to interpret 
    # but valid for tree models.
    # However, ideally feature engineering happens BEFORE scaling. 
    # But for this exercise, we will create interactions of the scaled features.
    
    # 1. Interaction: Screen Time * Age
    if 'Total_Screen_Time' in X.columns and 'Age' in X.columns:
        X_eng['Screen_Age_Interaction'] = X['Total_Screen_Time'] * X['Age']
        
    # 2. Interaction: Social Media * Social Interaction Rating (inverse?)
    if 'Social_Media_Hours' in X.columns and 'Social_Interaction_Rating' in X.columns:
        X_eng['Digital_Physical_Social_Interaction'] = X['Social_Media_Hours'] * X['Social_Interaction_Rating']

    # 3. Component: Tech Fatigue (Eye Strain + Stress)
    if 'Eye_Strain_Rating' in X.columns and 'Stress_Level' in X.columns:
        X_eng['Tech_Fatigue_Score'] = X['Eye_Strain_Rating'] + X['Stress_Level']

    # 4. Interaction: Wellness * Sleep
    if 'Mental_Wellness_Score' in X.columns and 'Sleep_Hours' in X.columns:
        X_eng['Wellness_Sleep_Interaction'] = X['Mental_Wellness_Score'] * X['Sleep_Hours']

    # 5. Difference: Leisure vs Work (Total - Work)
    # This helps distinguish 'necessary' vs 'optional' screen time impact
    if 'Total_Screen_Time' in X.columns and 'Work_Screen_Time' in X.columns:
        X_eng['Leisure_Screen_Time'] = X['Total_Screen_Time'] - X['Work_Screen_Time']
        
    return X_eng

def train_evaluate_advanced(data_dir='data/processed', output_dir='reports/advanced_results'):
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading processed data...")
    X_train, X_test, y_train, y_test = load_data(data_dir)
    
    # 1. Advanced Feature Engineering
    print("Performing advanced feature engineering...")
    X_train_eng = feature_engineering(X_train)
    X_test_eng = feature_engineering(X_test)
    
    # 2. Addressing Class Imbalance
    # Calculate class weights for XGBoost (metrics usually require class_weight for RF, sample_weight for XGB)
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, weights))
    
    print(f"Computed Class Weights: {class_weight_dict}")
    
    # Define Models
    # Using 'balanced' class_weight for RF to address imbalance
    # XGBoost supports 'scale_pos_weight' for binary, for multi-class we can try to use sample weights during fit if needed,
    # but XGBoost is robust. We will use default for now or pass weights if needed. A common way for multi-class XGB is weighting rows.
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42) 
        # Note: XGBoost doesn't have a simple 'class_weight="balanced"' param for multiclass directly in scikit API without sample_weight
    }
    
    results = []
    
    # Create sample weights for XGBoost
    sample_weights = np.ones(y_train.shape[0])
    for cls, weight in class_weight_dict.items():
        sample_weights[y_train == cls] = weight
    
    for name, model in models.items():
        print(f"Training {name} with engineered features...")
        
        if name == 'XGBoost':
            model.fit(X_train_eng, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train_eng, y_train)
            
        y_pred = model.predict(X_test_eng)
        y_prob = model.predict_proba(X_test_eng)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        try:
            roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
        except:
            roc_auc = 0.0
            
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        })
        
        # Classification Report
        print(f"\n--- {name} Classification Report ---")
        print(classification_report(y_test, y_pred))
        
        # Save Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
        plt.title(f'Confusion Matrix - {name} (Advanced)')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'confusion_matrix_{name.lower().replace(" ", "_")}.png'))
        plt.close()
        
    results_df = pd.DataFrame(results)
    print("\nAdvanced Model Performance:")
    print(results_df)
    results_df.to_csv(os.path.join(output_dir, 'advanced_metrics.csv'), index=False)
    
    # Save Feature Importance (RF)
    rf_model = models['Random Forest']
    importances = rf_model.feature_importances_
    feature_names = X_train_eng.columns
    feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp_df.head(10))
    plt.title('Top 10 Feature Importances (Random Forest)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance_rf.png'))
    plt.close()

    # Save Models
    models_dir = 'models/advanced'
    os.makedirs(models_dir, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, os.path.join(models_dir, f'{name.lower().replace(" ", "_")}.pkl'))
        
    print(f"Models and results saved to {output_dir} and {models_dir}")

if __name__ == "__main__":
    train_evaluate_advanced()
