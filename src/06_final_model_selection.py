import pandas as pd
import numpy as np
import os
import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

# -----------------------------
# Utility Functions
# -----------------------------
def load_data(data_dir):
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    return X_test, y_test

def feature_engineering(X):
    """
    MUST match logic used in advanced models
    """
    X_eng = X.copy()

    if 'Total_Screen_Time' in X.columns and 'Age' in X.columns:
        X_eng['Screen_Age_Interaction'] = X['Total_Screen_Time'] * X['Age']

    if 'Social_Media_Hours' in X.columns and 'Social_Interaction_Rating' in X.columns:
        X_eng['Digital_Physical_Social_Interaction'] = (
            X['Social_Media_Hours'] * X['Social_Interaction_Rating']
        )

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

def evaluate_model(model, X, y):
    y_pred = model.predict(X)

    try:
        y_prob = model.predict_proba(X)
        if len(np.unique(y)) > 2:
            auc = roc_auc_score(y, y_prob, multi_class='ovr', average='weighted')
        else:
            auc = roc_auc_score(y, y_prob[:, 1])
    except:
        auc = 0.0

    return {
        'Accuracy': accuracy_score(y, y_pred),
        'F1_Score': f1_score(y, y_pred, average='weighted'),
        'Precision': precision_score(y, y_pred, average='weighted'),
        'Recall': recall_score(y, y_pred, average='weighted'),
        'ROC_AUC': auc
    }

# -----------------------------
# Main Pipeline
# -----------------------------
def main(data_dir='data/processed', output_dir='reports/final_selection'):
    os.makedirs(output_dir, exist_ok=True)

    print("📥 Loading test data...")
    X_test, y_test = load_data(data_dir)

    X_test_eng = feature_engineering(X_test)

    models_map = [
        ('models/baseline/logistic_regression.pkl', 'Logistic Regression', False),
        ('models/baseline/decision_tree.pkl', 'Decision Tree', False),
        ('models/baseline/knn.pkl', 'KNN', False),
        ('models/advanced/random_forest.pkl', 'Random Forest (Advanced)', True),
        ('models/advanced/xgboost.pkl', 'XGBoost', True),
        ('models/tuned/best_rf_model.pkl', 'Tuned Random Forest', True)
    ]

    results = []
    loaded_models = {}

    print("\n🔍 Evaluating models on test data...")
    for path, name, requires_eng in models_map:
        if not os.path.exists(path):
            print(f"⚠️ Skipping missing model: {name}")
            continue

        model = joblib.load(path)
        loaded_models[name] = model

        X_eval = X_test_eng if requires_eng else X_test
        metrics = evaluate_model(model, X_eval, y_test)
        metrics['Model'] = name
        results.append(metrics)

        print(f"✔ {name} | F1 Score: {metrics['F1_Score']:.4f}")

    results_df = pd.DataFrame(results).sort_values(by='F1_Score', ascending=False)
    print("\n🏆 Final Model Comparison")
    print(results_df)

    results_df.to_csv(
        os.path.join(output_dir, 'final_model_comparison.csv'),
        index=False
    )

    # -----------------------------
    # Select Best Model
    # -----------------------------
    best_row = results_df.iloc[0]
    best_model_name = best_row['Model']
    best_model = loaded_models[best_model_name]

    print(f"\n✅ Selected Best Model: {best_model_name}")

    # -----------------------------
    # SAVE FINAL MODEL (FIXED PATH)
    # -----------------------------
    final_model_path = os.path.join("models", "final_model.pkl")
    os.makedirs("models", exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "uses_feature_engineering": True
        },
        final_model_path
    )

    print(f"💾 Final model saved at: {final_model_path}")

    # -----------------------------
    # Report
    # -----------------------------
    report_path = os.path.join(output_dir, 'final_selection_report.txt')
    with open(report_path, 'w') as f:
        f.write("Final Model Selection Report\n")
        f.write("============================\n\n")
        f.write(f"Selected Model: {best_model_name}\n\n")
        for metric in ['Accuracy', 'F1_Score', 'Precision', 'Recall', 'ROC_AUC']:
            f.write(f"{metric}: {best_row[metric]:.4f}\n")

    print(f"📄 Report saved to {report_path}")

if __name__ == "__main__":
    main()
