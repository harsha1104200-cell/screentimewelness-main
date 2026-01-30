
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

def load_data(data_dir):
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()
    return X_train, X_test, y_train, y_test

def train_evaluate_baselines(data_dir='data/processed', output_dir='reports/baseline_results'):
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Data
    print("Loading processed data...")
    X_train, X_test, y_train, y_test = load_data(data_dir)
    
    # Define Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = []
    
    # Prepare for ROC Plot
    n_classes = len(np.unique(y_train))
    # Binarize labels for ROC
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
    
    plt.figure(figsize=(10, 8))
    
    # Iterate through models
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        # Weighted average for multi-class
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # ROC-AUC (One-vs-Rest for multi-class)
        try:
            roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
        except ValueError:
            roc_auc = 0.0 # Fallback if issues
            
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        })
        
        # Save Confusion Matrix Plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Low', 'Mod', 'High'], 
                    yticklabels=['Low', 'Mod', 'High'])
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'confusion_matrix_{name.lower().replace(" ", "_")}.png'))
        plt.close()
        
        # Add to Combined ROC Curve (Micro-average for simplicity in summary plot, or class 0 for binary comparison look)
        # For multi-class ROC curves, it's complex to show all on one plot. 
        # We'll plot the Micro-average ROC curve for each model to compare them overall.
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())
        roc_auc_val = auc(fpr, tpr)
        plt.figure(1) # Switch back to main figure
        plt.plot(fpr, tpr, lw=2, label=f'{name} (area = {roc_auc_val:.2f})')

    # Finalize ROC Plot
    plt.figure(1)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (Micro-Average)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, 'roc_curves_comparison.png'))
    plt.close()
    
    # Save Results CSV
    results_df = pd.DataFrame(results)
    print("\nBaseline Model Performance:")
    print(results_df)
    results_df.to_csv(os.path.join(output_dir, 'baseline_metrics.csv'), index=False)
    
    # Save Models
    models_dir = 'models/baseline'
    os.makedirs(models_dir, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, os.path.join(models_dir, f'{name.lower().replace(" ", "_")}.pkl'))
        
    print(f"\nAll results saved to {output_dir}")
    print(f"Models saved to {models_dir}")

if __name__ == "__main__":
    train_evaluate_baselines()
