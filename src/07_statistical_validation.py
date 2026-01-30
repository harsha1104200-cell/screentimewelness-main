
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from scipy import stats
from sklearn.model_selection import learning_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

def load_data(data_dir):
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    return X_train, y_train

def plot_learning_curve(estimator, title, X, y, cv=None, n_jobs=None, train_sizes=np.linspace(.1, 1.0, 5), output_path=None):
    plt.figure(figsize=(10, 6))
    plt.title(title)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes, scoring='f1_weighted')
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    plt.grid()
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    
    plt.legend(loc="best")
    if output_path:
        plt.savefig(output_path)
    plt.close()

def main(data_dir='data/processed', output_dir='reports/statistical_validation'):
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading training data...")
    X_train, y_train = load_data(data_dir)
    
    # 1. Paired T-Test
    # Compare Baseline (Logistic) vs Advanced (Random Forest) using 10-fold CV
    print("Performing Paired T-Test (Baseline vs Advanced)...")
    
    model_baseline = LogisticRegression(max_iter=1000, random_state=42)
    model_advanced = RandomForestClassifier(n_estimators=100, random_state=42)
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    from sklearn.model_selection import cross_val_score
    
    scores_baseline = cross_val_score(model_baseline, X_train, y_train, cv=cv, scoring='accuracy')
    scores_advanced = cross_val_score(model_advanced, X_train, y_train, cv=cv, scoring='accuracy')
    
    t_stat, p_val = stats.ttest_rel(scores_baseline, scores_advanced)
    
    print(f"Baseline Mean Accuracy: {scores_baseline.mean():.4f}")
    print(f"Advanced Mean Accuracy: {scores_advanced.mean():.4f}")
    print(f"Paired t-test results: t-statistic={t_stat:.4f}, p-value={p_val:.4e}")
    
    significance = "Significant" if p_val < 0.05 else "Not Significant"
    
    # Save Report
    with open(os.path.join(output_dir, 'statistical_significance_report.txt'), 'w') as f:
        f.write("Statistical Validation Report\n")
        f.write("=============================\n\n")
        f.write("Hypothesis Test: Paired t-test\n")
        f.write("Model A: Logistic Regression (Baseline)\n")
        f.write("Model B: Random Forest (Advanced)\n\n")
        f.write(f"Model A Mean Accuracy (10-fold CV): {scores_baseline.mean():.4f}\n")
        f.write(f"Model B Mean Accuracy (10-fold CV): {scores_advanced.mean():.4f}\n\n")
        f.write(f"p-value: {p_val:.4e}\n")
        f.write(f"Result: The improvement is statistically {significance} at alpha=0.05.\n")
        
    print(f"Statistical report saved to {output_dir}")
    
    # 2. Learning Curves
    print("Generating Learning Curves...")
    
    plot_learning_curve(model_advanced, "Learning Curve (Random Forest)", X_train, y_train, cv=5, 
                        output_path=os.path.join(output_dir, 'learning_curve_rf.png'))
                        
    plot_learning_curve(model_baseline, "Learning Curve (Logistic Regression)", X_train, y_train, cv=5, 
                        output_path=os.path.join(output_dir, 'learning_curve_logreg.png'))
                        
    print(f"Learning curves saved to {output_dir}")

if __name__ == "__main__":
    main()
