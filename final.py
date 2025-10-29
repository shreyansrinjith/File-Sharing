# Credit Card Fraud Detection with Random Forest, SMOTE, and RandomizedSearchCV

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score, accuracy_score
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Load dataset (assumes file is in the same directory)
df = pd.read_csv('creditcard.csv')

# Inspect dataset structure
print("Dataset shape:", df.shape)
print(df['Class'].value_counts())

# No label encoding or one-hot encoding needed - all features are numerical

# Split features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train baseline Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

print("\n--- Baseline Random Forest ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

# Apply SMOTE for balancing
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Define param grid for RandomizedSearchCV
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    verbose=1,
    scoring='f1',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train_resampled, y_train_resampled)
best_rf = random_search.best_estimator_
y_pred_best = best_rf.predict(X_test)
y_prob_best = best_rf.predict_proba(X_test)[:, 1]

print("\n--- Random Forest After SMOTE + Hyperparameter Tuning ---")
print("Accuracy:", accuracy_score(y_test, y_pred_best))
print("Precision:", precision_score(y_test, y_pred_best))
print("Recall:", recall_score(y_test, y_pred_best))
print("ROC AUC:", roc_auc_score(y_test, y_prob_best))


# Compare multiple ML models with SMOTE-resampled training data
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import f1_score

# Create and store models in a dictionary (excluding RF, already evaluated)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Support Vector Machine": SVC(probability=True),
    "Naive Bayes": GaussianNB()
}

results = [
    {
        'Model': "Tuned Random Forest",
        'Accuracy': accuracy_score(y_test, y_pred_best),
        'Precision': precision_score(y_test, y_pred_best),
        'Recall': recall_score(y_test, y_pred_best),
        'F1 Score': f1_score(y_test, y_pred_best),
        'ROC AUC': roc_auc_score(y_test, y_prob_best)
    }
]

# Use same StandardScaler for fair comparison
scaler = StandardScaler()
X_train_resampled_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

for name, model in models.items():
    model.fit(X_train_resampled_scaled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'ROC AUC': roc_auc_score(y_test, y_prob)
    })

# Display results in a DataFrame
results_df = pd.DataFrame(results).sort_values(by='F1 Score', ascending=False)
print("\n--- Model Comparison Results ---")
print(results_df)

'''-----------------------optional------------------------
# Add XGBoost and LightGBM models
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Add XGBoost and LightGBM to the models dictionary
models.update({
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', scale_pos_weight=(y_train_resampled == 0).sum() / (y_train_resampled == 1).sum()),
    "LightGBM": LGBMClassifier(scale_pos_weight=(y_train_resampled == 0).sum() / (y_train_resampled == 1).sum())
})

# Evaluate the new models
for name in ["XGBoost", "LightGBM"]:
    model = models[name]
    model.fit(X_train_resampled_scaled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'ROC AUC': roc_auc_score(y_test, y_prob)
    })

# Update results DataFrame
results_df = pd.DataFrame(results).sort_values(by='F1 Score', ascending=False)
print("\n--- Updated Model Comparison Results (with Boosting) ---")
print(results_df)

-----------------------------------------------------------'''

# Visualize the comparison results
import matplotlib.pyplot as plt
import seaborn as sns

# Set plot style
sns.set(style="whitegrid")

# Melt the DataFrame for better seaborn plotting
results_melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")

# Set figure size
plt.figure(figsize=(12, 6))

# Create a barplot
sns.barplot(data=results_melted, x="Model", y="Score", hue="Metric")
plt.title("Model Performance Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.show()


