import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load data
df = pd.read_csv('data/loan_approval_dataset.csv')

# 2. Data Cleaning
df.columns = df.columns.str.strip()
df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
df = df.drop(columns=['loan_id'])

# 3. Encoding
le = LabelEncoder()
df['education'] = le.fit_transform(df['education'])
df['self_employed'] = le.fit_transform(df['self_employed'])
df['loan_status'] = le.fit_transform(df['loan_status'])

# 4. Split Features and Target
X = df.drop(columns=['loan_status'])
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. NEW IMPROVEMENT: Cross-Validation
# This tests the model on 5 different folds to ensure it's not just "lucky" on one split.
print("Running Cross-Validation...")
rf_base = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(rf_base, X, y, cv=5)
print(f"CV Average Accuracy: {cv_scores.mean() * 100:.2f}%")

# 6. NEW IMPROVEMENT: Hyperparameter Tuning with GridSearchCV
print("\nStarting GridSearchCV (this might take a minute)...")
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(estimator=rf_base, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

# Get the best parameters and model
best_model = grid_search.best_estimator_
print(f"Best Parameters: {grid_search.best_params_}")

# 7. Final Evaluation
final_accuracy = best_model.score(X_test, y_test)
print(f"\nFinal Toned Model Accuracy: {final_accuracy * 100:.2f}%")

# 8. Feature Importance (Updated)
importances = best_model.feature_importances_
feature_importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)

# 9. Save everything
joblib.dump(best_model, 'loan_model.pkl')
joblib.dump(feature_importance_df, 'feature_importance.pkl')
print("\nOptimized Model and Importance data saved!")