"""
Script to train models and save them for the Streamlit app.
Run this after executing all cells in ML_Project.ipynb
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import os

print("🚀 Starting model training and saving process...")

# Create models directory
os.makedirs('models', exist_ok=True)

# Load data
print("📥 Loading data from Google Drive...")
file_id = "1PnZMkLtdbXT4vD8UbX42-exaR4rUloze"
url = f"https://drive.google.com/uc?export=download&id={file_id}"
df = pd.read_csv(url)

print(f"✅ Data loaded: {df.shape}")

# Preprocessing
print("🔧 Preprocessing data...")
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

pollutant_cols = [
    'PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3',
    'Benzene','Toluene','Xylene'
]

# Impute missing values
for col in pollutant_cols:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

# Drop rows missing AQI or bucket
df.dropna(subset=['AQI', 'AQI_Bucket'], inplace=True)

# Encode AQI_Bucket
le = LabelEncoder()
df["AQI_Bucket_Encoded"] = le.fit_transform(df["AQI_Bucket"])

# Time features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Drop columns
df = df.drop(columns=["Date", "StationId"])

# Handle correlated features
drop_corr = ["NO", "NOx", "Xylene"]
df = df.drop(columns=[c for c in drop_corr if c in df.columns])

# Feature list
feature_cols = [
    col for col in pollutant_cols
    if col in df.columns and col not in drop_corr
] + ["Year", "Month", "Day"]

print(f"✅ Features: {feature_cols}")

# Prepare data
X = df[feature_cols].values
y_reg = df["AQI"].values
y_clf = df["AQI_Bucket_Encoded"].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_scaled, y_reg, test_size=0.2, random_state=42
)

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_scaled, y_clf, test_size=0.2, random_state=42
)

#############################
# REGRESSION MODELS COMPARISON
#############################
print("\n🎯 Training and Comparing Regression Models...")

regression_results = {}

# 1. Linear Regression (Baseline)
print("   Training Linear Regression...")
lin_reg = LinearRegression()
lin_reg.fit(X_train_reg, y_train_reg)
y_pred_lin = lin_reg.predict(X_test_reg)

regression_results['Linear Regression'] = {
    'MAE': mean_absolute_error(y_test_reg, y_pred_lin),
    'RMSE': mean_squared_error(y_test_reg, y_pred_lin) ** 0.5,
    'R2': r2_score(y_test_reg, y_pred_lin)
}

print(f"      MAE: {regression_results['Linear Regression']['MAE']:.2f}, "
      f"RMSE: {regression_results['Linear Regression']['RMSE']:.2f}, "
      f"R²: {regression_results['Linear Regression']['R2']:.3f}")

# 2. Random Forest (Default)
print("   Training Random Forest (Default)...")
rf_default = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf_default.fit(X_train_reg, y_train_reg)
y_pred_rf_default = rf_default.predict(X_test_reg)

regression_results['Random Forest (Default)'] = {
    'MAE': mean_absolute_error(y_test_reg, y_pred_rf_default),
    'RMSE': mean_squared_error(y_test_reg, y_pred_rf_default) ** 0.5,
    'R2': r2_score(y_test_reg, y_pred_rf_default)
}

print(f"      MAE: {regression_results['Random Forest (Default)']['MAE']:.2f}, "
      f"RMSE: {regression_results['Random Forest (Default)']['RMSE']:.2f}, "
      f"R²: {regression_results['Random Forest (Default)']['R2']:.3f}")

# 3. Random Forest (Tuned) - BEST MODEL TO SAVE
print("   Training Random Forest (Tuned)...")
reg_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
reg_model.fit(X_train_reg, y_train_reg)
y_pred_reg = reg_model.predict(X_test_reg)

regression_results['Random Forest (Tuned)'] = {
    'MAE': mean_absolute_error(y_test_reg, y_pred_reg),
    'RMSE': mean_squared_error(y_test_reg, y_pred_reg) ** 0.5,
    'R2': r2_score(y_test_reg, y_pred_reg)
}

mae = regression_results['Random Forest (Tuned)']['MAE']
rmse = regression_results['Random Forest (Tuned)']['RMSE']
r2 = regression_results['Random Forest (Tuned)']['R2']

print(f"      MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")

print(f"\n✅ Best Regression Model: Random Forest (Tuned)")
print(f"   MAE:  {mae:.2f}")
print(f"   RMSE: {rmse:.2f}")
print(f"   R²:   {r2:.3f}")

####################################
# CLASSIFICATION MODELS COMPARISON
####################################
print("\n🎯 Training and Comparing Classification Models (with SMOTE)...")

# Apply SMOTE
sm = SMOTE(random_state=42)
X_train_clf_sm, y_train_clf_sm = sm.fit_resample(X_train_clf, y_train_clf)

print(f"   SMOTE applied: {len(y_train_clf)} → {len(y_train_clf_sm)} samples")

classification_results = {}

# 1. Logistic Regression
print("   Training Logistic Regression...")
log_reg = LogisticRegression(max_iter=1000, multi_class='multinomial', n_jobs=-1, random_state=42)
log_reg.fit(X_train_clf_sm, y_train_clf_sm)
y_pred_log = log_reg.predict(X_test_clf)

classification_results['Logistic Regression'] = {
    'Accuracy': accuracy_score(y_test_clf, y_pred_log),
    'F1': f1_score(y_test_clf, y_pred_log, average='macro')
}

print(f"      Accuracy: {classification_results['Logistic Regression']['Accuracy']:.3f}, "
      f"F1: {classification_results['Logistic Regression']['F1']:.3f}")

# 2. Decision Tree
print("   Training Decision Tree...")
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_clf_sm, y_train_clf_sm)
y_pred_dt = dt.predict(X_test_clf)

classification_results['Decision Tree'] = {
    'Accuracy': accuracy_score(y_test_clf, y_pred_dt),
    'F1': f1_score(y_test_clf, y_pred_dt, average='macro')
}

print(f"      Accuracy: {classification_results['Decision Tree']['Accuracy']:.3f}, "
      f"F1: {classification_results['Decision Tree']['F1']:.3f}")

# 3. Random Forest (Default)
print("   Training Random Forest (Default)...")
rf_clf_default = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf_clf_default.fit(X_train_clf_sm, y_train_clf_sm)
y_pred_rf_clf_default = rf_clf_default.predict(X_test_clf)

classification_results['Random Forest (Default)'] = {
    'Accuracy': accuracy_score(y_test_clf, y_pred_rf_clf_default),
    'F1': f1_score(y_test_clf, y_pred_rf_clf_default, average='macro')
}

print(f"      Accuracy: {classification_results['Random Forest (Default)']['Accuracy']:.3f}, "
      f"F1: {classification_results['Random Forest (Default)']['F1']:.3f}")

# 4. Random Forest (Tuned) - BEST MODEL TO SAVE
print("   Training Random Forest (Tuned)...")
clf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
clf_model.fit(X_train_clf_sm, y_train_clf_sm)
y_pred_rf_tuned = clf_model.predict(X_test_clf)

classification_results['Random Forest (Tuned)'] = {
    'Accuracy': accuracy_score(y_test_clf, y_pred_rf_tuned),
    'F1': f1_score(y_test_clf, y_pred_rf_tuned, average='macro')
}

acc = classification_results['Random Forest (Tuned)']['Accuracy']
f1 = classification_results['Random Forest (Tuned)']['F1']

print(f"      Accuracy: {acc:.3f}, F1: {f1:.3f}")

# 5. Histogram Gradient Boosting
print("   Training Histogram Gradient Boosting...")
hgb = HistGradientBoostingClassifier(random_state=42, max_iter=100)
hgb.fit(X_train_clf_sm, y_train_clf_sm)
y_pred_hgb = hgb.predict(X_test_clf)

classification_results['Hist Gradient Boosting'] = {
    'Accuracy': accuracy_score(y_test_clf, y_pred_hgb),
    'F1': f1_score(y_test_clf, y_pred_hgb, average='macro')
}

print(f"      Accuracy: {classification_results['Hist Gradient Boosting']['Accuracy']:.3f}, "
      f"F1: {classification_results['Hist Gradient Boosting']['F1']:.3f}")

# 6. Logistic Regression (Scaled)
print("   Training Logistic Regression (Scaled)...")
log_reg_scaled = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(C=1.0, max_iter=2000, multi_class='multinomial', n_jobs=-1, random_state=42))
])
log_reg_scaled.fit(X_train_clf_sm, y_train_clf_sm)
y_pred_log_scaled = log_reg_scaled.predict(X_test_clf)

classification_results['Logistic Regression (Scaled)'] = {
    'Accuracy': accuracy_score(y_test_clf, y_pred_log_scaled),
    'F1': f1_score(y_test_clf, y_pred_log_scaled, average='macro')
}

print(f"      Accuracy: {classification_results['Logistic Regression (Scaled)']['Accuracy']:.3f}, "
      f"F1: {classification_results['Logistic Regression (Scaled)']['F1']:.3f}")

print(f"\n✅ Best Classification Model: Random Forest (Tuned)")
print(f"   Accuracy: {acc:.3f}")
print(f"   Macro F1: {f1:.3f}")

##################
# SAVE MODELS
##################
print("\n💾 Saving models and preprocessors...")

with open('models/regression_model.pkl', 'wb') as f:
    pickle.dump(reg_model, f)
print("✅ Saved: regression_model.pkl")

with open('models/classification_model.pkl', 'wb') as f:
    pickle.dump(clf_model, f)
print("✅ Saved: classification_model.pkl")

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✅ Saved: scaler.pkl")

with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print("✅ Saved: label_encoder.pkl")

# Save feature names for reference
with open('models/feature_names.txt', 'w') as f:
    f.write('\n'.join(feature_cols))
print("✅ Saved: feature_names.txt")

# Save model comparison results
with open('models/regression_results.pkl', 'wb') as f:
    pickle.dump(regression_results, f)
print("✅ Saved: regression_results.pkl")

with open('models/classification_results.pkl', 'wb') as f:
    pickle.dump(classification_results, f)
print("✅ Saved: classification_results.pkl")

print("\n🎉 All models saved successfully!")
print("📁 Models location: ./models/")
print("\n▶️  You can now run the Streamlit app using: streamlit run app.py")
