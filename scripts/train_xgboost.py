
import os
import shutil
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# =====================================================================
# STEP 1: FILE HANDLING & SOURCING
# =====================================================================
target_dir = "mining_data"
db_file = None

# Locate the CSV file inside the unzipped path
for root, dirs, files in os.walk(target_dir):
    for f in files:
        if f.lower().endswith('.csv'):
            db_file = os.path.join(root, f)
            break
    if db_file:
        break

if db_file is None:
    raise FileNotFoundError("❌ Could not find the CSV file. Please make sure the zip file is unzipped.")

print(f"🎯 Target File Located: {db_file}")
print("Parsing database records using native quote-aware comma splitting...")

# Read CSV using standard comma separator, handling the quote wrapped elements natively
df = pd.read_csv(db_file, sep=',', quotechar='"', parse_dates=[0])
print(f"Dataset successfully unpacked! Core matrix dimensions: {df.shape}")

# =====================================================================
# STEP 2: DATA CLEANING & TYPE CONVERSIONS
# =====================================================================
print("Converting European comma strings into mathematical floats...")
# Ensure the first column is locked down as a clean timestamp profile
df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], errors='coerce')

# Clean up all columns except the initial date marker
for col in df.columns[1:]:
    if df[col].dtype == 'object':
        # Replace remaining commas with standard decimal points and strip whitespace
        df[col] = df[col].astype(str).str.replace(',', '.', regex=False).str.strip()
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop any rows that failed parsing or contain missing values
df = df.dropna()
print(f"Cleaned dataset shape: {df.shape}")

# =====================================================================
# STEP 3: MULTI-FREQUENCY TEMPORAL AGGREGATION
# =====================================================================
print("Aggregating 20-second sensor loops into unified hourly data blocks...")
# Create a dedicated hourly reference point column
df['hourly_timestamp'] = df.iloc[:, 0].dt.floor('h')

# Drop the raw date column to prevent calculation bugs inside groupby
first_col_name = df.columns[0]
df_numeric = df.drop(columns=[first_col_name])

# Group by hour and calculate operational means
df_hourly = df_numeric.groupby('hourly_timestamp').mean().reset_index()
print(f"Aggregated hourly dataset shape: {df_hourly.shape}")

# =====================================================================
# STEP 4: FEATURE ISOLATION & SHORTCUT REMOVAL
# =====================================================================
target_column = df_hourly.columns[-1]  # Target variable is % Silica Concentrate
iron_columns = [col for col in df_hourly.columns if 'iron' in col.lower() and 'concentrate' in col.lower()]

# Eliminate index tracking, target metrics, and the highly correlated Iron column
drop_list = ['hourly_timestamp', target_column] + iron_columns
X = df_hourly.drop(columns=drop_list)
y = df_hourly[target_column]

print(f"Features successfully isolated. Dropped shortcut column: {iron_columns}")

# =====================================================================
# STEP 5: CHRONOLOGICAL SEPARATION
# =====================================================================
# Split data sequentially: 80% chronological past to train, 20% future to evaluate
split_idx = int(len(df_hourly) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# =====================================================================
# STEP 6: GRADIENT BOOSTING MODEL TRAINING
# =====================================================================
try:
    import xgboost as xgb
except ImportError:
    print("Installing missing dependency: xgboost...")
    os.system('pip install xgboost')
    import xgboost as xgb

print("Training XGBoost Regressor engine...")
model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# =====================================================================
# STEP 7: EVALUATION & ANALYSIS REPORT
# =====================================================================
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n================ PROJECT 10 PERFORMANCE METRICS ================")
print(f"Mean Absolute Error (MAE): {mae:.4f} % Silica Impurity")
print(f"R2 Tracking Accuracy Score: {r2:.4f}")
print("================================================================")

# =====================================================================
# STEP 8: COMPILING VISUAL REPORT PLOT
# =====================================================================
plt.figure(figsize=(12, 6))
plt.plot(y_test.values[:150], label='Actual % Silica (Lab Assay)', color='royalblue', alpha=0.8, linewidth=2)
plt.plot(predictions[:150], label='Predicted % Silica (Machine Learning Model)', color='darkorange', linestyle='--', linewidth=2)
plt.title('Project 10: Flotation Plant Lab Value vs. Real-Time Model Forecast', fontsize=14, fontweight='bold')
plt.xlabel('Hourly Evaluation Intervals (Timeline Sequence)', fontsize=12)
plt.ylabel('% Silica Concentrate', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()

