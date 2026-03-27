import pandas as pd
import json
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, f1_score

# 1. Load the dataset (Path assumes script runs from the repository root)
df = pd.read_csv('dataset/winequality-red.csv', sep=';')

X = df.drop('quality', axis=1)
y = df['quality']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate the model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

# Round predictions to nearest integer to calculate F1 score for wine quality classes
y_pred_rounded = y_pred.round()
f1 = f1_score(y_test, y_pred_rounded, average='weighted')

# 5. Save outputs
os.makedirs('output', exist_ok=True)

# Note the exact spelling of these keys, we will need them for the GitHub Action!
metrics = {
    "MSE": round(mse, 4),
    "F1_SCORE": round(f1, 4)
}

with open('output/metrics.json', 'w') as f:
    json.dump(metrics, f)

joblib.dump(model, 'output/model.pkl')

print(f"Mean Squared Error: {mse:.4f}")
print(f"F1 Score: {f1:.4f}")