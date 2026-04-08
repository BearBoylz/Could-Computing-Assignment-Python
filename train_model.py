# =========================
# 1. Import
# =========================
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# 2. Load Data
# =========================
sales = pd.read_csv("Coffee_Shop_Sales.csv")
weather = pd.read_csv("hrly_irish_weather.csv")

# =========================
# 3. Create datetime
# =========================
sales['datetime'] = pd.to_datetime(
    sales['transaction_date'].astype(str) + " " + sales['transaction_time'].astype(str)
)

weather['datetime'] = pd.to_datetime(
    weather['transaction_date'].astype(str) + " " + weather['transaction_time'].astype(str)
)

# =========================
# 4. Sort
# =========================
sales = sales.sort_values('datetime')
weather = weather.sort_values('datetime')

# =========================
# 5. Merge
# =========================
data = pd.merge_asof(
    sales,
    weather,
    on='datetime',
    direction='nearest'
)

print("Merged OK:", data.shape)

# =========================
# 6. Feature Engineering
# =========================
data['hour'] = data['datetime'].dt.hour
data['weekday'] = data['datetime'].dt.weekday

features = [
    'temp', 'rhum', 'wspd', 'msl',
    'hour', 'weekday'
]

features = [f for f in features if f in data.columns]

# =========================
# 7. Data Cleaning
# =========================

# Process Revenue column
data['Revenue'] = data['Revenue'].replace(r'[\$,]', '', regex=True)
data['Revenue'] = pd.to_numeric(data['Revenue'], errors='coerce')

# Process feature columns
for col in features:
    data[col] = pd.to_numeric(data[col], errors='coerce')

data[features] = data[features].fillna(0)

# Remove rows where target variable is missing
data = data.dropna(subset=['Revenue'])

# =========================
# 8. Create X and y
# =========================
X = data[features]
y = data['Revenue']

# =========================
# 9. Train
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 10. Evaluate
# =========================
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# Custom accuracy (within tolerance range)
tolerance = 1.0
accuracy = np.mean(np.abs(y_test - y_pred) <= tolerance)
print("Accuracy (±1€):", accuracy)

# =========================
# 11. Save Model (important)
# =========================
joblib.dump(model, "model.pkl")

print("Model saved as model.pkl")