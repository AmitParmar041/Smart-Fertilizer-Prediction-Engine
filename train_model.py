import pandas as pd
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# 1. Load Data
df = pd.read_csv("Industry_Realistic_Crops_yield.csv") 

# Data Cleaning
available_crops = ['chickpea', 'cotton', 'maize', 'rice', 'wheat', 'sugarcane', 'potato']
df['Crop'] = df['Crop'].str.lower().str.strip()
df = df[df['Crop'].isin(available_crops)]

# 2. Encoders
le_crop = LabelEncoder()
df["Crop_encoded"] = le_crop.fit_transform(df["Crop"])

le_fert = LabelEncoder()
df["Fertilizer_encoded"] = le_fert.fit_transform(df["Fertilizer_Name"])

le_state = LabelEncoder()
df["State_encoded"] = le_state.fit_transform(df["State Name"])

le_city = LabelEncoder()
df["City_encoded"] = le_city.fit_transform(df["Dist Name"])

# 3. Features & Target
X = df[["State_encoded", "City_encoded", "Crop_encoded", "N_req_kg_per_ha", 
        "P_req_kg_per_ha", "K_req_kg_per_ha", "Temperature_C", "Humidity_%", "pH", "Rainfall_mm"]]
y = df["Fertilizer_encoded"]

# 4. Training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
model = XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=6, random_state=42)

# 4. Models Comparison
# XGBoost
xgb_model = XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=6, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_acc = accuracy_score(y_test, xgb_model.predict(X_test)) * 100

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf_model.predict(X_test)) * 100

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr_model.predict(X_test)) * 100

model.fit(X_train, y_train)

# 5. DUMPING (Joblib)
if not os.path.exists('model'):
    os.makedirs('model')

mmodel_pack = {
    "classifier": xgb_model, # Best model
    "le_crop": le_crop,
    "le_fert": le_fert,
    "le_state": le_state,
    "le_city": le_city,
    "feature_names": X.columns.tolist(),
    "states_dict": {state: df[df['State Name'] == state]['Dist Name'].unique().tolist() for state in df['State Name'].unique()},
    "stats": {
        "avg_ph": round(df['pH'].mean(), 2),
        "avg_rain": round(df['Rainfall_mm'].mean(), 2),
        "total_records": len(df),
        "total_cities": df['Dist Name'].nunique()
    },
    "comparison": {
        "labels": ["XGBoost", "Random Forest", "Log. Regression"],
        "accuracies": [round(xgb_acc, 2), round(rf_acc, 2), round(lr_acc, 2)]
    }
}
joblib.dump(mmodel_pack, 'model/fertilizer_model_pack.pkl')
print("✅ Model and Pack saved successfully!")