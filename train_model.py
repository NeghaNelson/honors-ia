import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

# -----------------------------
# Step 1: Load dataset
# -----------------------------
data_path = "data/symptoms_data.csv"  # Make sure your CSV is here
if not os.path.exists(data_path):
    raise FileNotFoundError(f"{data_path} not found! Place your CSV there.")

data = pd.read_csv(data_path)

# All columns except 'Disease' are symptom columns
symptoms = data.columns[1:]

# -----------------------------
# Step 2: Extract all unique symptoms
# -----------------------------
# Flatten all symptom columns and get unique, non-empty values
all_symptoms = sorted({s for s in data[symptoms].values.flatten() if pd.notna(s)})

# -----------------------------
# Step 3: Create input matrix
# -----------------------------
# One-hot encode symptoms
X = pd.DataFrame(0, index=data.index, columns=all_symptoms)

for col in symptoms:
    for i, symptom in enumerate(data[col]):
        if pd.notna(symptom):
            X.at[i, symptom] = 1

# -----------------------------
# Step 4: Encode labels
# -----------------------------
y = data['Disease']
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# -----------------------------
# Step 5: Train the model
# -----------------------------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y_encoded)

# -----------------------------
# Step 6: Save model & label encoder
# -----------------------------
os.makedirs("models", exist_ok=True)
with open("models/disease_model.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Model and label encoder saved successfully!")
