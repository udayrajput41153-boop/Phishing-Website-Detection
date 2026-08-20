import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


DATA_DIR = "../extracted_csv_files"
MODEL_PATH = "RandomForestModel.sav"

legit = pd.read_csv(f"{DATA_DIR}/legitimate-urls.csv")
phish = pd.read_csv(f"{DATA_DIR}/phishing-urls.csv")

# Match the feature set used by the project training logic.
df = pd.concat([legit, phish], ignore_index=True)
df = df.drop(columns=df.columns[[0, 3, 5]])

# Ensure numeric values for the model.
for col in df.columns:
    if col != "label":
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
df["label"] = pd.to_numeric(df["label"], errors="coerce").astype(int)

X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print(f"Saved model to {MODEL_PATH}")
