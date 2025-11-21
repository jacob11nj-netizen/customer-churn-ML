import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import os

# -----------------------------
# Step 1: Create realistic synthetic dataset
# -----------------------------
np.random.seed(42)
n_samples = 500

data = pd.DataFrame({
    "gender": np.random.choice(["Male", "Female"], n_samples),
    "SeniorCitizen": np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
    "Partner": np.random.choice(["Yes", "No"], n_samples, p=[0.5, 0.5]),
    "Dependents": np.random.choice(["Yes", "No"], n_samples, p=[0.3, 0.7]),
    "tenure": np.random.randint(0, 72, n_samples),
    "PhoneService": np.random.choice(["Yes", "No"], n_samples, p=[0.9, 0.1]),
    "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n_samples),
    "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n_samples, p=[0.35, 0.5, 0.15]),
    "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n_samples, p=[0.6, 0.2, 0.2]),
    "PaperlessBilling": np.random.choice(["Yes", "No"], n_samples, p=[0.6, 0.4]),
    "PaymentMethod": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n_samples),
    "MonthlyCharges": np.round(np.random.uniform(20, 120, n_samples), 2),
    "TotalCharges": np.round(np.random.uniform(20, 8000, n_samples), 2),
})

# -----------------------------
# Step 1b: Create churn target with realistic patterns
# -----------------------------
data["Churn"] = 0  # base all zeros

for i in range(n_samples):
    churn_prob = 0.1  # base probability
    if data.loc[i, "Contract"] == "Month-to-month":
        churn_prob += 0.3
    if data.loc[i, "tenure"] < 12:
        churn_prob += 0.2
    if data.loc[i, "InternetService"] == "Fiber optic":
        churn_prob += 0.1
    if data.loc[i, "PaymentMethod"] == "Electronic check":
        churn_prob += 0.05

    data.loc[i, "Churn"] = np.random.choice([0,1], p=[1-churn_prob, churn_prob])

# -----------------------------
# Step 2: Data Cleaning
# -----------------------------
data.ffill(inplace=True)

# -----------------------------
# Step 3: Encode categorical variables
# -----------------------------
label_encoders = {}
for column in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le

# -----------------------------
# Step 4: Features & Target
# -----------------------------
X = data.drop("Churn", axis=1)
y = data["Churn"]

# -----------------------------
# Step 5: Split data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Step 6: Feature Scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# Step 7: Train multiple models
# -----------------------------
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

# Dictionary to store model accuracy for comparison
accuracy_summary = {}

for name, model in models.items():
    print(f"\n--- Training {name} ---")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    accuracy_summary[name] = accuracy
    print(f"Accuracy: {accuracy:.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{name} Confusion Matrix")
    plt.savefig(f"{results_dir}/{name.replace(' ', '_')}_confusion_matrix.png")
    plt.close()
    print(f"Confusion matrix saved as {results_dir}/{name.replace(' ', '_')}_confusion_matrix.png")

# -----------------------------
# Step 8: Compare model accuracy
# -----------------------------
print("\n--- Model Accuracy Comparison ---")
comparison_df = pd.DataFrame(list(accuracy_summary.items()), columns=["Model", "Accuracy"])
comparison_df = comparison_df.sort_values(by="Accuracy", ascending=False)
print(comparison_df)
comparison_df.to_csv(f"{results_dir}/model_accuracy_comparison.csv", index=False)
print(f"Accuracy comparison saved as {results_dir}/model_accuracy_comparison.csv")
