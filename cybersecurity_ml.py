# cybersecurity_ml.py

```python
# ==========================================
# MACHINE LEARNING FOR CYBERSECURITY
# Cyber Threat Detection and Analysis
# ==========================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# ==========================================
# LOAD DATASET
# ==========================================

# Replace with your dataset path
data = pd.read_csv('dataset.csv')

print("Dataset loaded successfully")
print(data.head())

# ==========================================
# DATA PREPROCESSING
# ==========================================

# Remove missing values
data = data.dropna()

# Encode target labels
encoder = LabelEncoder()
data['label'] = encoder.fit_transform(data['label'])

# ==========================================
# FEATURE ENGINEERING
# ==========================================

# Separate features and labels
X = data.drop('label', axis=1)
y = data['label']

# Normalize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.3,
    random_state=42
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ==========================================
# MACHINE LEARNING MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "SVM": SVC(),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000)
}

results = []

# ==========================================
# TRAINING AND EVALUATION
# ==========================================

for name, model in models.items():

    print("\n====================================")
    print(f"Training model: {name}")
    print("====================================")

    # Train model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Save results
    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

    # Print metrics
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# ==========================================
# RESULTS TABLE
# ==========================================

results_df = pd.DataFrame(results, columns=[
    'Model',
    'Accuracy',
    'Precision',
    'Recall',
    'F1-score'
])

print("\n====================================")
print("FINAL RESULTS")
print("====================================")
print(results_df)

# ==========================================
# VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(results_df['Model'], results_df['Accuracy'])

plt.title('Model Accuracy Comparison')
plt.xlabel('Models')
plt.ylabel('Accuracy')

plt.xticks(rotation=10)

plt.tight_layout()
plt.show()

# ==========================================
# CONFUSION MATRIX FOR RANDOM FOREST
# ==========================================

rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_rf)

print("\nConfusion Matrix:")
print(cm)

# ==========================================
# SAVE RESULTS
# ==========================================

results_df.to_csv('model_results.csv', index=False)

print("\nResults saved successfully")

# ==========================================
# END OF PROJECT
# ==========================================
```

---

# requirements.txt

```text
pandas
numpy
matplotlib
scikit-learn
```

---

# dataset_info.txt

```text
Dataset Used:
Cybersecurity Intrusion Detection Dataset

Source:
Kaggle

Classes:
- Normal Traffic
- DDoS
- Malware
- Phishing
- Brute Force

Features:
- Packet Count
- Traffic Volume
- Duration
- Protocol Type
- Login Attempts
```
