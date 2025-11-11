# evaluation.py
# -------------
# Step 3: Evaluate trained model using Precision, Recall, and Confusion Matrix.

import joblib
from sklearn.metrics import classification_report, confusion_matrix
from data_preprocessing import X_test, y_test

# Load model
model = joblib.load("models/readmission_model.pkl")

# Predictions
y_pred = model.predict(X_test)

# Evaluation metrics
print("📊 Evaluation Report:")
print(classification_report(y_test, y_pred))

print("📈 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
