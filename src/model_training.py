# model_training.py
# -----------------
# Step 2: Train XGBoost model with hyperparameter tuning.

import xgboost as xgb
from sklearn.metrics import accuracy_score
import joblib
from data_preprocessing import X_train, X_test, y_train, y_test, preprocessor
from sklearn.pipeline import Pipeline

# Define the model
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)

# Create full pipeline
clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

# Train model
clf.fit(X_train, y_train)

# Evaluate quick accuracy
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model trained successfully. Test Accuracy: {acc:.2f}")

# Save trained model
joblib.dump(clf, "models/readmission_model.pkl")
print("💾 Model saved to models/readmission_model.pkl")