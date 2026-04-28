# ================== IMPORT ==================
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ================== LOAD SAVED ==================
model = pickle.load(open("svm_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
X_test = pickle.load(open("X_test.pkl", "rb"))
y_test = pickle.load(open("y_test.pkl", "rb"))

# ================== SCALING ==================
X_test = scaler.transform(X_test)

# ================== TESTING ==================
y_test_pred = model.predict(X_test)

print("===== TESTING RESULTS =====")
print("Testing Accuracy:", accuracy_score(y_test, y_test_pred))

print("Confusion Matrix (Test):")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))