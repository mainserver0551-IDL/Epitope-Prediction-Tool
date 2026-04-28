import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# ================== LOAD DATA ==================
folder_path = r"C:\Users\Nouma\Downloads\office work\Pilot Epitopes\backend\Data_set_10AA"
file_path = os.path.join(folder_path, "dataset_10AA.csv")

df = pd.read_csv(file_path)

# ================== AAC FEATURE ==================
amino_acids = list("ACDEFGHIKLMNPQRSTVWY")

def compute_aac(sequence):
    sequence = str(sequence)
    length = len(sequence)
    return [sequence.count(aa)/length for aa in amino_acids]

X = np.array([compute_aac(seq) for seq in df["Sequence"]])
y = df["Label"]

# ================== SPLIT ==================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ================== SCALING ==================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# ================== TRAIN MODEL ==================
model = SVC(kernel='rbf', C=10, gamma=0.01, probability=True)
model.fit(X_train, y_train)
# ================== TRAINING RESULT ==================
y_train_pred = model.predict(X_train)

print("===== TRAINING RESULTS =====")
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))
print("Confusion Matrix (Train):")
print(confusion_matrix(y_train, y_train_pred))

# ================== SAVE OBJECTS ==================
import pickle

pickle.dump(model, open("svm_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(X_test, open("X_test.pkl", "wb"))
pickle.dump(y_test, open("y_test.pkl", "wb"))