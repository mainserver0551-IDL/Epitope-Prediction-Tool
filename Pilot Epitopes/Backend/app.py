from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__, template_folder="../Frontend/templates")

# ================== LOAD SVM ==================
# svm_model = pickle.load(open(r"D:\CP-Official Technical Data\Task Number 03\Pilot Epitopes\Pilot Epitopes\Backend\Trained_Model\svm_model.pkl", "rb"))
# svm_scaler = pickle.load(open(r"D:\CP-Official Technical Data\Task Number 03\Pilot Epitopes\Pilot Epitopes\Backend\Trained_Model\scaler.pkl", "rb"))

# # ================== LOAD RANDOM FOREST ==================
# rf_model = pickle.load(open(r"D:\CP-Official Technical Data\Task Number 03\Pilot Epitopes\Pilot Epitopes\Backend\Trained_model_Rf\rf_model.pkl", "rb"))
# rf_scaler = pickle.load(open(r"D:\CP-Official Technical Data\Task Number 03\Pilot Epitopes\Pilot Epitopes\Backend\Trained_model_Rf\scaler.pkl", "rb"))

# # ================== LOAD XGBOOST ==================
# xgb_bundle = pickle.load(open(r"D:\CP-Official Technical Data\Task Number 03\Pilot Epitopes\Pilot Epitopes\Backend\Trained_model_xgboost\epitope_model.pkl", "rb"))

svm_model = pickle.load(open("Backend/Trained_Model/svm_model.pkl", "rb"))
svm_scaler = pickle.load(open("Backend/Trained_Model/scaler.pkl", "rb"))
xgb_scaler = xgb_bundle["scaler"]
xgb_selector = xgb_bundle["selector"]
xgb_model = xgb_bundle["model"]

# ================== FEATURES ==================
amino_acids = list("ACDEFGHIKLMNPQRSTVWY")

def compute_aac(seq):
    length = len(seq)
    return [seq.count(aa)/length for aa in amino_acids]

def compute_dpc(sequence):
    length = len(sequence)
    dpc = []
    for aa1 in amino_acids:
        for aa2 in amino_acids:
            pair = aa1 + aa2
            count = sum(1 for i in range(len(sequence)-1) if sequence[i:i+2] == pair)
            dpc.append(count / (length - 1) if length > 1 else 0)
    return dpc

def sliding_window(sequence, window_size=10):
    return [sequence[i:i+window_size] for i in range(len(sequence)-window_size+1)]

# ================== ROUTE ==================
@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    svm_vals = []
    xgb_vals = []
    rf_vals = []
    labels = []
    selected_model = "svm"

    if request.method == "POST":
        sequence = request.form["sequence"]
        model_name = request.form["model"]

        selected_model = model_name

        peptides = sliding_window(sequence, 10)
        labels = peptides

        # ================== SVM ==================
        X_svm = np.array([compute_aac(p) for p in peptides])
        X_svm = svm_scaler.transform(X_svm)
        svm_probs = svm_model.predict_proba(X_svm)[:, 1]

        # ================== RANDOM FOREST ==================
        X_rf = np.array([compute_aac(p) for p in peptides])
        X_rf = rf_scaler.transform(X_rf)
        rf_probs = rf_model.predict_proba(X_rf)[:, 1]

        # ================== XGBOOST ==================
        X_xgb = []
        for p in peptides:
            aac = compute_aac(p)
            dpc = compute_dpc(p)
            X_xgb.append(aac + dpc)

        X_xgb = np.array(X_xgb)
        X_xgb = xgb_scaler.transform(X_xgb)
        X_xgb = xgb_selector.transform(X_xgb)
        xgb_probs = xgb_model.predict_proba(X_xgb)[:, 1]

        threshold = 0.5

        # ================== MODEL SELECT ==================
        if model_name == "xgboost":
            probs = xgb_probs
        elif model_name == "rf":
            probs = rf_probs
        else:
            probs = svm_probs

        # ================== RESULTS ==================
        for pep, prob in zip(peptides, probs):
            if prob >= threshold:
                results.append((pep, round(float(prob), 3)))

        svm_vals = [round(float(p), 3) for p in svm_probs]
        xgb_vals = [round(float(p), 3) for p in xgb_probs]
        rf_vals = [round(float(p), 3) for p in rf_probs]

    return render_template(
        "index.html",
        results=results,
        labels=labels,
        svm_vals=svm_vals,
        xgb_vals=xgb_vals,
        rf_vals=rf_vals,
        selected_model=selected_model
    )

# ================== RUN ==================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)