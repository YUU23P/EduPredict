"""Melatih model klasifikasi ketuntasan belajar dan menyimpannya sebagai .joblib.

Jalankan: python train_model.py
"""
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

FITUR = ["kehadiran", "nilai_tugas", "nilai_uts", "jam_belajar", "partisipasi"]

df = pd.read_csv("data/data_siswa.csv")
X = df[FITUR]
y = (df["status"] == "Tuntas").astype(int)  # 1 = Tuntas, 0 = Perlu Remedial

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1
)
model.fit(X_tr, y_tr)

pred = model.predict(X_te)
metrik = {
    "akurasi": round(accuracy_score(y_te, pred), 4),
    "f1": round(f1_score(y_te, pred), 4),
    "n_train": int(len(X_tr)),
    "n_test": int(len(X_te)),
    "fitur": FITUR,
    "importance": {f: round(float(i), 4) for f, i in zip(FITUR, model.feature_importances_)},
}
print(classification_report(y_te, pred, target_names=["Perlu Remedial", "Tuntas"]))

joblib.dump(model, "model/model_ketuntasan.joblib", compress=3)
with open("model/metrik.json", "w") as f:
    json.dump(metrik, f, indent=2)
print("Model & metrik tersimpan.", metrik["akurasi"])
