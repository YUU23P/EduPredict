"""Membuat dataset simulasi (sintetis) status ketuntasan belajar siswa.

Dataset ini HANYA untuk keperluan prototipe/pembelajaran, bukan data siswa asli.
Jalankan: python generate_data.py
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 1500

kehadiran = np.clip(RNG.normal(85, 10, N), 50, 100).round(1)
nilai_tugas = np.clip(RNG.normal(76, 12, N) + (kehadiran - 85) * 0.2, 30, 100).round(1)
nilai_uts = np.clip(RNG.normal(70, 15, N) + (nilai_tugas - 76) * 0.4, 20, 100).round(1)
jam_belajar = np.clip(RNG.normal(8, 3.5, N), 0, 25).round(1)
partisipasi = np.clip(np.round(RNG.normal(3.4, 1.0, N) + (kehadiran - 85) * 0.03), 1, 5).astype(int)

skor = (
    0.30 * nilai_uts
    + 0.25 * nilai_tugas
    + 0.20 * kehadiran
    + 1.1 * jam_belajar
    + 2.0 * partisipasi
    + RNG.normal(0, 4, N)
)
ambang = np.percentile(skor, 40)  # sekitar 60% siswa tuntas
status = np.where(skor >= ambang, "Tuntas", "Perlu Remedial")

df = pd.DataFrame({
    "kehadiran": kehadiran,
    "nilai_tugas": nilai_tugas,
    "nilai_uts": nilai_uts,
    "jam_belajar": jam_belajar,
    "partisipasi": partisipasi,
    "status": status,
})
df.to_csv("data/data_siswa.csv", index=False)
print(df.shape, df["status"].value_counts().to_dict())
