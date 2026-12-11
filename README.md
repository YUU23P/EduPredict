# 🎓 EduPredict - Prediksi Status Ketuntasan Belajar Siswa

Prototipe aplikasi web AI berbasis **Streamlit** (Tugas Pertemuan 12: Deployment, UI/UX, dan Optimasi Performa).
Model Random Forest memprediksi apakah siswa **Tuntas** atau **Perlu Remedial** dari 5 indikator:
kehadiran, rata-rata nilai tugas, nilai UTS, jam belajar mandiri, dan partisipasi kelas.

> Dataset bersifat **simulasi** (dibuat dengan `generate_data.py`), bukan data siswa sebenarnya.

## Fitur
- Tampilan elegan: font Inter, header gradien, kartu metrik, ikon Material (`:material/...:`), logo & favicon kustom (`assets/`)
- Layout terstruktur: `st.sidebar`, `st.tabs`, `st.columns`
- Input: slider, number_input, select_slider, text_input, file_uploader (CSV)
- Hasil + tingkat kepercayaan, indikator `st.success/warning/error`, grafik faktor pengaruh, saran
- Error handling: validasi nama, rentang nilai, kolom CSV, format/encoding file, file model hilang
- Optimasi: `@st.cache_resource` (model) dan `@st.cache_data` (dataset, metrik, template CSV), `st.spinner` + `st.progress`
- Benchmark waktu muat model dengan vs tanpa cache (tab *Tentang Model & Performa*)
- `st.session_state` untuk riwayat prediksi per sesi

## Struktur
```
app.py                  # aplikasi utama
generate_data.py        # membuat data/data_siswa.csv
train_model.py          # melatih & menyimpan model/model_ketuntasan.joblib
requirements.txt
data/data_siswa.csv
model/model_ketuntasan.joblib, metrik.json
assets/logo.svg, favicon.png, favicon.ico
.streamlit/config.toml
```

## Menjalankan lokal
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
(Opsional) latih ulang: `python generate_data.py && python train_model.py`

## Deploy ke Streamlit Community Cloud
1. Push seluruh isi folder ini ke repositori GitHub (pastikan folder `model/` dan `data/` ikut).
2. Buka https://share.streamlit.io lalu login dengan GitHub.
3. Klik **Create app** -> pilih repositori, branch `main`, main file path `app.py`.
4. Di *Advanced settings* pilih versi Python yang sama dengan lokal (3.11 atau 3.12 sama-sama didukung), lalu **Deploy**.
5. Salin URL publik (`https://nama-app.streamlit.app`) untuk dikumpulkan di edlink.
