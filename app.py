"""EduPredict - Prediksi Status Ketuntasan Belajar Siswa (Streamlit).

Tugas Pertemuan 12: Deployment, UI/UX Streamlit, dan Optimasi Performa.
"""
import json
import re
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------------
ASSETS_DIR = Path(__file__).parent / "assets"

st.set_page_config(
    page_title="EduPredict - Prediksi Ketuntasan Belajar",
    page_icon=str(ASSETS_DIR / "favicon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "model_ketuntasan.joblib"
METRIK_PATH = BASE_DIR / "model" / "metrik.json"
DATA_PATH = BASE_DIR / "data" / "data_siswa.csv"

FITUR = ["kehadiran", "nilai_tugas", "nilai_uts", "jam_belajar", "partisipasi"]
LABEL_FITUR = {
    "kehadiran": "Kehadiran (%)",
    "nilai_tugas": "Rata-rata Nilai Tugas",
    "nilai_uts": "Nilai UTS",
    "jam_belajar": "Jam Belajar Mandiri / Minggu",
    "partisipasi": "Partisipasi di Kelas (1-5)",
}
BATAS = {  # (min, max) untuk validasi input
    "kehadiran": (0, 100),
    "nilai_tugas": (0, 100),
    "nilai_uts": (0, 100),
    "jam_belajar": (0, 40),
    "partisipasi": (1, 5),
}


# ----------------------------------------------------------------------------
# Tema & gaya kustom (font Inter, kartu, gradien)
# ----------------------------------------------------------------------------
st.logo(str(ASSETS_DIR / "logo.svg"), icon_image=str(ASSETS_DIR / "favicon.png"), size="large")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp button, .stApp input, .stApp textarea, .stApp [data-baseweb="tab"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp [data-testid="stIconMaterial"], .stApp .material-icons, .stApp span[class*="material"] {
  font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important; }
.stApp h5 { font-size: 1.12rem; font-weight: 700; color: #1e1b4b; margin-top: .2rem; }
.block-container { padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1180px; }
#MainMenu, footer { visibility: hidden; }

/* Hero */
.hero {
  background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #a855f7 100%);
  border-radius: 24px; padding: 2.2rem 2.4rem; color: #fff; margin-bottom: 1.4rem;
  box-shadow: 0 18px 40px -18px rgba(79,70,229,.55); position: relative; overflow: hidden;
}
.hero::after { content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px;
  border-radius:50%; background: rgba(255,255,255,.10); }
.hero::before { content:""; position:absolute; right:90px; bottom:-90px; width:200px; height:200px;
  border-radius:50%; background: rgba(255,255,255,.07); }
.hero h1 { color:#fff; font-size: 2.2rem; font-weight: 800; margin: 0 0 .35rem 0; letter-spacing:-.02em; padding:0; }
.hero p { color: rgba(255,255,255,.88); font-size: 1.02rem; margin: 0; max-width: 640px; line-height:1.55; }
.hero .badge { display:inline-block; background: rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.28);
  padding: .22rem .75rem; border-radius: 999px; font-size:.78rem; font-weight:600; margin-bottom:.8rem; letter-spacing:.02em; }

/* Metric jadi kartu */
[data-testid="stMetric"] {
  background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 1rem 1.15rem;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 20px -14px rgba(15,23,42,.18);
}
[data-testid="stMetricLabel"] p { color:#64748b; font-weight:500; font-size:.85rem; }
[data-testid="stMetricValue"] { font-weight:700; color:#1e1b4b; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid #e2e8f0; }
.stTabs [data-baseweb="tab"] { height: 46px; padding: 0 1rem; border-radius: 12px 12px 0 0; font-weight:600; }
.stTabs [aria-selected="true"] { color:#4f46e5; }

/* Tombol */
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; font-weight: 600; padding: .55rem 1.1rem; transition: all .18s ease;
  border: 1px solid #c7d2fe;
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #4f46e5, #7c3aed); border: none; color:#fff;
  box-shadow: 0 10px 22px -12px rgba(79,70,229,.8);
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }

/* Sidebar */
[data-testid="stSidebar"] { background: #f8fafc; border-right: 1px solid #e2e8f0; }
[data-testid="stSidebar"] .stButton > button { width: 100%; }

/* Alert */
[data-testid="stAlert"] { border-radius: 14px; }

/* Kartu konten */
.card { background:#fff; border:1px solid #e2e8f0; border-radius:18px; padding:1.2rem 1.35rem;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 10px 24px -16px rgba(15,23,42,.2); height:100%; }
.card h4 { margin:.1rem 0 .5rem 0; font-size:1.02rem; color:#1e1b4b; }
.card p, .card li { color:#475569; font-size:.93rem; line-height:1.6; }
.step { display:flex; gap:.8rem; align-items:flex-start; margin:.65rem 0; }
.step .no { flex:0 0 30px; height:30px; border-radius:10px; background:#eef2ff; color:#4f46e5;
  font-weight:700; display:flex; align-items:center; justify-content:center; font-size:.9rem; }
.step .tx { color:#334155; font-size:.95rem; line-height:1.55; padding-top:.2rem; }
.chip { display:inline-block; background:#eef2ff; color:#4338ca; border-radius:999px;
  padding:.18rem .7rem; font-size:.78rem; font-weight:600; margin:.15rem .25rem .15rem 0; }
.section-title { font-size:1.15rem; font-weight:700; color:#1e1b4b; margin:.2rem 0 .6rem 0; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Pemuatan model & data (dengan caching)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model AI...")
def muat_model():
    """Model dimuat SEKALI per proses server, lalu dipakai ulang oleh semua sesi."""
    t0 = time.perf_counter()
    model = joblib.load(MODEL_PATH)
    return model, time.perf_counter() - t0


def muat_model_tanpa_cache():
    """Versi tanpa cache - hanya untuk perbandingan waktu pada tab Performa."""
    t0 = time.perf_counter()
    joblib.load(MODEL_PATH)
    return time.perf_counter() - t0


@st.cache_data(show_spinner="Memuat dataset referensi...")
def muat_dataset():
    """Dataset referensi (rata-rata fitur & ringkasan kelas) di-cache."""
    df = pd.read_csv(DATA_PATH)
    rata2 = df[FITUR].mean()
    return df, rata2


@st.cache_data
def muat_metrik():
    with open(METRIK_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def buat_template_csv() -> bytes:
    contoh = pd.DataFrame(
        {
            "nama": ["Contoh Siswa A", "Contoh Siswa B"],
            "kehadiran": [92, 68],
            "nilai_tugas": [85, 60],
            "nilai_uts": [80, 55],
            "jam_belajar": [10, 3],
            "partisipasi": [4, 2],
        }
    )
    return contoh.to_csv(index=False).encode("utf-8")


# ----------------------------------------------------------------------------
# Fungsi inti
# ----------------------------------------------------------------------------
def prediksi(model, df_fitur: pd.DataFrame):
    """Mengembalikan (label, probabilitas_tuntas)."""
    proba = model.predict_proba(df_fitur[FITUR])[:, 1]
    label = np.where(proba >= 0.5, "Tuntas", "Perlu Remedial")
    return label, proba


def kontribusi_fitur(model, nilai: dict, rata2: pd.Series) -> pd.Series:
    """Penjelasan lokal sederhana (occlusion): seberapa besar probabilitas 'Tuntas'
    berubah jika sebuah fitur diganti dengan rata-rata populasi.
    Positif = fitur tersebut menaikkan peluang tuntas."""
    dasar = pd.DataFrame([nilai])[FITUR]
    p_dasar = model.predict_proba(dasar)[0, 1]
    hasil = {}
    for f in FITUR:
        alt = dasar.copy()
        alt[f] = rata2[f]
        hasil[LABEL_FITUR[f]] = (p_dasar - model.predict_proba(alt)[0, 1]) * 100
    return pd.Series(hasil).sort_values()


def validasi_csv(df: pd.DataFrame):
    """Mengembalikan (df_bersih, daftar_error)."""
    error = []
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    hilang = [c for c in FITUR if c not in df.columns]
    if hilang:
        error.append(f"Kolom wajib tidak ditemukan: {', '.join(hilang)}")
        return None, error
    if df.empty:
        error.append("File CSV tidak berisi baris data.")
        return None, error
    for c in FITUR:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[FITUR].isna().any().any():
        n = int(df[FITUR].isna().any(axis=1).sum())
        error.append(f"{n} baris memiliki nilai kosong/bukan angka pada kolom fitur.")
    for c, (lo, hi) in BATAS.items():
        luar = int(((df[c] < lo) | (df[c] > hi)).sum())
        if luar:
            error.append(f"Kolom '{c}': {luar} baris di luar rentang {lo}-{hi}.")
    if error:
        return None, error
    if "nama" not in df.columns:
        df.insert(0, "nama", [f"Siswa {i + 1}" for i in range(len(df))])
    return df, []


def saran(nilai: dict, rata2: pd.Series) -> list[str]:
    s = []
    if nilai["kehadiran"] < 80:
        s.append("Tingkatkan kehadiran minimal di atas 80% agar tidak tertinggal materi.")
    if nilai["nilai_tugas"] < rata2["nilai_tugas"]:
        s.append("Rata-rata nilai tugas di bawah rata-rata kelas; coba kerjakan ulang tugas yang kurang.")
    if nilai["nilai_uts"] < rata2["nilai_uts"]:
        s.append("Nilai UTS di bawah rata-rata; pertimbangkan sesi pembahasan soal bersama guru.")
    if nilai["jam_belajar"] < 5:
        s.append("Tambah jam belajar mandiri (target awal 5-8 jam per minggu).")
    if nilai["partisipasi"] <= 2:
        s.append("Aktif bertanya/berdiskusi di kelas membantu pemahaman.")
    if not s:
        s.append("Pertahankan pola belajar saat ini. Kamu berada di jalur yang baik!")
    return s


# ----------------------------------------------------------------------------
# Muat resource (dengan penanganan error agar aplikasi tidak crash)
# ----------------------------------------------------------------------------
try:
    model, waktu_muat_awal = muat_model()
    df_ref, rata2_ref = muat_dataset()
    metrik = muat_metrik()
except FileNotFoundError as e:
    st.error(
        f"File yang dibutuhkan tidak ditemukan: `{Path(str(e.filename)).name}`. "
        "Jalankan `python generate_data.py` lalu `python train_model.py`, "
        "atau pastikan folder `model/` dan `data/` ikut di-commit ke repositori.",
        icon=":material/error:",
    )
    st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal memuat model: {e}", icon=":material/error:")
    st.stop()

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []
if "hasil_terakhir" not in st.session_state:
    st.session_state.hasil_terakhir = None

# ----------------------------------------------------------------------------
# Sidebar: input parameter
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("##### :material/person_edit: Input Data Siswa")
    nama = st.text_input("Nama siswa", placeholder="mis. Andi Pratama", icon=":material/badge:")
    kehadiran = st.slider("Kehadiran (%)", 0, 100, 85, help="Persentase kehadiran selama semester berjalan.")
    nilai_tugas = st.number_input("Rata-rata nilai tugas", 0.0, 100.0, 75.0, step=1.0)
    nilai_uts = st.number_input("Nilai UTS", 0.0, 100.0, 70.0, step=1.0)
    jam_belajar = st.slider("Jam belajar mandiri / minggu", 0.0, 40.0, 8.0, step=0.5)
    partisipasi = st.select_slider(
        "Partisipasi di kelas",
        options=[1, 2, 3, 4, 5],
        value=3,
        format_func=lambda x: {1: "1 - Sangat pasif", 2: "2 - Pasif", 3: "3 - Cukup", 4: "4 - Aktif", 5: "5 - Sangat aktif"}[x],
    )
    tombol = st.button("Prediksi Sekarang", type="primary", icon=":material/auto_awesome:")

    st.divider()
    st.caption(
        ":material/info: Prototipe edukasi. Model dilatih pada data simulasi, bukan data siswa sebenarnya."
    )

# ----------------------------------------------------------------------------
# Proses prediksi individu
# ----------------------------------------------------------------------------
if tombol:
    if not nama.strip():
        st.sidebar.warning("Nama siswa belum diisi. Isi nama terlebih dahulu.", icon=":material/warning:")
    else:
        nilai = {
            "kehadiran": kehadiran,
            "nilai_tugas": nilai_tugas,
            "nilai_uts": nilai_uts,
            "jam_belajar": jam_belajar,
            "partisipasi": partisipasi,
        }
        try:
            bar = st.sidebar.progress(0, text="Menyiapkan data...")
            with st.spinner("Model sedang menghitung prediksi..."):
                bar.progress(30, text="Menjalankan inferensi...")
                t0 = time.perf_counter()
                label, proba = prediksi(model, pd.DataFrame([nilai]))
                durasi_ms = (time.perf_counter() - t0) * 1000
                bar.progress(70, text="Menyusun penjelasan...")
                kontrib = kontribusi_fitur(model, nilai, rata2_ref)
                bar.progress(100, text="Selesai")
            bar.empty()
            hasil = {
                "nama": nama.strip(),
                "nilai": nilai,
                "label": str(label[0]),
                "proba_tuntas": float(proba[0]),
                "kontrib": kontrib,
                "durasi_ms": durasi_ms,
            }
            st.session_state.hasil_terakhir = hasil
            st.session_state.riwayat.insert(
                0,
                {
                    "Waktu": datetime.now().strftime("%H:%M:%S"),
                    "Nama": hasil["nama"],
                    "Hasil": hasil["label"],
                    "Peluang Tuntas (%)": round(hasil["proba_tuntas"] * 100, 1),
                    **{LABEL_FITUR[k]: v for k, v in nilai.items()},
                },
            )
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Terjadi kesalahan saat prediksi: {e}", icon=":material/error:")

# ----------------------------------------------------------------------------
# Halaman utama (tabs)
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <span class="badge">AI untuk Pendidikan</span>
  <h1>EduPredict</h1>
  <p>Prediksi status ketuntasan belajar siswa berbasis Machine Learning, lengkap dengan
  tingkat kepercayaan dan penjelasan faktor yang paling berpengaruh.</p>
</div>
""",
    unsafe_allow_html=True,
)

tab_beranda, tab_prediksi, tab_massal, tab_model = st.tabs(
    [
        ":material/home: Beranda",
        ":material/insights: Prediksi Individu",
        ":material/upload_file: Prediksi Massal",
        ":material/psychology: Model & Performa",
    ]
)

# ---- Tab 1: Beranda ---------------------------------------------------------
with tab_beranda:
    kiri, kanan = st.columns([3, 2], gap="large")
    with kiri:
        st.markdown(
            """
<div class="card">
  <h4>Apa itu EduPredict?</h4>
  <p>EduPredict membantu guru dan siswa memperkirakan apakah seorang siswa akan
  <b>Tuntas</b> atau <b>Perlu Remedial</b> berdasarkan lima indikator belajar.</p>
  <div>
    <span class="chip">Kehadiran</span><span class="chip">Nilai Tugas</span>
    <span class="chip">Nilai UTS</span><span class="chip">Jam Belajar</span>
    <span class="chip">Partisipasi</span>
  </div>
  <h4 style="margin-top:1.1rem">Cara menggunakan</h4>
  <div class="step"><div class="no">1</div><div class="tx">Isi <b>nama</b> dan data siswa pada panel <b>sidebar</b> di sebelah kiri.</div></div>
  <div class="step"><div class="no">2</div><div class="tx">Klik <b>Prediksi Sekarang</b>.</div></div>
  <div class="step"><div class="no">3</div><div class="tx">Buka tab <b>Prediksi Individu</b> untuk melihat hasil, tingkat kepercayaan, dan saran.</div></div>
  <div class="step"><div class="no">4</div><div class="tx">Untuk banyak siswa sekaligus, unggah file CSV di tab <b>Prediksi Massal</b>.</div></div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.info(
            "Semua perhitungan berjalan di server aplikasi dan tidak disimpan secara permanen.",
            icon=":material/lock:",
        )
    with kanan:
        st.markdown("##### :material/dataset: Ringkasan Dataset Referensi")
        c1, c2 = st.columns(2)
        c1.metric("Data latih", f"{len(df_ref):,}")
        c2.metric("Akurasi model", f"{metrik['akurasi'] * 100:.1f}%")
        st.bar_chart(df_ref["status"].value_counts(), color="#6366f1")
        st.caption("Distribusi status pada dataset referensi.")

# ---- Tab 2: Prediksi individu -----------------------------------------------
with tab_prediksi:
    h = st.session_state.hasil_terakhir
    if h is None:
        st.info("Belum ada prediksi. Isi data di sidebar lalu klik **Prediksi Sekarang**.", icon=":material/arrow_back:")
    else:
        p = h["proba_tuntas"]
        yakin = max(p, 1 - p)
        nama_aman = re.sub(r"([\\`*_{}\[\]()#+.!<>|~$:-])", r"\\\1", h["nama"])
        st.markdown(f"##### :material/person: Hasil untuk {nama_aman}")
        if h["label"] == "Tuntas":
            st.success(f"Diprediksi **TUNTAS** dengan tingkat kepercayaan {yakin * 100:.1f}%", icon=":material/check_circle:")
        elif yakin < 0.65:
            st.warning(f"Diprediksi **PERLU REMEDIAL** (tipis), kepercayaan {yakin * 100:.1f}%", icon=":material/warning:")
        else:
            st.error(f"Diprediksi **PERLU REMEDIAL** dengan tingkat kepercayaan {yakin * 100:.1f}%", icon=":material/error:")

        k1, k2, k3 = st.columns(3)
        k1.metric("Peluang Tuntas", f"{p * 100:.1f}%")
        k2.metric("Peluang Remedial", f"{(1 - p) * 100:.1f}%")
        k3.metric("Waktu inferensi", f"{h['durasi_ms']:.1f} ms")
        st.progress(p, text=f"Peluang tuntas: {p * 100:.1f}%")

        if yakin < 0.65:
            st.info("Tingkat kepercayaan rendah: kondisi siswa berada dekat batas keputusan model.", icon=":material/info:")

        kol_a, kol_b = st.columns(2, gap="large")
        with kol_a:
            st.markdown("##### :material/bar_chart: Faktor yang memengaruhi hasil")
            st.bar_chart(h["kontrib"], horizontal=True, color="#7c3aed")
            st.caption(
                "Nilai positif = faktor tersebut menaikkan peluang tuntas dibanding siswa rata-rata; "
                "negatif = menurunkan (dalam poin persentase)."
            )
        with kol_b:
            st.markdown("##### :material/lightbulb: Arti hasil & saran")
            if h["label"] == "Tuntas":
                st.write("Pola belajar siswa mirip dengan siswa yang umumnya mencapai ketuntasan.")
            else:
                st.write("Pola belajar siswa mirip dengan siswa yang umumnya membutuhkan remedial.")
            for s in saran(h["nilai"], rata2_ref):
                st.markdown(f"- {s}")

    st.divider()
    st.markdown("##### :material/history: Riwayat prediksi sesi ini")
    if st.session_state.riwayat:
        st.dataframe(pd.DataFrame(st.session_state.riwayat), hide_index=True)
        if st.button("Hapus riwayat", icon=":material/delete:"):
            st.session_state.riwayat = []
            st.session_state.hasil_terakhir = None
            st.rerun()
    else:
        st.caption("Riwayat masih kosong.")

# ---- Tab 3: Prediksi massal --------------------------------------------------
with tab_massal:
    st.markdown("##### :material/table_chart: Prediksi banyak siswa dari file CSV")
    st.write(
        "Kolom wajib: `kehadiran`, `nilai_tugas`, `nilai_uts`, `jam_belajar`, `partisipasi`. "
        "Kolom `nama` bersifat opsional."
    )
    st.download_button(
        "Unduh template CSV", buat_template_csv(), file_name="template_siswa.csv", mime="text/csv", icon=":material/download:"
    )
    berkas = st.file_uploader("Unggah file CSV", type=["csv"])
    if berkas is not None:
        try:
            if berkas.size > 5 * 1024 * 1024:
                st.error("Ukuran file maksimal 5 MB.", icon=":material/error:")
            else:
                mentah = pd.read_csv(berkas)
                bersih, daftar_error = validasi_csv(mentah)
                if daftar_error:
                    for e in daftar_error:
                        st.error(e, icon=":material/error:")
                else:
                    with st.spinner(f"Memproses {len(bersih)} siswa..."):
                        label, proba = prediksi(model, bersih)
                    hasil_df = bersih.copy()
                    hasil_df["prediksi"] = label
                    hasil_df["peluang_tuntas_%"] = (proba * 100).round(1)
                    n_t = int((label == "Tuntas").sum())
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total siswa", len(hasil_df))
                    m2.metric("Diprediksi tuntas", n_t)
                    m3.metric("Perlu remedial", len(hasil_df) - n_t)
                    st.dataframe(hasil_df, hide_index=True)
                    st.download_button(
                        "Unduh hasil prediksi",
                        hasil_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )
        except pd.errors.EmptyDataError:
            st.error("File CSV kosong.", icon=":material/error:")
        except pd.errors.ParserError:
            st.error("Format file tidak valid. Pastikan berkas adalah CSV yang dipisahkan koma.", icon=":material/error:")
        except UnicodeDecodeError:
            st.error("Encoding file tidak didukung. Simpan ulang sebagai CSV UTF-8.", icon=":material/error:")
        except Exception as e:  # noqa: BLE001
            st.error(f"Terjadi kesalahan tak terduga saat memproses file: {e}", icon=":material/error:")

# ---- Tab 4: Tentang model & performa ----------------------------------------
with tab_model:
    st.markdown("##### :material/psychology: Tentang Model")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(
            f"""
- **Algoritma:** Random Forest Classifier (300 pohon)
- **Fitur input:** {len(FITUR)} (kehadiran, nilai tugas, nilai UTS, jam belajar, partisipasi)
- **Target:** Tuntas / Perlu Remedial
- **Data latih / uji:** {metrik['n_train']} / {metrik['n_test']}
- **Akurasi uji:** {metrik['akurasi'] * 100:.1f}%  |  **F1 (Tuntas):** {metrik['f1'] * 100:.1f}%
            """
        )
        st.warning(
            "Keterbatasan: dataset bersifat simulasi. Hasil prediksi hanya alat bantu, "
            "bukan penentu keputusan akhir penilaian siswa.",
            icon=":material/warning:",
        )
    with b:
        st.markdown("**Kepentingan fitur (global)**")
        imp = pd.Series(metrik["importance"]).rename(index=LABEL_FITUR).sort_values()
        st.bar_chart(imp, horizontal=True, color="#6366f1")

    st.divider()
    st.markdown("##### :material/bolt: Performa & Caching")
    st.write(
        f"Model dimuat pertama kali dalam **{waktu_muat_awal * 1000:.1f} ms** "
        "dan disimpan di memori dengan `@st.cache_resource`. "
        "Interaksi berikutnya memakai objek yang sama tanpa membaca file lagi."
    )
    if st.button("Jalankan benchmark perbandingan", icon=":material/speed:"):
        with st.spinner("Mengukur waktu muat model..."):
            ulang = 5
            tanpa = [muat_model_tanpa_cache() for _ in range(ulang)]
            dengan = []
            for _ in range(ulang):
                t0 = time.perf_counter()
                muat_model()
                dengan.append(time.perf_counter() - t0)
        rata_tanpa = np.mean(tanpa) * 1000
        rata_dengan = np.mean(dengan) * 1000
        c1, c2, c3 = st.columns(3)
        c1.metric("Tanpa cache (rata-rata)", f"{rata_tanpa:.2f} ms")
        c2.metric("Dengan cache (rata-rata)", f"{rata_dengan:.4f} ms")
        c3.metric("Percepatan", f"{rata_tanpa / max(rata_dengan, 1e-6):,.0f}x")
        st.caption(f"Rata-rata dari {ulang} kali pengukuran. Hasil bergantung pada spesifikasi server.")
        st.bar_chart(pd.Series({"Tanpa cache": rata_tanpa, "Dengan cache": rata_dengan}), color="#7c3aed")
