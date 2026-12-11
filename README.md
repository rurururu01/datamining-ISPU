# Final Project Data Mining — Sistem Peringatan Dini Kualitas Udara (ISPU) DKI Jakarta

Repositori proyek ini berisi implementasi lengkap **Final Project Data Mining** berbasis kerangka kerja **CRISP-DM** dengan task **Klasifikasi Biner (*Next-Day Early Warning*)** menggunakan dataset riil resmi Indonesia.

## 1. Sumber Dataset Riil (Valid & Terverifikasi)
- **Nama Dataset:** Data Indeks Standar Pencemar Udara (ISPU) di Provinsi DKI Jakarta (Januari 2024 – November 2025)
- **Produsen Data:** Dinas Lingkungan Hidup (DLH) Provinsi DKI Jakarta
- **Portal Resmi:** [Satu Data Jakarta](https://satudata.jakarta.go.id/open-data/detail/data-indeks-standar-pencemar-udara-ispu-di-provinsi-dki-jakarta)
- **Regulasi Acuan:** Permen LHK RI No. P.14/MENLHK/SETJEN/KUM.1/7/2020 tentang Indeks Standar Pencemar Udara
- **Ukuran Data Mentah:** 3.501 baris × 13 kolom observasi harian di 5 Stasiun Pemantau Kualitas Udara (SPKU DKI1–DKI5).

## 2. Daftar File Luaran (Kelas D082 — Kelompok 02)
Sesuai ketentuan penamaan `FP-DM-[KELAS]-[NO. KELOMPOK]-[JENIS LUARAN]`:
- `FP-DM-D082-02-DATASET.csv` — Dataset mentah asli ISPU DKI Jakarta (sebelum Data Preparation).
- `FP-DM-D082-02-KODEPROGRAM.ipynb` — Notebook Python lengkap (CRISP-DM: Data Understanding & Audit, Data Preparation bebas data leakage, StratifiedGroupKFold CV, Tuning, Evaluasi Out-of-Time Test, dan Lift Analysis) beserta output eksekusi aktual.
- `FP-DM-D082-02-REPORT.docx` — Laporan Final Project lengkap (BAB I – BAB V + Daftar Pustaka, siap ekspor ke `FP-DM-D082-02-REPORT.pdf`).
- `FP-DM-D082-02-LINKSTREAMLIT.docx` — Dokumen tautan dan panduan akses aplikasi Streamlit (siap ekspor ke `FP-DM-D082-02-LINKSTREAMLIT.pdf`).
- `app.py` — Aplikasi dashboard interaktif Streamlit untuk visualisasi EDA, perbandingan performa model, interpretasi fitur, analisis lift peringatan dini, dan simulator prediksi.
- `artifacts/` — Model terlatih (`best_model.joblib`), ringkasan metrik (`metrics_summary.json`), dan grafik hasil eksekusi (`*.png`).

## 3. Cara Menjalankan Secara Lokal
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
3. (Opsional) Deploy gratis ke **Streamlit Community Cloud** melalui `share.streamlit.io` dengan menghubungkan repositori GitHub dan memilih file utama `app.py`, lalu cantumkan URL publiknya di `FP-DM-D082-02-LINKSTREAMLIT.docx` sebelum diekspor ke PDF.
