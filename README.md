# Final Project Data Mining (D082 - Kelompok 02)

Project Data Mining menggunakan dataset Indeks Standar Pencemar Udara (ISPU) Provinsi DKI Jakarta (Januari 2024 - November 2025) untuk klasifikasi prediksi hari berikutnya (`TIDAK SEHAT+`).

## Sumber Dataset
- Sumber: Portal Satu Data Jakarta (Dinas Lingkungan Hidup DKI Jakarta)
- Link: https://satudata.jakarta.go.id/open-data/detail/data-indeks-standar-pencemar-udara-ispu-di-provinsi-dki-jakarta
- Jumlah data mentah: 3.501 baris, 13 kolom (5 stasiun SPKU DKI1 - DKI5)

## Isi Folder
- `FP-DM-D082-02-DATASET.csv` : dataset mentah hasil konversi ke CSV.
- `data-indeks-standar-pencemar-udara-(ispu)-di-provinsi-dki-jakarta-komponen-data.xlsx` : file asli yang diunduh dari portal Satu Data Jakarta.
- `FP-DM-D082-02-KODEPROGRAM.ipynb` : notebook Python utama (data understanding, cleaning, EDA, modeling, evaluasi).
- `app.py` : kode aplikasi Streamlit.
- `FP-DM-D082-02-REPORT.docx` : draf laporan (untuk diexport ke PDF).
- `FP-DM-D082-02-LINKSTREAMLIT.docx` : dokumen berisi link Streamlit (untuk diexport ke PDF).
- `artifacts/` : model terlatih (`best_model.joblib`), metrik (`metrics_summary.json`), dan gambar grafik.
- `build_and_execute_notebook.py` & `generate_docx.py` : script bantu untuk generate notebook dan file Word.

## Aplikasi Streamlit
Sudah dideploy di: https://datamining-ispu-d082-02.streamlit.app

Cara menjalankan di lokal:
```bash
pip install -r requirements.txt
streamlit run app.py
```
