import json
import os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = r"C:\Users\adity\.gemini\antigravity\scratch\fp-data-mining"
SUMMARY_PATH = os.path.join(BASE_DIR, "artifacts", "metrics_summary.json")
REPORT_DOCX = os.path.join(BASE_DIR, "FP-DM-D082-02-REPORT.docx")
LINK_DOCX = os.path.join(BASE_DIR, "FP-DM-D082-02-LINKSTREAMLIT.docx")

with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
    summary = json.load(f)


def set_cell_shading(cell, fill_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:right w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run1 = p.add_run("FP Data Mining | Kelas D082 - Kelompok 02 | Halaman ")
    run1.font.name = "Calibri"
    run1.font.size = Pt(8.5)
    run1.font.color.rgb = RGBColor(100, 116, 139)

    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


def configure_doc():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(30, 41, 59)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(6)
    return doc


def add_bab(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(14)
    r.font.color.rgb = RGBColor(3, 105, 161)
    return p


def add_subbab(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(15, 23, 42)
    return p


def add_body(doc, text, justify=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    return p


def add_bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(4)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    return p


def add_styled_table(doc, headers, rows, col_widths_cm=None, header_hex="0369A1", left_cols=(0,)):
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    # Header
    hdr_cells = table.rows[0].cells
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for j, h in enumerate(headers):
        cell = hdr_cells[j]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        set_cell_shading(cell, header_hex)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols and len(headers) == 2 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(255, 255, 255)

    # Rows
    for i, row_data in enumerate(rows):
        row_cells = table.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_data):
            cell = row_cells[j]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            set_cell_shading(cell, bg)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.2)
            r.font.color.rgb = RGBColor(30, 41, 59)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.0)
    r.font.color.rgb = RGBColor(71, 85, 105)


def add_figure(doc, filename, caption, width_inches=6.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(os.path.join(BASE_DIR, "artifacts", filename), width=Inches(width_inches))
    add_caption(doc, caption)


def generate_report_docx():
    doc = configure_doc()
    add_page_number_footer(doc.sections[0])

    # --- COVER PAGE ---
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(36)
    p_top.paragraph_format.space_after = Pt(10)
    r_top = p_top.add_run("LAPORAN FINAL PROJECT DATA MINING")
    r_top.bold = True
    r_top.font.size = Pt(13)
    r_top.font.color.rgb = RGBColor(51, 65, 85)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(14)
    r_title = p_title.add_run(
        "SISTEM PERINGATAN DINI KUALITAS UDARA (ISPU) PROVINSI DKI JAKARTA "
        "BERBASIS KLASIFIKASI DERET WAKTU DAN KERANGKA KERJA CRISP-DM"
    )
    r_title.bold = True
    r_title.font.size = Pt(18)
    r_title.font.color.rgb = RGBColor(15, 23, 42)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(24)
    r_sub = p_sub.add_run(
        "Studi Kasus Dataset Riil Indonesia: Indeks Standar Pencemar Udara (ISPU) 2024–2025\n"
        "Satu Data Jakarta — Dinas Lingkungan Hidup Provinsi DKI Jakarta"
    )
    r_sub.font.size = Pt(11.5)
    r_sub.font.color.rgb = RGBColor(71, 85, 105)

    cover_rows = [
        ["Kelas / Nomor Kelompok", "Kelas D082 — Kelompok 02"],
        [
            "Anggota Kelompok",
            "1. Chelvin Bintang Samudera Haryanto / 23082010194\n"
            "2. Aditya Herumurti / 23082010031\n"
            "3. Raka Hanasta Syahrafi / 23082010199\n"
            "4. Dirga Firmansyah / 23082010207"
        ],
        ["Task Data Mining", "Klasifikasi Biner Peringatan Dini (Next-Day Classification, t+1)"],
        [
            "Sumber Dataset Resmi",
            "Portal Satu Data Jakarta (satudata.jakarta.go.id)\n"
            "Dinas Lingkungan Hidup Provinsi DKI Jakarta (Periode 202401–202511)\n"
            "API: https://ws.jakarta.go.id/gateway/DataPortalSatuDataJakarta/1.0/satudata"
            "?kategori=dataset&tipe=detail&url=data-indeks-standar-pencemar-udara-ispu-di-provinsi-dki-jakarta"
        ],
        ["File Dataset Mentah", "FP-DM-D082-02-DATASET.csv (3.501 baris × 13 kolom)"]
    ]
    add_styled_table(
        doc,
        ["Identitas Proyek", "Keterangan"],
        cover_rows,
        col_widths_cm=[5.2, 11.4],
        header_hex="0F172A",
        left_cols=(0, 1)
    )
    doc.add_page_break()

    # --- BAB I ---
    add_bab(doc, "BAB I – PENDAHULUAN")
    add_subbab(doc, "1.1 Latar Belakang")
    add_body(
        doc,
        "Pencemaran udara ambien di wilayah metropolitan DKI Jakarta merupakan persoalan kesehatan publik yang berdampak "
        "langsung terhadap risiko penyakit pernapasan, produktivitas masyarakat, serta kelompok rentan (anak-anak, lansia, "
        "dan penderita asma). Pemerintah Provinsi DKI Jakarta melalui Dinas Lingkungan Hidup (DLH) memantau Indeks Standar "
        "Pencemar Udara (ISPU) secara harian melalui lima Stasiun Pemantau Kualitas Udara (SPKU) sesuai Permen LHK RI "
        "No. P.14/MENLHK/SETJEN/KUM.1/7/2020. Namun, pelaporan status ISPU umumnya bersifat reaktif (menginformasikan "
        "kondisi hari ini setelah polusi terjadi), sehingga masyarakat dan pemangku kebijakan membutuhkan sistem peringatan "
        "dini untuk mengantisipasi lonjakan polusi pada esok hari (t+1)."
    )
    add_body(
        doc,
        "Apabila klasifikasi dilakukan secara naif pada hari yang sama (same-day) dari parameter polutan atau kolom 'max', "
        "tugas tersebut menjadi tautologis karena kategori ISPU ditentukan secara deterministik oleh aturan ambang batas nilai "
        "maksimum polutan. Oleh karena itu, proyek ini merumuskan masalah klasifikasi biner prediktif hari berikutnya "
        "(Next-Day Early Warning) untuk mendeteksi potensi status TIDAK SEHAT+ pada hari t+1 berdasarkan dinamika enam "
        "parameter polutan hingga hari t, tren jangka pendek, dan faktor musiman."
    )

    add_subbab(doc, "1.2 Rumusan Masalah")
    add_bullet(doc, "Bagaimana membersihkan dan mempersiapkan dataset mentah ISPU DKI Jakarta (2024–2025) yang mengandung inkonsistensi nama stasiun, missing values sensor, tanggal tidak valid, serta anomali pelabelan agar terbebas dari temporal dan target leakage?")
    add_bullet(doc, "Bagaimana perbandingan performa algoritma klasifikasi (Logistic Regression, Random Forest, HistGradientBoosting) serta pendekatan penanganan class imbalance (class_weight='balanced' vs SMOTE) dalam memprediksi hari TIDAK SEHAT+ pada t+1?")
    add_bullet(doc, "Parameter polutan dan fitur temporal apa yang paling menentukan risiko polusi esok hari, serta seberapa efektif pemeringkatan risiko model dalam menangkap kejadian hari tidak sehat?")

    add_subbab(doc, "1.3 Tujuan")
    add_bullet(doc, "Melakukan audit kualitas data mentah resmi Satu Data Jakarta dan merancang alur Data Preparation berbasis deret waktu yang bebas dari data leakage.")
    add_bullet(doc, "Membandingkan performa model klasifikasi menggunakan 5-Fold StratifiedGroupKFold (berbasis bulan) dan mengujinya pada data masa depan (Out-of-Time Test Set: Juli–November 2025).")
    add_bullet(doc, "Mengidentifikasi faktor pemicu dominan dan menyajikan visualisasi EDA, evaluasi model, serta simulator peringatan dini interaktif pada aplikasi Streamlit.")

    add_subbab(doc, "1.4 Batasan Masalah")
    add_body(
        doc,
        "Penelitian menggunakan dataset riil ISPU DKI Jakarta periode Januari 2024 hingga November 2025 (3.501 baris, 13 kolom). "
        "Kelas langka 'SANGAT TIDAK SEHAT' (1 baris) digabungkan dengan 'TIDAK SEHAT' (341 baris) menjadi kelas peringatan dini "
        "'TIDAK SEHAT+'. Prediksi hanya memakai informasi kausal hingga hari t (tanpa fitur hari t+1 seperti 'max' dan "
        "'parameter_pencemar_kritis' t+1). Evaluasi berfokus pada ROC-AUC, PR-AUC, F1-Score, Recall, Precision, dan Decile Lift."
    )

    # --- BAB II ---
    add_bab(doc, "BAB II – METODOLOGI")
    add_subbab(doc, "2.1 Alur Metodologi CRISP-DM")
    add_body(
        doc,
        "Penelitian mengikuti enam tahapan CRISP-DM (Cross-Industry Standard Process for Data Mining): (1) Business Understanding, "
        "merumuskan sistem peringatan dini polusi udara Jakarta; (2) Data Understanding, mengaudit 3.501 observasi mentah, missing "
        "values, anomali kalender, dan ketidakkonsistenan label stasiun; (3) Data Preparation, menormalisasi teks stasiun, "
        "merekayasa fitur lag/rolling kausal, dan memisahkan data secara kronologis (Out-of-Time Split); (4) Modeling, "
        "membandingkan empat konfigurasi algoritma dengan validasi silang StratifiedGroupKFold per bulan serta RandomizedSearchCV; "
        "(5) Evaluation, menguji ketahanan model pada periode Juli–November 2025 beserta analisis fitur dan Lift; dan "
        "(6) Deployment, menyusun dashboard interaktif menggunakan Streamlit."
    )

    add_subbab(doc, "2.2 Sumber Dataset Riil dan Struktur Atribut")
    add_body(
        doc,
        "Dataset diambil langsung dari portal resmi Satu Data Jakarta (https://satudata.jakarta.go.id/open-data/detail/"
        "data-indeks-standar-pencemar-udara-ispu-di-provinsi-dki-jakarta) dan endpoint API resmi ws.jakarta.go.id yang diproduksi "
        "oleh Dinas Lingkungan Hidup Provinsi DKI Jakarta (periode 202401–202511). Atribut mentah terdiri atas identitas waktu "
        "(periode_data, bulan, tanggal), stasiun SPKU, enam indeks polutan (pm_sepuluh, pm_duakomalima, sulfur_dioksida, "
        "karbon_monoksida, ozon, nitrogen_dioksida), nilai maksimum harian (max), parameter_pencemar_kritis, serta target "
        "kategori (BAIK, SEDANG, TIDAK SEHAT, SANGAT TIDAK SEHAT, TIDAK ADA DATA)."
    )

    add_subbab(doc, "2.3 Rancangan Data Preparation dan Pencegahan Data Leakage")
    add_bullet(doc, "Menyeragamkan 13 variasi penulisan teks kotor (spasi ganda, typo 'BUNDERAN HI', variasi 'JAKARTA BARAT') menjadi 5 kode SPKU standar (DKI1_BundaranHI s.d. DKI5_KebonJeruk).", bold_prefix="Normalisasi Nama Stasiun: ")
    add_bullet(doc, "Menghapus 1 baris tanggal kalender tidak valid (2025-09-31) dan 20 baris 'TIDAK ADA DATA', menyisakan 3.480 observasi harian valid.", bold_prefix="Pembersihan Tanggal & Target Invalid: ")
    add_bullet(doc, "Untuk setiap polutan di tiap stasiun, dihitung lag-1 (t-1), selisih harian (diff1), moving average 3 hari (roll3) dan 7 hari (roll7), status hari ini (is_unhealthy_today), hari dalam minggu, serta fitur siklikal bulan (sin/cos). Pasangan prediksi hanya dibentuk jika hari t dan t+1 berurutan (day_diff=1), menghasilkan 3.456 sampel (9,75% positif).", bold_prefix="Fitur Deret Waktu Kausal (Past-Only): ")
    add_bullet(doc, "Data dipisah secara kronologis menjadi Train Set (Januari 2024–Juni 2025, N=2.706) dan Test Set (Juli–November 2025, N=750) untuk mencegah temporal leakage. Imputasi median, StandardScaler, OneHotEncoder, SMOTE, dan optimasi threshold OOF seluruhnya terisolasi di dalam Pipeline dan hanya di-fit pada Train Set.", bold_prefix="Out-of-Time Temporal Split: ")

    add_subbab(doc, "2.4 Pemilihan Algoritma, Validasi, dan Metrik Evaluasi")
    add_body(
        doc,
        "Empat konfigurasi model diuji: (1) Logistic Regression (class_weight='balanced') sebagai baseline linear; (2) Logistic "
        "Regression + SMOTE untuk mengevaluasi efektivitas oversampling sintetis; (3) Random Forest (class_weight='balanced') "
        "sebagai ensemble bagging yang tahan outlier sensor dan multikolinearitas PM10–PM2.5; serta (4) HistGradientBoosting "
        "(class_weight='balanced') sebagai pembanding metode boosting. Validasi silang memakai 5-Fold StratifiedGroupKFold yang "
        "mengelompokkan data berdasarkan bulan (periode_data) sehingga tidak terjadi kebocoran antar-stasiun di bulan yang sama. "
        "Metrik utama adalah ROC-AUC, PR-AUC, F1-Score, Recall, dan Precision karena proporsi kelas positif hanya ~9,75%."
    )

    # --- BAB III ---
    doc.add_page_break()
    add_bab(doc, "BAB III – HASIL")
    add_subbab(doc, "3.1 Hasil Data Understanding dan Audit Kualitas Data")
    add_body(
        doc,
        f"Dataset mentah berisi {summary['dataset']['raw_rows']:,} baris × {summary['dataset']['raw_cols']} kolom dengan "
        f"{summary['dataset']['duplicates_removed']} duplikat, {summary['dataset']['station_variants_raw']} variasi penulisan "
        f"stasiun, {summary['dataset']['invalid_dates']} tanggal kalender invalid (2025-09-31), "
        f"{summary['dataset']['tidak_ada_data_rows']} baris 'TIDAK ADA DATA', serta anomali pelabelan "
        f"({summary['dataset']['anom_baik_rows']} baris label BAIK ber-max > 50 pada 202412 di DKI1 dan "
        f"{summary['dataset']['anom_sedang_rows']} baris SEDANG ber-max > 100). Tabel 3.1 dan 3.2 merangkum audit missing value dan profil SPKU."
    )

    miss_rows = [
        [r["Kolom"], r["Tipe_Data"], str(r["Missing_NaN"]), f"{r['Persentase_Missing (%)']:.2f}%"]
        for r in summary["dataset"]["missing_table"] if r["Missing_NaN"] > 0
    ]
    add_styled_table(
        doc,
        ["Kolom", "Tipe Data", "Jumlah NaN", "Persentase (%)"],
        miss_rows,
        col_widths_cm=[5.6, 3.0, 4.0, 4.0]
    )
    add_caption(doc, "Tabel 3.1 Ringkasan Kolom dengan Missing Values pada Dataset Mentah")

    st_rows = [
        [
            r["stasiun_clean"], str(r["Observasi"]), str(r["Hari_Tidak_Sehat"]),
            f"{r['Persentase_Tidak_Sehat']:.2f}%", f"{r['Rata2_PM25']:.2f}", f"{r['Rata2_PM10']:.2f}"
        ]
        for r in summary["dataset"]["station_summary"]
    ]
    add_styled_table(
        doc,
        ["Stasiun SPKU", "Observasi", "Hari Tidak Sehat+", "Persentase (%)", "Rata-rata PM2.5", "Rata-rata PM10"],
        st_rows,
        col_widths_cm=[4.4, 2.2, 2.8, 2.4, 2.4, 2.4]
    )
    add_caption(doc, "Tabel 3.2 Profil Kualitas Udara per Stasiun SPKU DKI Jakarta (2024–2025)")

    add_figure(
        doc,
        "fig1_eda_ispu_overview.png",
        "Gambar 3.1 Exploratory Data Analysis: Distribusi Kategori, Tingkat Tidak Sehat per SPKU, Tren Bulanan, dan Pencemar Kritis",
        width_inches=6.3
    )
    add_figure(
        doc,
        "fig2_eda_pollutants_corr.png",
        "Gambar 3.2 Matriks Korelasi 6 Polutan dan Sebaran Indeks PM2.5 per Stasiun SPKU",
        width_inches=6.3
    )

    add_subbab(doc, "3.2 Hasil Data Preparation")
    add_body(
        doc,
        f"Setelah pembersihan observasi tidak valid (tersisa {summary['dataset']['valid_daily_rows']:,} observasi) dan pembentukan "
        f"pasangan harian berurutan (t → t+1), diperoleh {summary['dataset']['sequential_rows']:,} sampel dengan 35 fitur "
        f"(34 fitur numerik kausal + 1 fitur kategorikal stasiun). Out-of-Time Split menghasilkan Train Set sebanyak "
        f"{summary['dataset']['train_rows']:,} baris ({summary['dataset']['train_pos']} positif; 9,57%) dan Test Set sebanyak "
        f"{summary['dataset']['test_rows']:,} baris ({summary['dataset']['test_pos']} positif; 10,40%)."
    )

    add_subbab(doc, "3.3 Hasil Modeling dan Validasi Silang (StratifiedGroupKFold)")
    cv_rows = [
        [
            r["Model"], f"{r['CV_ROC_AUC']:.4f}", f"{r['CV_PR_AUC']:.4f}",
            f"{r['CV_F1']:.4f}", f"{r['CV_Precision']:.4f}", f"{r['CV_Recall']:.4f}", f"{r['CV_Accuracy']:.4f}"
        ]
        for r in summary["cv_results"]
    ]
    add_styled_table(
        doc,
        ["Model", "ROC-AUC", "PR-AUC", "F1-Score", "Precision", "Recall", "Accuracy"],
        cv_rows,
        col_widths_cm=[5.4, 1.85, 1.85, 1.85, 1.85, 1.85, 1.95]
    )
    add_caption(doc, "Tabel 3.3 Hasil 5-Fold StratifiedGroupKFold Cross-Validation pada Train Set")

    bp = summary["best_params"]
    add_body(
        doc,
        f"RandomizedSearchCV pada Random Forest menghasilkan parameter terbaik: n_estimators={bp['clf__n_estimators']}, "
        f"max_depth={bp['clf__max_depth']}, min_samples_leaf={bp['clf__min_samples_leaf']}, "
        f"max_features='{bp['clf__max_features']}' dengan CV ROC-AUC = {summary['best_cv_roc_auc']:.4f}. "
        f"Optimasi threshold pada probabilitas OOF Train Set menghasilkan threshold optimal = {summary['optimal_threshold']:.4f}."
    )

    add_subbab(doc, "3.4 Hasil Evaluasi Out-of-Time Test Set, Feature Importance, dan Lift")
    test_rows = [
        [
            r["Model"], f"{r['Threshold']:.2f}", f"{r['ROC_AUC']:.4f}", f"{r['PR_AUC']:.4f}",
            f"{r['F1_Score']:.4f}", f"{r['Precision']:.4f}", f"{r['Recall']:.4f}", f"{r['Accuracy']:.4f}"
        ]
        for r in summary["test_results"]
    ]
    add_styled_table(
        doc,
        ["Model (Out-of-Time Test N=750)", "Thresh", "ROC-AUC", "PR-AUC", "F1", "Prec", "Rec", "Acc"],
        test_rows,
        col_widths_cm=[5.6, 1.35, 1.65, 1.65, 1.55, 1.6, 1.6, 1.6]
    )
    add_caption(doc, "Tabel 3.4 Hasil Evaluasi Final pada Out-of-Time Test Set (Jul–Nov 2025)")

    add_figure(
        doc,
        "fig3_model_comparison_roc_pr.png",
        "Gambar 3.3 Kurva ROC dan Precision-Recall pada Out-of-Time Test Set",
        width_inches=6.3
    )
    add_figure(
        doc,
        "fig4_confusion_matrix_threshold.png",
        "Gambar 3.4 Perbandingan Confusion Matrix (t=0,50 vs Optimal t=0,46) dan Kurva Optimasi Threshold OOF",
        width_inches=6.3
    )
    add_figure(
        doc,
        "fig5_feature_importance.png",
        "Gambar 3.5 Top 15 Permutation Feature Importance (Out-of-Time Test Set)",
        width_inches=5.8
    )
    add_figure(
        doc,
        "fig6_business_lift_gain.png",
        "Gambar 3.6 Cumulative Gains dan Decile Lift Chart Sistem Peringatan Dini",
        width_inches=6.3
    )

    lift_rows = [
        [
            r["decile"], str(r["Total_Hari_Stasiun"]), str(r["Hari_Tidak_Sehat"]),
            f"{r['Proporsi_Tidak_Sehat (%)']:.2f}%", f"{r['Cum_Gain (%)']:.2f}%", f"{r['Lift']:.2f}x"
        ]
        for r in summary["decile_lift"][:5]
    ]
    add_styled_table(
        doc,
        ["Desil", "Hari-Stasiun", "Aktual Tidak Sehat+", "Proporsi (%)", "Cumulative Gain (%)", "Lift Factor"],
        lift_rows,
        col_widths_cm=[2.0, 2.7, 3.0, 2.8, 3.3, 2.8],
        left_cols=()
    )
    add_caption(doc, "Tabel 3.5 Ringkasan 5 Desil Risiko Teratas (D1–D5) pada Out-of-Time Test Set")

    # --- BAB IV ---
    doc.add_page_break()
    add_bab(doc, "BAB IV – PEMBAHASAN")
    add_subbab(doc, "4.1 Dominasi Akumulasi PM2.5 dan Siklus Musiman Jakarta")
    add_body(
        doc,
        "Hasil Permutation Feature Importance (Gambar 3.5) menyingkap mekanisme fisis di balik memburuknya udara Jakarta pada "
        "hari berikutnya: empat dari lima prediktor teratas merupakan dinamika partikulat halus PM2.5 (pm_duakomalima hari ini, "
        "rata-rata bergerak 3 hari pm_duakomalima_roll3, rata-rata 7 hari pm_duakomalima_roll7, dan pm_duakomalima_lag1) serta "
        "komponen musiman bulan_cos. Hal ini selaras dengan temuan EDA bahwa PM2.5 menjadi pencemar kritis di 84,9% observasi "
        "harian, serta korelasi kuatnya terhadap PM10 (r = 0,70). Secara meteorologis, akumulasi PM2.5 selama 3–7 hari "
        "berturut-turut pada periode kemarau (Mei–Agustus, ditunjukkan lonjakan pada Gambar 3.1 dan tingginya tingkat "
        "ketidaksehatan di DKI5 Kebon Jeruk 16,33% serta DKI4 Lubang Buaya 11,59%) menciptakan efek persistensi polusi yang "
        "sulit terdispersi dalam semalam, sehingga menjadi sinyal dini paling akurat bagi kejadian TIDAK SEHAT+ keesokan harinya."
    )

    add_subbab(doc, "4.2 Mengapa Bagging (Random Forest) Mengungguli Boosting dan SMOTE?")
    add_body(
        doc,
        "Pengujian Out-of-Time (Tabel 3.4) memperlihatkan bahwa Random Forest (Tuned) meraih performa generalisasi terbaik "
        "(ROC-AUC 0,8284; PR-AUC 0,4036), mengungguli Logistic Regression (0,8007), LR + SMOTE (0,7965), dan HistGradientBoosting "
        "(0,7831). Pada dataset deret waktu lingkungan berukuran menengah (2.706 sampel latih) yang mengandung noise sensor "
        "harian, struktur bagging Random Forest dengan kedalaman terbatas dan min_samples_leaf=16 jauh lebih tahan terhadap "
        "varians ekstrem dibanding boosting yang cenderung menyesuaikan pola musiman spesifik periode latih. Selain itu, SMOTE "
        "justru menurunkan ROC-AUC dan F1 dibanding pembobotan kelas langsung (class_weight='balanced') karena interpolasi linier "
        "antar-sampel lintas bulan atau stasiun dapat menciptakan profil polutan sintetis yang tidak realistis. Penerapan "
        "threshold OOF optimal (t=0,4615) secara tepat menggeser prioritas sistem ke arah deteksi dini: Recall meningkat dari "
        "57,69% menjadi 64,10% (menyelamatkan 5 kejadian tidak sehat tambahan yang sebelumnya lolos sebagai False Negative)."
    )

    add_subbab(doc, "4.3 Implikasi Operasional Kebijakan Publik dan Kualitas Data DLH")
    add_body(
        doc,
        "Dari sudut pandang tata kelola lingkungan Pemprov DKI Jakarta, analisis Decile Lift (Tabel 3.5) membuktikan bahwa fokus "
        "kewaspadaan pada 20% hari-stasiun berisiko tertinggi (Desil D1–D2) sudah mampu mendeteksi 58,97% total kejadian TIDAK "
        "SEHAT+, dan perluasan ke 30% teratas (D1–D3) menangkap 74,36% seluruh episode udara tidak sehat (dengan Lift D1 mencapai "
        "3,59x dibanding pemantauan acak). Informasi ini dapat dimanfaatkan DLH DKI Jakarta untuk menerbitkan imbauan dini "
        "pembatasan aktivitas luar ruang sekolah, rekomendasi penggunaan masker, serta penyiapan rekayasa lalu lintas atau "
        "penyiraman jalan khusus di koridor berisiko tinggi seperti Jakarta Barat (DKI5) dan Jakarta Timur (DKI4). Sementara itu, "
        "temuan 13 variasi nama stasiun, tanggal invalid 2025-09-31, dan 19 anomali label BAIK di DKI1 pada Desember 2024 "
        "menjadi catatan penting bagi pengelola Satu Data Jakarta agar menerapkan validasi skema otomatis sebelum publikasi data terbuka."
    )

    # --- BAB V ---
    add_bab(doc, "BAB V – KESIMPULAN DAN SARAN")
    add_subbab(doc, "5.1 Kesimpulan")
    add_bullet(doc, "Pembersihan dan rekayasa fitur kausal bebas leakage berhasil mengolah 3.501 data mentah ISPU DKI Jakarta (menyeragamkan 13 variasi nama stasiun menjadi 5 SPKU, membuang tanggal invalid 2025-09-31 dan 20 baris 'TIDAK ADA DATA', serta membentuk 3.456 pasangan sekuensial t → t+1) dengan pembagian kronologis Out-of-Time Split (Train Jan 2024–Jun 2025; Test Jul–Nov 2025).")
    add_bullet(doc, "Random Forest dengan class_weight='balanced' hasil tuning meraih performa terbaik pada pengujian Out-of-Time (ROC-AUC 0,8284; PR-AUC 0,4036), mengungguli Logistic Regression (0,8007), LR + SMOTE (0,7965), dan HistGradientBoosting (0,7831). Optimasi threshold berbasis OOF (t=0,4615) meningkatkan F1-Score menjadi 0,4065 dengan Recall deteksi dini sebesar 64,10%.")
    add_bullet(doc, "Pemicu paling menentukan adalah konsentrasi PM2.5 hari ini beserta rata-rata bergerak 3 dan 7 hari terakhir serta faktor musiman (bulan_cos). Pemeringkatan probabilitas model menghasilkan Lift 3,59x pada 10% teratas (D1) dan menangkap 74,36% total hari tidak sehat pada 30% teratas (D1–D3).")

    add_subbab(doc, "5.2 Saran")
    add_bullet(doc, "Gabungkan data ISPU dengan variabel cuaca harian BMKG (kecepatan angin, curah hujan, suhu, dan kelembaban) untuk meningkatkan Precision prediksi di musim peralihan.", bold_prefix="Integrasi Data Meteorologi: ")
    add_bullet(doc, "Terapkan aturan validasi skema (nama stasiun baku, validitas kalender, dan pengecekan otomatis kesesuaian 'max' vs 'kategori' sesuai Permen LHK No. 14/2020) di portal Satu Data Jakarta.", bold_prefix="Tata Kelola Data Terbuka: ")

    add_bab(doc, "DAFTAR PUSTAKA")
    add_bullet(doc, "Dinas Lingkungan Hidup Provinsi DKI Jakarta. Data Indeks Standar Pencemar Udara (ISPU) di Provinsi DKI Jakarta. Portal Satu Data Jakarta: https://satudata.jakarta.go.id/open-data/detail/data-indeks-standar-pencemar-udara-ispu-di-provinsi-dki-jakarta.")
    add_bullet(doc, "Kementerian Lingkungan Hidup dan Kehutanan RI (2020). Peraturan Menteri LHK No. P.14/MENLHK/SETJEN/KUM.1/7/2020 tentang Indeks Standar Pencemar Udara.")
    add_bullet(doc, "Chapman, P., et al. (2000). CRISP-DM 1.0: Step-by-step data mining guide. SPSS Inc.")
    add_bullet(doc, "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.")
    add_bullet(doc, "Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. Journal of Artificial Intelligence Research, 16, 321-357.")

    doc.save(REPORT_DOCX)
    print("Generated:", REPORT_DOCX)


def generate_link_docx():
    doc = configure_doc()
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(18)
    p_title.paragraph_format.space_after = Pt(4)
    r_title = p_title.add_run("TAUTAN APLIKASI VISUALISASI STREAMLIT")
    r_title.bold = True
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = RGBColor(15, 23, 42)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(18)
    r_sub = p_sub.add_run("Final Project Data Mining — Kelas D082 / Kelompok 02 (Sistem Peringatan Dini ISPU DKI Jakarta)")
    r_sub.font.size = Pt(10.5)
    r_sub.font.color.rgb = RGBColor(71, 85, 105)

    rows = [
        ["Kelas / Kelompok", "D082 — Kelompok 02"],
        [
            "Anggota Kelompok",
            "1. Chelvin Bintang Samudera Haryanto / 23082010194\n"
            "2. Aditya Herumurti / 23082010031\n"
            "3. Raka Hanasta Syahrafi / 23082010199\n"
            "4. Dirga Firmansyah / 23082010207"
        ],
        ["Nama Aplikasi", "Dashboard Data Mining: Sistem Peringatan Dini Kualitas Udara (ISPU) DKI Jakarta"],
        ["File Utama Aplikasi", "app.py (tersedia pada repositori proyek)"],
        ["Link Aplikasi Streamlit Cloud", "[ISI URL STREAMLIT CLOUD ANDA SETELAH DEPLOY]\nContoh: https://fp-dm-d082-02-ispu.streamlit.app"],
        ["Alamat Lokal (Local Preview)", "http://localhost:8501 (perintah: streamlit run app.py)"]
    ]
    add_styled_table(doc, ["Komponen", "Keterangan"], rows, col_widths_cm=[5.2, 11.4], left_cols=(0, 1))

    add_subbab(doc, "Fitur Visualisasi yang Tersedia di Aplikasi Streamlit:")
    add_bullet(doc, "Profil dataset riil Satu Data Jakarta (3.501 baris), audit missing values, 13 variasi nama stasiun, tanggal invalid 2025-09-31, dan anomali pelabelan.", bold_prefix="1. Tab Data Understanding & Audit: ")
    add_bullet(doc, "Filter interaktif Stasiun SPKU dan Tahun, grafik proporsi hari tidak sehat, tren bulanan PM2.5, serta korelasi antar-polutan.", bold_prefix="2. Tab Exploratory Data Analysis (EDA): ")
    add_bullet(doc, "Tabel hasil 5-Fold StratifiedGroupKFold dan Out-of-Time Test Set (ROC-AUC, PR-AUC, F1, Precision, Recall), kurva ROC/PR, serta Confusion Matrix.", bold_prefix="3. Tab Evaluasi & Komparasi Model: ")
    add_bullet(doc, "Top 15 Permutation Feature Importance serta Cumulative Gains & Decile Lift Chart.", bold_prefix="4. Tab Interpretasi & Dampak Dini: ")
    add_bullet(doc, "Formulir interaktif input polutan hari ini & kemarin untuk memprediksi risiko udara TIDAK SEHAT+ esok hari (t+1).", bold_prefix="5. Tab Simulator Peringatan Dini: ")

    add_subbab(doc, "Panduan Singkat Deploy Gratis ke Streamlit Community Cloud:")
    add_bullet(doc, "Unggah seluruh file proyek (app.py, requirements.txt, FP-DM-D082-02-DATASET.csv, dan folder artifacts/) ke repositori GitHub.")
    add_bullet(doc, "Masuk ke https://share.streamlit.io menggunakan akun GitHub, klik 'New app', lalu pilih repositori dan file utama 'app.py'.")
    add_bullet(doc, "Salin URL publik yang muncul ke kolom 'Link Aplikasi Streamlit Cloud' di dokumen ini, lalu ekspor ke format PDF (FP-DM-D082-02-LINKSTREAMLIT.pdf).")

    doc.save(LINK_DOCX)
    print("Generated:", LINK_DOCX)


if __name__ == "__main__":
    generate_report_docx()
    generate_link_docx()
