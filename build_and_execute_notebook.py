import os
import nbformat as nbf
from nbclient import NotebookClient

BASE_DIR = r"C:\Users\adity\.gemini\antigravity\scratch\fp-data-mining"
NB_PATH = os.path.join(BASE_DIR, "FP-DM-D082-02-KODEPROGRAM.ipynb")

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Final Project Data Mining — Sistem Peringatan Dini Kualitas Udara (ISPU) DKI Jakarta Berbasis CRISP-DM

**Sumber Dataset Riil Resmi:**
- **Portal Open Data:** Satu Data Jakarta ([satudata.jakarta.go.id](https://satudata.jakarta.go.id/open-data/detail/data-indeks-standar-pencemar-udara-ispu-di-provinsi-dki-jakarta))
- **Produsen Data:** Dinas Lingkungan Hidup (DLH) Provinsi DKI Jakarta
- **Cakupan Waktu:** Januari 2024 – November 2025 (`3.501` observasi harian di 5 Stasiun Pemantau Kualitas Udara / SPKU DKI1–DKI5)
- **Acuan Regulasi:** Permen LHK RI No. P.14/MENLHK/SETJEN/KUM.1/7/2020 tentang Indeks Standar Pencemar Udara (ISPU)

**Rumusan Task Data Mining:** **Klasifikasi Biner Peringatan Dini Hari Berikutnya (*Next-Day Early Warning*)** — memprediksi apakah pada hari `t+1` stasiun SPKU akan mengalami status udara **`TIDAK SEHAT+`** (`TIDAK SEHAT` / `SANGAT TIDAK SEHAT`) berdasarkan dinamika polutan hingga hari `t`, tren *moving average*, dan pola musiman bulanan.
""")

code("""
import os
import re
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, classification_report
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

plt.rcParams['figure.dpi'] = 130
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
plt.rcParams['axes.linewidth'] = 0.8
sns.set_theme(style='whitegrid', palette='muted')

os.makedirs('artifacts', exist_ok=True)
RANDOM_STATE = 42
print("Environment ready! Random state =", RANDOM_STATE)
""")

md("""
## 1. Data Understanding & Audit Kualitas Data Mentah
Dataset mentah `FP-DM-D082-02-DATASET.csv` dimuat apa adanya untuk mengaudit:
1. Dimensi, tipe data, duplikat, dan *missing values* (`NaN`) pada 6 parameter polutan (`PM10`, `PM2.5`, `SO2`, `CO`, `O3`, `NO2`).
2. Inkonsistensi penulisan nama stasiun (`13` variasi teks untuk `5` SPKU resmi).
3. Anomali tanggal kalender (misalnya `2025-09-31`) dan kategori placeholder `'TIDAK ADA DATA'`.
4. Anomali pelabelan historis vs ambang batas Permen LHK (`max > 50` berlabel `BAIK` pada Desember 2024) serta keberadaan kelas langka `'SANGAT TIDAK SEHAT'` (`n=1`).
5. **Analisis Risiko Target Leakage:** Mengapa klasifikasi *same-day* dari `max` / seluruh polutan hari yang sama bersifat tautologis, sehingga prediksi **peringatan dini hari berikutnya (`t+1`)** jauh lebih valid secara ilmiah maupun operasional.
""")

code("""
df_raw = pd.read_csv('FP-DM-D082-02-DATASET.csv')
print(f"Dimensi dataset mentah : {df_raw.shape[0]:,} baris x {df_raw.shape[1]} kolom")
print(f"Jumlah baris duplikat  : {df_raw.duplicated().sum()}")
print(f"Rentang periode_data   : {df_raw['periode_data'].min()} s.d. {df_raw['periode_data'].max()}")

pollutants = ['pm_sepuluh', 'pm_duakomalima', 'sulfur_dioksida', 'karbon_monoksida', 'ozon', 'nitrogen_dioksida']
audit_missing = pd.DataFrame({
    'Kolom': df_raw.columns,
    'Tipe_Data': [str(t) for t in df_raw.dtypes],
    'Missing_NaN': df_raw.isna().sum().values,
    'Persentase_Missing (%)': (df_raw.isna().mean().values * 100).round(2)
})
print("\\n=== Audit Missing Values Dataset Mentah ===")
display(audit_missing)

print("\\n=== Distribusi Kategori Target Mentah ===")
display(df_raw['kategori'].value_counts(dropna=False).to_frame('Jumlah'))

print(f"\\n=== Variasi Teks Mentah pada Kolom 'stasiun' ({df_raw['stasiun'].nunique()} variasi) ===")
display(df_raw['stasiun'].value_counts().to_frame('Jumlah'))
""")

code("""
# Audit anomali kalender, placeholder 'TIDAK ADA DATA', dan anomali pelabelan
df_audit = df_raw.copy()
df_audit['tahun'] = df_audit['periode_data'] // 100
df_audit['date_parsed'] = pd.to_datetime(
    dict(year=df_audit['tahun'], month=df_audit['bulan'], day=df_audit['tanggal']),
    errors='coerce'
)
invalid_dates = df_audit[df_audit['date_parsed'].isna()]
print(f"Jumlah tanggal kalender tidak valid: {len(invalid_dates)}")
display(invalid_dates[['periode_data', 'bulan', 'tanggal', 'stasiun', 'kategori']])

anom_baik = df_audit[(df_audit['kategori'] == 'BAIK') & (df_audit['max'] > 50)]
anom_sedang = df_audit[(df_audit['kategori'] == 'SEDANG') & (df_audit['max'] > 100)]
print(f"Anomali label BAIK dengan max > 50   : {len(anom_baik)} baris (seluruhnya pada {anom_baik['periode_data'].unique().tolist()} di {anom_baik['stasiun'].unique().tolist()})")
print(f"Anomali label SEDANG dengan max > 100: {len(anom_sedang)} baris")

print("\\n=== Statistik Deskriptif 6 Polutan & Max (Data Mentah) ===")
display(df_raw[pollutants + ['max']].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].round(2))
""")

code("""
# Normalisasi stasiun sementara untuk visualisasi EDA yang akurat
def norm_stasiun(s):
    s = re.sub(r'\\s+', ' ', str(s).upper().strip())
    if s.startswith('DKI1'): return 'DKI1 Bundaran HI'
    if s.startswith('DKI2'): return 'DKI2 Kelapa Gading'
    if s.startswith('DKI3'): return 'DKI3 Jagakarsa'
    if s.startswith('DKI4'): return 'DKI4 Lubang Buaya'
    if s.startswith('DKI5'): return 'DKI5 Kebon Jeruk'
    return s

df_eda = df_audit[df_audit['date_parsed'].notna()].copy()
df_eda['stasiun_clean'] = df_eda['stasiun'].apply(norm_stasiun)
df_eda = df_eda[~df_eda['kategori'].isin(['TIDAK ADA DATA']) & df_eda['kategori'].notna()].copy()
df_eda['is_unhealthy'] = df_eda['kategori'].isin(['TIDAK SEHAT', 'SANGAT TIDAK SEHAT']).astype(int)

fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
fig.suptitle('Exploratory Data Analysis (EDA): Kualitas Udara (ISPU) DKI Jakarta 2024–2025', fontsize=14, fontweight='bold', y=0.98)

# 1. Distribusi Kategori ISPU Mentah
ax = axes[0, 0]
kat_cnt = df_raw['kategori'].fillna('NaN').value_counts()
pal_kat = ['#0284C7', '#10B981', '#EF4444', '#94A3B8', '#7C3AED', '#CBD5E1'][:len(kat_cnt)]
bars = ax.bar(kat_cnt.index, kat_cnt.values, color=pal_kat)
ax.set_title('Distribusi Kategori ISPU Mentah (Imbalanced)', fontweight='bold')
ax.set_ylabel('Jumlah Observasi Harian')
ax.tick_params(axis='x', rotation=20)
for b, v in zip(bars, kat_cnt.values):
    ax.text(b.get_x() + b.get_width()/2, v + 35, f"{v:,}\\n({v/len(df_raw)*100:.1f}%)", ha='center', fontsize=8.5, fontweight='bold')
ax.set_ylim(0, max(kat_cnt.values)*1.18)

# 2. Proporsi Hari Tidak Sehat per Stasiun SPKU
ax = axes[0, 1]
st_rate = (df_eda.groupby('stasiun_clean')['is_unhealthy'].mean() * 100).sort_values()
colors_st = ['#EF4444' if v > 12 else '#F59E0B' if v > 8 else '#0EA5E9' for v in st_rate.values]
st_rate.plot(kind='barh', ax=ax, color=colors_st)
ax.axvline(df_eda['is_unhealthy'].mean()*100, color='#334155', linestyle='--', linewidth=1.2, label=f"Rata-rata DKI ({df_eda['is_unhealthy'].mean()*100:.2f}%)")
ax.set_title('Persentase Hari TIDAK SEHAT+ per Stasiun SPKU', fontweight='bold')
ax.set_xlabel('Persentase Hari Tidak Sehat (%)')
for i, v in enumerate(st_rate.values):
    ax.text(v + 0.3, i, f"{v:.2f}%", va='center', fontsize=8.5, fontweight='bold')
ax.set_xlim(0, max(st_rate.values)*1.25)
ax.legend(fontsize=8)

# 3. Tren Bulanan Hari Tidak Sehat (Musim Kemarau vs Hujan)
ax = axes[1, 0]
m_trend = df_eda.groupby('periode_data')['is_unhealthy'].mean() * 100
ax.plot(range(len(m_trend)), m_trend.values, marker='o', color='#DC2626', linewidth=2)
ax.fill_between(range(len(m_trend)), m_trend.values, color='#FCA5A5', alpha=0.35)
ax.set_xticks(range(0, len(m_trend), 2))
ax.set_xticklabels([str(x) for x in m_trend.index[::2]], rotation=35, fontsize=8)
ax.set_title('Tren Bulanan Proporsi Hari TIDAK SEHAT+ (202401–202511)', fontweight='bold')
ax.set_ylabel('Hari Tidak Sehat (%)')
ax.grid(True, alpha=0.35)

# 4. Parameter Pencemar Kritis Dominan
ax = axes[1, 1]
crit_cnt = df_eda['parameter_pencemar_kritis'].fillna('NaN').value_counts()
bars = ax.bar(crit_cnt.index, crit_cnt.values, color='#0369A1')
ax.set_title('Distribusi Parameter Pencemar Kritis Dominan', fontweight='bold')
ax.set_ylabel('Jumlah Hari')
for b, v in zip(bars, crit_cnt.values):
    ax.text(b.get_x() + b.get_width()/2, v + 35, f"{v:,}\\n({v/len(df_eda)*100:.1f}%)", ha='center', fontsize=8.5)
ax.set_ylim(0, max(crit_cnt.values)*1.18)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('artifacts/fig1_eda_ispu_overview.png', bbox_inches='tight')
plt.show()
""")

code("""
# Korelasi antar 6 polutan & distribusi PM2.5 antar stasiun
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

corr_cols = pollutants + ['is_unhealthy']
corr_mat = df_eda[corr_cols].corr()
mask = np.triu(np.ones_like(corr_mat, dtype=bool))
sns.heatmap(corr_mat, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1, ax=axes[0], annot_kws={'size': 8.5})
axes[0].set_title('Matriks Korelasi 6 Polutan & Status Tidak Sehat', fontweight='bold')

sns.boxplot(data=df_eda, x='stasiun_clean', y='pm_duakomalima', ax=axes[1], palette='Blues')
axes[1].axhline(100, color='#EF4444', linestyle='--', linewidth=1.3, label='Batas TIDAK SEHAT (ISPU > 100)')
axes[1].set_title('Sebaran Indeks PM2.5 per Stasiun SPKU DKI Jakarta', fontweight='bold')
axes[1].set_xlabel('Stasiun SPKU')
axes[1].set_ylabel('Indeks PM2.5')
axes[1].tick_params(axis='x', rotation=18)
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig('artifacts/fig2_eda_pollutants_corr.png', bbox_inches='tight')
plt.show()
""")

md("""
## 2. Data Preparation (Pembersihan, Rekayasa Fitur Deret Waktu & Anti-Leakage)
Tahap persiapan data dirancang secara ketat agar **bebas dari *data leakage***:
1. **Normalisasi Nama Stasiun:** Menyatukan `13` variasi teks kotor menjadi `5` stasiun SPKU standar.
2. **Pembersihan Tanggal & Target Tidak Valid:** Menghapus `1` baris tanggal kalender tidak valid (`2025-09-31`) dan `20` baris `'TIDAK ADA DATA'` (`3.501 -> 3.480` observasi harian valid).
3. **Penyatuan Kelas Langka & Perumusan Target Peringatan Dini (`t+1`):** Menggabungkan `1` baris `'SANGAT TIDAK SEHAT'` bersama `'TIDAK SEHAT'` menjadi kelas peringatan dini **`TIDAK SEHAT+` (`1`)** vs **`AMAN / BAIK-SEDANG` (`0`)**, lalu menggeser target ke hari berikutnya (`t+1`) per stasiun hanya untuk pasangan hari yang berurutan (`day_diff == 1`), menghasilkan `3.456` sampel prediksi berurutan.
4. **Rekayasa Fitur Kausal (*Past-Only*):** Seluruh fitur hanya memakai informasi hingga hari `t` (nilai 6 polutan hari `t`, `lag1` hari `t-1`, perubahan harian `diff1`, rata-rata bergerak 3 hari `roll3` & 7 hari `roll7`, `is_unhealthy_today`, `day_of_week`, serta fitur siklikal musiman `bulan_sin`, `bulan_cos`). Kolom `max` dan `parameter_pencemar_kritis` hari `t+1` tidak pernah digunakan.
5. **Out-of-Time Temporal Split (Bebas *Temporal Leakage*):**
   - **Train Set:** `Januari 2024 – Juni 2025` (`2.706` baris)
   - **Hold-out Test Set:** `Juli 2025 – November 2025` (`750` baris)
6. **Imputasi & Scaling di dalam `Pipeline`:** `SimpleImputer(strategy='median')`, `StandardScaler()`, `OneHotEncoder`, dan `SMOTE` diisolasi di dalam `ColumnTransformer` / `Pipeline` sehingga hanya di-*fit* pada fold latih.
""")

code("""
df_clean = df_raw.copy()
df_clean['stasiun_clean'] = df_clean['stasiun'].apply(norm_stasiun)
df_clean['tahun'] = df_clean['periode_data'] // 100
df_clean['date'] = pd.to_datetime(dict(year=df_clean['tahun'], month=df_clean['bulan'], day=df_clean['tanggal']), errors='coerce')

# Hapus tanggal invalid & kategori tidak valid
df_clean = df_clean[df_clean['date'].notna()].copy()
df_clean = df_clean[~df_clean['kategori'].isin(['TIDAK ADA DATA']) & df_clean['kategori'].notna()].copy()
df_clean['is_unhealthy'] = df_clean['kategori'].isin(['TIDAK SEHAT', 'SANGAT TIDAK SEHAT']).astype(int)
df_clean = df_clean.sort_values(['stasiun_clean', 'date']).reset_index(drop=True)

# Rekayasa fitur deret waktu kausal per stasiun (hanya data <= t)
for c in pollutants:
    df_clean[f'{c}_lag1'] = df_clean.groupby('stasiun_clean')[c].shift(1)
    df_clean[f'{c}_diff1'] = df_clean[c] - df_clean[f'{c}_lag1']
    df_clean[f'{c}_roll3'] = df_clean.groupby('stasiun_clean')[c].transform(lambda x: x.rolling(3, min_periods=1).mean())
    df_clean[f'{c}_roll7'] = df_clean.groupby('stasiun_clean')[c].transform(lambda x: x.rolling(7, min_periods=1).mean())

df_clean['is_unhealthy_today'] = df_clean['is_unhealthy']
df_clean['day_of_week'] = df_clean['date'].dt.dayofweek
df_clean['bulan_sin'] = np.sin(2 * np.pi * df_clean['bulan'] / 12.0)
df_clean['bulan_cos'] = np.cos(2 * np.pi * df_clean['bulan'] / 12.0)

# Target peringatan dini hari berikutnya (t+1) untuk hari yang berurutan (day_diff == 1)
df_clean['next_date'] = df_clean.groupby('stasiun_clean')['date'].shift(-1)
df_clean['next_unhealthy'] = df_clean.groupby('stasiun_clean')['is_unhealthy'].shift(-1)
df_clean['day_diff'] = (df_clean['next_date'] - df_clean['date']).dt.days

df_model = df_clean[df_clean['day_diff'] == 1].dropna(subset=['next_unhealthy']).copy()
df_model['y'] = df_model['next_unhealthy'].astype(int)
df_model = df_model.sort_values(['date', 'stasiun_clean']).reset_index(drop=True)

# Out-of-Time Temporal Split: Train (< 2025-07-01) vs Test (>= 2025-07-01)
train_df = df_model[df_model['date'] < '2025-07-01'].copy()
test_df = df_model[df_model['date'] >= '2025-07-01'].copy()

num_features = (
    pollutants
    + [f'{c}_lag1' for c in pollutants]
    + [f'{c}_diff1' for c in pollutants]
    + [f'{c}_roll3' for c in pollutants]
    + [f'{c}_roll7' for c in pollutants]
    + ['is_unhealthy_today', 'day_of_week', 'bulan_sin', 'bulan_cos']
)
cat_features = ['stasiun_clean']

X_train, y_train, groups_train = train_df[num_features + cat_features], train_df['y'], train_df['periode_data']
X_test, y_test = test_df[num_features + cat_features], test_df['y']

print(f"Observasi valid setelah cleaning : {len(df_clean):,}")
print(f"Pasangan sekuensial (t -> t+1)   : {len(df_model):,} (positif TIDAK SEHAT+ = {df_model['y'].sum():,}, {df_model['y'].mean()*100:.2f}%)")
print(f"Train Set (Jan 2024 – Jun 2025)  : {len(X_train):,} baris (positif = {y_train.sum():,}, {y_train.mean()*100:.2f}%)")
print(f"Test Set  (Jul 2025 – Nov 2025)  : {len(X_test):,} baris (positif = {y_test.sum():,}, {y_test.mean()*100:.2f}%)")
print(f"Total fitur input                : {len(num_features)} numerik + {len(cat_features)} kategorikal")

preprocessor = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
])
""")

md("""
## 3. Modeling & Validasi Silang (`StratifiedGroupKFold` Berbasis Bulan)
Empat pendekatan klasifikasi dibandingkan menggunakan **5-Fold `StratifiedGroupKFold`** yang mengelompokkan observasi berdasarkan `periode_data` (tahun-bulan), sehingga seluruh stasiun pada bulan yang sama tetap berada di fold yang sama (mencegah kebocoran spasial-temporal dalam satu bulan sekaligus menjaga variasi musim di setiap fold):
1. **Logistic Regression (`class_weight='balanced'`)** — *baseline* linear terregularisasi (`C=0.1`).
2. **Logistic Regression + SMOTE (`imblearn.pipeline.Pipeline`)** — menguji *synthetic oversampling* terhadap *cost-sensitive weighting*.
3. **Random Forest (`class_weight='balanced'`)** — *bagging ensemble* non-linear yang stabil terhadap *outlier* sensor dan multikolinearitas polutan.
4. **HistGradientBoosting (`class_weight='balanced'`)** — *boosting ensemble* untuk menguji apakah *boosting* rentan *overfitting* pada ukuran data ~2.700 baris.
""")

code("""
sgkf = StratifiedGroupKFold(n_splits=5)

models = {
    'Logistic Regression (Balanced)': Pipeline([
        ('prep', preprocessor),
        ('clf', LogisticRegression(class_weight='balanced', C=0.1, max_iter=1000, random_state=RANDOM_STATE))
    ]),
    'Logistic Regression + SMOTE': ImbPipeline([
        ('prep', preprocessor),
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('clf', LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE))
    ]),
    'Random Forest (Balanced)': Pipeline([
        ('prep', preprocessor),
        ('clf', RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=8,
            class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1
        ))
    ]),
    'HistGradientBoosting (Balanced)': Pipeline([
        ('prep', preprocessor),
        ('clf', HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.04, max_leaf_nodes=15,
            min_samples_leaf=30, l2_regularization=10.0,
            class_weight='balanced', random_state=RANDOM_STATE
        ))
    ])
}

scoring = {
    'roc_auc': 'roc_auc',
    'pr_auc': 'average_precision',
    'f1': 'f1',
    'precision': 'precision',
    'recall': 'recall',
    'accuracy': 'accuracy'
}

cv_rows = []
for name, pipe in models.items():
    res = cross_validate(pipe, X_train, y_train, groups=groups_train, cv=sgkf, scoring=scoring, n_jobs=-1)
    cv_rows.append({
        'Model': name,
        'CV_ROC_AUC': res['test_roc_auc'].mean(),
        'CV_ROC_AUC_STD': res['test_roc_auc'].std(),
        'CV_PR_AUC': res['test_pr_auc'].mean(),
        'CV_F1': res['test_f1'].mean(),
        'CV_Precision': res['test_precision'].mean(),
        'CV_Recall': res['test_recall'].mean(),
        'CV_Accuracy': res['test_accuracy'].mean()
    })

df_cv = pd.DataFrame(cv_rows).sort_values('CV_ROC_AUC', ascending=False)
print("=== Hasil 5-Fold StratifiedGroupKFold CV (Train Set, Grouped by Month) ===")
display(df_cv.round(4))
""")

code("""
# Hyperparameter Tuning pada RandomForestClassifier (model terbaik di CV)
rf_pipe = Pipeline([
    ('prep', preprocessor),
    ('clf', RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1))
])

param_dist = {
    'clf__n_estimators': [200, 300, 400],
    'clf__max_depth': [6, 8, 10, 12],
    'clf__min_samples_leaf': [5, 8, 12, 16],
    'clf__max_features': ['sqrt', 0.3, 0.5]
}

search = RandomizedSearchCV(
    rf_pipe,
    param_distributions=param_dist,
    n_iter=16,
    scoring='roc_auc',
    cv=sgkf,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
search.fit(X_train, y_train, groups=groups_train)
best_model = search.best_estimator_

print("Best Hyperparameters:", search.best_params_)
print(f"Best CV ROC-AUC     : {search.best_score_:.4f}")
""")

code("""
# Optimasi Threshold Probabilitas pada Out-of-Fold (OOF) Train Set (Bebas Leakage Test Set!)
oof_probs = cross_val_predict(best_model, X_train, y_train, groups=groups_train, cv=sgkf, method='predict_proba', n_jobs=-1)[:, 1]
prec_oof, rec_oof, thresh_oof = precision_recall_curve(y_train, oof_probs)
f1_oof = 2 * (prec_oof[:-1] * rec_oof[:-1]) / (prec_oof[:-1] + rec_oof[:-1] + 1e-12)
best_idx = int(np.argmax(f1_oof))
optimal_threshold = float(thresh_oof[best_idx])

print(f"Threshold Default                       = 0.5000")
print(f"Threshold Optimal (OOF Max F1 di Train) = {optimal_threshold:.4f} (OOF F1 = {f1_oof[best_idx]:.4f})")
""")

md("""
## 4. Evaluation, Interpretasi Fitur & Simulasi Peringatan Dini (*Lift Analysis*)
Seluruh model diuji secara final pada **Out-of-Time Hold-out Test Set (Juli – November 2025, N = 750)** untuk menilai ketahanan prediksi terhadap kondisi polusi di bulan-bulan mendatang.
""")

code("""
test_rows = []
roc_curves = {}
pr_curves = {}

eval_models = dict(models)
eval_models['Random Forest (Tuned, t=0.50)'] = best_model

for name, pipe in eval_models.items():
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)
    
    roc_curves[name] = roc_curve(y_test, probs)
    pr_curves[name] = precision_recall_curve(y_test, probs)
    
    test_rows.append({
        'Model': name,
        'Threshold': 0.50,
        'ROC_AUC': roc_auc_score(y_test, probs),
        'PR_AUC': average_precision_score(y_test, probs),
        'F1_Score': f1_score(y_test, preds),
        'Precision': precision_score(y_test, preds),
        'Recall': recall_score(y_test, preds),
        'Accuracy': accuracy_score(y_test, preds)
    })

best_probs_test = best_model.predict_proba(X_test)[:, 1]
best_preds_opt = (best_probs_test >= optimal_threshold).astype(int)
test_rows.append({
    'Model': f'Random Forest (Tuned, t={optimal_threshold:.2f})',
    'Threshold': round(optimal_threshold, 4),
    'ROC_AUC': roc_auc_score(y_test, best_probs_test),
    'PR_AUC': average_precision_score(y_test, best_probs_test),
    'F1_Score': f1_score(y_test, best_preds_opt),
    'Precision': precision_score(y_test, best_preds_opt),
    'Recall': recall_score(y_test, best_preds_opt),
    'Accuracy': accuracy_score(y_test, best_preds_opt)
})

df_test = pd.DataFrame(test_rows)
print("=== Evaluasi Final pada Out-of-Time Test Set (Jul–Nov 2025, N = 750) ===")
display(df_test.round(4))
""")

code("""
# Plot ROC Curve & Precision-Recall Curve
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
palette_lines = ['#64748B', '#F59E0B', '#10B981', '#0284C7', '#7C3AED']

for (name, (fpr, tpr, _)), col in zip(roc_curves.items(), palette_lines):
    auc_val = roc_auc_score(y_test, eval_models[name].predict_proba(X_test)[:, 1])
    lw = 2.5 if 'Tuned' in name else 1.5
    axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", color=col, linewidth=lw)
axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier (AUC = 0.5000)')
axes[0].set_title('ROC Curve — Out-of-Time Test Set (Jul–Nov 2025)', fontweight='bold')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate (Recall)')
axes[0].legend(fontsize=8, loc='lower right')

baseline_pr = y_test.mean()
for (name, (prec, rec, _)), col in zip(pr_curves.items(), palette_lines):
    ap_val = average_precision_score(y_test, eval_models[name].predict_proba(X_test)[:, 1])
    lw = 2.5 if 'Tuned' in name else 1.5
    axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {ap_val:.4f})", color=col, linewidth=lw)
axes[1].axhline(baseline_pr, color='k', linestyle='--', linewidth=1, label=f'Baseline Positif ({baseline_pr:.4f})')
axes[1].set_title('Precision-Recall Curve — Out-of-Time Test Set', fontweight='bold')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].legend(fontsize=8, loc='upper right')

plt.tight_layout()
plt.savefig('artifacts/fig3_model_comparison_roc_pr.png', bbox_inches='tight')
plt.show()
""")

code("""
# Confusion Matrix Comparison & Threshold Optimization Curve
preds_default = (best_probs_test >= 0.50).astype(int)
cm_def = confusion_matrix(y_test, preds_default)
cm_opt = confusion_matrix(y_test, best_preds_opt)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

sns.heatmap(cm_def, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0],
            xticklabels=['Pred: Aman', 'Pred: Tidak Sehat+'], yticklabels=['Aktual: Aman', 'Aktual: Tidak Sehat+'])
axes[0].set_title(f'Confusion Matrix (t = 0.50)\\nF1={f1_score(y_test, preds_default):.4f}', fontweight='bold')

sns.heatmap(cm_opt, annot=True, fmt='d', cmap='Purples', cbar=False, ax=axes[1],
            xticklabels=['Pred: Aman', 'Pred: Tidak Sehat+'], yticklabels=['Aktual: Aman', 'Aktual: Tidak Sehat+'])
axes[1].set_title(f'Confusion Matrix (Optimal t = {optimal_threshold:.2f})\\nF1={f1_score(y_test, best_preds_opt):.4f}', fontweight='bold')

axes[2].plot(thresh_oof, f1_oof, color='#7C3AED', linewidth=2, label='OOF F1-Score (Train)')
axes[2].axvline(0.50, color='#64748B', linestyle='--', label='Default (0.50)')
axes[2].axvline(optimal_threshold, color='#EF4444', linestyle='-', linewidth=1.8, label=f'Optimal ({optimal_threshold:.3f})')
axes[2].set_title('Kurva Optimasi Threshold pada OOF Train', fontweight='bold')
axes[2].set_xlabel('Classification Threshold')
axes[2].set_ylabel('F1-Score')
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig('artifacts/fig4_confusion_matrix_threshold.png', bbox_inches='tight')
plt.show()

print("=== Classification Report Final (Out-of-Time Test, Optimal Threshold) ===")
print(classification_report(y_test, best_preds_opt, target_names=['AMAN', 'TIDAK SEHAT+'], digits=4))
""")

code("""
# Permutation Feature Importance pada Out-of-Time Test Set
perm = permutation_importance(
    best_model, X_test, y_test,
    n_repeats=15, scoring='roc_auc', random_state=RANDOM_STATE, n_jobs=-1
)
df_perm = pd.DataFrame({
    'Fitur': X_test.columns,
    'Importance_Mean': perm.importances_mean,
    'Importance_Std': perm.importances_std
}).sort_values('Importance_Mean', ascending=False)

fig, ax = plt.subplots(figsize=(10, 6))
top15 = df_perm.head(15).iloc[::-1]
ax.barh(top15['Fitur'], top15['Importance_Mean'], xerr=top15['Importance_Std'], color='#0284C7', ecolor='#64748B', capsize=3)
ax.set_title('Top 15 Permutation Feature Importance (Out-of-Time Test, ROC-AUC Drop)', fontweight='bold')
ax.set_xlabel('Penurunan Skor ROC-AUC Saat Fitur Diacak')
plt.tight_layout()
plt.savefig('artifacts/fig5_feature_importance.png', bbox_inches='tight')
plt.show()

display(df_perm.head(15).round(5))
""")

code("""
# Simulasi Dampak Operasional Peringatan Dini: Cumulative Gains & Decile Lift Chart
df_lift = pd.DataFrame({'y_true': y_test.values, 'prob': best_probs_test})
df_lift = df_lift.sort_values('prob', ascending=False).reset_index(drop=True)
df_lift['decile'] = pd.qcut(df_lift.index + 1, 10, labels=[f'D{i}' for i in range(1, 11)])

decile_summary = df_lift.groupby('decile', observed=False).agg(
    Total_Hari_Stasiun=('y_true', 'count'),
    Hari_Tidak_Sehat=('y_true', 'sum'),
    Proporsi_Tidak_Sehat=('y_true', 'mean')
).reset_index()
decile_summary['Cum_Positif'] = decile_summary['Hari_Tidak_Sehat'].cumsum()
total_pos = df_lift['y_true'].sum()
baseline_rate = df_lift['y_true'].mean()
decile_summary['Cum_Gain (%)'] = decile_summary['Cum_Positif'] / total_pos * 100
decile_summary['Lift'] = decile_summary['Proporsi_Tidak_Sehat'] / baseline_rate
decile_summary['Proporsi_Tidak_Sehat (%)'] = decile_summary['Proporsi_Tidak_Sehat'] * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x_pct = np.arange(10, 110, 10)
axes[0].plot(np.insert(x_pct, 0, 0), np.insert(decile_summary['Cum_Gain (%)'].values, 0, 0),
             marker='o', color='#0EA5E9', linewidth=2.5, label='Random Forest (Tuned)')
axes[0].plot([0, 100], [0, 100], 'k--', label='Baseline Acak')
axes[0].set_title('Cumulative Gains — Cakupan Peringatan Dini Hari Tidak Sehat', fontweight='bold')
axes[0].set_xlabel('Persentase Hari-Stasiun Teratas yang Diprioritaskan [%]')
axes[0].set_ylabel('Persentase Total Kejadian TIDAK SEHAT+ Terdeteksi [%]')
axes[0].legend()
axes[0].grid(True, alpha=0.4)

bars = axes[1].bar(decile_summary['decile'], decile_summary['Lift'], color=['#EF4444' if v > 1.5 else '#0EA5E9' if v > 1 else '#94A3B8' for v in decile_summary['Lift']])
axes[1].axhline(1.0, color='#334155', linestyle='--', linewidth=1.2, label='Baseline (Lift = 1.0x)')
axes[1].set_title('Decile Lift Chart — Deteksi Dini Polusi Jakarta', fontweight='bold')
axes[1].set_xlabel('Desil Probabilitas Risiko (D1 = Risiko Tertinggi)')
axes[1].set_ylabel('Lift Factor')
for b, v in zip(bars, decile_summary['Lift']):
    axes[1].text(b.get_x() + b.get_width()/2, v + 0.08, f"{v:.2f}x", ha='center', fontsize=8.5, fontweight='bold')
axes[1].set_ylim(0, max(decile_summary['Lift']) * 1.18)
axes[1].legend()

plt.tight_layout()
plt.savefig('artifacts/fig6_business_lift_gain.png', bbox_inches='tight')
plt.show()

display(decile_summary[['decile', 'Total_Hari_Stasiun', 'Hari_Tidak_Sehat', 'Proporsi_Tidak_Sehat (%)', 'Cum_Gain (%)', 'Lift']].round(2))
""")

code("""
# Simpan artefak model & metrik untuk konsistensi mutlak dengan Laporan PDF & Dashboard Streamlit
joblib.dump(best_model, 'artifacts/best_model.joblib')

station_summary = (df_eda.groupby('stasiun_clean').agg(
    Observasi=('is_unhealthy', 'count'),
    Hari_Tidak_Sehat=('is_unhealthy', 'sum'),
    Persentase_Tidak_Sehat=('is_unhealthy', lambda s: round(s.mean()*100, 2)),
    Rata2_PM25=('pm_duakomalima', lambda s: round(s.mean(), 2)),
    Rata2_PM10=('pm_sepuluh', lambda s: round(s.mean(), 2))
).reset_index()).to_dict(orient='records')

summary_payload = {
    'dataset': {
        'raw_rows': int(len(df_raw)),
        'raw_cols': int(df_raw.shape[1]),
        'duplicates_removed': int(df_raw.duplicated().sum()),
        'station_variants_raw': int(df_raw['stasiun'].nunique()),
        'invalid_dates': int(len(invalid_dates)),
        'tidak_ada_data_rows': int((df_raw['kategori'] == 'TIDAK ADA DATA').sum()),
        'anom_baik_rows': int(len(anom_baik)),
        'anom_sedang_rows': int(len(anom_sedang)),
        'valid_daily_rows': int(len(df_clean)),
        'sequential_rows': int(len(df_model)),
        'train_rows': int(len(X_train)),
        'train_pos': int(y_train.sum()),
        'test_rows': int(len(X_test)),
        'test_pos': int(y_test.sum()),
        'missing_table': audit_missing.to_dict(orient='records'),
        'station_summary': station_summary
    },
    'best_params': search.best_params_,
    'best_cv_roc_auc': round(float(search.best_score_), 4),
    'optimal_threshold': round(float(optimal_threshold), 4),
    'cv_results': df_cv.round(4).to_dict(orient='records'),
    'test_results': df_test.round(4).to_dict(orient='records'),
    'cm_default': cm_def.tolist(),
    'cm_optimal': cm_opt.tolist(),
    'top_features': df_perm.head(15).round(5).to_dict(orient='records'),
    'decile_lift': decile_summary[['decile', 'Total_Hari_Stasiun', 'Hari_Tidak_Sehat', 'Proporsi_Tidak_Sehat (%)', 'Cum_Gain (%)', 'Lift']].round(2).to_dict(orient='records')
}

with open('artifacts/metrics_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary_payload, f, indent=2, ensure_ascii=False)

print("Semua artefak ISPU Jakarta berhasil disimpan ke artifacts/!")
""")

nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.14'}
}

with open(NB_PATH, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Executing notebook:", NB_PATH)
client = NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': BASE_DIR}})
client.execute()

with open(NB_PATH, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook executed and saved successfully!")
