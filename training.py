import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# 1. Baca dataset asli
df = pd.read_csv('Materials_Cleaned.csv')
df = df.dropna(subset=['Su', 'Sy', 'E', 'Ro']).copy()

# 2. Rapikan pengelompokan label Heat Treatment agar AI belajar pola fisika yang akurat
def rapikan_ht(teks):
    if pd.isna(teks):
        return None
    t = str(teks).lower()
    if 'anneal' in t:
        return 'Annealed'
    elif 'normaliz' in t:
        return 'Normalized'
    elif 'quench' in t or 'temper' in t or 'heat treated' in t or 'harden' in t:
        return 'Quenched & Tempered'
    return None

df['HT_Clean'] = df['Heat treatment'].apply(rapikan_ht)

# Latih Model 1: Prediksi Heat Treatment (hanya dari data yang labelnya jelas)
df_ht = df.dropna(subset=['HT_Clean'])
X_ht = df_ht[['Su', 'Sy', 'E', 'Ro']]
y_ht = df_ht['HT_Clean']

X_train, X_test, y_train, y_test = train_test_split(X_ht, y_ht, test_size=0.2, random_state=42, stratify=y_ht)

model_ht = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    random_state=42
)
model_ht.fit(X_train, y_train)
print(f"Akurasi Model Heat Treatment: {model_ht.score(X_test, y_test)*100:.2f}%")

# Latih Model 2: Pencari 3 Grade Terdekat (dari seluruh database material)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['Su', 'Sy', 'E', 'Ro']])
model_grade = NearestNeighbors(n_neighbors=3)
model_grade.fit(X_scaled)

# Simpan paket model baru ke material_model.joblib
paket_model = {
    'model_ht': model_ht,
    'model_grade': model_grade,
    'scaler': scaler,
    'df_grade': df[['Material', 'Std', 'Su', 'Sy', 'E', 'Ro', 'Heat treatment']].reset_index(drop=True)
}
joblib.dump(paket_model, 'material_model.joblib')
print("✅ Otak AI baru berhasil disimpan ke material_model.joblib!")