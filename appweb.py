import platform
import subprocess
import os
import sys
import math
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

# ==============================================================================
# KONFIGURASI FLASK & PATH FILE LOKAL
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "material_model.joblib")
CSV_PATH = os.path.join(BASE_DIR, "Materials_Cleaned.csv")
APPGUI_PATH = os.path.join(BASE_DIR, "appgui.py")

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

# ==============================================================================
# INISIALISASI MODEL ML & DATASET
# ==============================================================================
MODEL_BUNDLE = {
    "model_ht": None,
    "model_grade": None,
    "scaler": None,
    "df_grade": None,
    "loaded": False,
}

FALLBACK_MATERIALS = [
    {"Std": "DIN", "Material": "DIN X20Cr13", "Heat treatment": "Quenched & Tempered", "Su": 650, "Sy": 450, "E": 207000, "Ro": 7700},
    {"Std": "ISO", "Material": "EN X2CrNiMoN22-5-3", "Heat treatment": "Annealed", "Su": 640, "Sy": 450, "E": 200000, "Ro": 7800},
    {"Std": "ISO", "Material": "EN X12Cr13", "Heat treatment": "Quenched & Tempered", "Su": 620, "Sy": 420, "E": 210000, "Ro": 7750},
    {"Std": "AISI", "Material": "AISI 4140", "Heat treatment": "Quenched & Tempered", "Su": 950, "Sy": 655, "E": 205000, "Ro": 7850},
    {"Std": "AISI", "Material": "AISI 1045", "Heat treatment": "Normalized", "Su": 585, "Sy": 310, "E": 205000, "Ro": 7870},
    {"Std": "AISI", "Material": "AISI 1020", "Heat treatment": "Annealed", "Su": 395, "Sy": 295, "E": 205000, "Ro": 7870},
    {"Std": "DIN", "Material": "DIN 42CrMo4", "Heat treatment": "Quenched & Tempered", "Su": 1000, "Sy": 750, "E": 210000, "Ro": 7830},
    {"Std": "ASTM", "Material": "ASTM A36", "Heat treatment": "Normalized", "Su": 450, "Sy": 250, "E": 200000, "Ro": 7850},
    {"Std": "AISI", "Material": "AISI 304", "Heat treatment": "Annealed", "Su": 515, "Sy": 205, "E": 193000, "Ro": 8000},
    {"Std": "AISI", "Material": "AISI 316L", "Heat treatment": "Annealed", "Su": 485, "Sy": 170, "E": 193000, "Ro": 8000},
    {"Std": "AA", "Material": "Al 6061-T6", "Heat treatment": "Quenched & Tempered", "Su": 310, "Sy": 276, "E": 68900, "Ro": 2700},
    {"Std": "ASTM", "Material": "Ti-6Al-4V", "Heat treatment": "Annealed", "Su": 950, "Sy": 880, "E": 113800, "Ro": 4430},
]


def load_ml_assets():
    """Memuat material_model.joblib secara fleksibel (mendukung format dict maupun tuple)."""
    if not os.path.exists(MODEL_PATH):
        print(f"[INFO] File '{MODEL_PATH}' tidak ditemukan. Mode fallback aktif.")
        return

    try:
        raw = joblib.load(MODEL_PATH)
        if isinstance(raw, dict):
            MODEL_BUNDLE["model_ht"] = raw.get("model_ht")
            MODEL_BUNDLE["model_grade"] = raw.get("model_grade")
            MODEL_BUNDLE["scaler"] = raw.get("scaler")
            MODEL_BUNDLE["df_grade"] = raw.get("df_grade")
            MODEL_BUNDLE["loaded"] = all(
                MODEL_BUNDLE[k] is not None
                for k in ("model_ht", "model_grade", "scaler", "df_grade")
            )
        elif isinstance(raw, (list, tuple)) and len(raw) >= 4:
            MODEL_BUNDLE["model_ht"] = raw[0]
            MODEL_BUNDLE["model_grade"] = raw[1]
            MODEL_BUNDLE["scaler"] = raw[2]
            MODEL_BUNDLE["df_grade"] = raw[3]
            MODEL_BUNDLE["loaded"] = True

        if MODEL_BUNDLE["loaded"]:
            print("[OK] Model 'material_model.joblib' berhasil dimuat.")
        else:
            print("[WARN] Struktur 'material_model.joblib' tidak lengkap. Mode fallback aktif.")
    except Exception as exc:
        print(f"[ERROR] Gagal memuat 'material_model.joblib': {exc}")


def get_col_value(row, candidates, default="-"):
    """Mengambil nilai kolom dari baris DataFrame secara case-insensitive."""
    lower_map = {str(c).strip().lower(): c for c in row.index}
    for cand in candidates:
        key = cand.lower()
        if key in lower_map:
            val = row[lower_map[key]]
            if pd.notna(val):
                return val
    return default


def safe_float(val, default=0.0):
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def load_materials_df():
    """Membaca Materials_Cleaned.csv jika tersedia, atau fallback DataFrame."""
    if os.path.exists(CSV_PATH):
        try:
            df = pd.read_csv(CSV_PATH)
            return df, "csv"
        except Exception as exc:
            print(f"[WARN] Gagal membaca '{CSV_PATH}': {exc}")
    return pd.DataFrame(FALLBACK_MATERIALS), "fallback"


def generate_stress_strain_curve(su, sy, e_mod, num_points=45):
    """
    Menghitung estimasi koordinat kurva Tegangan-Regangan (σ vs ε):
    1. Zona Elastis (Hukum Hooke): lurus dari (0, 0) hingga (ε_y, Sy).
    2. Zona Plastis & Strain Hardening: melengkung menuju puncak (ε_u, Su).
    3. Zona Necking hingga Patah (Fracture).
    """
    su = max(float(su), 1.0)
    sy = min(max(float(sy), 0.5), su)
    e_mod = max(float(e_mod), 1000.0)

    # Regangan luluh (yield strain)
    eps_y = sy / e_mod

    # Estimasi keuletan (ductility): rasio Sy/Su yang lebih rendah cenderung lebih ulet
    strength_ratio = sy / su
    eps_u = max(eps_y * 3.5, 0.045 + (1.0 - strength_ratio) * 0.14)
    eps_u = min(eps_u, 0.22)
    eps_f = eps_u * (1.28 + (1.0 - strength_ratio) * 0.25)

    # Titik patah (sedikit di bawah Su akibat pengecilan penampang / necking)
    sigma_f = su * (0.82 + 0.08 * strength_ratio)

    # 1. Segmen Elastis (8 titik)
    e_elastic = np.linspace(0.0, eps_y, 8)
    s_elastic = e_elastic * e_mod

    # 2. Segmen Plastis menuju UTS (22 titik, kurva halus berpangkat)
    t_plastic = np.linspace(0.0, 1.0, 22)[1:]
    e_plastic = eps_y + t_plastic * (eps_u - eps_y)
    # Kurva eksponensial halus agar gradien melandai mendekati puncak Su
    s_plastic = sy + (su - sy) * (1.0 - np.power(1.0 - t_plastic, 2.3))

    # 3. Segmen Necking menuju Patah (15 titik)
    t_neck = np.linspace(0.0, 1.0, 15)[1:]
    e_neck = eps_u + t_neck * (eps_f - eps_u)
    s_neck = su - (su - sigma_f) * np.power(t_neck, 1.75)

    strains = np.concatenate([e_elastic, e_plastic, e_neck])
    stresses = np.concatenate([s_elastic, s_plastic, s_neck])

    points = [
        {"x": round(float(ep), 5), "y": round(float(st), 2)}
        for ep, st in zip(strains, stresses)
    ]

    return {
        "points": points,
        "yield_point": {"x": round(float(eps_y), 5), "y": round(float(sy), 2)},
        "uts_point": {"x": round(float(eps_u), 5), "y": round(float(su), 2)},
        "fracture_point": {"x": round(float(eps_f), 5), "y": round(float(sigma_f), 2)},
    }


def predict_with_fallback(su, sy, e_mod, ro):
    """Fallback klasifikasi & 3 grade terdekat berbasis jarak Euclidean ternormalisasi."""
    df, _ = load_materials_df()
    records = []

    scales = {"Su": 600.0, "Sy": 450.0, "E": 120000.0, "Ro": 3000.0}
    for _, row in df.iterrows():
        r_su = safe_float(get_col_value(row, ["Su", "su", "Tensile Strength"], 500))
        r_sy = safe_float(get_col_value(row, ["Sy", "sy", "Yield Strength"], 350))
        r_e = safe_float(get_col_value(row, ["E", "e", "Modulus"], 200000))
        r_ro = safe_float(get_col_value(row, ["Ro", "ro", "Rho", "Density"], 7850))

        dist = math.sqrt(
            ((su - r_su) / scales["Su"]) ** 2
            + ((sy - r_sy) / scales["Sy"]) ** 2
            + ((e_mod - r_e) / scales["E"]) ** 2
            + ((ro - r_ro) / scales["Ro"]) ** 2
        )
        similarity = max(5.0, min(99.9, round(100.0 * math.exp(-dist * 0.65), 1)))
        records.append({
            "rank": 0,
            "std": str(get_col_value(row, ["Std", "std", "Standard"], "ISO")),
            "material": str(get_col_value(row, ["Material", "material", "Grade"], "Unknown")),
            "heat_treatment": str(get_col_value(row, ["Heat treatment", "Heat_Treatment", "heat_treatment"], "Annealed")),
            "Su": round(r_su, 2),
            "Sy": round(r_sy, 2),
            "E": round(r_e, 2),
            "Ro": round(r_ro, 2),
            "distance": round(dist, 4),
            "similarity": similarity,
        })

    records.sort(key=lambda item: item["distance"])
    top3 = records[:3]
    for idx, item in enumerate(top3, start=1):
        item["rank"] = idx

    # Klasifikasi Heat Treatment dari mayoritas top-3 atau aturan mekanik
    ht_votes = [item["heat_treatment"] for item in top3 if item["heat_treatment"] != "-"]
    if ht_votes:
        predicted_ht = max(set(ht_votes), key=ht_votes.count)
    else:
        if su >= 700 or (sy / su) >= 0.72:
            predicted_ht = "Quenched & Tempered"
        elif su >= 480:
            predicted_ht = "Normalized"
        else:
            predicted_ht = "Annealed"

    return predicted_ht, top3


# Muat aset saat server mulai berjalan
load_ml_assets()


# ==============================================================================
# ROUTES / ENDPOINTS FLASK
# ==============================================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        su = float(data.get("Su", 0))
        sy = float(data.get("Sy", 0))
        e_mod = float(data.get("E", 0))
        ro = float(data.get("Ro", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "Semua parameter harus berupa angka valid."}), 400

    # Validasi fisika dasar
    if su <= 0 or sy <= 0 or e_mod <= 0 or ro <= 0:
        return jsonify({"error": "Nilai Su, Sy, E, dan Densitas (ρ) harus lebih besar dari 0."}), 400
    if sy > su:
        return jsonify({
            "error": "Secara fisik, Kekuatan Luluh (Sy) tidak boleh lebih besar daripada Kekuatan Tarik Maksimum (Su)."
        }), 400

    mode = "ml_model"
    try:
        if MODEL_BUNDLE["loaded"]:
            scaler = MODEL_BUNDLE["scaler"]
            model_ht = MODEL_BUNDLE["model_ht"]
            model_grade = MODEL_BUNDLE["model_grade"]
            df_grade = MODEL_BUNDLE["df_grade"]

            # Sesuaikan input DataFrame/array dengan scaler
            feature_names = getattr(scaler, "feature_names_in_", None)
            if feature_names is not None:
                x_df = pd.DataFrame([[su, sy, e_mod, ro]], columns=list(feature_names))
                x_scaled = scaler.transform(x_df)
            else:
                x_scaled = scaler.transform(np.array([[su, sy, e_mod, ro]], dtype=float))

            # 1. Prediksi Heat Treatment
            ht_pred_raw = model_ht.predict(x_scaled)[0]
            predicted_ht = str(ht_pred_raw)

            # 2. Cari 3 Grade Standar Terdekat (KNN)
            n_recs = min(3, len(df_grade))
            distances, indices = model_grade.kneighbors(x_scaled, n_neighbors=n_recs)

            recommendations = []
            for rank_idx, (dist, row_idx) in enumerate(zip(distances[0], indices[0]), start=1):
                row = df_grade.iloc[int(row_idx)]
                similarity = max(5.0, min(99.9, round(100.0 * math.exp(-float(dist) * 0.45), 1)))
                recommendations.append({
                    "rank": rank_idx,
                    "std": str(get_col_value(row, ["Std", "std", "Standard"], "ISO")),
                    "material": str(get_col_value(row, ["Material", "material", "Grade"], f"Grade #{rank_idx}")),
                    "heat_treatment": str(get_col_value(row, ["Heat treatment", "Heat_Treatment", "heat_treatment"], predicted_ht)),
                    "Su": round(safe_float(get_col_value(row, ["Su", "su"], su)), 2),
                    "Sy": round(safe_float(get_col_value(row, ["Sy", "sy"], sy)), 2),
                    "E": round(safe_float(get_col_value(row, ["E", "e"], e_mod)), 2),
                    "Ro": round(safe_float(get_col_value(row, ["Ro", "ro", "Rho"], ro)), 2),
                    "distance": round(float(dist), 4),
                    "similarity": similarity,
                })
        else:
            mode = "fallback_knn"
            predicted_ht, recommendations = predict_with_fallback(su, sy, e_mod, ro)
    except Exception as exc:
        print(f"[WARN] Prediksi ML mengalami error ({exc}), beralih ke fallback KNN.")
        mode = "fallback_knn"
        predicted_ht, recommendations = predict_with_fallback(su, sy, e_mod, ro)

    # Buat kurva Tegangan-Regangan untuk input prediksi & material referensi peringkat #1
    predicted_curve = generate_stress_strain_curve(su, sy, e_mod)
    if recommendations:
        ref = recommendations[0]
        ref_curve = generate_stress_strain_curve(ref["Su"], ref["Sy"], ref["E"])
        ref_label = f"{ref['material']} ({ref['std']})"
    else:
        ref_curve = generate_stress_strain_curve(su * 0.96, sy * 0.94, e_mod)
        ref_label = "Referensi Standar"

    return jsonify({
        "status": "ok",
        "mode": mode,
        "input": {"Su": su, "Sy": sy, "E": e_mod, "Ro": ro},
        "heat_treatment": predicted_ht,
        "recommendations": recommendations,
        "curve": {
            "predicted": predicted_curve,
            "reference": ref_curve,
            "reference_label": ref_label,
        },
    })


@app.route("/api/materials", methods=["GET"])
def api_materials():
    df, source = load_materials_df()
    materials = []

    for _, row in df.iterrows():
        materials.append({
            "Std": str(get_col_value(row, ["Std", "std", "Standard"], "-")),
            "Material": str(get_col_value(row, ["Material", "material", "Grade"], "-")),
            "Heat treatment": str(get_col_value(row, ["Heat treatment", "Heat_Treatment", "heat_treatment"], "-")),
            "Su": round(safe_float(get_col_value(row, ["Su", "su"], 0)), 2),
            "Sy": round(safe_float(get_col_value(row, ["Sy", "sy"], 0)), 2),
            "E": round(safe_float(get_col_value(row, ["E", "e"], 0)), 2),
            "Ro": round(safe_float(get_col_value(row, ["Ro", "ro", "Rho"], 0)), 2),
        })

    return jsonify({
        "status": "ok",
        "source": source,
        "count": len(materials),
        "materials": materials,
    })


@app.route("/api/launch-gui", methods=["POST"])
@app.route("/launch-gui", methods=["POST"])
def launch_gui():
    """Lokal Windows: otomatis cari dan buka file .exe di folder dist/."""
    remote = request.remote_addr or ""
    is_local_windows = (
        platform.system() == "Windows"
        and (
            remote in ("127.0.0.1", "::1", "::ffff:127.0.0.1")
            or remote.startswith("192.168.")
            or remote.startswith("10.")
        )
    )

    if is_local_windows:
        dist_dir = os.path.join(BASE_DIR, "dist")
        kandidat_exe = []

        # Otomatis ambil semua file .exe yang ada di dalam folder dist/
        if os.path.isdir(dist_dir):
            for nama_file in os.listdir(dist_dir):
                if nama_file.lower().endswith(".exe"):
                    kandidat_exe.append(os.path.join(dist_dir, nama_file))

        # Cek juga jika file .exe ditaruh di folder utama
        for nama_file in os.listdir(BASE_DIR):
            if nama_file.lower().endswith(".exe"):
                kandidat_exe.append(os.path.join(BASE_DIR, nama_file))

        if kandidat_exe:
            path_exe = kandidat_exe[0]
            try:
                subprocess.Popen([os.path.abspath(path_exe)], cwd=os.path.dirname(path_exe), shell=False)
                return jsonify({
                    "status": "success",
                    "message": f"Aplikasi Desktop ({os.path.basename(path_exe)}) sedang dibuka. Tunggu 3–5 detik...",
                })
            except Exception as ex:
                return jsonify({"status": "error", "message": f"Gagal membuka .exe: {str(ex)}"}), 500

        return jsonify({
            "status": "not_found",
            "message": "Tidak ditemukan file .exe di dalam folder dist/.",
        }), 404

    if DESKTOP_GUI_DOWNLOAD_URL:
        return jsonify({
            "status": "download",
            "download_url": DESKTOP_GUI_DOWNLOAD_URL,
            "message": "Membuka tautan unduhan aplikasi Desktop GUI (.exe) untuk Windows...",
        })

    return jsonify({
        "status": "web_mode",
        "message": "Anda sedang mengakses versi Web Online. File Desktop GUI (.exe) hanya berjalan lokal di PC Windows.",
    }), 200

@app.route("/api/materials")
def get_materials():
    # Baca dataset yang digunakan
    df = pd.read_csv("Materials_Cleaned.csv")
    # Ganti nilai kosong (NaN) agar tidak error saat diubah ke JSON
    df = df.fillna("-")
    return jsonify({
        "columns": list(df.columns),
        "rows": df.to_dict(orient="records")
    })
if __name__ == "__main__":
    print("============================================================")
    print("  METAL INSIGHT — Metal Heat Treatment & Grade Predictor")
    print("  Buka di Chrome / Edge: http://127.0.0.1:5000")
    print("============================================================")
    app.run(host="127.0.0.1", port=5000, debug=True)
