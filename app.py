import customtkinter as ctk
import tkinter.messagebox as msgbox
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# 1. Konfigurasi Tema Tampilan Modern (Dark Mode)
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# 2. Muat Model ML yang sudah dilatih dari training.py
paket_model = joblib.load('material_model.joblib')
model_ht = paket_model['model_ht']
model_grade = paket_model['model_grade']
scaler = paket_model['scaler']
df_grade = paket_model['df_grade']


class MaterialPredictorApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Metal Heat-Treatment & Grade Predictor (Interactive)")
        self.geometry("1120x680")
        self.minsize(980, 600)

        # Variabel penyimpan state kurva untuk animasi gelombang & bayangan perbandingan
        self.kurva_sebelumnya = None
        self.kurva_saat_ini = None
        self.animasi_id = None

        # Layout Grid Utama (Kiri: Form Input, Kanan: Hasil & Grafik)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # ================= PANEL KIRI (INPUT PARAMETER) =================
        self.panel_kiri = ctk.CTkFrame(self, corner_radius=12)
        self.panel_kiri.grid(row=0, column=0, padx=16, pady=16, sticky="nsew")

        ctk.CTkLabel(
            self.panel_kiri,
            text="Parameter Mekanik Logam",
            font=ctk.CTkFont(size=20, weight="bold")
        ).pack(pady=(18, 4), padx=20)

        ctk.CTkLabel(
            self.panel_kiri,
            text="Pilih contoh preset atau ketik nilai uji tarik:",
            font=ctk.CTkFont(size=12),
            text_color="gray75"
        ).pack(pady=(0, 12), padx=20)

        # Tombol Preset Cepat untuk Demo Interaktif
        frame_preset = ctk.CTkFrame(self.panel_kiri, fg_color="transparent")
        frame_preset.pack(fill="x", padx=20, pady=(0, 10))
        frame_preset.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkButton(
            frame_preset, text="Annealed\n(Lunak)", height=36, font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#334155", hover_color="#475569",
            command=lambda: self.isi_preset(420, 250, 205000, 7850)
        ).grid(row=0, column=0, padx=(0, 4), sticky="ew")

        ctk.CTkButton(
            frame_preset, text="Normalized\n(Sedang)", height=36, font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#334155", hover_color="#475569",
            command=lambda: self.isi_preset(650, 450, 207000, 7860)
        ).grid(row=0, column=1, padx=4, sticky="ew")

        ctk.CTkButton(
            frame_preset, text="Quenched\n(Keras)", height=36, font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#334155", hover_color="#475569",
            command=lambda: self.isi_preset(1100, 950, 207000, 7860)
        ).grid(row=0, column=2, padx=(4, 0), sticky="ew")

        # Kotak-kotak Input
        self.entry_su = self.buat_input("Ultimate Tensile Strength - Su (MPa)", "650")
        self.entry_sy = self.buat_input("Yield Strength - Sy (MPa)", "450")
        self.entry_e  = self.buat_input("Modulus Young - E (MPa)", "207000")
        self.entry_ro = self.buat_input("Densitas - Ro (kg/m³)", "7860")

        # Tombol Prediksi
        self.btn_prediksi = ctk.CTkButton(
            self.panel_kiri,
            text="🔍 Prediksi & Animasi Kurva",
            height=44,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self.jalankan_prediksi
        )
        self.btn_prediksi.pack(pady=(20, 10), padx=20, fill="x")

        # ================= PANEL KANAN (OUTPUT & GRAFIK) =================
        self.panel_kanan = ctk.CTkFrame(self, corner_radius=12)
        self.panel_kanan.grid(row=0, column=1, padx=(0, 16), pady=16, sticky="nsew")
        self.panel_kanan.grid_rowconfigure(1, weight=1)
        self.panel_kanan.grid_columnconfigure(0, weight=1)

        # Kartu Hasil Prediksi Teks
        self.frame_hasil = ctk.CTkFrame(self.panel_kanan, fg_color="#1e293b", corner_radius=10)
        self.frame_hasil.grid(row=0, column=0, padx=16, pady=16, sticky="ew")

        self.lbl_ht = ctk.CTkLabel(
            self.frame_hasil,
            text="Prediksi Heat Treatment: -",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#38bdf8"
        )
        self.lbl_ht.pack(anchor="w", padx=16, pady=(12, 2))

        self.lbl_anomali = ctk.CTkLabel(
            self.frame_hasil,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#fbbf24"
        )
        self.lbl_anomali.pack(anchor="w", padx=16, pady=(0, 4))

        self.lbl_grade = ctk.CTkLabel(
            self.frame_hasil,
            text="Rekomendasi Grade Standar Terdekat:\n• Tekan tombol Prediksi untuk melihat hasil",
            font=ctk.CTkFont(size=13),
            justify="left"
        )
        self.lbl_grade.pack(anchor="w", padx=16, pady=(0, 12))

        # Area Grafik Stress-Strain (Matplotlib)
        self.frame_grafik = ctk.CTkFrame(self.panel_kanan, corner_radius=10)
        self.frame_grafik.grid(row=1, column=0, padx=16, pady=(0, 16), sticky="nsew")

        self.fig, self.ax = plt.subplots(figsize=(6, 4), dpi=100)
        self.fig.patch.set_facecolor("#2b2b2b")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame_grafik)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        # Jalankan simulasi awal saat aplikasi dibuka
        self.jalankan_prediksi()

    def buat_input(self, label_teks, nilai_default):
        ctk.CTkLabel(self.panel_kiri, text=label_teks, font=ctk.CTkFont(size=13)).pack(
            anchor="w", padx=20, pady=(6, 2)
        )
        entry = ctk.CTkEntry(self.panel_kiri, height=36)
        entry.insert(0, nilai_default)
        entry.pack(padx=20, fill="x")
        return entry

    def isi_preset(self, su, sy, e, ro):
        for entry, val in [(self.entry_su, su), (self.entry_sy, sy), (self.entry_e, e), (self.entry_ro, ro)]:
            entry.delete(0, "end")
            entry.insert(0, str(val))
        self.jalankan_prediksi()

    def hitung_titik_kurva(self, su, sy, e):
        """Menghitung array koordinat kurva elastis, plastis, dan necking"""
        eps_y = sy / e
        eps_el = np.linspace(0, eps_y, 50)
        sig_el = e * eps_el

        # Panjang keuletan mengikuti rasio kekuatan Sy/Su
        rasio = sy / su
        regangan_plastis = max(0.03, 0.28 * (1.15 - rasio))
        eps_u = eps_y + regangan_plastis
        eps_f = eps_u + (regangan_plastis * 0.35)

        eps_pl = np.linspace(eps_y, eps_u, 80)
        t = (eps_pl - eps_y) / (eps_u - eps_y)
        sig_pl = sy + (su - sy) * (2 * t - t**2)

        eps_nk = np.linspace(eps_u, eps_f, 30)
        sig_nk = su - 0.18 * (su - sy) * ((eps_nk - eps_u) / (eps_f - eps_u))**2

        return {
            'eps_el': eps_el, 'sig_el': sig_el,
            'eps_pl': eps_pl, 'sig_pl': sig_pl,
            'eps_nk': eps_nk, 'sig_nk': sig_nk,
            'eps_y': eps_y, 'sy': sy,
            'eps_u': eps_u, 'su': su, 'eps_f': eps_f
        }

    def render_frame_grafik(self, data_aktif, data_lama=None, su_target=1100, eps_f_target=0.25):
        """Menggambar satu frame grafik beserta bayangan kurva sebelumnya"""
        self.ax.clear()
        self.ax.set_facecolor("#1f1f1f")

        if data_lama is not None:
            eps_lama_all = np.concatenate([data_lama['eps_el'], data_lama['eps_pl'], data_lama['eps_nk']])
            sig_lama_all = np.concatenate([data_lama['sig_el'], data_lama['sig_pl'], data_lama['sig_nk']])
            self.ax.plot(
                eps_lama_all, sig_lama_all,
                color="#94a3b8", linestyle=":", linewidth=1.8, alpha=0.55,
                label=f"Kurva Sebelumnya (Su={data_lama['su']:.0f} MPa)"
            )

        self.ax.plot(data_aktif['eps_el'], data_aktif['sig_el'], color="#22c55e", linewidth=2.6, label="Daerah Elastis (Hooke)")
        self.ax.plot(data_aktif['eps_pl'], data_aktif['sig_pl'], color="#38bdf8", linewidth=2.6, label="Daerah Plastis (Strain Hardening)")
        self.ax.plot(data_aktif['eps_nk'], data_aktif['sig_nk'], color="#f97316", linestyle="--", linewidth=2.2, label="Necking -> Patah")

        self.ax.scatter([data_aktif['eps_y'], data_aktif['eps_u']], [data_aktif['sy'], data_aktif['su']], color="#facc15", zorder=5, s=55)
        self.ax.annotate(f"Sy = {data_aktif['sy']:.0f} MPa", (data_aktif['eps_y'], data_aktif['sy']),
                         textcoords="offset points", xytext=(8, -10), color="#facc15", fontsize=9, fontweight="bold")
        self.ax.annotate(f"Su = {data_aktif['su']:.0f} MPa", (data_aktif['eps_u'], data_aktif['su']),
                         textcoords="offset points", xytext=(-35, 8), color="#facc15", fontsize=9, fontweight="bold")

        batas_x = max(0.30, eps_f_target * 1.15, (data_lama['eps_f'] * 1.15 if data_lama else 0))
        batas_y = max(1300, su_target * 1.15, (data_lama['su'] * 1.15 if data_lama else 0))
        self.ax.set_xlim(-0.005, batas_x)
        self.ax.set_ylim(0, batas_y)

        self.ax.set_title("Simulasi Interaktif Kurva Stress-Strain (σ - ε)", color="white", fontsize=12, fontweight="bold")
        self.ax.set_xlabel("Regangan / Strain (ε)", color="white", fontsize=10)
        self.ax.set_ylabel("Tegangan / Stress, σ (MPa)", color="white", fontsize=10)
        self.ax.tick_params(colors="white")
        self.ax.grid(True, linestyle=":", alpha=0.3, color="gray")
        self.ax.legend(facecolor="#2b2b2b", edgecolor="none", labelcolor="white", fontsize=8.5, loc="upper right")
        self.fig.tight_layout()
        self.canvas.draw()

    def animasikan_transisi(self, kurva_awal, kurva_akhir, langkah=1, total_langkah=16):
        """Menggerakkan kurva secara bertahap (efek gelombang halus) dari awal ke akhir"""
        t = langkah / total_langkah
        alpha = 0.5 - 0.5 * np.cos(np.pi * t)
        riak = np.sin(np.pi * t) * np.sin(np.linspace(0, 2 * np.pi, 80)) * (kurva_akhir['su'] * 0.03)

        kurva_interp = {}
        for kunci in ['eps_el', 'sig_el', 'eps_pl', 'sig_pl', 'eps_nk', 'sig_nk', 'eps_y', 'sy', 'eps_u', 'su', 'eps_f']:
            kurva_interp[kunci] = kurva_awal[kunci] + alpha * (kurva_akhir[kunci] - kurva_awal[kunci])

        kurva_interp['sig_pl'] = kurva_interp['sig_pl'] + riak

        self.render_frame_grafik(
            kurva_interp,
            data_lama=kurva_awal,
            su_target=kurva_akhir['su'],
            eps_f_target=kurva_akhir['eps_f']
        )

        if langkah < total_langkah:
            self.animasi_id = self.after(
                22,
                lambda: self.animasikan_transisi(kurva_awal, kurva_akhir, langkah + 1, total_langkah)
            )
        else:
            self.kurva_saat_ini = kurva_akhir
            self.animasi_id = None

    def jalankan_prediksi(self):
        try:
            su = float(self.entry_su.get())
            sy = float(self.entry_sy.get())
            e  = float(self.entry_e.get())
            ro = float(self.entry_ro.get())

            if su <= 0 or sy <= 0 or e <= 0 or ro <= 0:
                msgbox.showwarning("Input Tidak Valid", "Semua nilai mekanik harus lebih besar dari 0!")
                return
            if sy > su:
                msgbox.showwarning("Cek Fisika", "Yield Strength (Sy) secara fisis tidak boleh melebihi Ultimate Tensile Strength (Su)!")
                return

            # Cari 3 Grade Material Terdekat & Cek Jarak Anomali
            sampel = pd.DataFrame([[su, sy, e, ro]], columns=['Su', 'Sy', 'E', 'Ro'])
            jarak, indeks = model_grade.kneighbors(scaler.transform(sampel))
            jarak_terdekat = jarak[0][0]
            kandidat = df_grade.iloc[indeks[0]]

            # Prediksi Heat Treatment (Gabungan ML + Validasi Fisika & Tetangga Terdekat)
            hasil_ht = model_ht.predict(sampel)[0]
            ht_tetangga = " ".join(kandidat['Heat treatment'].dropna().astype(str)).lower()
            if 'anneal' in ht_tetangga and su <= 520:
                hasil_ht = "Annealed"
            elif su <= 480 and sy <= 330:
                hasil_ht = "Annealed"
            elif su >= 850 and sy >= 650:
                hasil_ht = "Quenched & Tempered"

            self.lbl_ht.configure(text=f"Prediksi Heat Treatment: {hasil_ht}")

            if jarak_terdekat > 2.5:
                self.lbl_anomali.configure(
                    text="⚠️ Peringatan Anomali: Nilai input berada di luar rentang standar logam di database!"
                )
            else:
                self.lbl_anomali.configure(text="")

            teks_grade = "3 Rekomendasi Grade Standar Terdekat:\n"
            for i, (_, row) in enumerate(kandidat.iterrows(), start=1):
                ht_asli = row['Heat treatment'] if pd.notna(row['Heat treatment']) else "Tidak tercatat"
                teks_grade += f"  {i}. {row['Material']} ({row['Std']}) — Su: {row['Su']} MPa, Sy: {row['Sy']} MPa [{ht_asli}]\n"

            self.lbl_grade.configure(text=teks_grade.strip())

            # Hitung Kurva Baru & Jalankan Animasi Gelombang
            kurva_baru = self.hitung_titik_kurva(su, sy, e)

            if self.animasi_id is not None:
                self.after_cancel(self.animasi_id)

            if self.kurva_saat_ini is None:
                self.kurva_saat_ini = kurva_baru
                self.render_frame_grafik(kurva_baru, su_target=su, eps_f_target=kurva_baru['eps_f'])
            else:
                kurva_awal = self.kurva_saat_ini.copy()
                self.animasikan_transisi(kurva_awal, kurva_baru)

        except ValueError:
            msgbox.showerror("Error Input", "Pastikan semua kotak diisi dengan angka yang valid (gunakan titik untuk desimal).")


if __name__ == "__main__":
    app = MaterialPredictorApp()
    app.mainloop()