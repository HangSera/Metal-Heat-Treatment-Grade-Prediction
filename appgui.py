import os
import tkinter as tk
from tkinter import ttk
import tkinter.messagebox as msgbox
import sklearn
import sklearn.ensemble
import sklearn.tree
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- PALET WARNA RETRO ---
BG_PRIMARY = "#EFEAD4"      # Latar belakang utama (Krem klasik)
COLOR_SECONDARY = "#677178" # Warna kedua (Abu-abu slate untuk tombol/panel/border)
TEXT_COLOR = "#5C1E1F"      # Warna teks/font (Merah marun tua)
INPUT_BG = "#FAF8F0"        # Latar kotak input/grafik agar tetap kontras

import os
import sys

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# Muat Model ML yang sudah dilatih dari training.py
try:
    paket_model = joblib.load(resource_path('material_model.joblib'))
    model_ht = paket_model['model_ht']
    model_grade = paket_model['model_grade']
    scaler = paket_model['scaler']
    df_grade = paket_model['df_grade']
    MODEL_TERMUAT = True
except FileNotFoundError:
    MODEL_TERMUAT = False
    print("Peringatan: material_model.joblib tidak ditemukan. Harap jalankan training.py terlebih dahulu!")


class MetalPredictorRetroApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Metal Heat-Treatment & Grade Predictor")
        self.geometry("1120x660")
        self.minsize(1020, 620)
        self.configure(bg=BG_PRIMARY)

        # Konfigurasi gaya ttk klasik untuk Combobox/Scrollbar bila perlu
        style = ttk.Style(self)
        style.theme_use("classic")

        # Container Utama Multi-Halaman
        self.container = tk.Frame(self, bg=BG_PRIMARY, bd=2, relief="ridge")
        self.container.pack(fill="both", expand=True, padx=4, pady=4)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.frames = {}
        self.frames["LandingPage"] = LandingPageRetro(parent=self.container, controller=self)
        self.frames["LandingPage"].grid(row=0, column=0, sticky="nsew")

        self.frames["InputDashboard"] = InputDashboardRetro(parent=self.container, controller=self)
        self.frames["InputDashboard"].grid(row=0, column=0, sticky="nsew")

        self.tampilkan_halaman("LandingPage")

    def tampilkan_halaman(self, nama_halaman):
        frame = self.frames[nama_halaman]
        frame.tkraise()


class LandingPageRetro(tk.Frame):
    """HALAMAN AWAL / LANDING PAGE BERGAYA KOMPUTER KLASIK"""
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG_PRIMARY)
        self.controller = controller

        # Title Bar Retro Internal
        top_bar = tk.Frame(self, bg=COLOR_SECONDARY, bd=2, relief="raised")
        top_bar.pack(fill="x", padx=8, pady=(8, 4))
        tk.Label(
            top_bar, text=" ■ SYSTEM INITIALIZATION - METAL PREDICTOR v1.0",
            bg=COLOR_SECONDARY, fg=BG_PRIMARY, font=("Tahoma", 9, "bold")
        ).pack(side="left", padx=6, pady=3)

        # Header Identitas Kelompok & Mata Kuliah
        frame_atas = tk.Frame(self, bg=INPUT_BG, bd=2, relief="groove")
        frame_atas.pack(fill="x", padx=8, pady=4)

        frame_grup_nama = tk.Frame(frame_atas, bg=INPUT_BG)
        frame_grup_nama.pack(side="left", padx=20, pady=12)

        # Simbol Pixel Grid Klasik
        canvas_simbol = tk.Canvas(frame_grup_nama, width=32, height=32, bg=INPUT_BG, highlightthickness=0)
        canvas_simbol.pack(side="left", padx=(0, 12))
        canvas_simbol.create_rectangle(2, 2, 14, 14, fill=TEXT_COLOR, outline=COLOR_SECONDARY)
        canvas_simbol.create_rectangle(16, 2, 28, 14, fill=COLOR_SECONDARY, outline=TEXT_COLOR)
        canvas_simbol.create_rectangle(2, 16, 14, 28, fill=COLOR_SECONDARY, outline=TEXT_COLOR)
        canvas_simbol.create_rectangle(16, 16, 28, 28, fill=TEXT_COLOR, outline=COLOR_SECONDARY)

        tk.Label(
            frame_grup_nama,
            text="Az-Zahra Cahaya Mentari\nDinantya Quiniko\nKhaerunnisa Rachman",
            bg=INPUT_BG, fg=TEXT_COLOR,
            font=("Courier New", 11, "bold"), justify="left"
        ).pack(side="left")

        tk.Label(
            frame_atas,
            text="ALGORITMA DAN\nPEMROGRAMAN\n2026",
            bg=INPUT_BG, fg=TEXT_COLOR,
            font=("Tahoma", 11, "bold"), justify="right"
        ).pack(side="right", padx=20, pady=12)

        # Frame Utama Bawah (Bevel Sunken seperti layar monitor lama)
        # 3. Area Konten Utama (Tanpa Lingkaran, Rata Tengah)
        frame_bawah = tk.Frame(self, bg=BG_PRIMARY, relief="sunken", bd=2)
        frame_bawah.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # Container agar Judul, Subjudul, dan 2 Tombol berada tepat di tengah
        center_box = tk.Frame(frame_bawah, bg=BG_PRIMARY)
        center_box.place(relx=0.5, rely=0.48, anchor="center")

        # Judul Utama (Tengah)
        tk.Label(
            center_box,
            text="Metal Heat-Treatment\n& Grade Predictor",
            bg=BG_PRIMARY, fg=TEXT_COLOR,
            font=("Tahoma", 34, "bold"),
            justify="center"
        ).pack(pady=(0, 12))

        # Subjudul di bawah judul besar
        tk.Label(
            center_box,
            text="Sistem Klasifikasi Perlakuan Panas & Rekomendasi Grade Logam Standar",
            bg=BG_PRIMARY, fg=COLOR_SECONDARY,
            font=("Courier New", 11, "bold"),
            justify="center",
            wraplength=680
        ).pack(pady=(0, 32))

        # Container 2 Tombol Sejajar di Tengah
        btn_frame = tk.Frame(center_box, bg=BG_PRIMARY)
        btn_frame.pack()

        # Tombol 1: Start >> (Link ke Halaman Utama)
        tk.Button(
            btn_frame,
            text="Start  >>",
            bg=COLOR_SECONDARY, fg="white",
            activebackground="#4F585E", activeforeground="white",
            font=("Tahoma", 13, "bold"),
            width=16, height=2,
            relief="raised", bd=3, cursor="hand2",
            command=lambda: self.controller.tampilkan_halaman("InputDashboard")
        ).pack(side="left", padx=12)

        # Tombol 2: User Guide
        tk.Button(
            btn_frame,
            text="User Guide",
            bg="#F7F6F0", fg=TEXT_COLOR,
            activebackground="#E2DEC9", activeforeground=TEXT_COLOR,
            font=("Tahoma", 13, "bold"),
            width=16, height=2,
            relief="raised", bd=3, cursor="hand2",
            command=self.buka_user_guide
        ).pack(side="left", padx=12)
    def buka_user_guide(self):
        """Menampilkan jendela pop-up User Guide interaktif dengan visualisasi & langkah runtut"""
        guide_win = tk.Toplevel(self)
        guide_win.title("User Guide - Metal Heat-Treatment & Grade Predictor")
        guide_win.geometry("720x540")
        guide_win.configure(bg=BG_PRIMARY)
        guide_win.resizable(False, False)
        guide_win.grab_set()

        # Simpan referensi gambar agar tidak terhapus otomatis oleh memori Python
        self.guide_images = []

        # 1. Header Bar Atas
        bar = tk.Frame(guide_win, bg=COLOR_SECONDARY, height=32, relief="raised", bd=1)
        bar.pack(fill="x", padx=6, pady=(6, 4))
        bar.pack_propagate(False)
        tk.Label(
            bar,
            text="■ PANDUAN PENGGUNAAN APLIKASI (USER GUIDE) - v1.0",
            bg=COLOR_SECONDARY, fg="white",
            font=("Tahoma", 9, "bold")
        ).pack(side="left", padx=10)

        # 2. Area Scrollable Utama
        outer_frame = tk.Frame(guide_win, bg="#F7F6F0", relief="sunken", bd=2)
        outer_frame.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        canvas = tk.Canvas(outer_frame, bg="#F7F6F0", highlightthickness=0)
        scrollbar = tk.Scrollbar(outer_frame, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg="#F7F6F0")

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw", width=682)
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Aktifkan scroll menggunakan roda mouse
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # Banner Judul Panduan
        intro_box = tk.Frame(scroll_frame, bg=BG_PRIMARY, relief="groove", bd=2)
        intro_box.pack(fill="x", padx=14, pady=(14, 10))
        tk.Label(
            intro_box,
            text="Alur Penggunaan Metal Heat-Treatment & Grade Predictor",
            bg=BG_PRIMARY, fg=TEXT_COLOR,
            font=("Tahoma", 12, "bold")
        ).pack(anchor="w", padx=12, pady=(8, 2))
        tk.Label(
            intro_box,
            text="Ikuti 5 langkah sederhana di bawah ini untuk memprediksi jenis perlakuan panas\ndan melihat rekomendasi standar grade logam beserta kurva Stress-Strain.",
            bg=BG_PRIMARY, fg="#333333",
            font=("Courier New", 9), justify="left"
        ).pack(anchor="w", padx=12, pady=(0, 8))

        # Fungsi pembantu memuat screenshot asli (.png) atau menggambar ilustrasi UI otomatis
        def buat_visual_langkah(parent_card, img_filename, jenis_mockup):
            vis_frame = tk.Frame(parent_card, bg="#E5E0C8", relief="sunken", bd=1)
            vis_frame.pack(fill="x", padx=12, pady=(4, 10))

            # Cek apakah file screenshot asli tersedia di folder proyek
            if os.path.exists(img_filename):
                try:
                    from PIL import Image, ImageTk
                    img = Image.open(img_filename)
                    img.thumbnail((630, 210), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    self.guide_images.append(photo)
                    tk.Label(vis_frame, image=photo, bg="#E5E0C8").pack(pady=6)
                    return
                except Exception:
                    pass

            # Fallback: Gambar diagram antarmuka retro jika file .png belum dimasukkan
            c = tk.Canvas(vis_frame, width=630, height=130, bg="#EFEAD4", highlightthickness=0)
            c.pack(pady=6)

            if jenis_mockup == "start":
                c.create_rectangle(10, 10, 620, 120, outline="#677178", width=2, fill="#F7F6F0")
                c.create_text(315, 38, text="Metal Heat-Treatment & Grade Predictor", fill="#5C1E1F", font=("Tahoma", 11, "bold"))
                c.create_rectangle(205, 65, 305, 98, fill="#677178", outline="#333")
                c.create_text(255, 81, text="Start >>", fill="white", font=("Tahoma", 9, "bold"))
                c.create_rectangle(325, 65, 425, 98, fill="#F7F6F0", outline="#333")
                c.create_text(375, 81, text="User Guide", fill="#5C1E1F", font=("Tahoma", 9, "bold"))
                c.create_text(135, 81, text="Klik di sini →", fill="#5C1E1F", font=("Courier New", 9, "bold"))

            elif jenis_mockup == "input":
                c.create_rectangle(10, 10, 620, 120, outline="#677178", width=2, fill="#F7F6F0")
                fields = [("Su (MPa)", "500"), ("Sy (MPa)", "350"), ("E (MPa)", "200000"), ("Densitas", "7850")]
                for idx, (lbl, val) in enumerate(fields):
                    x0 = 25 + idx * 148
                    c.create_text(x0 + 65, 32, text=lbl, fill="#5C1E1F", font=("Tahoma", 8, "bold"))
                    c.create_rectangle(x0, 45, x0 + 132, 72, fill="white", outline="#677178", width=2)
                    c.create_text(x0 + 66, 58, text=val, fill="#222", font=("Courier New", 10, "bold"))
                c.create_text(315, 98, text="*Gunakan tanda titik (.) untuk desimal | Atau pilih tombol Preset di atas", fill="#677178", font=("Courier New", 8, "bold"))

            elif jenis_mockup == "predict":
                c.create_rectangle(10, 10, 620, 120, outline="#677178", width=2, fill="#F7F6F0")
                c.create_rectangle(40, 42, 230, 88, fill="#5C1E1F", outline="#333", width=2)
                c.create_text(135, 65, text="PREDIKSI / HITUNG", fill="white", font=("Tahoma", 9, "bold"))
                c.create_text(275, 65, text="══▶", fill="#677178", font=("Tahoma", 14, "bold"))
                c.create_rectangle(320, 25, 595, 105, fill="#EFEAD4", outline="#677178", width=1)
                c.create_text(457, 45, text="Hasil: Quenched & Tempered", fill="#5C1E1F", font=("Tahoma", 9, "bold"))
                c.create_text(457, 68, text="Top 3 Grade: AISI 4140 | DIN 42CrMo4", fill="#222", font=("Courier New", 8))
                c.create_text(457, 88, text="Status: Data Normal & Valid", fill="#2E6F40", font=("Courier New", 8, "bold"))

            elif jenis_mockup == "chart":
                c.create_rectangle(10, 10, 620, 120, outline="#677178", width=2, fill="white")
                c.create_line(60, 100, 580, 100, fill="#333", width=2)
                c.create_line(60, 100, 60, 22, fill="#333", width=2)
                # Kurva bayangan (input sebelumnya)
                c.create_line(60, 100, 160, 65, 340, 58, 500, 68, fill="#B0B7BC", width=2, dash=(4, 3))
                # Kurva aktif (input terbaru)
                c.create_line(60, 100, 180, 40, 380, 30, 540, 45, fill="#5C1E1F", width=3, smooth=True)
                c.create_text(430, 20, text="— Kurva Aktif   --- Kurva Sebelumnya", fill="#5C1E1F", font=("Courier New", 8, "bold"))

        # Daftar Langkah Tutorial
        langkah_list = [
            (
                "LANGKAH 1 : Masuk ke Halaman Kalkulator",
                "Klik tombol 'Start >>' pada halaman pembuka untuk berpindah ke halaman utama\n"
                "pengisian parameter dan visualisasi grafik.",
                "guide_step1.png",
                "start"
            ),
            (
                "LANGKAH 2 : Isi 4 Parameter Sifat Mekanik",
                "Masukkan angka positif pada keempat kolom (gunakan titik '.' untuk desimal):\n"
                "• Tensile Strength (Su) : Kekuatan tarik maksimum dalam MPa (contoh: 500)\n"
                "• Yield Strength (Sy)   : Batas luluh material dalam MPa (contoh: 350)\n"
                "• Modulus Young (E)     : Kekakuan elastis dalam MPa (contoh: 200000)\n"
                "• Densitas (Ro)         : Massa jenis logam dalam kg/m³ (contoh: 7850)\n"
                "Tips: Klik tombol Preset di bagian atas jika ingin mengisi contoh otomatis.",
                "guide_step2.png",
                "input"
            ),
            (
                "LANGKAH 3 : Jalankan Prediksi & Lihat Rekomendasi",
                "Tekan tombol 'Prediksi / Hitung'. Panel hasil akan langsung menampilkan:\n"
                "• Kategori Heat Treatment (Annealed, Normalized, atau Quenched & Tempered)\n"
                "• Daftar 3 rekomendasi standar grade industri terdekat beserta kemiripannya.",
                "guide_step3.png",
                "predict"
            ),
            (
                "LANGKAH 4 : Analisis Kurva Stress-Strain",
                "Perhatikan panel grafik di sisi kanan yang menampilkan animasi kurva tegangan-\n"
                "regangan. Saat mencoba angka baru, garis bayangan (putus-putus) dari hasil\n"
                "sebelumnya tetap ditampilkan agar perbandingan kekuatan mudah diamati.",
                "guide_step4.png",
                "chart"
            ),
            (
                "LANGKAH 5 : Perhatikan Pesan Validasi Sistem",
                "• Pastikan tidak ada kolom yang kosong atau terisi huruf.\n"
                "• Nilai Yield Strength (Sy) tidak boleh lebih besar dari Tensile Strength (Su).\n"
                "• Jika muncul peringatan anomali, artinya kombinasi angka berada di luar pola\n"
                "  dataset referensi sehingga hasil prediksi perlu ditinjau ulang.",
                "",
                None
            )
        ]

        # Render setiap kartu langkah ke dalam scroll_frame
        for judul_step, deskripsi_step, file_gbr, tipe_mock in langkah_list:
            card = tk.Frame(scroll_frame, bg="white", relief="groove", bd=2)
            card.pack(fill="x", padx=14, pady=6)

            header_step = tk.Frame(card, bg=COLOR_SECONDARY)
            header_step.pack(fill="x")
            tk.Label(
                header_step, text=f"  {judul_step}",
                bg=COLOR_SECONDARY, fg="white",
                font=("Tahoma", 9, "bold"), anchor="w"
            ).pack(fill="x", pady=4)

            tk.Label(
                card, text=deskripsi_step,
                bg="white", fg="#222222",
                font=("Courier New", 9), justify="left", anchor="w"
            ).pack(fill="x", padx=12, pady=(8, 6))

            if tipe_mock is not None:
                buat_visual_langkah(card, file_gbr, tipe_mock)

        # 3. Tombol Tutup di Bagian Bawah
        def tutup_panduan():
            canvas.unbind_all("<MouseWheel>")
            guide_win.destroy()

        guide_win.protocol("WM_DELETE_WINDOW", tutup_panduan)

        tk.Button(
            guide_win,
            text="Tutup Panduan",
            bg=TEXT_COLOR, fg="white",
            font=("Tahoma", 10, "bold"),
            width=18, relief="raised", bd=2, cursor="hand2",
            command=tutup_panduan
        ).pack(pady=(2, 8))


class InputDashboardRetro(tk.Frame):
    """HALAMAN DASHBOARD INPUT & GRAFIK BERGAYA KOMPUTER KLASIK"""
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG_PRIMARY)
        self.controller = controller

        self.kurva_sebelumnya = None
        self.kurva_saat_ini = None
        self.animasi_id = None

        # Toolbar Atas (Khas aplikasi desktop lama)
        toolbar = tk.Frame(self, bg=COLOR_SECONDARY, bd=2, relief="raised")
        toolbar.pack(fill="x", padx=6, pady=(6, 4))

        btn_kembali = tk.Button(
            toolbar, text="◄ Kembali",
            font=("Tahoma", 9, "bold"),
            bg=BG_PRIMARY, fg=TEXT_COLOR,
            activebackground=INPUT_BG, activeforeground=TEXT_COLOR,
            bd=2, relief="raised", cursor="hand2",
            command=lambda: self.controller.tampilkan_halaman("LandingPage")
        )
        btn_kembali.pack(side="left", padx=6, pady=3)

        tk.Label(
            toolbar, text="WORKSPACE: ANALISIS PARAMETER MEKANIK LOGAM",
            bg=COLOR_SECONDARY, fg=BG_PRIMARY, font=("Tahoma", 9, "bold")
        ).pack(side="left", padx=10)

        # Area Kerja Utama (Kiri: Input, Kanan: Output & Grafik)
        main_area = tk.Frame(self, bg=BG_PRIMARY)
        main_area.pack(fill="both", expand=True, padx=6, pady=(2, 6))
        main_area.grid_columnconfigure(0, weight=1)
        main_area.grid_columnconfigure(1, weight=2)
        main_area.grid_rowconfigure(0, weight=1)

        # ================= PANEL KIRI (INPUT) =================
        panel_kiri = tk.Frame(main_area, bg=BG_PRIMARY, bd=2, relief="groove")
        panel_kiri.grid(row=0, column=0, padx=(0, 6), sticky="nsew")

        tk.Label(
            panel_kiri, text="Parameter Mekanik Logam",
            bg=BG_PRIMARY, fg=TEXT_COLOR, font=("Tahoma", 13, "bold")
        ).pack(pady=(12, 2), padx=12)

        tk.Label(
            panel_kiri, text="Pilih preset atau isi nilai uji tarik:",
            bg=BG_PRIMARY, fg=TEXT_COLOR, font=("Tahoma", 9)
        ).pack(pady=(0, 8), padx=12)

        # GroupBox Klasik (LabelFrame): Preset Cepat
        group_preset = tk.LabelFrame(
            panel_kiri, text=" Preset Perlakuan Panas ",
            bg=BG_PRIMARY, fg=TEXT_COLOR, font=("Tahoma", 9, "bold"),
            bd=2, relief="groove"
        )
        group_preset.pack(fill="x", padx=12, pady=(0, 10))
        group_preset.grid_columnconfigure((0, 1, 2), weight=1)

        presets = [
            ("Annealed\n(Lunak)", 420, 250, 205000, 7850),
            ("Normalized\n(Sedang)", 650, 450, 207000, 7860),
            ("Quenched\n(Keras)", 1100, 950, 207000, 7860)
        ]
        for idx, (label_btn, su_v, sy_v, e_v, ro_v) in enumerate(presets):
            tk.Button(
                group_preset, text=label_btn,
                font=("Tahoma", 8, "bold"),
                bg=COLOR_SECONDARY, fg=BG_PRIMARY,
                activebackground=TEXT_COLOR, activeforeground=BG_PRIMARY,
                bd=3, relief="raised", cursor="hand2",
                command=lambda s=su_v, y=sy_v, e=e_v, r=ro_v: self.isi_preset(s, y, e, r)
            ).grid(row=0, column=idx, padx=4, pady=6, sticky="ew")

        # GroupBox Klasik (LabelFrame): Input Parameter
        group_input = tk.LabelFrame(
            panel_kiri, text=" Input Data Uji Tarik ",
            bg=BG_PRIMARY, fg=TEXT_COLOR, font=("Tahoma", 9, "bold"),
            bd=2, relief="groove"
        )
        group_input.pack(fill="x", padx=12, pady=(0, 12))

        self.entry_su = self.buat_input(group_input, "Ultimate Tensile Strength - Su (MPa):", "650")
        self.entry_sy = self.buat_input(group_input, "Yield Strength - Sy (MPa):", "450")
        self.entry_e  = self.buat_input(group_input, "Modulus Young - E (MPa):", "207000")
        self.entry_ro = self.buat_input(group_input, "Densitas - Ro (kg/m³):", "7860")

        # Tombol Eksekusi Klasik
        self.btn_prediksi = tk.Button(
            panel_kiri,
            text="[ Prediksi & Animasi Kurva ]",
            font=("Tahoma", 11, "bold"),
            bg=COLOR_SECONDARY, fg=BG_PRIMARY,
            activebackground=TEXT_COLOR, activeforeground=BG_PRIMARY,
            bd=4, relief="raised", cursor="hand2",
            height=2,
            command=self.jalankan_prediksi
        )
        self.btn_prediksi.pack(pady=(6, 12), padx=12, fill="x")

        # Status Bar Kecil di Bawah Panel Kiri
        status_kiri = tk.Label(
            panel_kiri,
            text=f"Status Model ML: {'TERHUBUNG' if MODEL_TERMUAT else 'FILE .JOBLIB TIDAK ADA'}",
            bg=BG_PRIMARY, fg=COLOR_SECONDARY, font=("Courier New", 8, "bold"),
            bd=1, relief="sunken", anchor="w"
        )
        status_kiri.pack(side="bottom", fill="x", padx=12, pady=8)

        # ================= PANEL KANAN (OUTPUT & GRAFIK) =================
        panel_kanan = tk.Frame(main_area, bg=BG_PRIMARY, bd=2, relief="groove")
        panel_kanan.grid(row=0, column=1, sticky="nsew")
        panel_kanan.grid_rowconfigure(1, weight=1)
        panel_kanan.grid_columnconfigure(0, weight=1)

        # Kotak Hasil Prediksi (Sunken Box khas layar klasik)
        frame_hasil = tk.LabelFrame(
            panel_kanan, text=" Hasil Klasifikasi & Rekomendasi ",
            bg=INPUT_BG, fg=TEXT_COLOR, font=("Tahoma", 9, "bold"),
            bd=2, relief="groove"
        )
        frame_hasil.grid(row=0, column=0, padx=10, pady=(8, 6), sticky="ew")

        self.lbl_ht = tk.Label(
            frame_hasil,
            text="Prediksi Heat Treatment: -",
            bg=INPUT_BG, fg=TEXT_COLOR,
            font=("Tahoma", 12, "bold")
        )
        self.lbl_ht.pack(anchor="w", padx=10, pady=(6, 2))

        self.lbl_anomali = tk.Label(
            frame_hasil,
            text="",
            bg=INPUT_BG, fg="#B91C1C",
            font=("Tahoma", 9, "bold")
        )
        self.lbl_anomali.pack(anchor="w", padx=10)

        self.lbl_grade = tk.Label(
            frame_hasil,
            text="Rekomendasi Grade Standar Terdekat:\n• Tekan tombol Prediksi untuk melihat hasil",
            bg=INPUT_BG, fg=TEXT_COLOR,
            font=("Courier New", 9, "bold"), justify="left"
        )
        self.lbl_grade.pack(anchor="w", padx=10, pady=(2, 8))

        # Canvas Grafik (Sunken Frame)
        frame_grafik = tk.Frame(panel_kanan, bg=INPUT_BG, bd=3, relief="sunken")
        frame_grafik.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="nsew")

        self.fig, self.ax = plt.subplots(figsize=(6, 4), dpi=100)
        self.fig.patch.set_facecolor(BG_PRIMARY)
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame_grafik)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        # Jalankan pertama kali saat dibuka
        self.jalankan_prediksi()

    def buat_input(self, parent, label_teks, nilai_default):
        tk.Label(
            parent, text=label_teks,
            bg=BG_PRIMARY, fg=TEXT_COLOR, font=("Tahoma", 9)
        ).pack(anchor="w", padx=10, pady=(6, 1))

        entry = tk.Entry(
            parent,
            bg=INPUT_BG, fg=TEXT_COLOR,
            insertbackground=TEXT_COLOR,
            font=("Courier New", 10, "bold"),
            bd=2, relief="sunken"
        )
        entry.insert(0, nilai_default)
        entry.pack(padx=10, pady=(0, 4), fill="x", ipady=2)
        return entry

    def isi_preset(self, su, sy, e, ro):
        for entry, val in [(self.entry_su, su), (self.entry_sy, sy), (self.entry_e, e), (self.entry_ro, ro)]:
            entry.delete(0, "end")
            entry.insert(0, str(val))
        self.jalankan_prediksi()

    def hitung_titik_kurva(self, su, sy, e):
        eps_y = sy / e
        eps_el = np.linspace(0, eps_y, 50)
        sig_el = e * eps_el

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
        self.ax.clear()
        self.ax.set_facecolor(INPUT_BG)

        if data_lama is not None:
            eps_lama_all = np.concatenate([data_lama['eps_el'], data_lama['eps_pl'], data_lama['eps_nk']])
            sig_lama_all = np.concatenate([data_lama['sig_el'], data_lama['sig_pl'], data_lama['sig_nk']])
            self.ax.plot(
                eps_lama_all, sig_lama_all,
                color=COLOR_SECONDARY, linestyle=":", linewidth=1.6, alpha=0.65,
                label=f"Sebelumnya (Su={data_lama['su']:.0f} MPa)"
            )

        self.ax.plot(data_aktif['eps_el'], data_aktif['sig_el'], color="#15803d", linewidth=2.4, label="Daerah Elastis (Hooke)")
        self.ax.plot(data_aktif['eps_pl'], data_aktif['sig_pl'], color=TEXT_COLOR, linewidth=2.4, label="Daerah Plastis (Strain Hardening)")
        self.ax.plot(data_aktif['eps_nk'], data_aktif['sig_nk'], color="#c2410c", linestyle="--", linewidth=2.0, label="Necking -> Patah")

        self.ax.scatter([data_aktif['eps_y'], data_aktif['eps_u']], [data_aktif['sy'], data_aktif['su']], color=TEXT_COLOR, zorder=5, s=45)
        self.ax.annotate(f"Sy = {data_aktif['sy']:.0f} MPa", (data_aktif['eps_y'], data_aktif['sy']),
                         textcoords="offset points", xytext=(8, -10), color=TEXT_COLOR, fontsize=8.5, fontweight="bold")
        self.ax.annotate(f"Su = {data_aktif['su']:.0f} MPa", (data_aktif['eps_u'], data_aktif['su']),
                         textcoords="offset points", xytext=(-35, 8), color=TEXT_COLOR, fontsize=8.5, fontweight="bold")

        batas_x = max(0.30, eps_f_target * 1.15, (data_lama['eps_f'] * 1.15 if data_lama else 0))
        batas_y = max(1300, su_target * 1.15, (data_lama['su'] * 1.15 if data_lama else 0))
        self.ax.set_xlim(-0.005, batas_x)
        self.ax.set_ylim(0, batas_y)

        self.ax.set_title("Simulasi Kurva Stress-Strain (σ - ε)", color=TEXT_COLOR, fontsize=11, fontweight="bold")
        self.ax.set_xlabel("Regangan / Strain (ε)", color=TEXT_COLOR, fontsize=9, fontweight="bold")
        self.ax.set_ylabel("Tegangan / Stress, σ (MPa)", color=TEXT_COLOR, fontsize=9, fontweight="bold")
        self.ax.tick_params(colors=TEXT_COLOR, labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor(COLOR_SECONDARY)
            spine.set_linewidth(1.5)

        self.ax.grid(True, linestyle="--", alpha=0.45, color=COLOR_SECONDARY)
        self.ax.legend(facecolor=BG_PRIMARY, edgecolor=COLOR_SECONDARY, labelcolor=TEXT_COLOR, fontsize=8, loc="upper right")
        self.fig.tight_layout()
        self.canvas.draw()

    def animasikan_transisi(self, kurva_awal, kurva_akhir, langkah=1, total_langkah=16):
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

            if MODEL_TERMUAT:
                try:
                    sampel = pd.DataFrame([[su, sy, e, ro]], columns=['Su', 'Sy', 'E', 'Ro'])
                    jarak, indeks = model_grade.kneighbors(scaler.transform(sampel))
                    jarak_terdekat = jarak[0][0]
                    kandidat = df_grade.iloc[indeks[0]]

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
                            text="[!] Peringatan Anomali: Nilai input berada di luar rentang standar logam!"
                        )
                    else:
                        self.lbl_anomali.configure(text="")

                    teks_grade = "3 Rekomendasi Grade Standar Terdekat:\n"
                    for i, (_, row) in enumerate(kandidat.iterrows(), start=1):
                        ht_asli = row['Heat treatment'] if pd.notna(row['Heat treatment']) else "Tidak tercatat"
                        teks_grade += f" {i}. {row['Material']} ({row['Std']}) — Su: {row['Su']} MPa, Sy: {row['Sy']} MPa [{ht_asli}]\n"
                    self.lbl_grade.configure(text=teks_grade.strip())

                except Exception as ex:
                    self.lbl_ht.configure(text="Prediksi Heat Treatment: Error Model")
                    self.lbl_grade.configure(text=f"Detail: {ex}")
            else:
                self.lbl_ht.configure(text="Prediksi Heat Treatment: - (Jalankan training.py dulu)")
                self.lbl_grade.configure(text="Rekomendasi Grade Standar Terdekat:\n• File material_model.joblib belum ditemukan.")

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
            msgbox.showerror("Error Input", "Pastikan semua kotak diisi dengan angka yang valid.")


if __name__ == "__main__":
    app = MetalPredictorRetroApp()
    app.mainloop()