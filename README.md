**Metal Heat Treatment & Grade Prediction**
Aplikasi web dan desktop GUI yang kami buat ini memiliki tujuan **_untuk menyelesaikan projek akhir kami pada mata kuliah Algoritma dan Pemograman yang diampu oleh Bapak Nanang Dwi Ardi, S.Si., M.T. dan Bapak Mohammad Dharul Asmawan, M.Si._**
Tetapi projek kami juga dirancang agar mampu **memprediksi jenis perlakuan panas logam, mendapatkan rekomendasi standar grade industri, serta memvisualisasikan kurva tegangan-regangan (σ – ϵ) secara instan hanya dari empat parameter uji tarik dasar: Tensile Strength (Su), Yield Strength (Sy), Modulus Young (E), dan densitas (ρ).**
Dengan **fitur utama**, sebagai berikut:
1. Memberikan **tiga rekomendasi 3 material terdekat** secara instan _dengan memprediksikan heat treatment logam tersebut._
2. Menampilkan **kurva tegangan-regangan (stress-strain surve)** _berdasarkan parameter sifat fisis logam yang diinputkan_
3. Memberikan **akses ke pengguna untuk dapat mengeksplorasi data set fisis logam** berbagai jenis yang dapat diinputkan
4. Berisikan **landasan teori**, berupa jurnal yang kami dijadikan acuan  untuk membuat projek ini.
5. Berisikan **flowchart tahapan pengerjaan projek.**
6. Tersedia juga **versi desktop mandiri (appgui.exe) yang _dapat diunduh langsung_** melalui antarmuka web.

**Teknologi yang digunakan:**
1. **Bahasa Pemograman:** **_Python_**
2. **Backend web:** _**Flask**_
3. **Desktop GUI:** **_Tkinter/CustomTkinter & PyInstaller_**
4. **Machine Learning:** **_Scikit-Learn (RandomForestClassifier, StandardScaler, Dan NearestNeighbors), Pandas, Numpy, dan Joblib_**
5. **Visualisasi Data:** **_Matplotlib_**

**Arsitektur Machine Learning & Data Procesiing:**
1. **Data Preprocessing & Scaling:** Pembersihan data mentah (*missing values* & duplikasi pada `Materials_Cleaned.csv`), *label encoding* kelas perlakuan panas, pembagian *train-test split*, serta standardisasi fitur numerik menggunakan **`StandardScaler`** (`scikit-learn`).
* **Klasifikasi Perlakuan Panas (*Heat Treatment*):** Menggunakan algoritma **`RandomForestClassifier` (`n_estimators=200`)** dari `scikit-learn` (ensambel 200 pohon keputusan) untuk memprediksi kategori perlakuan panas secara stabil dan akurat.
* **Rekomendasi Grade Material:** Menggunakan pencarian kemiripan jarak (*Nearest Neighbors* / *Euclidean Distance*) pada ruang fitur ternormalisasi untuk menemukan 3 standar *grade* logam paling mendekati input pengguna.
* **Serialisasi Model:** Model terlatih beserta objek *scaler* dan *encoder* disimpan ke dalam berkas **`material_model.joblib`** menggunakan `joblib` untuk inferensi cepat di sisi server web maupun desktop GUI.

**Tim Pengembang:**
1. Az-zahra Cahaya Mentari (2606215) [@HangSera]
2. Dinantya Quiniko (2607760) [@quiniko0]
3. Khaerunnisa Rachman (2603358) [@run-010106]
