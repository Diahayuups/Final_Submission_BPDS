# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan

## Business Understanding

**Jaya Jaya Institut** merupakan salah satu institusi pendidikan tinggi yang telah berdiri sejak tahun 2000 dan berhasil mencetak banyak lulusan bereputasi baik. Meskipun demikian, institusi ini menghadapi tantangan serius berupa **tingginya tingkat *dropout*** (mahasiswa yang tidak menyelesaikan pendidikannya). Dari total **4.424 mahasiswa** pada data historis, sebanyak **1.421 mahasiswa (32,12%)** mengalami *dropout*, **2.209 mahasiswa (49,93%)** lulus (*graduate*), dan **794 mahasiswa (17,95%)** masih berstatus aktif (*enrolled*).

Tingginya angka *dropout* berdampak langsung pada reputasi institusi, efektivitas proses belajar-mengajar, serta keberlanjutan operasional kampus. Oleh karena itu, Jaya Jaya Institut membutuhkan sistem **deteksi dini (*early warning system*)** serta **business dashboard** untuk memantau performa mahasiswa dan memberikan bimbingan khusus secepat mungkin kepada mahasiswa yang berisiko tinggi *dropout*.

### Permasalahan Bisnis
1. **Tingginya angka *dropout* (32,12%)**: Hampir 1 dari 3 mahasiswa gagal menyelesaikan studi hingga lulus.
2. **Belum adanya pemetaan faktor risiko secara terukur**: Manajemen perlu mengetahui faktor finansial, akademik, dan demografis mana yang paling dominan memicu *dropout* serta program studi mana yang paling rentan.
3. **Ketiadaan sistem deteksi dini untuk mahasiswa aktif (`Enrolled`)**: Dari 794 mahasiswa aktif saat ini, institusi belum memiliki alat prediktif untuk mengidentifikasi secara objektif siapa saja yang paling membutuhkan bimbingan khusus sebelum terlambat.

### Cakupan Proyek
1. **Exploratory Data Analysis (EDA) & Pemahaman Data**: Menganalisis 4.424 data mahasiswa pada 36 fitur (akademik semester 1–2, finansial, demografi, program studi, dan makroekonomi) untuk mengidentifikasi pola utama penyebab *dropout*.
2. **Pemodelan Machine Learning (*Early Warning System*)**: Membangun dan mengevaluasi beberapa model klasifikasi (Logistic Regression, Random Forest, Gradient Boosting, dan HistGradientBoosting) menggunakan *5-Fold Stratified Cross-Validation* dan *Hyperparameter Tuning* untuk memprediksi probabilitas risiko *dropout* mahasiswa.
3. **Pembuatan Business Dashboard (Tableau Public)**: Merancang dashboard interaktif menggunakan dataset bersih yang telah dilengkapi label terbaca manusia dan skor prediksi risiko (`data/students_dashboard_clean.csv`) untuk memonitor performa mahasiswa secara menyeluruh.
4. **Pengembangan & Deployment Prototype Streamlit**: Membangun aplikasi web interaktif (`app.py`) dengan fitur prediksi individu (beserta rekomendasi tindakan otomatis), prediksi massal (*batch CSV screening*), dan ringkasan cohort aktif (`Enrolled`), lalu men-deploy-nya ke **Streamlit Community Cloud**.
5. **Penyusunan Kesimpulan & Rekomendasi Action Items**: Merumuskan langkah strategis berbasis data yang dapat langsung dieksekusi oleh pihak manajemen dan dosen wali Jaya Jaya Institut.

### Persiapan

**Sumber data:**
Dataset *Students' Performance* dari repositori resmi Dicoding:
- [Students' Performance Dataset (Dicoding)](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md)
- Disimpan secara lokal pada `data/data.csv` (4.424 baris, 37 kolom) dan hasil olahan bersih untuk dashboard pada `data/students_dashboard_clean.csv`.

**Setup environment:**
```bash
# 1. Buat dan aktifkan virtual environment (opsional namun disarankan)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 2. Install seluruh library yang dibutuhkan
pip install -r requirements.txt
```

## Business Dashboard

Dashboard bisnis dibuat menggunakan **Tableau Public** dengan sumber data `data/students_dashboard_clean.csv` agar manajemen Jaya Jaya Institut dapat memantau performa mahasiswa dan faktor risiko *dropout* secara interaktif.

**Komponen utama yang ditampilkan pada dashboard:**
1. **Executive KPI Cards**: Total mahasiswa (4.424), tingkat *dropout* keseluruhan (32,1%), tingkat kelulusan (49,9%), serta jumlah mahasiswa aktif (`Enrolled`) berisiko tinggi (`High Risk`: 313 mahasiswa).
2. **Analisis Faktor Finansial**: Perbandingan *dropout rate* berdasarkan ketepatan pembayaran SPP (`Tuition Status`: 86,6% pada penunggak vs 24,7% lancar), status utang (`Debtor`: 62,0% vs 28,3%), dan penerima beasiswa (`Scholarship`: 12,2% vs 38,7%).
3. **Analisis Performa Akademik Semester 1 & 2**: Perbandingan rata-rata mata kuliah/unit lulus (*approved*) dan nilai (*grade*) antar status mahasiswa.
4. **Ranking Dropout per Program Studi**: Grafik batang horizontal terurut yang menyoroti program studi dengan *dropout* tertinggi (seperti *Equinculture*, *Informatics Engineering*, dan *Management Evening*) beserta jumlah populasinya (`n`).
5. **Profil Demografi & Pemantauan Mahasiswa Aktif (`Enrolled`)**: Distribusi risiko *dropout* berdasarkan usia, gender, waktu kuliah (pagi vs malam), serta pemetaan segmen risiko (`High Risk`, `Medium Risk`, `Low Risk`) untuk cohort aktif.

- **Link Dashboard Tableau Public:** [Jaya Jaya Institut - Student Dropout Monitoring Dashboard](https://public.tableau.com/app/profile/diah.ayu.puspasari/viz/JayaJayaInstitut-StudentDropoutMonitoringDashboard/JayaJayaInstitutStudentDropoutPerformanceMonitoringDashboard)
- **Screenshot Dashboard:** Dilampirkan pada folder submission dengan nama file `diahapsss-dashboard.png`.

## Menjalankan Sistem Machine Learning

Prototype sistem deteksi dini *dropout* dibangun menggunakan **Streamlit** (`app.py`) dengan model terbaik hasil pelatihan di `notebook.ipynb`, yaitu **Tuned Gradient Boosting Classifier** (`model/dropout_model.joblib`).

**Ringkasan Performa Model pada Test Set (20% Holdout):**
| Metrik Evaluasi | Skor |
| :--- | :---: |
| **ROC-AUC** | **0.9714** |
| **PR-AUC** | **0.9709** |
| **Accuracy** | **93.25%** |
| **Precision (Dropout)** | **90.94%** |
| **Recall (Dropout)** | **91.90%** |
| **F1-Score (Dropout)** | **91.42%** |

**Fitur Utama Aplikasi Prototype:**
- **Prediksi Individu**: Memasukkan data akademik semester 1–2, kondisi finansial, dan profil mahasiswa (atau memilih profil contoh di sidebar) untuk mendapatkan skor probabilitas risiko *dropout*, kategori risiko (`High` / `Medium` / `Low`), indikator penyebab, serta rekomendasi bimbingan otomatis.
- **Prediksi Massal (Batch CSV)**: Mengunggah file CSV daftar mahasiswa untuk melakukan *screening* massal dan mengunduh daftar prioritas bimbingan dalam format `.csv`.
- **Ringkasan Cohort Aktif (`Enrolled`)**: Memantau distribusi risiko pada 794 mahasiswa aktif saat ini.

**Cara Menjalankan Prototype Secara Lokal:**
```bash
# Pastikan dependencies sudah terinstall
pip install -r requirements.txt

# Jalankan aplikasi Streamlit
streamlit run app.py
```

Setelah perintah dijalankan, aplikasi dapat diakses melalui browser pada alamat `http://localhost:8501`.

- **Link Prototype (Streamlit Community Cloud):** `[TEMPATKAN LINK STREAMLIT COMMUNITY CLOUD ANDA DI SINI]`

## Conclusion

Berdasarkan keseluruhan proses analisis data (*EDA*) dan pemodelan *machine learning* terhadap 4.424 mahasiswa Jaya Jaya Institut, diperoleh kesimpulan utama sebagai berikut:

1. **Tingkat *Dropout* Sangat Tinggi**: Sebesar **32,12% (1.421 mahasiswa)** mengalami *dropout*. Permasalahan ini tidak merata, melainkan terkonsentrasi tajam pada kelompok mahasiswa dengan kendala akademik tahun pertama dan kendala finansial.
2. **Performa Akademik Tahun Pertama adalah Prediktor Terkuat**: Jumlah unit lulus dan nilai pada Semester 1 & 2 (beserta rasio kelulusan `Approval_rate_2nd_sem` dan `Total_approved_units`) memiliki korelasi negatif terkuat terhadap *dropout* (`r = -0,65` pada unit lulus Semester 2). Mahasiswa *dropout* rata-rata hanya meluluskan **2,55 unit** di Semester 1 dan **1,94 unit** di Semester 2, jauh tertinggal dari mahasiswa lulus (**6,23** dan **6,18 unit**).
3. **Kendala Finansial Memicu Risiko Ekstrem**: Mahasiswa yang **menunggak SPP (`Tuition_fees_up_to_date = 0`)** memiliki tingkat *dropout* **86,6%** (vs 24,7% bagi yang lancar), dan mahasiswa berstatus **Debtor** memiliki *dropout* **62,0%**. Sebaliknya, **penerima beasiswa** menunjukkan daya tahan sangat tinggi dengan tingkat kelulusan **76,0%** dan *dropout* hanya **12,2%**.
4. **Segmen Demografi & Program Studi Rentan**: Risiko *dropout* jauh lebih tinggi pada mahasiswa **kelas malam (42,9% vs 30,8%)**, **laki-laki (45,1% vs 25,1%)**, mahasiswa yang mendaftar di **usia lebih dewasa (median 23 tahun vs 19 tahun)**, serta program studi berpopulasi besar seperti **Equinculture (55,3%)**, **Informatics Engineering (54,1%)**, dan **Management Evening (50,7%)**.
5. **Hasil Deteksi Dini pada Mahasiswa Aktif (`Enrolled`)**: Model **Tuned Gradient Boosting** (ROC-AUC **0,9714**, Recall *Dropout* **91,90%**) berhasil memetakan 794 mahasiswa aktif ke dalam **313 mahasiswa High Risk (`>= 70%`)**, **129 mahasiswa Medium Risk (`40–69%`)**, dan **352 mahasiswa Low Risk (`< 40%`)**, sehingga tim akademik memiliki daftar prioritas intervensi yang konkret dan siap ditindaklanjuti.

### Rekomendasi Action Items

Berikut adalah rekomendasi langkah strategis yang dapat segera dijalankan oleh Jaya Jaya Institut untuk menurunkan angka *dropout*:

- **Implementasi Early Warning System Berbasis Model di Akhir Semester 1 & 2**: Gunakan aplikasi Streamlit (*batch screening*) setiap selesai evaluasi semester untuk menandai mahasiswa dengan `Approval Rate < 50%` atau probabilitas risiko `>= 70%`, lalu wajibkan sesi bimbingan 1-on-1 bersama dosen wali dalam 7 hari kerja.
- **Intervensi Proaktif untuk 313 Mahasiswa Aktif (`Enrolled`) Berisiko Tinggi**: Segera tindak lanjuti 313 mahasiswa *High Risk* yang teridentifikasi saat ini melalui asesmen akademik dan finansial sebelum masa registrasi semester berikutnya dimulai.
- **Program Restrukturisasi Pembayaran SPP & Perluasan Beasiswa Tepat Sasaran**: Mengingat 86,6% penunggak SPP berakhir *dropout* sedangkan penerima beasiswa memiliki *dropout* hanya 12,2%, kampus perlu menyediakan skema cicilan fleksibel, notifikasi dini sebelum tunggakan menumpuk, serta kuota beasiswa/keringanan biaya bagi mahasiswa berpotensi akademik baik yang terdampak kendala finansial.
- **Penguatan Bimbingan Akademik & *Peer Tutoring* pada Program Studi Prioritas**: Fokuskan kelas tambahan, evaluasi kurikulum, dan pendampingan praktikum pada program studi berpopulasi besar dengan tingkat *dropout* tinggi (*Informatics Engineering*, *Management Evening*, *Equinculture*, dan *Basic Education*).
- **Dukungan Fleksibel untuk Mahasiswa Kelas Malam & Usia Dewasa**: Karena mahasiswa kelas malam (42,9% *dropout*) dan usia `>= 26` tahun cenderung bekerja sambil kuliah, sediakan materi ajar asinkron (rekaman perkuliahan/LMS), jadwal konsultasi daring di luar jam kerja, serta opsi beban SKS adaptif agar mereka tetap mampu menyelesaikan studi.
- **Monitoring Berkala melalui Business Dashboard**: Integrasikan pembaruan data semesteran ke dalam dashboard Tableau Public agar pimpinan fakultas dan kaprodi dapat mengevaluasi efektivitas program intervensi dan memantau tren penurunan *dropout* dari semester ke semester.
