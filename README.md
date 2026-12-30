# Klasifikasi Pilihan Metode Kontrasepsi pada Perempuan Menikah di Indonesia

Proyek kelompok mata kuliah **Pemelajaran Mesin** (Semester Ganjil 2026/2027, dosen: Mustikasari).
Model klasifikasi tiga kelas untuk membantu perencana program Keluarga Berencana (KB) melihat kelompok yang cenderung tidak memakai kontrasepsi, sehingga penyuluhan lebih tepat sasaran. Hasilnya untuk analisis kelompok, **bukan** keputusan tentang individu.

## Anggota

|            Nama            |      NIM     |
|----------------------------|--------------|
| Dwiyanti Annisa Suangga    | 60200124004  |
| Miftahul Rahmah            | 60200124023  |
| Nur Faidah Rahmah          | 60200124046  |
| Maharani Sausan Salsabilah | 60200124012  |
| Nurul Mutmainnah Musfi     | 60200124061  |

## Ringkasan

| Hal | Isi |
|-----|-----|
| Tugas | Klasifikasi 3 kelas: 1 = tidak memakai, 2 = jangka panjang, 3 = jangka pendek |
| Dataset | *Contraceptive Method Choice* (Lim, 1997), bagian dari Survei Prevalensi Kontrasepsi Nasional Indonesia 1987 |
| URL | https://archive.ics.uci.edu/dataset/30 |
| Lisensi | CC BY 4.0 |
| Tanggal unduh | 9 Desember 2026 |
| Ukuran | 1.473 baris, 9 fitur (1.178 latih, 295 uji; hold-out 20% *stratified*) |
| Model final | SVC kernel RBF (C=5,0; gamma=scale) dalam `Pipeline` bersama pra-pemrosesan |
| Metrik utama | F1-makro; pendukung: *recall* kelas 1 dan *balanced accuracy* |
| Hasil uji | F1-makro 0,5499 (CI 95%: 0,4883–0,6068) dibanding baseline 0,1995 |
| Kunci acak | `random_state=42` di semua langkah |

Model hanya mengenali sekitar separuh perempuan yang tidak memakai kontrasepsi (*recall* kelas 1 = 0,49). Keterbatasan lengkap ada di laporan.

## Struktur repositori

```
nama-kelompok-ml/
├── README.md
├── requirements.txt
├── data/                      # cmc.data (diunduh otomatis oleh notebook)
├── notebooks/
│   └── proyek_ml.ipynb
├── models/                    # dibuat oleh notebook
│   ├── model_final.joblib     # dibutuhkan aplikasi
│   ├── feature_info.json      # dibutuhkan aplikasi
│   └── versions.txt           # versi pustaka saat model dibuat
├── app/
│   └── app.py                 # aplikasi demo Streamlit
├── results/
│   ├── experiments.csv
│   └── permutation_importance.png
└── docs/                      # laporan, poster, slide, pernyataan kontribusi
```

## Cara menjalankan

Prasyarat: Python 3.10 atau lebih baru.

**1. Siapkan lingkungan** (dari akar repositori)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Model disimpan dengan `joblib`, jadi versi scikit-learn saat menjalankan aplikasi harus sama dengan saat model dibuat. Lihat `models/versions.txt`.

**2. Jalankan notebook** `notebooks/proyek_ml.ipynb` dengan *Restart & Run All*. Notebook mengunduh data ke `data/`, melatih dan membandingkan model, lalu menulis `models/`, `results/experiments.csv`, dan `results/permutation_importance.png`.
Waktu eksekusi di CPU: [ISI menit].

Catatan: jika notebook dijalankan dari folder `notebooks/`, folder `models/` dan `results/` terbentuk di dalamnya. Pindahkan keduanya ke akar repositori sebelum menjalankan aplikasi.

**3. Jalankan aplikasi demo** (dari akar repositori)

```bash
streamlit run app/app.py
```

Aplikasi terbuka di `http://localhost:8501`. Aplikasi hanya memuat `models/model_final.joblib` dan `models/feature_info.json`, tanpa melatih ulang.

Input di luar rentang data (umur 16–49 tahun, jumlah anak 0–16) ditolak dengan pesan galat. Peringatan "keyakinan rendah" muncul bila probabilitas tertinggi di bawah 50%.

## Peta diagram alur ke notebook

Diagram alur ada di poster dan laporan (Gambar 5). Setiap kotak dapat ditelusuri ke bagian notebook berikut.

| Kotak diagram | Bagian notebook | Sel atau fungsi |
|---|---|---|
| 1. Ambil data | a2. Profil dan Eksplorasi Dataset | pengunduhan `cmc.data` menjadi `df` |
| 2. Periksa dan bersihkan | a2 | pemeriksaan nilai hilang, duplikat, IQR dan Z-score |
| 3. Bagi data | b1. Rancangan Pipeline | `train_test_split(test_size=0.20, stratify=y)` |
| 4. Siapkan data | b1 | `preprocessor_scaled` (`ColumnTransformer`) |
| 5. Latih dan pilih model | b2 dan b3 | validasi silang 10-fold; `GridSearchCV` |
| 6. Ujian akhir | b4. Evaluasi pada Data Uji | `final_model.predict(X_test)`; *bootstrap* 1.000 kali |
| 7. Pakai model | b4 (lanjutan) dan `app/app.py` | `models/model_final.joblib` dipanggil aplikasi |

## Uji keterbacaan diagram

Diagram diuji pada dua orang non-TI. Umpan balik dan perubahannya:

| Penguji | Yang membingungkan | Perubahan |
|---|---|---|
| Penguji 1 (non-TI) | Alasan 48 baris kembar dipertahankan (kotak 2) belum jelas; maksud "ubah pilihan menjadi kode" (kotak 4) kurang terbayang | Ditambah keterangan bahwa baris kembar wajar pada data survei, dan contoh arti kode di catatan bawah |
| Penguji 2 (non-TI) | Istilah SVC (kotak 5) dan acuan 0,20 (kotak 6) belum cukup jelas untuk menilai skor 0,55 | Ditambah penjelasan satu baris tentang arti SVC dan fungsi acuan 0,20 sebagai pembanding dasar |

## Ringkasan eksperimen

Rincian lengkap ada di `results/experiments.csv`. Nilai CV adalah rerata ± simpangan baku F1-makro, validasi silang 10-fold pada data latih.

| ID | Model | F1-makro CV |
|---|---|---|
| E01 | Baseline (Dummy) | 0,1995 ± 0,0015 |
| E02 | Logistic Regression | 0,5012 ± 0,0375 |
| E03 | Random Forest | 0,4923 ± 0,0330 |
| E04 | HistGradientBoosting | 0,4861 ± 0,0508 |
| E05 | SVC (RBF) | 0,5240 ± 0,0509 |
| E06 | HistGradientBoosting (tuned) | 0,5256 ± 0,0303 |
| E07 | Random Forest (tuned) | 0,5329 ± 0,0551 |
| **E08** | **SVC (tuned), model final** | **0,5342 ± 0,0558** (uji: 0,5499) |

Selisih antarmodel tidak signifikan secara statistik (uji Wilcoxon pada skor per *fold*). Model final dipilih berdasarkan skor CV tertinggi, ditetapkan sebelum melihat data uji.

## Berkas dokumen

Semua ada di `docs/`: laporan (`Laporan_Kontrasepsi_kelompok_6`), poster A3, slide, video demo cadangan, dan pernyataan kontribusi (termasuk penggunaan alat bantu AI generatif).

## Referensi

- Lim, T. (1997). *Contraceptive Method Choice* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/30
- Pedregosa, F., dkk. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
