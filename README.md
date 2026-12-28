# Analisis Sentimen Ulasan Coursera: BiLSTM dan DistilBERT

Proyek Ujian Akhir Praktikum (UAP) Pembelajaran Mesin. Dua model deep learning dilatih untuk menebak sentimen ulasan kursus berbahasa Inggris (**negatif**, **netral**, atau **positif**), lalu dibandingkan dan dipakai dalam web app Streamlit.

## Deskripsi proyek

**Latar belakang.** Satu kursus online bisa punya ribuan ulasan, sehingga sulit dibaca satu per satu. Bintang saja juga belum menjelaskan kata mana yang membuat ulasan terasa baik atau buruk. Tantangan utamanya adalah data yang sangat timpang: sekitar 90% ulasan bernilai positif.

**Tujuan.**
1. Menebak sentimen ulasan ke dalam tiga kelas.
2. Membandingkan model yang dilatih dari nol (BiLSTM) dengan model pretrained yang di-fine-tune (DistilBERT).
3. Menjelaskan alasan tebakan dengan LIME.
4. Menyediakan web app untuk mencoba kedua model.

## Dataset

Sumber: [100k Coursera's Course Reviews Dataset (Kaggle)](https://www.kaggle.com/datasets/septa97/100k-courseras-course-reviews-dataset). File yang dipakai adalah `reviews.csv`. Data tidak disimpan di repository ini; cara menyiapkannya ada di bagian [Menyiapkan data](#menyiapkan-data).

Label dibuat dari jumlah bintang: 1-2 = negatif, 3 = netral, 4-5 = positif. Data mentah berisi 107.018 ulasan. Setelah teks dibersihkan dan duplikat dibuang, tersisa **99.280 ulasan** yang dibagi 80/10/10.

| Kelas | Train | Validasi | Test |
|---|---:|---:|---:|
| Negatif | 3.675 | 459 | 460 |
| Netral | 3.971 | 496 | 496 |
| Positif | 71.778 | 8.973 | 8.972 |
| **Total** | **79.424** | **9.928** | **9.928** |

## Instalasi

Dibuat dan dijalankan di Windows 11 dengan **Python 3.11.9** dan GPU NVIDIA RTX 4050. Jalankan perintah berikut di PowerShell dari folder utama proyek.

1. Buat lingkungan Python:

   ```powershell
   py -3.11 -m venv .venv
   ```

2. Pasang PyTorch. Untuk laptop dengan GPU NVIDIA:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
   ```

   Tanpa GPU, pakai versi CPU. Ini cukup untuk web app, tetapi tidak untuk melatih ulang:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
   ```

3. Pasang pustaka lainnya:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install transformers==5.27.1 numpy==2.4.6 pandas==3.1.2 scikit-learn==1.9.1 matplotlib==3.11.2 streamlit==1.69.0 lime==0.2.0.1 ipykernel==7.4.0 nbconvert==7.18.0
   ```

`app/requirements.txt` hanya untuk menjalankan web app di Linux tanpa GPU, jadi tidak dipakai pada langkah di atas.

### Menyiapkan data

Langkah ini diperlukan untuk menjalankan notebook, tetapi tidak untuk web app.

1. Unduh dataset dari [halaman Kaggle](https://www.kaggle.com/datasets/septa97/100k-courseras-course-reviews-dataset) (perlu akun Kaggle), lalu ekstrak file ZIP-nya.
2. Buat folder `dataset` di folder utama proyek, lalu salin `reviews.csv` ke dalamnya sehingga lokasinya menjadi `dataset/reviews.csv`.
3. Jalankan semua sel `01_persiapan_data.ipynb`. Notebook ini membuat `train.csv`, `val.csv`, dan `test.csv` di folder `data_bersih`.

### Bobot DistilBERT

**Bobot DistilBERT belum tersedia di repository ini, dan web app belum bisa berjalan tanpanya.** `model/distilbert/model.safetensors` dan `model/distilbert.pt` masing-masing sekitar 268 MB, melebihi batas 100 MB per file di GitHub. Web app hanya memerlukan file yang pertama. Saat ini ada dua cara mendapatkannya:

- minta kedua file dari pemilik proyek, lalu salin ke lokasi di atas, atau
- latih ulang: ubah `LATIH_ULANG = True` di `02_training_model.ipynb`, lalu jalankan semua sel (perlu GPU dan data dari langkah sebelumnya). Hasilnya masuk ke folder `model_latih_ulang`. Supaya web app memakainya, jalankan ini sebelum membuka app:

  ```powershell
  $env:FOLDER_MODEL = "model_latih_ulang"
  ```

## Menjalankan web app secara lokal

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py --server.port 8600 --server.address localhost
```

Buka http://localhost:8600. Tekan `Ctrl+C` di terminal untuk berhenti.

Port 8600 dipilih supaya tidak bertabrakan dengan app Streamlit lain, yang biasanya memakai 8501. Pembukaan pertama setelah laptop dinyalakan bisa memakan waktu lebih dari satu menit karena pustakanya besar.

Isi web app:
- **Analisis ulasan:** tulis ulasan atau pilih contoh, lalu lihat tebakan dan probabilitas dari kedua model. Tombol LIME menunjukkan kata yang mendukung dan menentang tebakan.
- **Perbandingan model:** tabel skor dan confusion matrix di data test.

## Menjalankan notebook

Buka folder ini di VS Code, pilih kernel `.venv`, lalu jalankan notebook sesuai urutan nomornya. Output semua notebook sudah tersimpan, jadi bisa dibaca tanpa dijalankan.

Yang bisa dijalankan dari isi repository ini:
- **Notebook 01:** setelah `reviews.csv` diunduh.
- **Notebook 02:** dengan `LATIH_ULANG = True` dan GPU. Dengan `False`, notebook ini memerlukan bobot DistilBERT dan `contoh_salah.csv`.
- **Notebook 03:** belum bisa, karena `contoh_salah.csv` dan lembar pelabelan manual ditahan sampai pelabelan selesai supaya jawabannya tidak bocor.
- **Notebook 04:** setelah bobot DistilBERT tersedia di `model/distilbert`.

## Deskripsi model

| | BiLSTM | DistilBERT |
|---|---|---|
| Cara melatih | Dari nol | Fine-tuning `distilbert-base-uncased` |
| Susunan | Embedding 128, LSTM dua arah 128, max pooling, dropout 0,4, lapisan keluaran | 6 lapisan Transformer dengan 12 attention head, lapisan klasifikasi |
| Jumlah parameter | 2.265.603 | 66.955.779 |
| Pengaturan | 5 epoch, batch 128, learning rate 0,002 | 2 epoch, batch 32, learning rate 0,00002 |
| Lama training | sekitar 36 detik per epoch | sekitar 509 detik per epoch |
| Macro-F1 validasi terbaik | 0,6725 | 0,7094 |

- **BiLSTM** membaca kata dari kiri ke kanan dan dari kanan ke kiri. Kosakatanya berisi 15.630 token dari data train.
- **DistilBERT** adalah versi ringkas dari BERT yang sudah mengenal bahasa Inggris, lalu disesuaikan dengan ulasan Coursera.

Kedua model memakai data, batas 128 token, dan bobot kelas yang sama: negatif 1,37, netral 1,32, positif 0,31. Bobot ini membuat kesalahan pada kelas yang jarang dihukum lebih berat. Bobot model yang disimpan berasal dari epoch dengan macro-F1 validasi terbaik.

## Hasil dan analisis

### Skor di data test

| Model | Akurasi | Macro-F1 | F1 negatif | F1 netral | F1 positif | ms/ulasan (GPU) |
|---|---:|---:|---:|---:|---:|---:|
| Selalu positif (baseline) | 0,9037 | 0,3165 | 0,0000 | 0,0000 | 0,9494 | - |
| BiLSTM | 0,9106 | 0,6519 | 0,6289 | 0,3646 | 0,9622 | 0,18 |
| **DistilBERT** | **0,9254** | **0,6969** | **0,7049** | **0,4159** | **0,9699** | 2,39 |

Sumber: `model/hasil_test.csv`.

- **Akurasi saja menyesatkan.** Baseline yang selalu menebak positif sudah mendapat akurasi 0,9037, tetapi macro-F1-nya hanya 0,3165. Karena itu macro-F1 menjadi ukuran utama.
- **DistilBERT unggul di semua skor**, dengan selisih terbesar pada kelas negatif dan netral.
- **BiLSTM jauh lebih ringan.** Parameternya sekitar 30 kali lebih sedikit dan prediksinya sekitar 13 kali lebih cepat di GPU.

### Seberapa berat kesalahannya

Sentimen punya urutan: negatif < netral < positif. Salah satu tingkat (misalnya netral ditebak positif) lebih ringan daripada salah dua tingkat (negatif ditebak positif).

| Model | Jumlah salah | Salah 1 tingkat | Salah 2 tingkat | MAE | MAE per kelas | QWK |
|---|---:|---:|---:|---:|---:|---:|
| Selalu positif (baseline) | 956 | 496 (51,9%) | 460 (48,1%) | 0,1426 | 1,0000 | 0,0000 |
| BiLSTM | 888 | 753 (84,8%) | 135 (15,2%) | 0,1030 | 0,3574 | 0,7141 |
| **DistilBERT** | **741** | **660 (89,1%)** | **81 (10,9%)** | **0,0828** | **0,2966** | **0,7842** |

Sumber: `03_analisis_kesalahan.ipynb`. MAE adalah rata-rata jarak kesalahan, makin kecil makin baik. "MAE per kelas" merata-ratakan MAE ketiga kelas dengan bobot sama. QWK mengukur kesesuaian yang memperhitungkan urutan kelas, makin dekat ke 1 makin baik.

DistilBERT bukan hanya lebih jarang salah. Kesalahan beratnya juga lebih sedikit: 81 dibanding 135 pada BiLSTM.

### Confusion matrix

![Confusion matrix BiLSTM dan DistilBERT](model/confusion_matrix.png)

Jumlah ulasan (baris = label asli, kolom = tebakan):

| Label asli | BiLSTM: negatif | netral | positif | DistilBERT: negatif | netral | positif |
|---|---:|---:|---:|---:|---:|---:|
| Negatif | 300 | 114 | 46 | 344 | 86 | 30 |
| Netral | 105 | 216 | 175 | 121 | 235 | 140 |
| Positif | 89 | 359 | 8.524 | 51 | 313 | 8.608 |

Kelas netral paling sulit. DistilBERT hanya menebak benar 235 dari 496 ulasan netral (47,4%), dan BiLSTM 216 (43,5%).

## Keterbatasan

- **Kelas netral lemah.** Datanya hanya sekitar 5%, dan ulasan bintang 3 sering mencampur pujian dengan keluhan.
- **Label berasal dari bintang, bukan dari isi teks.** Bintang dan isi ulasan bisa tidak sejalan.
- **Sebagian ulasan test hampir kembar dengan data train.** Ada 286 ulasan test (2,9%) yang hanya berbeda tanda baca, simbol, atau spasi dari ulasan di data train. Pengaruhnya kecil: tanpa ulasan itu, macro-F1 DistilBERT 0,6970 (semula 0,6969) dan BiLSTM 0,6517 (semula 0,6519).
- **Loss tidak mengenal urutan kelas.** Cross-entropy memperlakukan salah satu tingkat dan dua tingkat dengan cara yang sama.
- **LIME hanya perkiraan.** Hasilnya bergantung pada sampel acak. App menampilkan nilai R² untuk menunjukkan seberapa cocok penjelasan itu dengan model.
- **Hanya bahasa Inggris** dan ulasan kursus. Teks di atas 128 token dipotong.

## Saran pengembangan

- Menambah data netral, atau memeriksa ulang label ulasan bintang 3 secara manual.
- Membuang ulasan yang hampir kembar sebelum data dibagi.
- Mencoba loss ordinal yang menghukum kesalahan dua tingkat lebih berat.
- Menambah jumlah sampel LIME atau membandingkannya dengan metode penjelasan lain.

## Struktur folder

```text
.
├── 01_persiapan_data.ipynb        pembersihan, label, dan pembagian data
├── 02_training_model.ipynb        training dan evaluasi kedua model
├── 03_analisis_kesalahan.ipynb    analisis kesalahan dan metrik ordinal
├── 04_lime_dan_web_app.ipynb      penjelasan LIME dan web app
├── app/                           kode web app Streamlit
│   ├── .streamlit/config.toml     warna tampilan
│   ├── app.py                     tampilan
│   ├── model_sentimen.py          pemuatan model, prediksi, dan LIME
│   └── requirements.txt           pustaka untuk Linux tanpa GPU
└── model/                         hasil training
    ├── bilstm.pt                  bobot BiLSTM
    ├── kosakata.json              kosakata BiLSTM
    ├── distilbert/                konfigurasi dan tokenizer, tanpa bobot
    ├── hasil_test.csv             skor di data test
    ├── confusion_matrix.png       gambar confusion matrix
    └── riwayat_*.csv              riwayat training per epoch
```

Folder `dataset/` dan `data_bersih/` tidak ada di repository dan dibuat dengan mengikuti [Menyiapkan data](#menyiapkan-data).

## Live Demo

https://ulasancoursera-bagus.streamlit.app/

