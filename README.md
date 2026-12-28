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
