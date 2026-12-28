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
