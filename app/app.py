"""Web app analisis sentimen ulasan Coursera.

Cara menjalankan dari folder proyek:  streamlit run app/app.py
"""
import html
import re

import pandas as pd
import streamlit as st

from model_sentimen import (FOLDER_MODEL, MAKS_TOKEN, NAMA_KELAS, PEMISAH_KATA, PILIHAN_MODEL,
                            bersihkan, jelaskan, muat_model)

st.set_page_config(page_title="Sentimen Ulasan Coursera", page_icon="💬", layout="wide")

# Tiap kelas punya ikon dan nama selain warna, supaya tetap terbaca tanpa melihat warna.
WARNA = {"negatif": "#d03b3b", "netral": "#c98500", "positif": "#2a78d6"}
IKON = {"negatif": "▼", "netral": "●", "positif": "▲"}
WARNA_DUKUNG, WARNA_TENTANG = "#0a8f1f", "#7a5cf0"

CONTOH = {
    "Positif": "Excellent course! The instructor explains every concept clearly and the assignments are fun.",
    "Negatif": "Waste of time. The videos are outdated and nobody answers questions in the forum.",
    "Campuran": "The content is okay, but the assignments are confusing and some videos are too long.",
    "Negasi": "This course is not good. I would not recommend it to anyone.",
}


# ----------------------------------------------------------------------- cache
# cache_resource: model dimuat sekali lalu dipakai bersama oleh semua pengunjung.
@st.cache_resource(show_spinner="Memuat model...")
def ambil_model(nama):
    return muat_model(nama)


# cache_data: LIME lambat, jadi hasil untuk ulasan yang sama disimpan.
@st.cache_data(show_spinner="Menghitung penjelasan LIME...", max_entries=50)
def ambil_penjelasan(nama, teks):
    return jelaskan(ambil_model(nama), teks)


# -------------------------------------------------------------------- tampilan
def baris_batang(label, nilai, teks_nilai, warna):
    """Satu batang mendatar. nilai antara 0 dan 1."""
    return (
        '<div style="display:flex;align-items:center;gap:10px;margin:6px 0">'
        f'<div style="width:96px;flex:none">{label}</div>'
        '<div style="flex:1;height:14px;border-radius:4px;background:rgba(128,128,128,.18)">'
        f'<div style="width:{nilai * 100:.1f}%;height:14px;border-radius:4px;background:{warna}"></div></div>'
        f'<div style="width:58px;flex:none;text-align:right;font-variant-numeric:tabular-nums">{teks_nilai}</div>'
        '</div>'
    )


def label_kelas(kelas):
    return f'<span style="color:{WARNA[kelas]}">{IKON[kelas]}</span> {kelas}'


def tampilkan_prediksi(nama, peluang):
    kelas = NAMA_KELAS[int(peluang.argmax())]
    with st.container(border=True):
        st.markdown(f"**{nama}**")
        st.html(f'<div style="font-size:1.7rem;font-weight:600">{label_kelas(kelas)}</div>')
        st.html("".join(baris_batang(label_kelas(k), p, f"{p:.1%}", WARNA[k])
                        for k, p in zip(NAMA_KELAS, peluang)))


def sorot_kata(teks, bobot):
    """Memberi latar pada kata penting. Garis utuh = mendukung, garis putus = menentang."""
    terbesar = max((abs(b) for b in bobot.values()), default=0) or 1
    potongan = []
    for bagian in re.split(f"({PEMISAH_KATA})", teks):
        aman = html.escape(bagian)  # teks pengguna tidak boleh dibaca sebagai HTML
        if bagian in bobot:
            b = bobot[bagian]
            warna, garis = (WARNA_DUKUNG, "solid") if b > 0 else (WARNA_TENTANG, "dashed")
            pekat = format(int(30 + 70 * abs(b) / terbesar), "02x")  # makin penting makin pekat
            aman = (f'<span style="background:{warna}{pekat};border-bottom:3px {garis} {warna};'
                    f'border-radius:3px;padding:1px 3px">{aman}</span>')
        potongan.append(aman)
    return f'<div style="line-height:2.1;font-size:1.05rem">{"".join(potongan)}</div>'


def tampilkan_penjelasan(hasil):
    kelas = NAMA_KELAS[hasil["kelas"]]
    bobot = dict(hasil["bobot"])
    st.html(
        f'<div>Prediksi yang dijelaskan: <b>{label_kelas(kelas)}</b> &nbsp;|&nbsp; '
        f'<span style="border-bottom:3px solid {WARNA_DUKUNG}">+ mendukung</span> &nbsp; '
        f'<span style="border-bottom:3px dashed {WARNA_TENTANG}">− menentang</span></div>'
    )
    st.html(sorot_kata(hasil["teks"], bobot))

    terbesar = max((abs(b) for b in bobot.values()), default=0) or 1
    kiri, kanan = st.columns(2)
    for kolom, judul, tanda in [(kiri, "Kata yang mendukung", 1), (kanan, "Kata yang menentang", -1)]:
        isi = [(k, b) for k, b in bobot.items() if b * tanda > 0]
        with kolom:
            st.markdown(f"**{judul}**")
            if isi:
                warna = WARNA_DUKUNG if tanda > 0 else WARNA_TENTANG
                st.html("".join(baris_batang(html.escape(k[:14]), abs(b) / terbesar, f"{b:+.3f}", warna)
                                for k, b in isi))
            else:
                st.caption("Tidak ada.")
    st.caption(
        f"Bobot adalah perkiraan pengaruh kata terhadap probabilitas kelas {kelas}. "
        f"Kecocokan LIME dengan model (R²): {hasil['r2']:.2f}. Makin dekat ke 1, makin bisa dipercaya. "
        "LIME memakai sampel acak, jadi bobotnya perkiraan, bukan nilai pasti."
    )


# ---------------------------------------------------------------- tab analisis
def pakai_contoh(teks):
    st.session_state.ulasan = teks


def periksa_masukan(teks):
    """Mengembalikan pesan kesalahan, atau None kalau teks bisa diproses."""
    if not teks:
        return "Ulasan masih kosong. Tulis ulasan atau pilih salah satu contoh."
    if not any(huruf.isalpha() for huruf in teks):
        return "Ulasan tidak berisi huruf, jadi tidak ada kata yang bisa dianalisis."
    return None


def tab_analisis():
    st.info("Tulis ulasan dalam **bahasa Inggris**. Kedua model hanya dilatih dengan ulasan berbahasa Inggris.")

    st.caption("Coba contoh:")
    for kolom, (nama, teks) in zip(st.columns(len(CONTOH)), CONTOH.items()):
        kolom.button(nama, on_click=pakai_contoh, args=(teks,), width="stretch")

    masukan = st.text_area("Ulasan kursus", key="ulasan", height=130, max_chars=10_000,
                           placeholder="Contoh: The lectures are clear, but the quizzes are too easy.")
    if st.button("Analisis", type="primary"):
        st.session_state.dianalisis = masukan  # diingat supaya hasil tidak hilang saat pindah model

    if "dianalisis" not in st.session_state:
        return
    teks = bersihkan(st.session_state.dianalisis)
    pesan = periksa_masukan(teks)
    if pesan:
        st.warning(pesan)
        return

    model = {nama: ambil_model(nama) for nama in PILIHAN_MODEL}
    if model["BiLSTM"].persen_dikenal(teks) < 0.5:
        st.warning("Lebih dari separuh kata tidak dikenal. Mungkin ulasan ini bukan bahasa Inggris, "
                   "jadi hasilnya tidak bisa diandalkan.")
    terpotong = [nama for nama, m in model.items() if m.bagian_terbaca(teks) != teks]
    if terpotong:
        st.warning(f"Ulasan terlalu panjang untuk {' dan '.join(terpotong)}. "
                   f"Hanya {MAKS_TOKEN} token pertama yang dibaca.")

    st.subheader("Hasil prediksi")
    if st.session_state.dianalisis != masukan:
        st.caption("Teks di kotak sudah berubah. Hasil di bawah untuk ulasan sebelumnya; tekan Analisis lagi.")
    st.markdown(f"> {teks[:200].replace('$', chr(92) + '$')}{'...' if len(teks) > 200 else ''}")
    peluang = {nama: m.prediksi([teks])[0] for nama, m in model.items()}
    for kolom, nama in zip(st.columns(len(model)), model):
        with kolom:
            tampilkan_prediksi(nama, peluang[nama])
    if len({p.argmax() for p in peluang.values()}) > 1:
        st.info("Kedua model berbeda pendapat. Biasanya ini terjadi pada ulasan yang isinya campuran.")
    st.caption("Kelas **netral** adalah yang paling lemah di kedua model. Lihat tab Perbandingan model.")

    st.subheader("Kenapa model menebak begitu?")
    pilihan = st.radio("Jelaskan model", list(model), index=1, horizontal=True)
    if st.button("Jelaskan dengan LIME"):
        st.session_state.minta_lime = (pilihan, teks)
    if st.session_state.get("minta_lime") == (pilihan, teks):
        tampilkan_penjelasan(ambil_penjelasan(pilihan, teks))


# ------------------------------------------------------------- tab perbandingan
def tab_perbandingan():
    hasil = pd.read_csv(FOLDER_MODEL / "hasil_test.csv", index_col=0)
    dasar = hasil.loc["Selalu positif"]

    st.subheader("Hasil di data test")
    kiri, kanan = st.columns(2)
    for kolom, judul, nama_kolom in [(kiri, "Akurasi", "akurasi"), (kanan, "Macro-F1", "macro_f1")]:
        with kolom:
            st.markdown(f"**{judul}**")
            st.html("".join(baris_batang(nama, nilai, f"{nilai:.1%}", "#7f8792")
                            for nama, nilai in hasil[nama_kolom].items()))
    st.markdown(
        f"Baseline **Selalu positif** menebak positif untuk semua ulasan. Akurasinya sudah "
        f"{dasar['akurasi']:.1%} karena sebagian besar ulasan memang positif, tetapi macro-F1-nya hanya "
        f"{dasar['macro_f1']:.1%}. Karena itu **macro-F1** (rata-rata F1 ketiga kelas) lebih adil dipakai "
        "untuk membandingkan model."
    )

    nama_kolom = {"akurasi": "Akurasi", "macro_f1": "Macro-F1",
                  **{f"f1_{k}": f"F1 {IKON[k]} {k}" for k in NAMA_KELAS}, "ms_per_ulasan": "ms/ulasan (GPU)"}
    tabel = hasil[list(nama_kolom)].rename(columns=nama_kolom)
    tabel.index.name = "Model"
    persen = [k for k in tabel.columns if k != "ms/ulasan (GPU)"]
    tabel["ms/ulasan (GPU)"] = [f"{x:.2f}" if pd.notna(x) else "-" for x in tabel["ms/ulasan (GPU)"]]
    st.dataframe(tabel.style.format("{:.1%}", subset=persen))

    f1_netral = hasil.drop(index="Selalu positif")["f1_netral"]
    st.warning(
        "**Kelas netral paling lemah.** F1 netral: "
        + ", ".join(f"{nama} {nilai:.1%}" for nama, nilai in f1_netral.items())
        + ". Data netral (bintang 3) hanya sekitar 5% dan isinya sering campuran pujian dan keluhan, "
          "sehingga mudah tertukar dengan positif atau negatif."
    )

    st.subheader("Confusion matrix")
    st.image(str(FOLDER_MODEL / "confusion_matrix.png"), width="stretch")
    st.caption("Tiap baris adalah label asli dan jumlahnya 1 (bisa selisih sedikit karena pembulatan). Diagonal menunjukkan bagian yang ditebak benar.")


# --------------------------------------------------------------------- halaman
st.title("Analisis Sentimen Ulasan Coursera")
st.write("Membandingkan BiLSTM (dilatih dari nol) dan DistilBERT (fine-tuning) untuk menebak sentimen ulasan kursus.")

analisis, perbandingan = st.tabs(["Analisis ulasan", "Perbandingan model"])
for tab, isi in [(analisis, tab_analisis), (perbandingan, tab_perbandingan)]:
    with tab:
        try:
            isi()
        except (FileNotFoundError, OSError) as galat:
            st.error(f"File model tidak ditemukan. Periksa folder `{FOLDER_MODEL}`.\n\nDetail: {galat}")
