"""Memuat BiLSTM dan DistilBERT hasil training, lalu memakainya untuk prediksi.

File ini tidak berisi tampilan. Tampilannya ada di app.py.
Pemrosesan teks harus sama persis dengan notebook 01 dan 02. Kalau berbeda,
model menerima masukan yang tidak pernah dilihatnya saat training.
"""
import html
import json
import os
import re
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------------------------------------------------------------- lokasi model
# Bisa diganti lewat environment variable tanpa mengubah kode.
# LOKASI_DISTILBERT boleh berupa folder, atau nama repo Hugging Face
# ("nama_akun/nama_model") karena from_pretrained menerima keduanya.
FOLDER_MODEL = Path(os.environ.get("FOLDER_MODEL", Path(__file__).resolve().parent.parent / "model"))
LOKASI_DISTILBERT = os.environ.get("LOKASI_DISTILBERT", str(FOLDER_MODEL / "distilbert"))

NAMA_KELAS = ["negatif", "netral", "positif"]
MAKS_TOKEN = 128


# --------------------------------------------- pemrosesan teks (dari notebook)
def bersihkan(teks):
    """Sama dengan notebook 01."""
    teks = html.unescape(str(teks))
    teks = re.sub(r"</?(?:p|br|b|i|a|div|span|li|ul|ol)\b[^>]*>", " ", teks, flags=re.I)  # tag HTML asli saja
    teks = re.sub(r"https?://\S+", " ", teks)
    teks = re.sub(r"[\x00-\x1f\x7f-\x9f\ufffd]", " ", teks)  # karakter kontrol / rusak
    return re.sub(r"\s+", " ", teks).strip()


POLA_KATA = r"\w+(?:'\w+)?|[!?]"


def pecah_kata(teks):
    """Sama dengan notebook 02."""
    return re.findall(POLA_KATA, teks.lower())


class BiLSTM(nn.Module):
    """Sama dengan notebook 02. Susunannya harus sama supaya bobotnya bisa dimuat."""

    def __init__(self, ukuran_kosakata, dim_embed=128, dim_hidden=128, jumlah_kelas=3, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(ukuran_kosakata, dim_embed, padding_idx=0)
        self.lstm = nn.LSTM(dim_embed, dim_hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.keluaran = nn.Linear(dim_hidden * 2, jumlah_kelas)

    def forward(self, token, panjang):
        x = self.dropout(self.embedding(token))
        paket = pack_padded_sequence(x, panjang.cpu(), batch_first=True, enforce_sorted=False)
        # padding diisi -inf supaya tidak pernah terpilih oleh max pooling
        hasil, _ = pad_packed_sequence(self.lstm(paket)[0], batch_first=True, padding_value=float("-inf"))
        return self.keluaran(self.dropout(hasil.max(dim=1).values))


# ------------------------------------------------------------- pembungkus model
class ModelSentimen:
    """Bagian yang sama untuk kedua model: prediksi per batch."""

    def __init__(self, device="cpu"):
        self.device = device
        # Beberapa pengunjung bisa memakai model yang sama bersamaan.
        # Kunci ini membuat prediksi berjalan bergantian.
        self.kunci = threading.Lock()

    def prediksi(self, daftar_teks, ukuran_batch=32):
        """Daftar N teks -> array N x 3 berisi probabilitas negatif, netral, positif."""
        hasil = []
        with self.kunci, torch.no_grad():
            for i in range(0, len(daftar_teks), ukuran_batch):
                logit = self.hitung_logit(list(daftar_teks[i:i + ukuran_batch]))
                hasil.append(logit.float().softmax(-1).cpu().numpy())
        return np.concatenate(hasil) if hasil else np.empty((0, len(NAMA_KELAS)))


class ModelBiLSTM(ModelSentimen):
    def __init__(self, device="cpu"):
        super().__init__(device)
        self.kosakata = json.loads((FOLDER_MODEL / "kosakata.json").read_text(encoding="utf-8"))
        self.jaringan = BiLSTM(len(self.kosakata))
        self.jaringan.load_state_dict(torch.load(FOLDER_MODEL / "bilstm.pt", map_location="cpu"))
        self.jaringan.to(device).eval()  # eval() mematikan dropout

    def ke_angka(self, teks):
        return [self.kosakata.get(k, 1) for k in pecah_kata(teks)[:MAKS_TOKEN]] or [1]

    def hitung_logit(self, daftar_teks):
        urutan = [torch.tensor(self.ke_angka(teks)) for teks in daftar_teks]
        token = pad_sequence(urutan, batch_first=True).to(self.device)
        panjang = torch.tensor([len(u) for u in urutan])
        return self.jaringan(token, panjang)

    def bagian_terbaca(self, teks):
        """Potongan awal teks yang benar-benar dibaca model (128 kata pertama)."""
        kata = list(re.finditer(POLA_KATA, teks, flags=re.I))
        return teks if len(kata) <= MAKS_TOKEN else teks[:kata[MAKS_TOKEN - 1].end()]

    def persen_dikenal(self, teks):
        """Bagian kata yang ada di kosakata training. Rendah = mungkin bukan bahasa Inggris."""
        angka = self.ke_angka(teks)
        return sum(a != 1 for a in angka) / len(angka)


class ModelDistilBERT(ModelSentimen):
    def __init__(self, device="cpu"):
        super().__init__(device)
        self.tokenizer = AutoTokenizer.from_pretrained(LOKASI_DISTILBERT)
        self.jaringan = AutoModelForSequenceClassification.from_pretrained(LOKASI_DISTILBERT)
        self.jaringan.to(device).eval()

    def hitung_logit(self, daftar_teks):
        masukan = self.tokenizer(daftar_teks, truncation=True, max_length=MAKS_TOKEN,
                                 padding=True, return_tensors="pt")
        return self.jaringan(input_ids=masukan["input_ids"].to(self.device),
                             attention_mask=masukan["attention_mask"].to(self.device)).logits

    def bagian_terbaca(self, teks):
        """Potongan awal teks yang benar-benar dibaca model.

        128 token sudah termasuk [CLS] dan [SEP], jadi tersisa 126 untuk teks.
        Satu kata yang jarang bisa menjadi beberapa token.
        """
        with self.kunci:
            posisi = self.tokenizer(teks, add_special_tokens=False,
                                    return_offsets_mapping=True, verbose=False)["offset_mapping"]
        batas = MAKS_TOKEN - 2
        return teks if len(posisi) <= batas else teks[:posisi[batas - 1][1]]


PILIHAN_MODEL = {"BiLSTM": ModelBiLSTM, "DistilBERT": ModelDistilBERT}


def muat_model(nama, device="cpu"):
    return PILIHAN_MODEL[nama](device)


# ------------------------------------------------------------------------ LIME
PEMISAH_KATA = r"[^\w'’]+"  # tanda petik tidak memisahkan kata, jadi "don't" tetap satu kata
JUMLAH_SAMPEL = 500  # makin banyak makin stabil, tetapi makin lama


def jelaskan(model, teks, jumlah_kata=10, jumlah_sampel=JUMLAH_SAMPEL, seed=42):
    """Mencari kata yang paling memengaruhi prediksi model untuk satu ulasan.

    Cara kerja LIME: buat banyak salinan ulasan dengan kata yang dihapus acak,
    lihat perubahan probabilitasnya, lalu cocokkan model linear sederhana.
    Koefisien model linear itulah bobot tiap kata.
    """
    from lime.lime_text import LimeTextExplainer

    # Tanpa pemotongan ini, menghapus kata di awal akan menarik masuk kata
    # setelah batas 128 token yang sebenarnya tidak dibaca model.
    teks = model.bagian_terbaca(teks)
    kelas = int(model.prediksi([teks])[0].argmax())
    penjelas = LimeTextExplainer(class_names=NAMA_KELAS, split_expression=PEMISAH_KATA, random_state=seed)
    hasil = penjelas.explain_instance(teks, model.prediksi, labels=[kelas],
                                      num_features=jumlah_kata, num_samples=jumlah_sampel)
    return {
        "teks": teks,
        "kelas": kelas,
        "bobot": hasil.as_list(label=kelas),  # [(kata, bobot)], positif = mendukung prediksi
        "r2": float(hasil.score),  # 1 = model linear meniru model asli dengan sempurna
    }
