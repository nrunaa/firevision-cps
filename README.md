# FireVision 🔥

Klasifikasi citra kebakaran hutan dengan transfer learning **MobileNetV2**, disajikan sebagai aplikasi web Streamlit.

Kebakaran hutan dan lahan terjadi hampir setiap tahun di Indonesia, dan pemantauannya masih banyak bergantung pada pengamatan manual. FireVision membantu mengenali kondisi hutan dari **satu foto**: ada api (**Fire**), ada asap tanpa api (**Smoke**), atau normal (**No Fire**). Aplikasi menampilkan kelas teratas beserta peluang setiap kelas.

> ⚠️ FireVision hanya alat bantu pemantauan. Aplikasi ini **tidak menggantikan** sistem peringatan resmi maupun petugas berwenang.

Proyek Akhir Cyber Academy Divisi AI, CPS Laboratory, Kelompok 4.

---

## Demo

🌐 **Aplikasi:** https://firevision-app.streamlit.app

![Tangkapan layar aplikasi FireVision](assets/demo.png)

Fitur aplikasi:
- Unggah foto JPG atau PNG, dengan pratinjau gambar.
- Kelas prediksi dengan peluang tertinggi, ditambah peluang setiap kelas.
- Bagian informasi: sumber data, keterbatasan model, dan pernyataan bahwa aplikasi hanya alat bantu.
- Input tidak wajar tetap ditangani dengan pesan yang jelas:
  - belum ada gambar → muncul petunjuk;
  - berkas bukan JPG/PNG → pesan format;
  - gambar RGBA atau grayscale → otomatis diubah ke RGB;
  - gambar sangat besar → ditolak dengan pesan.

---

## Dataset

| Keterangan | Isi |
|---|---|
| Nama | Forest Fire C4 |
| Penyusun | obulisainaren (Kaggle) |
| Tautan | https://www.kaggle.com/datasets/obulisainaren/forest-fire-c4 |
| Lisensi | `[isi lisensi dari halaman Kaggle]` |
| Tanggal akses | `[isi tanggal akses, mis. 20 November 2026]` |
| Jenis data | Citra berwarna lokasi hutan |
| Jumlah | 4.800 citra, 4 kelas, masing-masing 800 latih / 200 validasi / 200 uji |

**Definisi kelas pada dataset:**
- **Fire:** api terlihat jelas
- **No Fire:** kondisi hutan normal
- **Smoke:** asap tanpa api yang terlihat
- **SmokeFire:** api dan asap bersamaan

**Kelas pada model.** Model dilatih dengan **3 kelas**. SmokeFire digabung ke **Fire** karena sama-sama menandakan ada api. Data latih akhirnya berisi Fire 1.600, No Fire 800, dan Smoke 800 citra.

---

## Metodologi

### Preprocessing
1. **Konversi ke RGB:** semua citra dibaca dengan 3 kanal.
2. **Crop persegi tengah:** sisi terpendek diambil di tengah. Langkah ini mencegah model menebak kelas dari bentuk foto, karena hampir semua citra Fire dan No Fire berbentuk persegi, sedangkan Smoke hanya 4,4%.
3. **Resize 224×224:** sesuai ukuran input MobileNetV2.
4. **Normalisasi ke [-1, 1]:** dilakukan oleh lapisan `Rescaling` di dalam model, sehingga aplikasi cukup mengirim nilai piksel 0–255.
5. **Augmentasi (hanya saat latih):** flip horizontal, rotasi ±5%, zoom 10%, kontras dan kecerahan ±10%.

Data validasi dibersihkan dari 38 citra yang sangat mirip dengan data latih (tersisa 762). Data uji hanya dipakai sekali di akhir.

### Arsitektur
```
Input 224×224×3 → Augmentasi → Rescaling [-1,1] → MobileNetV2 (ImageNet)
→ GlobalAveragePooling → Dropout 0,3 → Dense 3 (softmax)
```
2,26 juta parameter, berkas model ±22 MB.

### Strategi pelatihan
| Parameter | Nilai |
|---|---|
| Tahap 1 (head) | 10 epoch, learning rate 1e-3, backbone dibekukan |
| Tahap 2 (fine-tune) | 15 epoch, learning rate 1e-5, 30 layer terakhir dibuka |
| Batch size | 32 |
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Callback | EarlyStopping (patience 4), ReduceLROnPlateau (×0,3, patience 2) |
| Class weight | Fire 0,667 · No Fire 1,333 · Smoke 1,333 |
| Seed | 42 |

Model dipilih dari 4 percobaan preprocessing. Percobaan **crop persegi tengah** memberi akurasi validasi terbaik (96,9%), sedangkan cara padding hanya 84,0%.

---

## Hasil evaluasi (data uji, 800 citra)

| Metrik | Nilai |
|---|---|
| **Accuracy** | **83,0%** |
| **Macro F1** | **84,1%** |

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Fire | 91,0% | 73,3% | 81,2% |
| No Fire | 98,5% | 100% | 99,3% |
| Smoke | 62,2% | 85,5% | 72,0% |

![Confusion matrix](assets/confusion_matrix.png)

**Kelas yang paling sering tertukar: Fire → Smoke (104 citra).** Semuanya berasal dari kelas asli SmokeFire. Asap yang mendominasi foto membuat model membacanya sebagai Smoke. Selain itu, akurasi pada foto tidak persegi hanya 66,3%, jauh di bawah foto persegi (99,8%).

### Keterbatasan
- Hanya 3 kelas karena SmokeFire digabung ke Fire.
- Fire dan Smoke masih sering tertukar.
- Cahaya terang atau kabut bisa terbaca sebagai asap, dan foto malam belum diuji.

---

## Cara menjalankan

Butuh **Python 3.11**.

```bash
# 1. Clone repositori
git clone https://github.com/nrunaa/firevision-cps.git
cd firevision-cps

# 2. Buat dan aktifkan lingkungan virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Pasang pustaka
pip install -r requirements.txt

# 4. Jalankan aplikasi
streamlit run app.py
```

Saat pertama kali dijalankan, `app.py` mengunduh `best_model.keras` dan `class_names.json` dari Hugging Face Hub, lalu menyimpannya di cache. Berkas model tidak disimpan di repositori ini.

---

## Struktur repositori

```
firevision-cps/
├── app.py                 # aplikasi Streamlit
├── requirements.txt       # pustaka untuk deployment
├── README.md
├── .gitignore
├── notebooks/
│   └── nama_nim.ipynb     # pelatihan dan evaluasi model
└── assets/
    ├── demo.png
    └── confusion_matrix.png
```

---

## Tautan terkait

- 🤗 **Hugging Face Hub:** https://huggingface.co/nrunaa/firevision-model
- 💼 **Postingan LinkedIn:** `[isi tautan postingan LinkedIn]`
- 🌐 **Aplikasi Streamlit:** https://firevision-app.streamlit.app

---

## Tim

| Nama | Peran |
|---|---|
| Rainda Akmal Ghazali | **Model:** EDA, preprocessing, training & evaluasi |
| Nahdah Runa Musyaffa | **Aplikasi & Deployment:** Streamlit, Hugging Face, Streamlit Cloud |
| Nafidhiya Alistiani | **Dokumentasi & Presentasi:** README, slide, postingan LinkedIn |
