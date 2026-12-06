import html as htmllib
import io
import json

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# ============================================================
# 1. PENGATURAN
# ============================================================
HF_REPO_ID = "nrunaa/firevision-model"
MODEL_FILENAME = "best_model.keras"
CLASSES_FILENAME = "class_names.json"

# urutan kelas mengikuti urutan saat training
DEFAULT_CLASS_NAMES = ["fire", "nofire", "smoke"]

# nama kelas dari model -> nama yang tampil di web
DISPLAY_NAMES = {"fire": "Fire", "nofire": "No Fire", "smoke": "Smoke"}

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.70  # di bawah ini dianggap tidak yakin
MAX_PIXELS = 40_000_000      # 40 megapiksel

# True = prediksi acak, dipakai selama model belum tersedia
DEMO_MODE = False

# info untuk panel "Tentang model"
MODEL_ARCH = "MobileNetV2 (transfer learning)"
MODEL_ACCURACY = "83,0% (data uji)"

DATASET_NAME = "Forest Fire Image Classification Dataset"
DATASET_URL = "https://www.kaggle.com/datasets/obulisainaren/forest-fire-c4"
DATASET_AUTHOR = "obulisainaren"

CLASS_INFO = {
    "Fire": "Terdapat api yang terlihat, dengan atau tanpa asap.",
    "No Fire": "Kondisi hutan normal tanpa tanda kebakaran.",
    "Smoke": "Terdapat asap tanpa api yang terlihat.",
}

# warna tiap kelas: teks, latar, garis, bar
CLASS_STYLE = {
    "Fire": {"text": "#F5A25D", "bg": "#3A2A1C", "border": "#6B4A2C", "bar": "#F0A060"},
    "Smoke": {"text": "#D6C8B2", "bg": "#2D2A25", "border": "#555046", "bar": "#C9BBA6"},
    "No Fire": {"text": "#8FD39B", "bg": "#1F3024", "border": "#3C6247", "bar": "#7DBF86"},
}
DEFAULT_STYLE = CLASS_STYLE["Smoke"]

# batas ukuran gambar untuk Pillow
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

st.set_page_config(page_title="FireVision", page_icon="🌲", layout="wide")


# ============================================================
# 2. CSS
# ============================================================
def squash(text):
    """Gabung HTML/CSS jadi satu baris agar tidak terbaca sebagai markdown."""
    return "".join(line.strip() for line in text.splitlines())


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp button, .stApp input, .stApp textarea {font-family: 'Inter', sans-serif;}
.block-container {max-width: none; padding: 1.6rem 2rem 2.5rem;}
#MainMenu, footer, [data-testid="stToolbar"] {display: none;}
header[data-testid="stHeader"] {display: none;}

.hero {display: flex; align-items: center; gap: 14px; padding-bottom: 1rem; margin-bottom: 1.15rem; border-bottom: 1px solid #38322A;}
.logo {width: 44px; height: 44px; flex-shrink: 0; border-radius: 11px; background: #2F5D3A; border: 1px solid #4A8A5C; display: flex; align-items: center; justify-content: center;}
.hero-title {font-size: 1.55rem; font-weight: 700; line-height: 1.2; letter-spacing: -.01em; color: #F2ECE1;}
.hero-sub {font-size: .9rem; color: #B9AA91; margin-top: 2px;}

[class*="st-key-card_"], .info-card {background: #1F1C17; border: 1px solid #38322A; border-radius: 12px; padding: 1.25rem 1.4rem;}
[class*="st-key-card_result"] {box-shadow: 0 12px 30px rgba(0, 0, 0, .35);}
.step-title {display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 1rem; margin-bottom: .35rem; color: #F2ECE1;}
.step-num {color: #9BE0A4; background: #1D3324; border: 1px solid #355D41; border-radius: 6px; padding: 2px 7px; font-size: .75rem; font-weight: 700; letter-spacing: .03em;}

[data-testid="stFileUploaderDropzone"] {background: #1B2620; border: 1.5px dashed #3C5646; border-radius: 10px; padding: 1rem; display: flex; flex-wrap: wrap; align-items: center; gap: .75rem 1rem; max-width: 100%; box-sizing: border-box;}
[data-testid="stFileUploaderDropzoneInstructions"] {flex: 1 1 180px; min-width: 0; white-space: normal;}
[data-testid="stFileUploaderDropzoneInstructions"] span {font-size: 0 !important; display: block; line-height: 1.35; white-space: normal;}
[data-testid="stFileUploaderDropzoneInstructions"] span::before {content: "Unggah foto lokasi (JPG atau PNG)"; display: block; font-size: .92rem; font-weight: 600; color: #F2ECE1;}
[data-testid="stFileUploaderDropzoneInstructions"] span::after {content: "Maksimal 10 MB per file"; display: block; font-size: .8rem; font-weight: 400; color: #B9AA91; margin-top: 2px;}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {background: #243629; border: 1px solid #4A8A5C; color: #DDF5E0; border-radius: 8px; padding: .45rem .85rem; flex-shrink: 0;}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover {background: #2F5D3A; border-color: #63AA77;}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] {display: none;}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after {content: "Pilih berkas"; font-size: .85rem; font-weight: 600; margin-left: 6px;}
[data-testid="stFileChips"] {width: 100%; max-width: 100%;}
[data-testid="stFileChip"] {max-width: 100%; overflow: hidden;}
[data-testid="stFileChipName"] {overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}

.st-key-card_photo [data-testid="stImage"] img {max-height: 280px; width: 100%; object-fit: contain; border-radius: 8px; background: #14120F;}

button[kind="primary"], button[data-testid="stBaseButton-primary"] {background: #2F5D3A; border: 1px solid #4A8A5C; color: #E5F8E8; font-weight: 600; min-height: 42px; border-radius: 8px;}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {background: #3A7247; border-color: #63AA77; color: #FFFFFF;}
.st-key-photo_actions button[kind="secondary"], .st-key-photo_actions button[data-testid="stBaseButton-secondary"] {background: transparent; border: 1px solid #5A5246; color: #F2ECE1; font-weight: 500; min-height: 42px; border-radius: 8px;}
.st-key-photo_actions button[kind="secondary"]:hover, .st-key-photo_actions button[data-testid="stBaseButton-secondary"]:hover {background: #2A251E; border-color: #7D7262;}

.meta {font-size: .82rem; color: #B9AA91; margin: .15rem 0 .45rem; overflow-wrap: anywhere;}
.meta b {color: #F2ECE1; font-weight: 600;}

.result {border-radius: 10px; padding: 1.25rem 1.4rem; margin: .55rem 0 1.25rem; border: 1px solid; border-left-width: 5px;}
.result-top {display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;}
.result-label {font-size: .72rem; letter-spacing: .08em; font-weight: 700; opacity: .9;}
.result-badge {font-size: .78rem; font-weight: 700; padding: 3px 10px; border-radius: 999px; border: 1px solid; background: rgba(0, 0, 0, .25);}
.result-class {font-size: 3.1rem; font-weight: 700; line-height: 1.08; margin: .4rem 0 .35rem; letter-spacing: -.02em;}
.result-desc {font-size: .95rem; color: #F2ECE1; line-height: 1.5;}

.prob-head {font-weight: 600; font-size: .88rem; margin-bottom: .55rem; color: #F2ECE1;}
.prob-row {display: grid; grid-template-columns: 84px 1fr 56px; align-items: center; gap: 12px; margin: .5rem 0; font-size: .85rem; color: #D8CDBA;}
.prob-row.is-top {color: #F2ECE1; font-weight: 600;}
.prob-track {height: 8px; border-radius: 4px; background: #3A342C; overflow: hidden;}
.prob-fill {height: 100%; border-radius: 4px;}
.prob-val {text-align: right; font-weight: 600; font-variant-numeric: tabular-nums;}
.note {font-size: .8rem; color: #B9AA91; border-top: 1px solid #38322A; padding-top: .75rem; margin-top: 1rem;}

.empty {padding: 1.5rem 1.2rem; border: 1px dashed #4A4338; border-radius: 10px; color: #B9AA91; font-size: .9rem; text-align: center; margin-top: .5rem; line-height: 1.5;}
.notice {border: 1px solid; border-radius: 10px; padding: .85rem 1rem; font-size: .88rem; line-height: 1.5; margin: .5rem 0 .85rem;}

.side-stack {display: flex; flex-direction: column; gap: 16px;}
.info-title {display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: .95rem; margin-bottom: .7rem; color: #F2ECE1;}
.info-icon {display: inline-flex; align-items: center; justify-content: center; color: #9BE0A4; flex-shrink: 0;}
.kv {display: flex; justify-content: space-between; align-items: baseline; gap: 12px; padding: .55rem 0; border-bottom: 1px solid #38322A; font-size: .85rem;}
.kv:last-child {border-bottom: 0; padding-bottom: 0;}
.kv span {color: #B9AA91;}
.kv b {font-weight: 600; text-align: right; color: #F2ECE1; overflow-wrap: anywhere;}
.info-card ul {margin: 0; padding-left: 1.15rem; color: #D8CDBA; font-size: .85rem; line-height: 1.7;}
.info-card a {color: #9BE0A4; text-decoration: underline; text-underline-offset: 3px; overflow-wrap: anywhere;}
.info-card p {margin: 0 0 .35rem; font-size: .85rem;}
.info-card .muted {color: #B9AA91; font-size: .8rem;}
.callout {background: #243629; border: 1px solid #3C6247; border-radius: 12px; padding: 1.15rem 1.3rem; color: #CDEBD0; font-size: .85rem; line-height: 1.6;}
.callout b {display: block; margin-bottom: .3rem; color: #E4F6E6;}

.footer {margin-top: 2rem; padding-top: 1.25rem; border-top: 1px solid #38322A; display: flex; justify-content: space-between; align-items: center; gap: 16px 24px; flex-wrap: wrap;}
.footer-brand {display: flex; align-items: center; gap: 12px;}
.footer-logo {width: 38px; height: 38px; flex-shrink: 0; border-radius: 10px; background: #2F5D3A; border: 1px solid #4A8A5C; display: flex; align-items: center; justify-content: center;}
.footer-name {font-size: 1.05rem; font-weight: 700; color: #F2ECE1; line-height: 1.2;}
.footer-sub {font-size: .78rem; color: #B9AA91; margin-top: 2px;}
.footer-names {display: flex; flex-direction: column; align-items: flex-end; gap: 4px; font-size: .84rem; color: #D8CDBA; text-align: right; line-height: 1.4;}

@media (max-width: 640px) {
  .block-container {padding: 1rem .9rem 2rem;}
  .hero {gap: 12px; padding-bottom: .85rem; margin-bottom: .9rem;}
  .logo {width: 40px; height: 40px;}
  .hero-title {font-size: 1.35rem;}
  .hero-sub {font-size: .84rem;}
  [class*="st-key-card_"], .info-card {padding: 1.05rem 1.05rem;}
  .st-key-photo_actions [data-testid="stHorizontalBlock"] {display: grid !important; grid-template-columns: 1fr 1fr !important; gap: 10px !important;}
  .result {padding: 1.05rem 1.1rem;}
  .result-class {font-size: 2.25rem;}
  .prob-row {grid-template-columns: 80px 1fr 50px; gap: 10px;}
  .footer {flex-direction: column; align-items: flex-start; gap: 14px;}
  .footer-names {align-items: flex-start; text-align: left;}
}
"""
st.markdown(f"<style>{squash(CSS)}</style>", unsafe_allow_html=True)


# ============================================================
# 3. FUNGSI BANTU TAMPILAN
# ============================================================
def fmt_pct(p):
    """0.912 -> '91,2%'"""
    return f"{p * 100:.1f}".replace(".", ",") + "%"


def notice(kind, text):
    """Kotak pesan: error, warn, atau info."""
    colors = {
        "error": ("#3A2220", "#7A3B35", "#F6C4BD"),
        "warn": ("#3A311C", "#7A6530", "#F2DDA0"),
        "info": ("#1F2F26", "#3C6247", "#CDEBD0"),
    }
    bg, border, color = colors[kind]
    return (
        f'<div class="notice" style="background:{bg};border-color:{border};color:{color}">'
        f"{htmllib.escape(text)}</div>"
    )


def step_title(num, title):
    return f'<div class="step-title"><span class="step-num">{num}</span>{title}</div>'


def info_card(title, inner, icon=""):
    icon_html = f'<span class="info-icon">{icon}</span>' if icon else ""
    return squash(
        f'<div class="info-card"><div class="info-title">{icon_html}{title}</div>{inner}</div>'
    )


# ============================================================
# 4. MEMUAT MODEL
# ============================================================
@st.cache_resource(show_spinner="Memuat model dari Hugging Face...")
def load_model_and_classes():
    """Unduh model dan daftar kelas dari Hugging Face Hub."""
    import tensorflow as tf
    from huggingface_hub import hf_hub_download

    model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILENAME)
    model = tf.keras.models.load_model(model_path)

    # kalau class_names.json tidak ada, pakai urutan default
    try:
        classes_path = hf_hub_download(repo_id=HF_REPO_ID, filename=CLASSES_FILENAME)
        with open(classes_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    except Exception:
        class_names = DEFAULT_CLASS_NAMES

    return model, class_names


# ============================================================
# 5. MEMBACA & MENYIAPKAN GAMBAR
# ============================================================
TOO_BIG = (
    "Ukuran gambar terlalu besar untuk diproses. "
    "Perkecil resolusinya lalu unggah lagi."
)
UNREADABLE = (
    "File ini tidak bisa dibaca sebagai gambar. "
    "Pastikan file berformat JPG atau PNG dan tidak rusak."
)


def read_image(uploaded_file):
    """Buka file upload. Hasil: (gambar_rgb, pesan_error), salah satunya None."""
    try:
        img = Image.open(io.BytesIO(uploaded_file.getvalue()))
    except Image.DecompressionBombError:
        return None, TOO_BIG
    except Exception:
        return None, UNREADABLE

    if img.format not in ("JPEG", "PNG"):
        return None, "Format file harus JPG atau PNG."

    # cek ukuran sebelum gambar dimuat ke memori
    if img.width * img.height > MAX_PIXELS:
        return None, TOO_BIG

    try:
        img.load()
    except Image.DecompressionBombError:
        return None, TOO_BIG
    except Exception:
        return None, UNREADABLE

    # rotasi sesuai EXIF (foto HP)
    img = ImageOps.exif_transpose(img)

    # konversi RGBA / grayscale / palet ke RGB
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    return img, None


def preprocess(img):
    """Crop persegi di tengah, resize ke IMG_SIZE, hasil (1, H, W, 3) nilai 0-255."""
    import tensorflow as tf

    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    arr = np.asarray(img, dtype=np.float32)
    arr = tf.image.resize(arr, IMG_SIZE).numpy()
    return np.expand_dims(arr, axis=0)


def predict(img, model, class_names):
    """Hasil: {nama_kelas: peluang}."""
    if DEMO_MODE:
        rng = np.random.default_rng()
        probs = rng.dirichlet(np.ones(len(class_names)))
    else:
        probs = model.predict(preprocess(img), verbose=0)[0]
    return {DISPLAY_NAMES.get(name, name): float(p) for name, p in zip(class_names, probs)}



# ============================================================
# 6. STATE & LOAD MODEL
# ============================================================
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0   # dinaikkan untuk mengosongkan uploader
if "result" not in st.session_state:
    st.session_state.result = None      # hasil prediksi terakhir

model, class_names = None, DEFAULT_CLASS_NAMES
if not DEMO_MODE:
    try:
        model, class_names = load_model_and_classes()
    except Exception as e:
        st.markdown(
            notice(
                "error",
                "Model belum bisa dimuat dari Hugging Face. "
                "Periksa nama repo dan nama file model, lalu muat ulang halaman. "
                f"(Detail: {type(e).__name__}: {e})",
            ),
            unsafe_allow_html=True,
        )
        st.stop()


# ============================================================
# 7. TAMPILAN HALAMAN
# ============================================================
LOGO = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#BFEBC6" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3 5 13h4l-3 5h12l-3-5h4z"/><path d="M12 18v3"/></svg>'
)
st.markdown(
    squash(
        f"""
        <div class="hero">
        <div class="logo">{LOGO}</div>
        <div>
        <div class="hero-title">FireVision</div>
        <div class="hero-sub">Deteksi dini kebakaran hutan dari satu foto.</div>
        </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

st.markdown(
    notice(
        "info",
        "Aplikasi ini mengenali 3 kondisi dari satu foto hutan: Fire (ada api, dengan atau "
        "tanpa asap), Smoke (ada asap tanpa api), dan No Fire (tidak ada keduanya). "
        "Unggah foto di bawah, lalu hasil dan tingkat keyakinannya muncul.",
    ),
    unsafe_allow_html=True,
)

col_main, col_side = st.columns([1.7, 1], gap="large")

# ------------------------------------------------------------
# Kolom kiri: 01 Foto lokasi
# ------------------------------------------------------------
with col_main:
    with st.container(key="card_photo"):
        st.markdown(step_title("01", "Foto lokasi"), unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Foto lokasi (JPG atau PNG)",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key=f"uploader_{st.session_state.uploader_key}",
        )

        img, file_key, detect = None, None, False
        if uploaded is not None:
            file_key = f"{uploaded.name}-{uploaded.size}"
            img, error = read_image(uploaded)
            if error:
                st.markdown(notice("error", error), unsafe_allow_html=True)
            else:
                st.image(img, width="stretch")
                st.markdown(
                    f'<div class="meta"><b>{htmllib.escape(uploaded.name)}</b>'
                    f" &nbsp;{img.width} × {img.height} piksel</div>",
                    unsafe_allow_html=True,
                )
                with st.container(key="photo_actions"):
                    btn_detect, btn_clear = st.columns(2, gap="small")
                    detect = btn_detect.button("Deteksi", type="primary", width="stretch")
                    if btn_clear.button("Hapus foto", width="stretch"):
                        st.session_state.uploader_key += 1
                        st.session_state.result = None
                        st.rerun()

        if detect and img is not None:
            with st.spinner("Menganalisis foto..."):
                probs = predict(img, model, class_names)
            st.session_state.result = {"file": file_key, "probs": probs}

    # reset hasil kalau foto berganti / dihapus
    result = st.session_state.result
    if result is not None and result["file"] != file_key:
        st.session_state.result = None
        result = None

    # --------------------------------------------------------
    # Kolom kiri: 02 Hasil deteksi
    # --------------------------------------------------------
    with st.container(key="card_result"):
        st.markdown(step_title("02", "Hasil deteksi"), unsafe_allow_html=True)

        if result is None:
            if uploaded is None:
                msg = "Belum ada foto. Unggah satu foto lokasi hutan untuk mulai."
            elif img is None:
                msg = "Foto belum bisa diproses. Perbaiki masalah di atas, lalu unggah lagi."
            else:
                msg = "Foto sudah siap. Klik Deteksi untuk melihat hasilnya."
            st.markdown(f'<div class="empty">{msg}</div>', unsafe_allow_html=True)
        else:
            probs = result["probs"]
            top_class = max(probs, key=probs.get)
            top_prob = probs[top_class]
            style = CLASS_STYLE.get(top_class, DEFAULT_STYLE)

            if top_prob < CONFIDENCE_THRESHOLD:
                st.markdown(
                    notice(
                        "warn",
                        f"Model tidak yakin (keyakinan tertinggi {fmt_pct(top_prob)}). "
                        "Coba foto lain yang lebih jelas.",
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown(
                squash(
                    f"""
                    <div class="result" style="background:{style['bg']};border-color:{style['border']};border-left-color:{style['bar']}">
                    <div class="result-top">
                    <div class="result-label" style="color:{style['text']}">KELAS PREDIKSI</div>
                    <div class="result-badge" style="color:{style['text']};border-color:{style['border']}">Keyakinan {fmt_pct(top_prob)}</div>
                    </div>
                    <div class="result-class" style="color:{style['text']}">{htmllib.escape(top_class)}</div>
                    <div class="result-desc">{CLASS_INFO.get(top_class, '')}</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            rows = ""
            for name, p in sorted(probs.items(), key=lambda x: -x[1]):
                bar = CLASS_STYLE.get(name, DEFAULT_STYLE)["bar"]
                row_cls = "prob-row is-top" if name == top_class else "prob-row"
                rows += (
                    f'<div class="{row_cls}"><span>{htmllib.escape(name)}</span>'
                    f'<div class="prob-track"><div class="prob-fill" '
                    f'style="width:{p * 100:.1f}%;background:{bar}"></div></div>'
                    f'<span class="prob-val">{fmt_pct(p)}</span></div>'
                )
            st.markdown(
                f'<div class="prob-head">Probabilitas per kelas</div>{rows}',
                unsafe_allow_html=True,
            )

            note = (
                "Mode demo: angka di atas acak, bukan hasil model asli."
                if DEMO_MODE
                else "Hasil prediksi model. Bukan keputusan resmi."
            )
            st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------
# Kolom kanan: info model, data, keterbatasan
# ------------------------------------------------------------
ICON_MODEL = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 2 2 7l10 5 10-5-10-5z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/></svg>'
)
ICON_DATA = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/>'
    '<path d="M3 12a9 3 0 0 0 18 0"/></svg>'
)
ICON_WARN = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
    '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>'
)

with col_side:
    card_model = info_card(
        "Tentang model",
        f'<div class="kv"><span>Arsitektur</span><b>{MODEL_ARCH}</b></div>'
        f'<div class="kv"><span>Akurasi</span><b>{MODEL_ACCURACY}</b></div>'
        f'<div class="kv"><span>Ukuran masukan</span><b>{IMG_SIZE[0]}×{IMG_SIZE[1]} piksel</b></div>'
        f'<div class="kv"><span>Ambang keyakinan</span><b>{CONFIDENCE_THRESHOLD:.2f}</b></div>',
        icon=ICON_MODEL,
    )
    card_data = info_card(
        "Sumber data",
        f'<p><a href="{DATASET_URL}" target="_blank">{DATASET_NAME}</a></p>'
        f'<div class="muted">Kaggle · oleh {DATASET_AUTHOR}</div>',
        icon=ICON_DATA,
    )
    card_limit = info_card(
        "Keterbatasan",
        "<ul>"
        "<li>Model hanya mengenal tiga kelas. Api yang disertai asap (SmokeFire) digolongkan sebagai Fire.</li>"
        "<li>Asap dengan nyala api kecil bisa terbaca sebagai Smoke.</li>"
        "<li>Akurasi lebih rendah pada foto yang tidak berbentuk persegi.</li>"
        "<li>Kabut atau awan bisa terbaca sebagai asap. Foto malam belum teruji.</li>"
        "</ul>",
        icon=ICON_WARN,
    )
    card_callout = squash(
        """
        <div class="callout"><b>Catatan penggunaan</b>
        Aplikasi ini hanya alat bantu pemantauan dan tidak menggantikan sistem peringatan resmi maupun petugas berwenang.
        </div>
        """
    )
    st.markdown(
        f'<div class="side-stack">{card_model}{card_data}{card_limit}{card_callout}</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    squash(
        f"""
        <div class="footer">
        <div class="footer-brand">
        <div class="footer-logo">{LOGO}</div>
        <div>
        <div class="footer-name">FireVision</div>
        <div class="footer-sub">Deteksi dini kebakaran hutan</div>
        </div>
        </div>
        <div class="footer-names">
        <span>Rainda Akmal Ghazali</span>
        <span>Nahdah Runa Musyaffa</span>
        <span>Nafidhiya Alistiani</span>
        </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)
