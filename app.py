"""SAVIRA - Antarmuka Streamlit ringkas untuk super-resolusi citra satelit 4x."""

import io
import os
import time

import streamlit as st
from PIL import Image

from core.model import (
    FINAL_KEY,
    INFERENCE_DIR,
    PRETRAINED_KEY,
    SCALE,
    available_checkpoints,
    build_crisp_reference,
    degrade_for_evaluation,
    enhance_image_tiled,
    get_device,
    load_model,
    prepare_crisp_hr,
)

ACCENT = "#2DD4BF"
ACCENT_2 = "#60A5FA"
MUTED = "#94A3B8"
MIN_HR_EVAL_SIDE = 384

st.set_page_config(
    page_title="SAVIRA · Super-Resolusi Citra Satelit",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Gaya tampilan minimalis tanpa panel samping
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input {{
    font-family: 'Plus Jakarta Sans', sans-serif;
}}
.block-container {{ padding-top: 2.8rem; padding-bottom: 2.5rem; max-width: 1360px; }}
#MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}

.hero {{
    position: relative; overflow: hidden;
    padding: 1.5rem 2rem; border-radius: 20px; margin-bottom: 1.3rem; text-align: center;
    background:
        radial-gradient(1200px 300px at 0% 0%, rgba(45,212,191,.22), transparent 60%),
        radial-gradient(900px 300px at 100% 100%, rgba(96,165,250,.20), transparent 60%),
        linear-gradient(135deg, #0F1B2D 0%, #0B1322 100%);
    border: 1px solid rgba(148,163,184,.16);
}}
.hero h1 {{
    display: inline-block; font-size: 2.4rem; font-weight: 800; margin: 0; line-height: 1.1; letter-spacing: .04em;
    background: linear-gradient(90deg, #F8FAFC 0%, {ACCENT} 55%, {ACCENT_2} 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}}
.hero h1 a, .hero [data-testid="stHeaderActionElements"] {{ display: none; }}
.hero p {{ color: #CBD5E1; font-size: .98rem; margin: .3rem 0 0 0; }}

.panel-card {{
    background: #111B2E; border: 1px solid rgba(148,163,184,.16);
    border-radius: 14px; padding: .55rem .75rem; margin-top: .35rem; text-align: center;
}}
.panel-card .title {{ color: #F1F5F9; font-size: .92rem; font-weight: 700; }}
.panel-card .title.accent {{ color: {ACCENT}; }}
.panel-card .meta {{ color: {MUTED}; font-size: .78rem; margin-top: .1rem; }}

[data-testid="stFileUploaderDropzone"] {{
    border-radius: 14px; border: 1.5px dashed rgba(45,212,191,.45); background: rgba(45,212,191,.04);
    height: 64px; padding: 0 1rem; box-sizing: border-box; align-items: center;
}}
[data-testid="stFileUploaderDropzoneInstructions"] > * {{ display: none; }}
[data-testid="stFileUploaderDropzoneInstructions"]::after {{
    content: "PNG, JPG, TIF, WEBP"; color: {MUTED}; font-size: .9rem;
}}
.stButton > button[kind="primary"], .stDownloadButton > button {{
    height: 64px; border-radius: 14px; font-weight: 700; white-space: nowrap;
}}
.stDownloadButton > button {{ height: 44px; border-radius: 12px; margin-top: .6rem; }}
</style>
""",
    unsafe_allow_html=True,
)


# Pemuatan kedua model ke memori secara otomatis
@st.cache_resource(show_spinner=False)
def get_models():
    dev = get_device()
    return load_model(PRETRAINED_KEY, dev), load_model(FINAL_KEY, dev)


def img_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# Tajuk aplikasi
st.markdown(
    """
<div class="hero">
  <h1>SAVIRA</h1>
  <p>Satellite Visual Resolution Enhancer · Super-Resolusi Citra Satelit 4×</p>
</div>
""",
    unsafe_allow_html=True,
)

ckpts = available_checkpoints()
if FINAL_KEY not in ckpts or PRETRAINED_KEY not in ckpts:
    st.error("Berkas `final_model.pth` atau `pretrained_model.pth` belum tersedia pada folder proyek.")
    st.stop()

# Masukan citra
up_col, btn_col = st.columns([3, 1], gap="small", vertical_alignment="center")
with up_col:
    uploaded = st.file_uploader(
        "Unggah citra satelit",
        type=["png", "jpg", "jpeg", "tif", "tiff", "webp"],
        label_visibility="collapsed",
    )
with btn_col:
    go = st.button("Proses Citra", type="primary", width="stretch", disabled=uploaded is None)

if uploaded is None:
    st.stop()

device = get_device()
tile_sz = 256 if device.type == "cuda" else 160

if go:
    raw_img = Image.open(uploaded).convert("RGB")
    with st.spinner("Memproses citra pada Model Pre-trained dan SAVIRA…"):
        t0 = time.time()
        model_pre, model_savira = get_models()

        # Citra beresolusi tinggi (>=384 px) dijalankan sebagai sampel uji dengan Referensi Crisp HR;
        # citra nyata beresolusi rendah (<384 px) langsung ditingkatkan 4x tanpa diperkecil lagi.
        has_gt_ref = min(raw_img.width, raw_img.height) >= MIN_HR_EVAL_SIDE
        if has_gt_ref:
            hr_crop = prepare_crisp_hr(raw_img)
            ref_img = build_crisp_reference(hr_crop)
            lr_in = degrade_for_evaluation(hr_crop)
            ref_label = "Referensi Crisp HR"
        else:
            lr_in = raw_img
            ref_img = raw_img.resize((raw_img.width * SCALE, raw_img.height * SCALE), Image.Resampling.BICUBIC)
            ref_label = "Interpolasi Bikubik 4x"

        out_pre = enhance_image_tiled(model_pre, lr_in, tile_size=tile_sz, overlap=32)
        out_savira = enhance_image_tiled(model_savira, lr_in, tile_size=tile_sz, overlap=32)
        elapsed = time.time() - t0

    os.makedirs(INFERENCE_DIR, exist_ok=True)
    out_savira.save(os.path.join(INFERENCE_DIR, "enhanced_image.png"))

    st.session_state["result"] = {
        "id": uploaded.file_id,
        "has_gt": has_gt_ref,
        "lr": lr_in,
        "pre": out_pre,
        "savira": out_savira,
        "ref": ref_img,
        "ref_label": ref_label,
        "time": elapsed,
    }

# Keluaran 4 panel langsung
res = st.session_state.get("result")
if res and res["id"] == uploaded.file_id:
    lr_in, out_pre, out_savira, ref_img = res["lr"], res["pre"], res["savira"], res["ref"]
    lr_display = lr_in.resize(out_savira.size, Image.Resampling.NEAREST)

    if res["has_gt"]:
        panels = [
            ("Gambar Original (LR)", f"{lr_in.width}×{lr_in.height} px", lr_display, False),
            ("Hasil Model Pre-trained", f"{out_pre.width}×{out_pre.height} px", out_pre, False),
            ("Hasil SAVIRA", f"{out_savira.width}×{out_savira.height} px", out_savira, True),
            (res["ref_label"], f"{ref_img.width}×{ref_img.height} px", ref_img, False),
        ]
    else:
        panels = [
            ("Gambar Original", f"{lr_in.width}×{lr_in.height} px", lr_display, False),
            (res["ref_label"], f"{ref_img.width}×{ref_img.height} px", ref_img, False),
            ("Hasil Model Pre-trained", f"{out_pre.width}×{out_pre.height} px", out_pre, False),
            ("Hasil SAVIRA", f"{out_savira.width}×{out_savira.height} px", out_savira, True),
        ]

    cols = st.columns(4, gap="medium")
    for col, (title, dims, im, is_accent) in zip(cols, panels):
        with col:
            st.image(im, width="stretch")
            cls = "title accent" if is_accent else "title"
            st.markdown(
                f'<div class="panel-card"><div class="{cls}">{title}</div><div class="meta">{dims}</div></div>',
                unsafe_allow_html=True,
            )

    _, dl_col, _ = st.columns([1.2, 1, 1.2])
    with dl_col:
        st.download_button(
            "Unduh Hasil SAVIRA (enhanced_image.png)",
            img_to_png_bytes(out_savira),
            "enhanced_image.png",
            "image/png",
            width="stretch",
        )
