"""Demo v1 (Role 11): choose an image and a notch filter, see noisy vs cleaned.

Run from the repo root:  streamlit run demo/app_v1.py
"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # lets `import src...` work when launched by streamlit

from src.batch_eval import (NOISE_SEED, NOISE_SETTINGS, TEST_IMAGES, _apply_mask,
                            _make_noisy, load_test_image, spike_centers)
from src.filters import butterworth_notch_mask, gaussian_notch_mask, ideal_notch_mask
from src.metrics import psnr, ssim

CLEAN_DIR = ROOT / "data" / "clean"


# ---------- helpers ----------

@st.cache_data
def get_dev_image(key: str) -> np.ndarray:
    """One of the 5 shared development images (T1-T5)."""
    return load_test_image(TEST_IMAGES[key])


@st.cache_data
def get_clean_file(name: str) -> np.ndarray:
    """One of the 20 images in data/clean, as uint8 grayscale."""
    return np.asarray(Image.open(CLEAN_DIR / name).convert("L"), dtype=np.uint8)


def log_spectrum(img: np.ndarray) -> np.ndarray:
    """Centred log-magnitude spectrum (for display only)."""
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    return np.log1p(np.abs(F))


def as_pixels(img: np.ndarray) -> np.ndarray:
    """Show a 0-255 image on a fixed scale, so noisy and cleaned are compared fairly."""
    return np.clip(img, 0, 255) / 255.0


def stretch(arr: np.ndarray) -> np.ndarray:
    """Stretch any array to 0..1 (used for spectra)."""
    arr = arr.astype(np.float64) - arr.min()
    return arr / arr.max() if arr.max() > 0 else arr


# ---------- page ----------

st.set_page_config(page_title="Notch Filter Demo v1", layout="wide")
st.title("Periodic Noise Removal with Notch Filters - Demo v1")
st.caption("Pick an image, a noise setting and a notch filter. "
           "The app adds stripe noise, blocks its spikes in the spectrum and shows the result.")

with st.sidebar:
    st.header("1. Image")
    dev_options = [f"{k} - {v}" for k, v in TEST_IMAGES.items()]
    clean_options = sorted(p.name for p in CLEAN_DIR.glob("*.png"))
    pick = st.selectbox("Test image", dev_options + clean_options)
    uploaded = st.file_uploader("...or upload your own",
                                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

    st.header("2. Noise")
    setting = st.selectbox("Noise setting", list(NOISE_SETTINGS),
                           help="Defined in docs/experiments.md, section 2.")
    st.caption(" + ".join(f"(u={u}, v={v}, A={a})" for u, v, a in NOISE_SETTINGS[setting]))

    st.header("3. Method")
    method = st.radio("Notch filter", ["Ideal", "Butterworth", "Gaussian"])
    if method == "Ideal":
        radius = st.slider("Radius (pixels)", 1, 30, 8)
    elif method == "Butterworth":
        radius = st.slider("Radius (pixels)", 1, 30, 8)
        order = st.slider("Order n", 1, 6, 2)
    else:
        sigma = st.slider("Sigma (pixels)", 1, 20, 5)

# ---------- load the clean image ----------

if uploaded is not None:
    pil = Image.open(uploaded).convert("L")
    pil.thumbnail((512, 512))  # keep the FFT fast for big photos
    clean = np.asarray(pil, dtype=np.uint8)
    image_label = uploaded.name
elif pick in dev_options:
    clean = get_dev_image(pick.split(" - ")[0])
    image_label = pick
else:
    clean = get_clean_file(pick)
    image_label = pick

# ---------- pipeline (shared team code) ----------

components = NOISE_SETTINGS[setting]
noisy = _make_noisy(clean, components, seed=NOISE_SEED)
centers = spike_centers(noisy.shape, components)  # manual (known) spike positions

if method == "Ideal":
    mask = ideal_notch_mask(noisy.shape, centers, radius)
    params = f"r={radius}"
elif method == "Butterworth":
    mask = butterworth_notch_mask(noisy.shape, centers, radius, order=order)
    params = f"r={radius}, n={order}"
else:
    mask = gaussian_notch_mask(noisy.shape, centers, sigma)
    params = f"sigma={sigma}"

cleaned = _apply_mask(noisy, mask)

psnr_noisy, psnr_clean = psnr(clean, noisy), psnr(clean, cleaned)
ssim_noisy, ssim_clean = ssim(clean, noisy), ssim(clean, cleaned)

# ---------- results ----------

st.subheader(f"{image_label} - {setting} - {method} ({params})")

m1, m2, m3, m4 = st.columns(4)
m1.metric("PSNR noisy (dB)", f"{psnr_noisy:.2f}")
m2.metric("PSNR cleaned (dB)", f"{psnr_clean:.2f}", delta=f"{psnr_clean - psnr_noisy:+.2f}")
m3.metric("SSIM noisy", f"{ssim_noisy:.3f}")
m4.metric("SSIM cleaned", f"{ssim_clean:.3f}", delta=f"{ssim_clean - ssim_noisy:+.3f}")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Clean (original)**")
    st.image(as_pixels(clean), clamp=True)
with c2:
    st.markdown("**Noisy**")
    st.image(as_pixels(noisy), clamp=True)
with c3:
    st.markdown("**Cleaned**")
    st.image(as_pixels(cleaned), clamp=True)

st.markdown("#### In the frequency domain")
s1, s2, s3 = st.columns(3)
with s1:
    st.markdown("**Noisy spectrum** (bright spikes = stripe noise)")
    st.image(stretch(log_spectrum(noisy)), clamp=True)
with s2:
    st.markdown("**Notch mask** (black = blocked)")
    st.image(stretch(mask), clamp=True)
with s3:
    st.markdown("**Cleaned spectrum**")
    st.image(stretch(log_spectrum(cleaned)), clamp=True)