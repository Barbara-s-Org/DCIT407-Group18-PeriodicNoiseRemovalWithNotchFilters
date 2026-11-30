"""Demo v0 (Role 11): load an image and show its centred log-magnitude spectrum.

Run from the repo root:  streamlit run demo/app_v0.py
"""
import numpy as np
import streamlit as st
from PIL import Image


# TODO: replace with the shared spectrum function in src/fourier.py once R4 merges it.
def log_spectrum(img: np.ndarray) -> np.ndarray:
    """Return the centred log-magnitude spectrum of a 2D grayscale image."""
    F = np.fft.fftshift(np.fft.fft2(img))
    return np.log1p(np.abs(F))


def to_display(arr: np.ndarray) -> np.ndarray:
    """Scale any array to the 0..1 range so st.image can show it."""
    arr = arr - arr.min()
    return arr / arr.max() if arr.max() > 0 else arr


def sample_image(size: int = 256) -> np.ndarray:
    """Built-in test image: a soft blob plus diagonal stripes (periodic noise)."""
    y, x = np.mgrid[0:size, 0:size]
    c = size / 2
    blob = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * (size / 6) ** 2))
    stripes = 0.3 * np.sin(2 * np.pi * (12 * x + 8 * y) / size)
    return blob + stripes


st.set_page_config(page_title="Notch Filter Demo v0", layout="wide")
st.title("Periodic Noise Removal with Notch Filters - Demo v0")
st.caption("Load an image to see its Fourier spectrum. Periodic noise shows up as bright, symmetric spikes.")

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

if uploaded is not None:
    img = np.asarray(Image.open(uploaded).convert("L"), dtype=np.float64) / 255.0
    st.write(f"Loaded **{uploaded.name}**: {img.shape[1]} x {img.shape[0]} px")
else:
    img = sample_image()
    st.info("No image uploaded, so this is a built-in sample with stripe noise.")

spectrum = log_spectrum(img)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Image (grayscale)")
    st.image(to_display(img), clamp=True)
with col2:
    st.subheader("Log-magnitude spectrum (centred)")
    st.image(to_display(spectrum), clamp=True)