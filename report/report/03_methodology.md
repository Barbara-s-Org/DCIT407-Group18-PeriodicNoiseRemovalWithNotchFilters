# 3. Methodology

## 3.1 Overview
The goal is to remove periodic noise using frequency-domain notch filtering, and to evaluate the result.

Pipeline:
Noisy Image -> FFT -> Visualise Spectrum -> Detect Peaks -> Build Notch Filter -> Apply Filter -> IFFT -> Denoised Image

## 3.2 Data / Test Images
- Use grayscale test images e.g. `cameraman`, `lena`, or any image from `skimage.data`.
- Add synthetic periodic noise with known frequency (u0, v0) and amplitude A, so we can measure how well the filter works.
- Also test on a real noisy image if available.

## 3.3 Implementation Steps

### Step 1: Load Image and Add Noise
Load image as float in range [0, 1]. Generate sinusoidal noise:
n(x, y) = A * sin(2π(u0*x/M + v0*y/N))
Add it to the clean image and clip to [0, 1].

### Step 2: Compute FFT
F = fftshift(fft2(noisy_image))
Compute log-magnitude spectrum: log(1 + |F|) for visualisation.

### Step 3: Detect Noise Peaks
- Find bright isolated peaks away from the centre (DC).
- Peaks come in symmetric pairs at ±(u0, v0).
- Can be done manually by inspecting the spectrum, or automatically with peak detection.

### Step 4: Design Notch Filter
Create a mask H of same size as F, initially all 1s.
For each detected peak, set a small disk around it to 0, or use Gaussian notch for smooth transition:
H = 1 - exp(-D^2 / (2*D0^2))
where D is distance from peak centre, D0 controls notch radius.

### Step 5: Apply Filter and Inverse FFT
G = F * H
Denoised = real(ifft2(ifftshift(G)))
Clip to [0, 1].

### Step 6: Evaluation
- Visual comparison: original vs noisy vs denoised.
- PSNR: Peak Signal-to-Noise Ratio between clean and denoised.
- SSIM: Structural Similarity Index.
- Spectrum check: noise peaks should disappear after filtering.

## 3.4 Tools
- Python, NumPy, Matplotlib
- scikit-image for test images and metrics
- Jupyter Notebook / Codespaces for experiments
- GitHub for version control and report

## 3.5 Expected Outcome
The notch filter should remove the stripes with minimal blurring, and PSNR/SSIM should improve compared to the noisy image.
