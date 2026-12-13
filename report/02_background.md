# 2. Background

## 2.1 Images and Periodic Noise
A digital grayscale image can be seen as a 2D function f(x, y) where x, y are spatial coordinates and f is intensity.

Periodic noise is a repeating pattern added to the image, e.g. sinusoidal stripes:
n(x, y) = A * sin(2π(u0*x + v0*y) + φ)

In the spatial domain it looks like stripes. In the frequency domain it appears as isolated bright impulses, which makes it easy to isolate.

## 2.2 The 2D Fourier Transform
The 2D Discrete Fourier Transform (DFT) converts the image from spatial domain to frequency domain:

F(u, v) = sum sum f(x, y) * exp(-j2π(ux/M + vy/N))

- Low frequencies (centre after shifting) = smooth areas / general structure
- High frequencies (edges) = edges and fine details
- A periodic pattern becomes a pair of symmetric peaks at ±(u0, v0)

The inverse transform (IDFT) brings the filtered spectrum back to an image.

In practice we use the Fast Fourier Transform (FFT) via numpy.fft.fft2 and fftshift for visualisation.

## 2.3 Notch Filters
A notch filter rejects a narrow band of frequencies while passing all others.

Ideal notch filter:
H(u, v) = 0 if (u, v) is at a noise peak, else 1

Because a hard 0/1 cut causes ringing artefacts, a Butterworth / Gaussian notch is often used for a smoother transition.

After filtering:
G(u, v) = F(u, v) * H(u, v)
g(x, y) = IDFT(G)

This removes the periodic stripes while preserving most of the original image content.
