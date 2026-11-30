import numpy as np
from src.detect import find_peaks


def test_find_peaks_on_periodic_noise():
    # 1. Create a synthetic 256x256 clean image with a smooth background gradient
    size = 256
    y, x = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    clean_img = 100.0 + 30.0 * np.sin(2 * np.pi * x / size)

    # 2. Inject periodic noise at known frequencies (u0=30, v0=20 cycles per image)
    u0, v0 = 30, 20
    periodic_noise = 40.0 * np.cos(2 * np.pi * (u0 * x / size + v0 * y / size))
    noisy_img = clean_img + periodic_noise

    # 3. Compute the shifted log-magnitude spectrum
    f_transform = np.fft.fft2(noisy_img)
    f_shift = np.fft.fftshift(f_transform)
    log_spectrum = np.log1p(np.abs(f_shift))

    # 4. Run peak detection
    peaks = find_peaks(log_spectrum, dc_radius=10, min_distance=10, threshold_rel=0.65)

    # 5. Verify results
    center = np.array([size // 2, size // 2])
    expected_peaks = {
        (center[0] - v0, center[1] - u0),  # (108, 98)
        (center[0] + v0, center[1] + u0),  # (148, 158)
    }
    detected_peaks = {tuple(coord) for coord in peaks}

    print("Detected peak coordinates (row, col):", detected_peaks)
    print("Expected peak coordinates (row, col):", expected_peaks)

    # Ensure DC peak is NOT in the results
    assert tuple(center) not in detected_peaks, "DC center peak was not ignored!"
    # Ensure both injected periodic noise peaks were caught
    assert expected_peaks.issubset(detected_peaks), (
        f"Missed expected peaks. Got {detected_peaks}, expected {expected_peaks}"
    )
    print("Test passed successfully!")


if __name__ == "__main__":
    test_find_peaks_on_periodic_noise()