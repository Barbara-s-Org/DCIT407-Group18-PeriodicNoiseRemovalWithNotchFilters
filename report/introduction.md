# Chapter 1: Introduction and Problem Statement

## 1.1 Background
Digital images are widely used in medicine, surveillance, and photography. During acquisition and transmission, images can be corrupted by noise. One common type is periodic noise, which appears as repeating stripes or patterns across the image.

Periodic noise often comes from electrical interference, faulty sensors, or scanning devices. Because it repeats, it is difficult to remove with normal smoothing filters without blurring the image.

## 1.2 Problem Statement
Periodic noise degrades image quality and hides important details. Traditional spatial filters like median or Gaussian blur remove some noise but also blur edges and fine details.

There is a need for a method that removes periodic noise while preserving image details.

This project uses the Fourier Transform to move the image to the frequency domain, where periodic noise appears as bright peaks. We then apply Notch Filters to remove those peaks and return the image to normal.

## 1.3 Objectives
1. To understand periodic noise and its effect in the frequency domain.
2. To implement Notch Filters (Ideal, Butterworth, Gaussian) for noise removal.
3. To compare manual and automatic peak detection methods.
4. To evaluate results using PSNR, SSIM, and visual quality.

## 1.4 Scope
This work focuses on grayscale and colour images corrupted by periodic noise. It covers 20 to 100 test images, including clean, artificially noisy, and real noisy images.
