# Dataset statement

## Purpose

This dataset provides clean reference images for testing periodic-noise removal methods. Synthetic stripe and moiré noise can be added to each reference, and restoration quality can then be compared against the clean image using measures such as PSNR and SSIM.

## Composition and collection

The dataset contains 50 source images: 20 photographs previously collected from Unsplash and Pexels, plus 30 additional images discovered through Openverse and identified there as CC0 1.0. The images cover varied scenes and objects, including landscapes, buildings, plants, water, food, animals, and documents. The set has no class labels or annotations.

The 30 additions were retrieved on 2026-12-16. Their creators, source pages, and CC0 license links are listed with the original 20 images in [SOURCES.md](SOURCES.md). The first 20 images remain subject to the applicable [Unsplash License](https://unsplash.com/license) or [Pexels License](https://www.pexels.com/license/); they are not represented as CC0. Openverse aggregates license metadata, so users should consult each linked source page before reuse.

## Files and processing

- `raw/` contains the 50 downloaded source files.
- `clean/clean_001.png` through `clean/clean_050.png` contain the corresponding reference images converted to 8-bit grayscale and resized to 512 × 512 pixels.
- `noisy/` is reserved for generated test inputs. No noisy variants are included in the 50-image count.

The source-to-reference mapping is recorded in [SOURCES.md](SOURCES.md). The preprocessing normalizes image dimensions and colour mode for consistent experiments; resizing may distort source aspect ratios and conversion to grayscale discards colour information.

## Intended use and limitations

Use the images as inputs to image-restoration experiments, particularly controlled evaluation of periodic-noise filters. This is a small convenience sample, not a representative sample of real-world scans or a benchmark. It was gathered from open image sources using descriptive searches, so its scene mix and visual characteristics reflect those sources and search terms. It has not been screened for demographic representativeness, and the presence of people, text, or other sensitive content should not be inferred from its intended use. The images have no ground-truth periodic noise; noise should be generated separately and reproducibly.
