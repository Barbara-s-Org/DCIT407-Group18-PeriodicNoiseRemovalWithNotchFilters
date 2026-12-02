# DCIT407 Group 18: Periodic Noise Removal with Notch Filters

**Course:** DCIT407 Image Processing, Semester 1, 2026/27
**Domain:** Restoration and analysis (Project 18)

## Project Overview

**What we build:** A tool that removes stripes or moiré patterns from scanned or printed images in the Fourier domain.

**How it works:** Periodic noise shows up as bright spikes in the image's frequency spectrum. A notch filter blocks those spikes, and the inverse FFT gives back a clean image.

**Evaluation reference:** Clean original images, after adding synthetic periodic noise to them. We measure how close each cleaned image is to its original with PSNR and SSIM.

**Methods we compare**
- Ideal vs Butterworth vs Gaussian notch filters
- Manual vs automatic peak detection in the spectrum

## Deliverables

- A Jupyter notebook or app
- A short report (problem, method, results, limitations)
- A 10-minute presentation in Week 13

## Course Requirements

- At least one quantitative result (PSNR, SSIM, processing time) and a comparison of at least two methods
- 20-100 test images, each with a clean original; dataset stated in `data/README.md`
- Classical methods only. A small deep-learning baseline is allowed purely as a comparison.

Full official requirements: [docs/course/project_instructions.md](docs/course/project_instructions.md).
How each role approaches its task: [docs/course/member_guide.md](docs/course/member_guide.md).

## Team and Roles

| # | Role | Member | GitHub |
|---|------|--------|--------|
| 1 | Project Lead and Integrator | Barbara Elizabeth Korlekie Sackey | @barbarasackey |
| 2 | Dataset Curator | Roselyn Sakyi | @Be-Linny |
| 3 | Noise Generator | Henry Ampomah | @henryampomah |
| 4 | Fourier Analyst | Samuel Ampadu | @psamm-y |
| 5 | Ideal Notch Filter Developer | Kelvin Yemoh Odoi | @c8sts8qzxv-png |
| 6 | Butterworth and Gaussian Filter Developer | Boadu-Acheampong Asante Yaw | @yawasante-dev |
| 7 | Auto Peak Detection Developer | Lambert Klenam Nenemse | @Klenam07 |
| 8 | Evaluation Engineer | Dzah Solomon Sampson Kofi | @ZiglaCity |
| 9 | Experiment and Comparison Analyst | Somuah Kofi Sasu | @KofiSasu |
| 10 | Report and Documentation Lead | Glorious James Okyere | @OkyereJames |
| 11 | Presentation and Demo Lead | Thomas Theophilus Kwasi Kutin | @theThomas-tech |

## Schedule

All tasks live in **GitHub Issues**, one per person per sprint or week, grouped under **Milestones**. Check your assigned issues there rather than in this file.

| Milestone | Due | Goal |
|-----------|-----|------|
| Sprint 1: Foundations | Tue 1 Dec 2026 | Each person writes their own module and tests it on one image |
| Sprint 2: Core methods working | Fri 4 Dec 2026 | Modules merged; filters work end to end; first manual vs auto comparison |
| Sprint 3: Working pipeline end to end | Tue 8 Dec 2026 | v1 methods on the full set, results table, fresh-clone test |
| Week 7: Working first pipeline | Fri 11 Dec 2026 | Fixes and checks; release tag v0.1 |
| Weeks 8 to 10 | Weekly, Fridays | Harder noise, tuning, full evaluation, analysis |
| Week 11: Results with evaluation | Fri 8 Jan 2027 | 1+ quantitative result, 2+ methods compared; draft report |
| Week 12 | Fri 15 Jan 2027 | Polish, talk notes, rehearsal |
| Week 13: Presentation | Week 13 | 10-minute presentation (10% of course grade) |

## How We Work

1. **Pull first.** Run `git pull` before you start, every time.
2. **Never push straight to `main`.** Make a branch named `role<N>/<sprint>-<short-name>`, for example `role3/sprint1-add-stripes`.
3. **Work in your own files.** Each file in `src/` has an owner (named at the top of the file). In `src/filters.py`, Role 5 and Role 6 each keep to their own section.
4. **Open a pull request** that says `Closes #<issue number>`. Your reviewer is the next role number (Role 11 is reviewed by Role 1). The reviewer approves and merges.
5. **Check in on your issue.** Reply `started` when you begin, add a one-line update at the halfway point, and comment `blocked` if you are stuck.
6. **Keep notebooks clean.** Restart and run all cells before committing a notebook.

## Quickstart

```
git clone https://github.com/Barbara-s-Org/DCIT407-Group18-PeriodicNoiseRemovalWithNotchFilters.git
cd DCIT407-Group18-PeriodicNoiseRemovalWithNotchFilters
pip install -r requirements.txt
```

The main notebook is `notebooks/pipeline.ipynb` once the Project Lead has created it.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── clean/          # original images
│   ├── noisy/          # images with synthetic periodic noise
│   └── real/           # real scanned or printed images
├── notebooks/
│   └── pipeline.ipynb  # main pipeline notebook
├── src/
│   ├── noise.py        # noise generation
│   ├── fourier.py      # FFT utilities
│   ├── filters.py      # notch filters
│   ├── detect.py       # automatic peak detection
│   └── metrics.py      # PSNR, SSIM, timing
├── tests/              # small tests for each module
├── docs/               # interfaces.md, notes, parameters
├── demo/               # demo app
├── results/            # tables and figures
├── report/
│   └── figures/
└── slides/
```

 ## Role 10 - Report Quickstart (Sprint 1)

Report outline and introduction live in `report/`:
- `report/outline.md` - Full report structure
- `report/introduction.md` - Introduction chapter

To preview the report, open the files in `report/` on GitHub.
