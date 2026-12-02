# DCIT 407: Semester Project Instructions (2026)

> Transcribed from the official course handout *DCIT 407 Semester Project Instructions 2026.pdf*
> so the whole team works from the same requirements. Our assigned topic is at the bottom.

## 1. Project Grouping

- Students are divided into 24 groups.
- Each group has been assigned one image processing project topic.
- Groups must work strictly on their assigned topic.
- Topic changes are not normally allowed. Two groups may not swap topics without approval.

## 2. Project Requirements

Each group is expected to complete the following.

### 2.1 Theory

- Clearly explain the image processing concept related to the project.
- Include relevant mathematical explanations where applicable (for example, the transformation
  function, kernel, transform equations or evaluation formulas used).

### 2.2 Implementation

- Implement the project using Python.
- Use OpenCV, NumPy and Matplotlib. SciPy, scikit-image (for example, for PSNR and SSIM) and
  Pandas are also allowed. For a project that needs a user interface (such as the photo editor),
  Tkinter or Streamlit may be used.
- **Core algorithm requirement:** each group must implement the central algorithm of its topic
  from first principles using NumPy (or plain Python loops), for example histogram equalization,
  a spatial filter, a notch filter or a Wiener filter. The group must then **compare its own
  implementation with the equivalent OpenCV function**. Calling a single OpenCV function does not
  satisfy this requirement.
- Deep learning and pretrained models are not required and must not form the core of the project.
  A small learned baseline may be added only as an optional comparison, and it must be clearly
  labelled as such.
- Students may use VS Code, Jupyter Notebook, Google Colab or any other suitable Python
  development environment.
- The implementation must be properly organized, documented and easy to understand. It must run
  from start to finish on another computer by following the README.

### 2.3 Data and Results

- Use real or publicly available images, and state the source and licence of every dataset used.
- Projects do not require training data. A set of about 20 to 100 test images (or a few short
  video clips) is enough, together with a reference for evaluation, such as ground-truth masks,
  manual counts or the clean original image.
- Medical, biometric and personal images must be public and anonymised. Any photograph of a person
  taken by the group requires that person's consent.
- Show the original and processed images side by side.
- **Quantitative evaluation (compulsory):** report at least one measurable result, for example
  PSNR, SSIM, accuracy, counting error, IoU, F-measure or processing time.
- **Comparison (compulsory):** compare at least two methods or two parameter settings, with a short
  table or chart.

### 2.4 Discussion

- Explain the results obtained, including cases where the method failed.
- Discuss the strengths and limitations of the implementation.
- Explain possible real-world applications of the project.

### 2.5 Documentation

- Code must be well-structured and properly commented.
- The project report must include:
  - Introduction
  - Methodology
  - Results
  - Discussion
  - Conclusion
  - References (dataset sources and any papers, books or websites used)
- The report should be submitted as a PDF or Markdown file in the repository, and should be
  roughly **8 to 15 pages including figures**.

## 3. GitHub Organisation (Compulsory)

A GitHub organisation has been created for DCIT 407, and all semester projects will be managed and
submitted through it.

### What Group Leaders Must Do

- Only group leaders are required to complete the course Google Form (link in the original handout).
- Group leaders must provide: full name, student ID, university email address, group number,
  project topic and GitHub username.
- These details are required to add group leaders to the GitHub organisation.
- Once added, the group leader will create the group's project repository and add the other group
  members as collaborators.

*Incorrect GitHub usernames or email addresses may delay access to the organisation.*

### Repository Rules

- Name the repository using the format `DCIT407-Group<number>-<ProjectName>`, for example
  `DCIT407-Group07-LeafDiseaseDetector`.
- **Every member must contribute to the repository using their own GitHub account. Commit history
  will be used to confirm individual contribution.**
- Do not push very large datasets. Include a small set of sample images and link to the full
  dataset in the README.

## 4. Submission Guidelines

All project files must be pushed to the group's GitHub repository before the final submission
deadline. Each repository should contain:

- The complete project source code.
- A `README.md` file explaining the project, how to install the requirements, how to run the code
  and what results to expect.
- A `requirements.txt` file (or equivalent environment file).
- Sample images used for testing, where applicable, and a link to any larger dataset.
- The project report (see Section 2.5).
- Presentation slides.
- Any other files necessary to reproduce the results.

## 5. Presentation

Each group will give a presentation of **10 minutes, followed by 5 minutes of questions**. All group
members must take part in the presentation or in answering questions. **A live demonstration of
the working code is expected.**

The presentation should cover:

- Project overview
- Theoretical background
- Methodology and implementation
- Results and demonstrations (including the quantitative evaluation)
- Challenges encountered
- Conclusion

---

## Our assigned topic (Group 18)

| # | Domain | Project | Description | Evaluation reference |
|---|--------|---------|-------------|----------------------|
| 18 | Restoration and analysis | **Periodic noise removal with notch filters** | Removes stripes or moiré patterns from scanned or printed images in the Fourier domain | Clean originals after adding synthetic periodic noise |
