# Brain MRI Segmentation

A Streamlit dashboard for experimenting with brain MRI tumor segmentation. It loads a pre-trained TensorFlow/Keras model, predicts a pixel-level mask, and presents the scan, mask, overlay, summary metrics, and confidence map together.

> **Research demonstration only.** This project is not a medical device. Its output is not a diagnosis and must not be used to guide clinical decisions.

## Features

- Upload a PNG, JPG, or JPEG MRI image, or try one of the three bundled example scans.
- Confirm before starting segmentation.
- Adjust the prediction threshold and toggle tumor boundary contours in the sidebar.
- Review the source scan, predicted binary mask, and tumor overlay side by side.
- View predicted tumor-pixel count, affected-pixel percentage, connected regions, and a probability map.
- Download the segmentation mask and overlay as PNG files.
- View a centered progress indicator while a prediction is running.

## How it works

1. The dashboard loads `brain_mri_segmentation.keras` with TensorFlow/Keras.
2. The selected image is converted to RGB, resized to 256 × 256, converted to BGR, and normalized to the 0–1 range before prediction.
3. The model's probability output is thresholded (default `0.50`) to produce a binary mask.
4. OpenCV counts connected mask regions and creates the colored overlay. Matplotlib displays the probability map.

The **Affected Area** metric is the percentage of positive pixels on the resized 256 × 256 input. It is not a physical area or tumor-volume measurement. Model output depends on the trained model and input scan; no clinical validation is implied.

## Project files

```text
.
├── app.py                         # Streamlit dashboard and inference flow
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Excludes local environments, caches, and model weights
├── brain_mri_segmentation.keras   # Required pre-trained model (not tracked by Git)
└── images/
    ├── mri-1.webp                 # Bundled sample scan
    ├── mri-2.webp                 # Bundled sample scan
    └── mri-3.webp                 # Bundled sample scan
```

The included notebook reference uses the Kaggle **LGG MRI Segmentation** dataset: [mateuszbuda/lgg-mri-segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). The dataset is not required to run the dashboard with its bundled example images.

## Requirements

- Python with a TensorFlow-compatible version available for your platform.
- The packages listed in `requirements.txt`.
- The pre-trained model file named exactly `brain_mri_segmentation.keras` in the project root.

The model file is excluded by `.gitignore` because it is large. It is present in some local working copies, but is not included when cloning or publishing this repository. Obtain the model through your project's approved distribution method and place it in the project root before launching the app. Do not commit model weights or other large/private data unless you have checked their license and repository policy.

The app has been run locally with Python 3.12.3, TensorFlow 2.21.0, and Streamlit 1.67.0. TensorFlow availability can vary by operating system and Python version.

## Run on Windows

Open PowerShell in the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ensure `brain_mri_segmentation.keras` is in the project root, then start Streamlit:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>).

If PowerShell activation is restricted, run Streamlit directly through the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Run on macOS or Linux

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place `brain_mri_segmentation.keras` in the project root and launch:

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit.

## Using the dashboard

1. Upload an MRI image, or select **Use this sample** on one of the example cards.
2. Confirm **Start segmentation** in the dialog. Choose **Cancel** to return without running inference.
3. Optionally adjust **Segmentation Threshold** or **Show tumor boundary** in the sidebar; the dashboard reruns with the updated settings.
4. Review the segmentation results, analysis summary, and confidence map.
5. Use the download buttons to save the PNG mask and overlay.

