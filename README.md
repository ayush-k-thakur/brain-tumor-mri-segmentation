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
└── images/
    ├── mri-1.webp                 # Bundled sample scan
    ├── mri-2.webp                 # Bundled sample scan
    └── mri-3.webp                 # Bundled sample scan
```

The included notebook reference uses the Kaggle **LGG MRI Segmentation** dataset: [mateuszbuda/lgg-mri-segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). The dataset is not required to run the dashboard with its bundled example images.

## Requirements

- Python with a TensorFlow-compatible version available for your platform.
- The packages listed in `requirements.txt`.
- A Google Drive file ID for the trained `brain_mri_segmentation.keras` model, configured as `MODEL_FILE_ID`.

The app uses `gdown` to download the model from Google Drive into the runtime's temporary directory, then loads it with TensorFlow/Keras. The model does not need to be committed to GitHub or stored beside `app.py`. The Drive file must be accessible to the deployed app (for example, set sharing to **Anyone with the link — Viewer**).

The app has been run locally with Python 3.12.3, TensorFlow 2.21.0, and Streamlit 1.67.0. TensorFlow availability can vary by operating system and Python version.

## Deploy on Streamlit Community Cloud

1. Upload `brain_mri_segmentation.keras` to Google Drive.
2. Make the file accessible to the deployed app. For a public link, set sharing to **Anyone with the link — Viewer**.
3. Copy the file ID from its share URL. For a URL like `https://drive.google.com/file/d/FILE_ID/view`, the ID is the `FILE_ID` part.
4. In your app's **Settings → Secrets** in Streamlit Community Cloud, add:

   ```toml
   MODEL_FILE_ID = "your-google-drive-file-id"
   ```

5. Add `gdown` through `requirements.txt` (already included in this project), then deploy or reboot the app. On startup, `gdown` downloads the model to temporary storage and TensorFlow/Keras loads it. Streamlit caches the loaded model for subsequent reruns; a fresh deployment or restart may download it again.

Do not commit `.streamlit/secrets.toml` or the model weights to GitHub.

## Run on Windows

Open PowerShell in the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For local runs, create `.streamlit/secrets.toml` and set your Drive file ID:

```toml
MODEL_FILE_ID = "your-google-drive-file-id"
```

Then start Streamlit:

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

Create `.streamlit/secrets.toml` with your Drive file ID as above, then launch:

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

