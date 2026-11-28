
import hashlib
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from io import BytesIO
from pathlib import Path
import streamlit.components.v1 as components
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Brain MRI Segmentation",
    page_icon="🧠",
    layout="wide"
)

APP_DIR = Path(__file__).resolve().parent
SAMPLE_IMAGES = {
    "Sample MRI 1": APP_DIR / "images" / "mri-1.webp",
    "Sample MRI 2": APP_DIR / "images" / "mri-2.webp",
    "Sample MRI 3": APP_DIR / "images" / "mri-3.webp",
}

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #f3f7fc 0%, #fbfcfe 360px);
    color: #172b4d;
    color-scheme: light;
    --primary-color: #2874bd;
    --background-color: #f3f7fc;
    --secondary-background-color: #ffffff;
    --text-color: #172b4d;
}

.block-container {
    max-width: 1440px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
    border: 1px solid #dce7f3;
    border-radius: 20px;
    background: linear-gradient(115deg, #ffffff 15%, #eaf3ff 100%);
    box-shadow: 0 12px 32px rgba(34, 73, 120, 0.08);
}

.hero-kicker {
    margin: 0 0 .45rem;
    color: #2874bd;
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
}

.hero-title {
    margin: 0;
    color: #15385e;
    font-size: clamp(1.8rem, 3vw, 2.6rem);
    font-weight: 750;
    line-height: 1.2;
}

.hero-copy {
    max-width: 780px;
    margin: .65rem 0 0;
    color: #58708c;
    font-size: 1.03rem;
}

[data-testid="stMetric"] {
    padding: 1rem 1.1rem;
    border: 1px solid #e2eaf3;
    border-radius: 14px;
    background: #ffffff;
    box-shadow: 0 5px 16px rgba(34, 73, 120, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #385675 !important;
    opacity: 1 !important;
}

[data-testid="stMetricLabel"] * {
    color: #385675 !important;
    opacity: 1 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #15385e !important;
    opacity: 1 !important;
    font-weight: 700;
}

[data-testid="stFileUploader"] {
    padding: .8rem;
    border: 1px dashed #9ab7d4;
    border-radius: 14px;
    background: #f8fbff;
}

[data-testid="stImage"] img {
    border-radius: 10px;
}

.stApp button,
.stApp button * {
    color: #ffffff !important;
}

.stApp button {
    background-color: #2874bd !important;
    border-color: #2874bd !important;
    transition: background-color .15s ease, border-color .15s ease;
}

.stApp button:hover {
    background-color: #1d5e9c !important;
    border-color: #1d5e9c !important;
}

.stApp button:hover * {
    color: #ffffff !important;
}

[data-testid="stDialog"] {
    align-items: center !important;
    background: rgba(38, 48, 62, .72) !important;
    backdrop-filter: blur(2px);
}

[data-testid="stDialog"] [role="dialog"] {
    background: #f1f4f8 !important;
    border: 1px solid #d2dbe6;
    border-radius: 18px;
    box-shadow: 0 24px 70px rgba(8, 20, 35, .3);
}

@media (prefers-color-scheme: dark) {
    [data-testid="stDialog"] {
        background: rgba(15, 18, 24, .82) !important;
    }

    [data-testid="stDialog"] [role="dialog"],
    [data-testid="stSpinner"] {
        background: #2b3038 !important;
        border-color: #4b5563;
        color: #f1f5f9 !important;
    }

    [data-testid="stDialog"] [role="dialog"] *,
    [data-testid="stSpinner"] * {
        color: #f1f5f9 !important;
    }

    [data-testid="stDialog"] [role="dialog"] button:not([kind="primary"]) {
        background: #424a56 !important;
        border-color: #5b6573 !important;
    }
}

.stApp:has([data-testid="stSpinner"])::after {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 9998;
    background: rgba(38, 48, 62, .72);
    backdrop-filter: blur(2px);
}

[data-testid="stSpinner"] {
    position: fixed !important;
    top: 50% !important;
    left: 50% !important;
    z-index: 9999 !important;
    width: min(380px, calc(100vw - 2rem));
    padding: 1.75rem !important;
    transform: translate(-50%, -50%);
    border: 1px solid #d2dbe6;
    border-radius: 18px;
    background: #f1f4f8 !important;
    box-shadow: 0 24px 70px rgba(8, 20, 35, .3);
    color: #17365d !important;
    text-align: center;
}

[data-testid="stSpinner"] * {
    color: #17365d !important;
}

#segmentation-results {
    scroll-margin-top: 1.5rem;
}

div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# LOAD MODEL
# =====================================

def get_model_setting(name):
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return None


def get_file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_model_path():
    configured_path = get_model_setting("MODEL_PATH")
    if configured_path:
        model_path = Path(configured_path).expanduser()
        if not model_path.is_absolute():
            model_path = APP_DIR / model_path
    else:
        model_url = get_model_setting("MODEL_URL")
        if model_url:
            url_hash = hashlib.sha256(model_url.encode("utf-8")).hexdigest()[:16]
            model_path = Path(tempfile.gettempdir()) / (
                f"brain_mri_segmentation_{url_hash}.keras"
            )
            expected_hash = get_model_setting("MODEL_SHA256")
            model_is_cached = (
                model_path.is_file()
                and zipfile.is_zipfile(model_path)
            )
            if model_is_cached and expected_hash:
                cached_hash = get_file_sha256(model_path)
                model_is_cached = cached_hash.lower() == expected_hash.lower()

            if not model_is_cached:
                temporary_path = model_path.with_suffix(".download")
                try:
                    with urllib.request.urlopen(model_url, timeout=60) as response:
                        with temporary_path.open("wb") as destination:
                            shutil.copyfileobj(response, destination, length=1024 * 1024)

                    if not zipfile.is_zipfile(temporary_path):
                        raise ValueError(
                            "The configured MODEL_URL did not return a valid .keras "
                            "model archive. Use a direct download URL."
                        )

                    if expected_hash:
                        downloaded_hash = get_file_sha256(temporary_path)
                        if downloaded_hash.lower() != expected_hash.lower():
                            raise ValueError(
                                "The downloaded model does not match MODEL_SHA256."
                            )

                    temporary_path.replace(model_path)
                finally:
                    temporary_path.unlink(missing_ok=True)
        else:
            model_path = APP_DIR / "brain_mri_segmentation.keras"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. The .keras file is excluded "
            "from Git by .gitignore. For deployment, set MODEL_PATH to an existing "
            "model file or configure MODEL_URL in Streamlit secrets with a direct "
            "download URL."
        )

    if not zipfile.is_zipfile(model_path):
        raise ValueError(
            f"Model file at {model_path} is not a valid .keras ZIP archive."
        )

    return model_path


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        str(get_model_path()),
        compile=False
    )

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model loading failed: {e}")

for state_key, default_value in (
    ("active_image_source", None),
    ("confirmation_open", False),
    ("segmentation_confirmed", False),
    ("scroll_to_results", False),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value


def select_uploaded_image():
    st.session_state["active_image_source"] = "upload"
    st.session_state["confirmation_open"] = True
    st.session_state["segmentation_confirmed"] = False


def select_sample_image(sample_name):
    st.session_state["active_image_source"] = sample_name
    st.session_state["confirmation_open"] = True
    st.session_state["segmentation_confirmed"] = False


def request_segmentation_confirmation():
    st.session_state["confirmation_open"] = True


@st.dialog("Start segmentation?")
def show_segmentation_confirmation(image_label):
    st.write(f"Ready to analyze **{image_label}**?")
    st.caption("Segmentation will begin only after you confirm.")

    confirm_column, cancel_column = st.columns(2)
    with confirm_column:
        if st.button(
            "Start segmentation",
            type="primary",
            use_container_width=True
        ):
            st.session_state["confirmation_open"] = False
            st.session_state["segmentation_confirmed"] = True
            st.session_state["scroll_to_results"] = True
            st.rerun()

    with cancel_column:
        if st.button(
            "Cancel",
            use_container_width=True
        ):
            st.session_state["confirmation_open"] = False
            st.session_state["segmentation_confirmed"] = False
            st.rerun()

# =====================================
# HEADER AND IMAGE SELECTION
# =====================================

st.markdown(
    '<div class="hero">'
    '<p class="hero-kicker">MRI analysis workspace</p>'
    '<h1 class="hero-title">🧠 Brain MRI Segmentation</h1>'
    '<p class="hero-copy">Explore an MRI scan, review the predicted segmentation, '
    'and inspect the analysis in one place.</p>'
    '</div>',
    unsafe_allow_html=True
)

st.subheader("1. Upload an MRI image")
st.caption("Choose a PNG or JPG image. You will be asked to confirm before analysis starts.")
uploaded_file = st.file_uploader(
    "Upload an MRI image",
    type=["png", "jpg", "jpeg"],
    help="Supported formats: PNG, JPG, and JPEG.",
    key="mri_upload",
    on_change=select_uploaded_image
)

st.subheader("Or try one of the sample scans")
st.caption("Select any included sample to review it and confirm segmentation.")

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("⚙️ Analysis settings")

st.sidebar.info(
    "Adjust the prediction threshold and display options before reviewing results."
)

threshold = st.sidebar.slider(
    "Segmentation Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

show_contours = st.sidebar.checkbox(
    "Show tumor boundary",
    value=True
)

if model_loaded:
    st.sidebar.success("Segmentation model ready")

# =====================================
# SAMPLE IMAGE GALLERY
# =====================================

sample_columns = st.columns(3)
for column, (sample_name, sample_path) in zip(sample_columns, SAMPLE_IMAGES.items()):
    with column:
        with st.container(border=True):
            sample_preview = ImageOps.pad(
                Image.open(sample_path).convert("RGB"),
                (600, 400),
                color=(12, 19, 32)
            )
            st.image(sample_preview, use_container_width=True)
            st.caption(sample_name)
            st.button(
                "Selected" if st.session_state["active_image_source"] == sample_name else "Use this sample",
                key=f"select_{sample_name.lower().replace(' ', '_')}",
                use_container_width=True,
                on_click=select_sample_image,
                args=(sample_name,)
            )

active_image_source = st.session_state["active_image_source"]
source_image = None
source_label = None
if active_image_source == "upload" and uploaded_file is not None:
    source_label = uploaded_file.name
    source_image = Image.open(uploaded_file).convert("RGB")
elif active_image_source in SAMPLE_IMAGES:
    source_label = active_image_source
    source_image = Image.open(SAMPLE_IMAGES[active_image_source]).convert("RGB")

if (
    st.session_state["confirmation_open"]
    and source_image is not None
    and model_loaded
):
    show_segmentation_confirmation(source_label)

if source_image is not None:
    st.caption(f"Selected image: {source_label}")

if source_image is not None and not st.session_state["segmentation_confirmed"]:
    if not st.session_state["confirmation_open"]:
        st.info("Segmentation has not started. Confirm when you are ready.")
        st.button(
            "Ask to start segmentation",
            on_click=request_segmentation_confirmation
        )

st.warning(
    "Research demonstration only. Results are not a medical diagnosis."
)

if (
    source_image is not None
    and model_loaded
    and st.session_state["segmentation_confirmed"]
):
    # Read uploaded image or selected sample
    original = np.array(source_image)

    # =================================
    # PREPROCESS IMAGE
    # =================================

    resized = cv2.resize(
        original,
        (256, 256)
    )

    # Convert RGB to BGR to match
    # the OpenCV-based training pipeline
    resized = cv2.cvtColor(
        resized,
        cv2.COLOR_RGB2BGR
    )

    normalized = resized.astype(
        np.float32
    ) / 255.0

    input_image = np.expand_dims(
        normalized,
        axis=0
    )

    # =================================
    # MODEL PREDICTION
    # =================================

    analysis_started_at = time.perf_counter()
    with st.spinner("Analyzing the MRI. Please wait while segmentation runs..."):

        prediction = model.predict(
            input_image,
            verbose=0
        )

        probability = prediction[0, :, :, 0]

        # Binary segmentation mask
        mask = (
            probability > threshold
        ).astype(np.uint8)
        time.sleep(max(0, 0.8 - (time.perf_counter() - analysis_started_at)))

    # =================================
    # CALCULATE METRICS
    # =================================

    tumor_pixels = int(np.sum(mask))

    total_pixels = mask.size

    tumor_percentage = (
        tumor_pixels / total_pixels
    ) * 100

    # Number of connected tumor regions
    num_labels, labels = cv2.connectedComponents(
        mask
    )

    tumor_regions = num_labels - 1

    # =================================
    # CREATE OVERLAY
    # =================================

    display_image = cv2.resize(
        original,
        (256, 256)
    )

    overlay = display_image.copy()

    # Red tumor region
    overlay[mask == 1] = [255, 0, 0]

    # Blend original and segmentation
    overlay = cv2.addWeighted(
        display_image,
        0.65,
        overlay,
        0.35,
        0
    )

    # =================================
    # CONTOUR DETECTION
    # =================================

    if show_contours:

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        overlay = cv2.drawContours(
            overlay,
            contours,
            -1,
            (0, 255, 0),
            1
        )

    # =================================
    # DISPLAY RESULTS
    # =================================

    st.divider()

    st.markdown(
        '<div id="segmentation-results"></div>',
        unsafe_allow_html=True
    )
    st.subheader("2. Segmentation results")
    st.caption("Compare the source scan with the predicted mask and highlighted regions.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Original MRI**")
        st.image(
            display_image,
            use_container_width=True
        )

    with col2:
        st.markdown("**Predicted Tumor Mask**")
        st.image(
            mask * 255,
            clamp=True,
            use_container_width=True
        )

    with col3:
        st.markdown("**Tumor Overlay**")
        st.image(
            overlay,
            use_container_width=True
        )

    # =================================
    # METRICS DASHBOARD
    # =================================

    st.divider()

    st.subheader("3. Analysis summary")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Tumor Pixels",
        f"{tumor_pixels:,}"
    )

    m2.metric(
        "Affected Area",
        f"{tumor_percentage:.2f}%"
    )

    m3.metric(
        "Tumor Regions",
        tumor_regions
    )

    # =================================
    # PROBABILITY MAP
    # =================================

    st.subheader("Prediction confidence map")
    st.caption("Brighter areas indicate pixels with a higher predicted tumor probability.")

    fig, ax = plt.subplots(figsize=(7, 5))

    heatmap = ax.imshow(
        probability,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    ax.axis("off")

    fig.colorbar(
        heatmap,
        ax=ax,
        label="Predicted probability"
    )

    st.pyplot(fig)

    plt.close(fig)

    # =================================
    # DOWNLOAD RESULTS
    # =================================

    st.divider()

    st.subheader("Download results")

    col1, col2 = st.columns(2)

    # Convert mask to PNG
    mask_image = Image.fromarray(
        mask * 255
    )

    mask_buffer = BytesIO()

    mask_image.save(
        mask_buffer,
        format="PNG"
    )

    # Convert overlay to PNG
    overlay_image = Image.fromarray(
        overlay.astype(np.uint8)
    )

    overlay_buffer = BytesIO()

    overlay_image.save(
        overlay_buffer,
        format="PNG"
    )

    with col1:
        st.download_button(
            "⬇️ Download Segmentation Mask",
            data=mask_buffer.getvalue(),
            file_name="tumor_mask.png",
            mime="image/png"
        )

    with col2:
        st.download_button(
            "⬇️ Download Tumor Overlay",
            data=overlay_buffer.getvalue(),
            file_name="tumor_overlay.png",
            mime="image/png"
        )

    st.success(
        "MRI segmentation completed successfully!"
    )

    if st.session_state["scroll_to_results"]:
        components.html(
            """
            <script>
                const results = window.parent.document.getElementById("segmentation-results");
                if (results) {
                    results.scrollIntoView({ behavior: "smooth", block: "start" });
                }
            </script>
            """,
            height=0
        )
        st.session_state["scroll_to_results"] = False


elif source_image is not None and not model_loaded:
    st.error("Please fix the model loading error first.")

elif source_image is None:
    st.info("Upload an image or choose one of the sample scans to begin.")
