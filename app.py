import os
import time
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch

import echonet
from echonet.utils.snn_common import load_cnn, build_snn, reset_lifs


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CNN_WEIGHTS = os.path.abspath("best.pt")
SNN_CHECKPOINT = (
    r"C:\Users\priyanka\OneDrive\Desktop\Folder\Capstone\snn_checkpoint_epoch_24.pt"
)

MEAN = np.array(
    [32.17089, 32.344757, 32.69524],
    dtype=np.float32
)

STD = np.array(
    [49.570095, 49.708492, 50.082714],
    dtype=np.float32
)

LIF_THRESHOLD = 0.5
LIF_DECAY = 0.9

FRAMES = 32
PERIOD = 2
MAX_VIDEOS = 3


# --------------------------------------------------
# PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="EchoNet AI | EF Predictor",
    page_icon="🫀",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
.result-card {
    background: white;
    padding: 12px;
    border-radius: 14px;
    border: 1px solid #e5eaf1;
}
.ef-value {
    font-size: 32px;
    font-weight: 750;
    color: #16865b;
}
.small-note {
    color: #64748b;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading fine-tuned SNN...")
def load_model(cnn_path, snn_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    cnn = load_cnn(cnn_path, device)

    snn, metadata = build_snn(
        cnn,
        LIF_THRESHOLD,
        LIF_DECAY,
        device,
        ckpt_path=snn_path
    )

    snn.eval()

    return snn, device, metadata


# --------------------------------------------------
# VIDEO PREPROCESSING
# --------------------------------------------------

def preprocess_video(video_path):

    video = echonet.utils.loadvideo(video_path)

    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError("Unexpected video format.")

    # EchoNet format: C, F, H, W
    video = video.astype(np.float32)

    channels, frame_count, height, width = video.shape

    required_frames = (FRAMES - 1) * PERIOD + 1

    # Pad short videos using the same raw-frame convention
    # as the EchoNet dataset loader.
    if frame_count < required_frames:
        padding = required_frames - frame_count

        video = np.concatenate(
            [
                video,
                np.zeros(
                    (channels, padding, height, width),
                    dtype=np.float32
                )
            ],
            axis=1
        )

        frame_count = video.shape[1]

    # Normalize using the training dataset statistics.
    video = (
        video - MEAN.reshape(3, 1, 1, 1)
    ) / STD.reshape(3, 1, 1, 1)

    # Deterministic centre clip instead of random training clips.
    start = max(
        (frame_count - required_frames) // 2,
        0
    )

    indices = start + PERIOD * np.arange(FRAMES)

    clip = video[:, indices, :, :]

    # Shape: 1, 3, 32, H, W
    tensor = torch.from_numpy(
        np.ascontiguousarray(clip)
    ).unsqueeze(0).float()

    return tensor, frame_count, height, width


# --------------------------------------------------
# SNN INFERENCE
# --------------------------------------------------

@torch.inference_mode()
def predict_ef(model, video_tensor, device, timesteps):

    video_tensor = video_tensor.to(device)

    reset_lifs(model)

    running = None
    prediction = None

    try:
        for step in range(1, timesteps + 1):

            output = model(video_tensor).reshape(-1)

            running = (
                output if running is None
                else running + output
            )

            prediction = running / step

    finally:
        reset_lifs(model)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return float(prediction.item())


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🫀 EchoNet AI")
st.subheader("Echocardiogram Ejection Fraction Prediction")

st.markdown(
    "Upload echocardiogram videos and estimate "
    "Left Ventricular Ejection Fraction (LVEF) "
    "using the fine-tuned CNN–SNN model."
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Model Configuration")

    st.success("Fine-tuned SNN")

    st.write("CNN architecture: R(2+1)D-18")
    st.write("Checkpoint: Epoch 24")

    timesteps = st.select_slider(
        "SNN inference timesteps",
        options=[10, 20, 30, 50],
        value=10
    )

    st.caption(
        "Higher timestep counts require more computation."
    )

    st.divider()

    st.write("Model input: 32 sampled frames (every 2nd frame)")
    st.write("Sampling period: 2")
    st.write("Batch size: 1 video")

    if torch.cuda.is_available():
        st.success(
            "GPU available: " +
            torch.cuda.get_device_name(0)
        )
    else:
        st.warning("Running on CPU")


# --------------------------------------------------
# MODEL FILE CHECK
# --------------------------------------------------

if not os.path.exists(CNN_WEIGHTS):
    st.error(
        f"CNN checkpoint not found: {CNN_WEIGHTS}"
    )
    st.stop()

if not os.path.exists(SNN_CHECKPOINT):
    st.error(
        f"SNN checkpoint not found: {SNN_CHECKPOINT}"
    )
    st.stop()


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

st.header("1. Upload Echocardiogram Videos")

uploaded_files = st.file_uploader(
    "Choose up to 3 AVI videos",
    type=["avi"],
    accept_multiple_files=True
)

if len(uploaded_files) > MAX_VIDEOS:
    st.error("Please upload no more than 3 videos.")
    st.stop()


# --------------------------------------------------
# VIDEO PREVIEW
# --------------------------------------------------

if uploaded_files:

    st.header("2. Video Preview")

    columns = st.columns(
        min(len(uploaded_files), 3)
    )

    for index, uploaded in enumerate(uploaded_files):

        with columns[index]:

            st.markdown(
                f"**Video {index + 1}: {uploaded.name}**"
            )

            # Extract representative frames for browser-compatible preview.
            preview_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".avi", delete=False
                ) as preview_file:
                    preview_file.write(uploaded.getbuffer())
                    preview_path = preview_file.name

                cap = cv2.VideoCapture(preview_path)

                if not cap.isOpened():
                    st.warning("Could not open this video for preview.")
                    continue

                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total <= 0:
                    st.warning("No frames found in this video.")
                    continue

                frame_ids = np.linspace(
                    0, total - 1, min(6, total), dtype=int
                )

                preview_frames = []

                for frame_id in frame_ids:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
                    ok, frame = cap.read()

                    if ok:
                        frame = cv2.cvtColor(
                            frame, cv2.COLOR_BGR2RGB
                        )
                        preview_frames.append(frame)

                cap.release()

                if preview_frames:
                    st.markdown("**6 representative preview frames**")

                    for row_start in range(0, len(preview_frames), 3):
                        frame_columns = st.columns(3)

                        for j, col in enumerate(frame_columns):
                            frame_index = row_start + j

                            if frame_index < len(preview_frames):
                                with col:
                                    st.image(
                                        preview_frames[frame_index],
                                        caption=f"Frame {frame_index + 1}",
                                        width=150
                                    )

                    st.caption(
                        f"{total} total frames | "
                        f"{preview_frames[0].shape[1]} ? "
                        f"{preview_frames[0].shape[0]} pixels"
                    )
                else:
                    st.warning("Could not extract preview frames.")

            finally:
                if preview_path and os.path.exists(preview_path):
                    os.remove(preview_path)

    st.divider()

    run_prediction = st.button(
        "🧠 Run EF Prediction",
        type="primary",
        use_container_width=True
    )

    if run_prediction:

        try:

            model, device, metadata = load_model(
                CNN_WEIGHTS,
                SNN_CHECKPOINT
            )

            st.success(
                f"Model loaded successfully. "
                f"Using {device.type.upper()}."
            )

            st.header("3. Prediction Results")

            results = []

            for index, uploaded in enumerate(uploaded_files):

                st.markdown(
                    f"### Video {index + 1}: {uploaded.name}"
                )

                progress = st.progress(0)

                with tempfile.NamedTemporaryFile(
                    suffix=".avi",
                    delete=False
                ) as temporary:

                    temporary.write(uploaded.getbuffer())
                    temporary_path = temporary.name

                try:

                    progress.progress(15)

                    video_tensor, frame_count, height, width = (
                        preprocess_video(temporary_path)
                    )

                    progress.progress(35)

                    st.caption(
                        f"Frames: {frame_count} | "
                        f"Resolution: {width} × {height}"
                    )

                    start_time = time.perf_counter()

                    ef = predict_ef(
                        model,
                        video_tensor,
                        device,
                        timesteps
                    )

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    progress.progress(100)

                    results.append({
                        "Video": uploaded.name,
                        "Predicted EF (%)": round(ef, 2),
                        "Inference Time (seconds)": round(
                            elapsed, 3
                        ),
                        "Timesteps": timesteps
                    })

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="small-note">
                                PREDICTED EJECTION FRACTION
                            </div>
                            <div class="ef-value">
                                {ef:.2f}%
                            </div>
                            <div class="small-note">
                                Inference time: {elapsed:.3f} seconds
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.progress(100)

                finally:

                    if os.path.exists(temporary_path):
                        os.remove(temporary_path)

                st.divider()

            st.header("4. Results Summary")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            import pandas as pd

            csv_data = pd.DataFrame(results).to_csv(
                index=False
            )

            st.download_button(
                "Download Prediction Results CSV",
                data=csv_data,
                file_name="echonet_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.info(
                "Predictions are experimental model outputs, "
                "not clinical diagnoses."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.exception(error)


else:

    st.info(
        "Upload at least one AVI video to begin."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "EchoNet AI | CNN–SNN Hybrid EF Prediction | "
    "Research Demonstration"
)
