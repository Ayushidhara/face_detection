"""Streamlit application for face detection and local LBPH recognition."""

from __future__ import annotations

from pathlib import Path
from typing import List

import streamlit as st

from face_detection import FaceDetector
from face_recognition import LBPHFaceRecognizer


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "registered_faces"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


st.set_page_config(
    page_title="AI Face Detection and Recognition",
    page_icon="🧑",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main > div { max-width: 1200px; }
    .stButton button { border-radius: 8px; height: 3em; }
    .privacy-box {
        background-color: #f7f9fc; border-left: 5px solid #3498db;
        padding: 12px 16px; border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_detector() -> FaceDetector:
    return FaceDetector()


@st.cache_resource
def get_recognizer() -> LBPHFaceRecognizer:
    return LBPHFaceRecognizer(DATASET_DIR, MODELS_DIR)


detector = get_detector()
recognizer = get_recognizer()

st.title("AI Face Detection and Recognition System")
st.caption("CodSoft Task 5 | OpenCV Haar Cascade + OpenCV LBPH")

st.markdown(
    """
    <div class="privacy-box">
    <strong>Privacy notice:</strong> Register and process only images you have permission to use.
    All reference data remains in this local project. Recognition may be inaccurate; it is not an identity proof.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Recognition Settings")
    threshold = st.slider(
        "LBPH distance threshold",
        min_value=30.0,
        max_value=150.0,
        value=85.0,
        step=1.0,
        help="Lower values are stricter. Higher values accept more uncertain matches.",
    )
    recognizer.confidence_threshold = threshold

    st.divider()
    st.subheader("Registered identities")
    names = recognizer.registered_names()
    if names:
        for name in names:
            col1, col2 = st.columns([3, 1])
            col1.write(name)
            if col2.button("Delete", key=f"delete_{name}", use_container_width=True):
                try:
                    recognizer.delete_identity(name)
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    else:
        st.write("No identities registered.")

    if names and st.button("Delete all data", use_container_width=True):
        recognizer.delete_all()
        st.cache_resource.clear()
        st.rerun()

process_tab, register_tab = st.tabs(["Process Images", "Register a Person"])

with process_tab:
    uploaded_files = st.file_uploader(
        "Upload one or more JPG, JPEG, or PNG images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="process_upload",
    )

    col_detect, col_recognize, col_clear = st.columns([1, 1, 1])
    detect_clicked = col_detect.button("Detect Faces", use_container_width=True)
    recognize_clicked = col_recognize.button(
        "Recognize Faces", use_container_width=True,
        disabled=not recognizer.is_trained(),
        help="Register and train at least one person before recognition.",
    )
    clear_clicked = col_clear.button("Clear Results", use_container_width=True)

    if clear_clicked:
        st.session_state.pop("process_upload", None)
        st.rerun()

    if uploaded_files:
        if detect_clicked or recognize_clicked:
            for index, uploaded_file in enumerate(uploaded_files, start=1):
                try:
                    rgb_image = detector.load_uploaded_image(uploaded_file)
                    faces = detector.detect_faces(rgb_image)
                    labels: List[str] = ["Face"] * len(faces)

                    if recognize_clicked:
                        recognition_results = recognizer.recognize_faces(rgb_image, faces)
                        labels = [name for name, _ in recognition_results]

                    processed = detector.draw_results(rgb_image, faces, labels)
                    st.subheader(f"{index}. {uploaded_file.name}")
                    st.image(processed, caption=f"{len(faces)} face(s) detected", use_container_width=True)

                    if faces:
                        st.success(f"Detected {len(faces)} face(s).")
                        if recognize_clicked:
                            for face_number, ((name, distance), rect) in enumerate(
                                zip(recognizer.recognize_faces(rgb_image, faces),
                                    faces),
                                start=1,
                            ):
                                if name == "Unknown":
                                    st.write(f"Face {face_number}: **Unknown**")
                                else:
                                    st.write(
                                        f"Face {face_number}: **{name}** "
                                        f"(LBPH distance: {distance:.2f})"
                                    )
                    else:
                        st.warning("No faces detected in this image.")
                except ValueError as exc:
                    st.error(f"{uploaded_file.name}: {exc}")
                except Exception as exc:
                    st.error(f"{uploaded_file.name}: Could not process image ({exc})")
        elif not recognize_clicked:
            st.info("Upload complete. Choose Detect Faces or Recognize Faces.")
    else:
        st.info("Choose one or more images to begin.")

with register_tab:
    st.subheader("Consent-based face registration")
    st.caption("Use clear, front-facing reference images of a consenting person.")

    name = st.text_input("Registered person's name", max_chars=80)
    consent = st.checkbox(
        "I confirm that I have permission to use these images for local recognition."
    )
    reference_files = st.file_uploader(
        "Upload reference image(s)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="registration_upload",
    )

    if st.button("Save and Train", use_container_width=True):
        if not consent:
            st.error("Consent confirmation is required.")
        elif not name.strip():
            st.error("Enter the person's registered name.")
        elif not reference_files:
            st.error("Upload at least one reference image.")
        else:
            images = []
            for reference_file in reference_files:
                try:
                    images.append(detector.load_uploaded_image(reference_file))
                except ValueError as exc:
                    st.error(f"{reference_file.name}: {exc}")

            if images:
                try:
                    saved, _ = recognizer.register_samples(name, images)
                    sample_count = recognizer.train()
                    st.success(
                        f"Saved {saved} new reference sample(s). "
                        f"Training complete with {sample_count} total sample(s)."
                    )
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
