import streamlit as st
import tempfile
import os
import random
import time
import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from inference import load_model, predict_image

MODEL_MIXED_PATH = "src/model.pth"
MODEL_CASIA_PATH = "src/model_casia.pth"

model_mixed = load_model(MODEL_MIXED_PATH)
model_casia = load_model(MODEL_CASIA_PATH)


# ------------UI Setup----------------
st.set_page_config(page_title="Image Integrity Analyzer", layout="wide")
# Sidebar
st.sidebar.title("About")
st.sidebar.info(
    "This tool analyzes image integrity using multiple forensic domains:\n\n-Metadata\n-Compression\n-Statistical\n-Steganography"
)
st.sidebar.write("Developed for forensic analysis pipeline")

# Header
st.title("Deep Image Forgery Detection")
st.write("Upload an image to analyze potential tampering")

uploaded_file = st.file_uploader(
    "Upload Image", type=["jpg", "jpeg", "png", "tif", "tiff"]
)


def extract_scores(domain_results):
    scores = {}
    for domain, data in domain_results.items():
        scores[domain] = {"score": round(data.get("score", 0), 2)}
    return scores


# ------------MAIN---------------
if uploaded_file:
    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        image_path = tmp.name
    col1, col2 = st.columns([1, 1])

    # Show image
    with col1:
        st.image(image_path, caption="Uploaded Image", use_container_width=True)

    with col2:
        st.info("Click analyze to run forensic checks")

        if st.button("Analyze Image"):
            progress = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress.progress(i + 1)

            with st.spinner("Running forensic analysis...."):
                label_mixed, score_mixed = predict_image(model_mixed, image_path)
                label_casia, score_casia = predict_image(model_casia, image_path)

                score_mixed = round(score_mixed.item(), 4)
                score_casia = round(score_casia.item(), 4)

            # ------------- RESULT------------
            st.subheader("Model Result Comparison")

            st.write(f"**Mixed Model →** {label_mixed} (Confidence: {score_mixed})")
            st.write(f"**CASIA Model →** {label_casia} (Confidence: {score_casia})")
            st.write(
                f"**Confidence Score Range:** 0-0.5 (Authentic); 0.5-1.0 (Tampered)"
            )

            # Final decision (use mixed as primary)
            st.subheader("Final Verdict")

            if label_mixed == "Tampered":
                st.error(f"Tampered Image! (Confidence: {score_mixed})")
            else:
                st.success(f"Authentic Image! (Confidence: {score_mixed})")

            # Highlight disagreement
            if label_mixed != label_casia:
                st.warning("⚠️ Models disagree — potential edge case")

    os.remove(image_path)
