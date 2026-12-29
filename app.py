import os

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TUMOR_MODEL_PATH = os.path.join(BASE_DIR, "models", "tumor_model.pt")

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Size Cam — Brain Tumor Detection & Object Measurement",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Size Cam: Dual-Module Computer Vision System")
st.markdown(
    "Research Platform: **Brain Tumor Detection** & **Reference-Based Object Measurement**"
)
st.warning(
    "⚠️ Educational/research project only. The brain tumor module's predictions "
    "are **not a medical diagnosis**. Please consult a qualified medical professional "
    "for any health concerns."
)


# --- MODEL LOADERS ---
@st.cache_resource
def load_tumor_model():
    if os.path.exists(TUMOR_MODEL_PATH):
        return YOLO(TUMOR_MODEL_PATH)
    return None


@st.cache_resource
def load_seg_model():
    # Downloaded automatically by Ultralytics on first run if not present.
    return YOLO("yolov8m-seg.pt")


tumor_model = load_tumor_model()
seg_model = load_seg_model()


def load_image_rgb(uploaded_file):
    """Open an uploaded image and always return an RGB PIL image.

    MRI scans are often grayscale and some photos have an alpha channel;
    converting to RGB keeps the model input consistent and avoids crashes.
    """
    return Image.open(uploaded_file).convert("RGB")


# --- INTERFACE TABS ---
tab1, tab2 = st.tabs(
    ["🧠 Feature 1: Brain Tumor Detection", "📏 Feature 2: Object Height Measurement"]
)

# ==========================================
# TAB 1: BRAIN TUMOR DETECTION
# ==========================================
with tab1:
    st.header("Brain Tumor Classification & Localization")
    st.write(
        "Upload a brain MRI scan (.jpg, .png, .jpeg). The fine-tuned YOLOv8m model "
        "detects and localizes glioma, meningioma, and pituitary tumors."
    )

    conf_threshold = st.slider(
        "Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05,
        help="Detections below this confidence are hidden. Lower it if nothing is detected.",
    )

    uploaded_mri = st.file_uploader(
        "Choose an MRI Scan...", type=["jpg", "png", "jpeg"], key="mri"
    )

    if uploaded_mri is not None:
        col1, col2 = st.columns(2)
        image_mri = load_image_rgb(uploaded_mri)

        with col1:
            st.image(image_mri, caption="Uploaded MRI Scan", use_container_width=True)

        if st.button("Analyze MRI Scan"):
            if tumor_model is None:
                st.error(
                    "Error: 'models/tumor_model.pt' not found! "
                    "Place the trained model weights in the 'models' folder."
                )
            else:
                with st.spinner("Processing MRI through fine-tuned YOLOv8 model..."):
                    img_array = np.array(image_mri)
                    results = tumor_model(img_array, conf=conf_threshold)

                    res_plotted = results[0].plot()
                    with col2:
                        st.image(
                            res_plotted,
                            caption="AI Detection Result",
                            use_container_width=True,
                        )

                    st.subheader("Detection Results")
                    boxes = results[0].boxes
                    if len(boxes) > 0:
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            conf = float(box.conf[0]) * 100
                            class_name = results[0].names[cls_id]
                            st.success(
                                f"**Detected:** {class_name} (Confidence: {conf:.2f}%)"
                            )
                    else:
                        st.info(
                            "No tumor detected above the confidence threshold. "
                            "Try lowering the threshold."
                        )

# ==========================================
# TAB 2: OBJECT HEIGHT MEASUREMENT
# ==========================================
with tab2:
    st.header("Reference-Based Object Height Measurement")
    st.write(
        "Upload an image containing the object you want to measure **and** a reference "
        "object whose real height you know (for example, a coin or a bottle). "
        "Both should be at roughly the same distance from the camera."
    )

    ref_real_size = st.number_input(
        "Known reference object height (cm)", value=2.5, min_value=0.1
    )

    uploaded_obj = st.file_uploader(
        "Choose Object Image...", type=["jpg", "png", "jpeg"], key="obj"
    )

    if uploaded_obj is not None:
        image_obj = load_image_rgb(uploaded_obj)
        col_orig, col_proc = st.columns(2)
        with col_orig:
            st.image(image_obj, caption="Uploaded Image", use_container_width=True)

        # Run segmentation once and remember the detections for this image,
        # so the user can choose which object is the reference and which is the target.
        image_key = f"{uploaded_obj.name}-{uploaded_obj.size}"
        if st.session_state.get("seg_image_key") != image_key:
            with st.spinner("Segmenting objects..."):
                results = seg_model(np.array(image_obj))
            detections = []
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                detections.append(
                    {
                        "label": results[0].names[int(box.cls[0])],
                        "confidence": float(box.conf[0]),
                        "height_px": float(abs(xyxy[3] - xyxy[1])),
                    }
                )
            st.session_state["seg_image_key"] = image_key
            st.session_state["seg_detections"] = detections
            st.session_state["seg_plot"] = results[0].plot()

        detections = st.session_state["seg_detections"]
        with col_proc:
            st.image(
                st.session_state["seg_plot"],
                caption="Instance Segmentation Result",
                use_container_width=True,
            )

        if len(detections) >= 2:
            options = [
                f"{i + 1}. {d['label']} — {d['height_px']:.0f} px "
                f"(confidence {d['confidence'] * 100:.0f}%)"
                for i, d in enumerate(detections)
            ]
            col_ref, col_target = st.columns(2)
            with col_ref:
                ref_idx = st.selectbox(
                    "Which object is the reference (known height)?",
                    range(len(options)),
                    format_func=lambda i: options[i],
                    index=int(np.argmin([d["height_px"] for d in detections])),
                )
            with col_target:
                target_idx = st.selectbox(
                    "Which object do you want to measure?",
                    range(len(options)),
                    format_func=lambda i: options[i],
                    index=int(np.argmax([d["height_px"] for d in detections])),
                )

            if ref_idx == target_idx:
                st.warning("Please choose two different objects.")
            elif st.button("Calculate Height"):
                ref_pixel_height = detections[ref_idx]["height_px"]
                target_pixel_height = detections[target_idx]["height_px"]

                calibration_ratio = ref_pixel_height / ref_real_size  # px per cm
                target_real_height = target_pixel_height / calibration_ratio

                st.subheader("Measurement Results")
                st.metric("Reference Pixel Height", f"{ref_pixel_height:.1f} px")
                st.metric("Target Pixel Height", f"{target_pixel_height:.1f} px")
                st.metric("Estimated Physical Height", f"{target_real_height:.2f} cm")

                st.latex(
                    r"R = \frac{P_{\text{ref}}}{D_{\text{real}}} = \frac{"
                    + f"{ref_pixel_height:.1f}"
                    + r"}{"
                    + f"{ref_real_size}"
                    + r"} = "
                    + f"{calibration_ratio:.2f}"
                    + r"\text{ px/cm}"
                )
                st.latex(
                    r"D_{\text{target}} = \frac{P_{\text{target}}}{R} = \frac{"
                    + f"{target_pixel_height:.1f}"
                    + r"}{"
                    + f"{calibration_ratio:.2f}"
                    + r"} = "
                    + f"{target_real_height:.2f}"
                    + r"\text{ cm}"
                )
                st.caption(
                    "Estimate only: accuracy depends on the reference and target being "
                    "at a similar distance from the camera and on correct detection."
                )
        else:
            st.warning(
                "Detection warning: please ensure both the target object and the "
                "reference object are clearly visible in the image."
            )
