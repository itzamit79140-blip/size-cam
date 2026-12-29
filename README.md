# Size Cam — Dual-Module Computer Vision System

A Streamlit web application with two computer-vision modules:

1. **Brain Tumor Detection** — a fine-tuned YOLOv8m model that detects and localizes
   brain tumors in MRI scans across three classes: **glioma, meningioma, and pituitary tumor**.
2. **Reference-Based Object Measurement** — a YOLOv8m-seg segmentation model that estimates
   an object's real-world height from a photograph using a reference object of known size.

> ⚠️ The brain tumor module is a research/educational project. Its predictions are **not a medical diagnosis**.

## Brain Tumor Module

- **Dataset:** 3,064 MRI images with YOLO-format bounding-box annotations,
  stratified 80/10/10 re-split (Train: 2,450 · Validation: 305 · Test: 309)
- **Classes:** glioma, meningioma, pituitary tumor
- **Training:** YOLOv8m (`yolov8m.pt` pretrained weights), 50 epochs,
  Google Colab (Tesla T4 GPU)
- **App flow:** upload an MRI scan → the model annotates the image and lists detected
  tumor classes with confidence scores (adjustable confidence threshold)

### Model Performance

Evaluated with Ultralytics YOLOv8 validation:

| Split | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| Validation | 0.922 | 0.868 | 0.927 | 0.670 |

> Note: the original dataset splits were heavily class-imbalanced and the
> class order was mislabelled. The dataset was re-split in a stratified way
> with corrected class labels and the model retrained for 50 epochs, which
> improved validation mAP50 from 0.659 to 0.927. These numbers are
> indicative research results, not clinical-grade performance.

![Sample detection on test MRI scans](assets/sample-detection.jpg)

## Object Measurement Module

- Uses YOLOv8m-seg instance segmentation to locate objects in a photo
- The user selects which detected object is the reference and which is the target
- Pixel scale = reference height in pixels ÷ reference real height in cm
- Estimated target height = target height in pixels ÷ pixel scale

## Tech Stack

Python · Streamlit · Ultralytics YOLOv8 · OpenCV · NumPy · Pillow

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Place the trained tumor model at `models/tumor_model.pt` before running.
The segmentation weights (`yolov8m-seg.pt`) are downloaded automatically by Ultralytics on first run.
Model weights and the dataset are not included in this repository because of their size.

## Review Paper

A review paper covering the methods, dataset, training workflow, and limitations of both
modules is included in [`docs/review-paper.pdf`](docs/review-paper.pdf).

## Author

**Amit Kumar** — M.Tech CSE (AI/ML), Manipal University Jaipur
[LinkedIn](https://www.linkedin.com/in/amit-kumar-233405303) · [GitHub](https://github.com/itzamit79140-blip)
