# Deepfake Detection System

An AI-powered image classification application that detects whether an uploaded image is **REAL** or **FAKE** using a fine-tuned Vision Transformer (ViT) model. The project provides a simple interactive interface built with Gradio, supporting both image uploads and webcam input.

## Overview

The application processes an input image, extracts visual features using a Vision Transformer, and predicts the most likely class:

- **REAL** — the model classifies the image as real.
- **FAKE** — the model classifies the image as fake.

Along with the predicted label, the interface displays the model's confidence score and class probability values.

> **Note:** This repository currently implements image-level classification. It does not perform video-frame extraction or video-level deepfake detection.

## Features

- Real-time image classification through an interactive Gradio interface.
- Upload an image from your device.
- Capture an image using a webcam.
- Predict REAL or FAKE.
- Display prediction confidence and class probabilities.
- Load the trained model and image processor locally using Hugging Face Transformers.
- Run inference using PyTorch on CPU.

## Tech Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning framework | PyTorch |
| Model architecture | Vision Transformer (ViT) |
| Model utilities | Hugging Face Transformers |
| Image processing | PIL (Pillow), NumPy |
| User interface | Gradio |
| Inference device | CPU |

## Repository Structure

```text
Deepfake_Detection/
├── deepfake project/
│   ├── config.json
│   └── preprocessor_config.json
├── flagged/
│   ├── image/
│   ├── output/
│   └── log.csv
├── test.py
├── .gitignore
└── README.md
```

**Important files and directories:**

- `test.py` — loads the model, preprocesses images, runs predictions, and launches the Gradio application.
- `deepfake project/config.json` — model architecture and class-label configuration.
- `deepfake project/preprocessor_config.json` — image preprocessing configuration.
- `flagged/` — Gradio-generated flagged-image and log data.

The trained model weights are not included in the repository. The application expects the complete model directory, including its weights, to be available locally.

## Model Information

The project uses the `ViTForImageClassification` architecture from Hugging Face Transformers.

| Configuration | Value |
|---|---|
| Architecture | Vision Transformer |
| Model type | ViT |
| Input image size | 224 × 224 |
| Number of classes | 2 |
| Class 0 | REAL |
| Class 1 | FAKE |
| Hidden size | 768 |
| Transformer layers | 12 |
| Attention heads | 12 |
| Inference framework | PyTorch |

### Image Preprocessing

Before inference, each image is:

1. Converted to RGB.
2. Resized to 224 × 224 pixels by the configured image processor.
3. Rescaled and normalized using the processor configuration.
4. Converted into tensors for model inference.

### Prediction Pipeline

```text
Input Image
    |
    v
Image Preprocessing
    |
    v
Vision Transformer (ViT)
    |
    v
Classification Logits
    |
    v
Softmax Probability
    |
    v
Predicted Class + Confidence
    |
    v
Gradio Results Interface
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Om236-bee/Deepfake_Detection.git
cd Deepfake_Detection
```

### 2. Create a Virtual Environment

Using Python's built-in virtual environment:

**macOS / Linux**

```bash
python3 -m venv deepfake_env
source deepfake_env/bin/activate
```

**Windows**

```powershell
python -m venv deepfake_env
deepfake_env\\Scripts\\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install torch transformers gradio pillow numpy
```

For reproducible deployments, use a tested and pinned dependency file. The repository does not currently include a `requirements.txt`.

### 4. Configure the Model Path

The model-loading code in `test.py` currently uses a machine-specific absolute path:

```python
MODEL_PATH = "/Users/omprakashrout/Downloads/deepfake project"
```

Change this to the path of your local model directory.

For example, when using the model directory inside the cloned repository:

```python
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "deepfake project"
)
```

Ensure the directory contains all required model files, especially:

- `config.json`
- `preprocessor_config.json`
- Model weights, such as `model.safetensors` or `pytorch_model.bin`

The model weights are excluded from Git by the repository's `.gitignore`. You must obtain or place the trained weights separately.

### 5. Run the Application

```bash
python test.py
```

The application launches a Gradio interface. The current script uses `share=True`, which creates a publicly accessible Gradio sharing link, and `inbrowser=True`, which attempts to open the interface in a browser.

**Security note:** Do not enable public sharing for sensitive images or an unreviewed deployment. Use `demo.launch(share=False)` for local-only access.

## Using the Application

1. Start the application.
2. Select the **Upload** tab to choose an image, or the **Webcam** tab to capture one.
3. The application processes the image automatically.
4. View the predicted REAL or FAKE label.
5. Review the confidence score and class probabilities.
6. Select **Clear** to reset the interface.

## Project Limitations

- The current implementation classifies images, not complete videos.
- Prediction quality depends on the training dataset, model weights, and image quality.
- A confidence score is the model's estimated class probability, not a guarantee that the prediction is correct.
- The repository does not currently provide a complete training pipeline, dataset, evaluation report, or model weights.
- The current inference implementation runs on CPU.
- The model path must be configured for the local environment.

## Responsible Use

This project is intended for educational and research purposes. Deepfake detection is an evolving field, and automated predictions can be incorrect. Do not use this model as the sole basis for identity verification, legal decisions, or other high-impact judgments. Always combine automated analysis with appropriate human review and additional evidence.

## Future Improvements

- Add video upload and frame-based deepfake detection.
- Introduce model evaluation metrics such as accuracy, precision, recall, F1-score, and ROC-AUC.
- Add explainability tools such as Grad-CAM or attention visualizations.
- Improve inference performance and support GPU acceleration.
- Add automated tests and a pinned dependency file.
- Replace hard-coded configuration with environment-based settings.
- Add deployment documentation and a production-ready inference API.

## Contributing

Contributions, bug reports, and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Test the application.
5. Submit a pull request with a clear description.

## Author

**Om Prakash Rout**

- GitHub: [@Om236-bee](https://github.com/Om236-bee)
- Repository: [Deepfake_Detection](https://github.com/Om236-bee/Deepfake_Detection)

## License

No license file is currently present in this repository. Unless a license is added, the repository's reuse and redistribution permissions are not explicitly granted. Add a suitable open-source license if you intend to allow others to use, modify, and distribute this project.
