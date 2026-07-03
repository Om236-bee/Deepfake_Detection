
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gradio as gr
import torch
import numpy as np
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification

torch.set_num_threads(1)

MODEL_PATH = "/Users/omprakashrout/Downloads/deepfake project"
device = torch.device("cpu")

def load_model_safe(path):
    try:
        print("\n🔍 Checking model folder...")
        if not os.path.exists(path):
            raise Exception("❌ Model path does not exist")

        files = os.listdir(path)
        print("📂 Files found:", files)

        required = ["config.json", "preprocessor_config.json"]
        for f in required:
            if f not in files:
                raise Exception(f"❌ Missing required file: {f}")

        print("✅ Loading processor...")
        processor = ViTImageProcessor.from_pretrained(path, local_files_only=True)

        print("✅ Loading model...")
        model = ViTForImageClassification.from_pretrained(path, local_files_only=True)

        model.to(device)
        model.eval()

        id2label = {int(k): v for k, v in model.config.id2label.items()}

        print("🚀 Model loaded successfully!\n")
        return processor, model, id2label

    except Exception as e:
        print("❌ MODEL LOAD ERROR:", e)
        return None, None, None


processor, model, id2label = load_model_safe(MODEL_PATH)

if model is not None:
    dummy = Image.new("RGB", (224, 224))
    inputs = processor(images=dummy, return_tensors="pt")
    with torch.no_grad():
        model(**inputs)

def predict(image):
    if model is None:
        return "❌ Model not loaded properly", None

    try:
        if image is None:
            return "⚠️ Upload an image", None

        inputs = processor(images=image.convert("RGB"), return_tensors="pt")

        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=1)[0].numpy()

        pred_idx = int(np.argmax(probs))
        label = id2label[pred_idx]
        confidence = probs[pred_idx]

        if label.lower() == "real":
            verdict = f"## ✅ REAL\nConfidence: {confidence:.2%}"
        else:
            verdict = f"## ⚠️ FAKE\nConfidence: {confidence:.2%}"

        prob_dict = {
            id2label[i]: float(probs[i])
            for i in range(len(probs))
        }

        return verdict, prob_dict

    except Exception as e:
        return f"❌ Error: {str(e)}", None

def clear():
    return None, None, "Upload image to begin", None


with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue")) as demo:

    gr.Markdown("## 🧠 Deepfake Detector")
    gr.Markdown("Upload or capture an image to detect REAL vs FAKE")

    with gr.Row():

        with gr.Column():
            with gr.Tab("📁 Upload"):
                upload_input = gr.Image(type="pil")

            with gr.Tab("📷 Webcam"):
                webcam_input = gr.Image(source="webcam", type="pil")

            clear_btn = gr.Button("🔄 Clear")

        with gr.Column():
            result = gr.Markdown("Upload image to begin")
            confidence = gr.Label()

    upload_input.change(predict, upload_input, [result, confidence])
    webcam_input.change(predict, webcam_input, [result, confidence])

    clear_btn.click(clear, outputs=[upload_input, webcam_input, result, confidence])


demo.launch(share=True, inbrowser=True)