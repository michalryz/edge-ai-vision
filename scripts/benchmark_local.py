import os
import json
import time
import warnings
import ssl
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms
from datasets import load_dataset
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Suppress SSL and statistical warnings for clean CLI output
ssl._create_default_https_context = ssl._create_unverified_context
warnings.filterwarnings('ignore')

DATA_DIR = "./local_imagenet_1000"
LABELS_FILE = os.path.join(DATA_DIR, "labels.json")
TOTAL_IMAGES = 1000

def prepare_dataset():
    if os.path.exists(LABELS_FILE) and len(os.listdir(DATA_DIR)) >= TOTAL_IMAGES:
        print(f"[INFO] Local dataset found ({TOTAL_IMAGES} images). Skipping download.")
        return

    print(f"[INFO] Downloading {TOTAL_IMAGES} validation images...")
    os.makedirs(DATA_DIR, exist_ok=True)
    
    dataset_stream = load_dataset("mrm8488/ImageNet1K-val", split="train", streaming=True)
    dataset_stream = dataset_stream.shuffle(seed=42, buffer_size=10000)
    iterator = iter(dataset_stream)
    
    labels_map = {}
    for i in tqdm(range(TOTAL_IMAGES), desc="Downloading"):
        try:
            item = next(iterator)
        except StopIteration:
            break
            
        img = item['image'].convert('RGB')
        label = item['label']
        
        filename = f"img_{i:04d}.jpg"
        filepath = os.path.join(DATA_DIR, filename)
        img.save(filepath)
        labels_map[filename] = label
        
    with open(LABELS_FILE, 'w') as f:
        json.dump(labels_map, f)
        
    print("[INFO] Dataset prepared successfully.")

def main():
    print("--- Local Inference Benchmark ---")
    prepare_dataset()
        
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

    fp32_path = os.path.join(PROJECT_ROOT, "models", "mobilenet_v2_fp32.onnx")
    int8_path = os.path.join(PROJECT_ROOT, "models", "mobilenet_v2_int8_STATIC.onnx")
    
    if not os.path.exists(fp32_path):
        print(f"\n[FATAL ERROR] Baseline model not found at: {fp32_path}")
        print("[INFO] Please run tools/export_model.py first.")
        sys.exit(1)
        
    if not os.path.exists(int8_path):
        print(f"\n[FATAL ERROR] Quantized model not found at: {int8_path}")
        print("[INFO] Please run scripts/static_quantization.py first.")
        sys.exit(1)
    
    sess_opt = ort.SessionOptions()
    sess_opt.intra_op_num_threads = 1
    
    try:
        session_fp32 = ort.InferenceSession(fp32_path, sess_opt)
        session_int8 = ort.InferenceSession(int8_path, sess_opt)
    except Exception as e:
        print(f"[ERROR] Failed to load models: {e}")
        sys.exit(1)

    input_name_fp32 = session_fp32.get_inputs()[0].name
    input_name_int8 = session_int8.get_inputs()[0].name

    with open(LABELS_FILE, 'r') as f:
        labels_map = json.load(f)

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    y_true, y_pred_fp32, y_pred_int8 = [], [], []
    conf_fp32, conf_int8 = [], []
    times_fp32, times_int8 = [], []
    
    print(f"[INFO] Running inference on {TOTAL_IMAGES} images...")
    
    for filename, true_label in tqdm(labels_map.items(), desc="Processing"):
        filepath = os.path.join(DATA_DIR, filename)
        img = Image.open(filepath).convert('RGB')
        input_tensor = preprocess(img)
        input_batch = input_tensor.unsqueeze(0).numpy()
        
        y_true.append(true_label)
        
        # FP32 Inference
        t0 = time.time()
        out_fp32 = session_fp32.run(None, {input_name_fp32: input_batch})[0][0]
        times_fp32.append(time.time() - t0)
        
        exp_fp32 = np.exp(out_fp32 - np.max(out_fp32))
        prob_fp32 = exp_fp32 / exp_fp32.sum()
        class_fp32 = np.argmax(prob_fp32)
        y_pred_fp32.append(class_fp32)
        conf_fp32.append(prob_fp32[class_fp32])
        
        # INT8 Inference
        t0 = time.time()
        out_int8 = session_int8.run(None, {input_name_int8: input_batch})[0][0]
        times_int8.append(time.time() - t0)
        
        exp_int8 = np.exp(out_int8 - np.max(out_int8))
        prob_int8 = exp_int8 / exp_int8.sum()
        class_int8 = np.argmax(prob_int8)
        y_pred_int8.append(class_int8)
        conf_int8.append(prob_int8[class_int8])

    # Metrics calculation
    metrics = {
        "fp32": {
            "acc": accuracy_score(y_true, y_pred_fp32),
            "prec": precision_score(y_true, y_pred_fp32, average='weighted', zero_division=0),
            "rec": recall_score(y_true, y_pred_fp32, average='weighted', zero_division=0),
            "f1": f1_score(y_true, y_pred_fp32, average='weighted', zero_division=0),
            "conf": np.mean(conf_fp32),
            "time": np.mean(times_fp32) * 1000
        },
        "int8": {
            "acc": accuracy_score(y_true, y_pred_int8),
            "prec": precision_score(y_true, y_pred_int8, average='weighted', zero_division=0),
            "rec": recall_score(y_true, y_pred_int8, average='weighted', zero_division=0),
            "f1": f1_score(y_true, y_pred_int8, average='weighted', zero_division=0),
            "conf": np.mean(conf_int8),
            "time": np.mean(times_int8) * 1000
        }
    }

    # Final Report
    print("\n" + "="*50)
    print("                 BENCHMARK REPORT")
    print("="*50)
    
    for model_type, data in zip(["[1] BASELINE (FP32)", "[2] EDGE AI (INT8)"], [metrics["fp32"], metrics["int8"]]):
        print(f"\n{model_type}")
        print(f" - Mean Confidence : {data['conf']*100:.2f} %")
        print(f" - Accuracy        : {data['acc']*100:.2f} %")
        print(f" - Precision       : {data['prec']*100:.2f} %")
        print(f" - Recall          : {data['rec']*100:.2f} %")
        print(f" - F1-Score        : {data['f1']*100:.2f} %")
        print(f" - Avg Latency     : {data['time']:.2f} ms")

    print("\n[3] COMPRESSION ANALYSIS")
    rel_acc = accuracy_score(y_pred_fp32, y_pred_int8)
    print(f" - Accuracy Drop (vs FP32) : {abs((metrics['fp32']['acc'] - metrics['int8']['acc']) * 100):.2f} %")
    print(f" - Absolute Output Match   : {rel_acc*100:.2f} %")
    print("="*50 + "\n")
if __name__ == "__main__":
    main()