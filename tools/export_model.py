import os
import torch
import torchvision.models as models

def main():
    print("--- PyTorch to ONNX Exporter ---")
    
    print("[INFO] Downloading MobileNetV2 model (ImageNet weights)...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.eval()

    print("[INFO] Preparing dummy input tensor (1x3x224x224)...")
    dummy_input = torch.randn(1, 3, 224, 224)
    onnx_fp32_path = "../models/mobilenet_v2_fp32.onnx"

    print("[INFO] Exporting to native ONNX format (FP32)...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_fp32_path,
        export_params=True,
        input_names=['input'],
        output_names=['output']
    )
    
    if os.path.exists(onnx_fp32_path):
        fp32_size = os.path.getsize(onnx_fp32_path) / (1024 * 1024)
        print(f"[SUCCESS] Model saved: {onnx_fp32_path} (Size: {fp32_size:.2f} MB)")
        print("[INFO] Baseline model ready for C++ inference or INT8 quantization.")
    else:
        print("[ERROR] Export failed. File not found.")

if __name__ == "__main__":
    main()