import os
import numpy as np
import sys
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
from torchvision import transforms
from PIL import Image
from onnxruntime.quantization import shape_inference


class ImageNetDataReader(CalibrationDataReader):

    def __init__(self, calibration_image_folder, model_path, batch_size=1, limit=100):
        self.image_folder = calibration_image_folder
        self.batch_size = batch_size
        self.limit = limit
        
        # Extract the input node name directly from the ONNX model
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = session.get_inputs()[0].name
        
        self.image_files = [
            os.path.join(self.image_folder, f) 
            for f in os.listdir(self.image_folder) if f.endswith('.jpg')
        ][:self.limit]
        
        self.enum_data_dicts = iter(self._generate_batches())
        
        # Standard ImageNet preprocessing pipeline
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _generate_batches(self):
        print(f"[INFO] Calibrating with {len(self.image_files)} images...")
        for image_path in self.image_files:
            img = Image.open(image_path).convert('RGB')
            input_tensor = self.preprocess(img)
            input_batch = input_tensor.unsqueeze(0).numpy()
            
            yield {self.input_name: input_batch}

    def get_next(self):
        return next(self.enum_data_dicts, None)


def main():
    print("--- Static INT8 Quantization ---")
    
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
    
    input_model_path = os.path.join(PROJECT_ROOT, "models", "mobilenet_v2_fp32.onnx")
    prep_model_path = os.path.join(PROJECT_ROOT, "models", "mobilenet_v2_fp32_prep.onnx")
    output_model_path = os.path.join(PROJECT_ROOT, "models", "mobilenet_v2_int8_STATIC.onnx")
    calibration_folder = os.path.join(PROJECT_ROOT, "local_imagenet_1000")
    
    print(f"[DEBUG] Project root identified as: {PROJECT_ROOT}")
    print(f"[DEBUG] Checking model at: {input_model_path}")
    
    if not os.path.exists(input_model_path):
        print(f"\n[FATAL ERROR] Baseline model not found at: {input_model_path}")
        print("[INFO] Did you run tools/export_model.py first?")
        sys.exit(1) 
    
    if not os.path.exists(calibration_folder):
        print(f"\n[FATAL ERROR] Missing directory: {calibration_folder}")
        print("[INFO] Please run the download script (benchmark_local.py) first to fetch the dataset.")
        sys.exit(1)

    print("[INFO] Running ONNX pre-processing (Shape Inference)...")
    shape_inference.quant_pre_process(
        input_model_path=input_model_path,
        output_model_path=prep_model_path,
        skip_optimization=False
    )

    data_reader = ImageNetDataReader(calibration_folder, prep_model_path, limit=100)
    
    print("[INFO] Generating Static INT8 model. This may take a moment...")
    
    quantize_static(
        model_input=prep_model_path,
        model_output=output_model_path,
        calibration_data_reader=data_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8
    )
    
    if os.path.exists(prep_model_path):
        os.remove(prep_model_path)
    
    if os.path.exists(output_model_path):
        print(f"[SUCCESS] Optimized model saved to: {output_model_path}")
    else:
        print("[ERROR] Quantization process failed.")

if __name__ == "__main__":
    main()