# Edge AI Vision: Low-Latency Inference Pipeline

A production-ready C++ and Python pipeline for deploying Deep Learning vision models on Edge devices. This repository demonstrates the end-to-end process of taking a baseline PyTorch model (MobileNetV2), applying ONNX graph optimizations, performing Static INT8 Quantization, and executing it in a highly optimized, thread-safe C++ environment.

## Architecture Highlights
* **Hardware-Software Co-Design:** Eliminates Python overhead by mapping memory layouts (HWC to NCHW) natively in C++ using zero-copy tensor allocations.
* **Static INT8 Quantization:** Replaced naive dynamic quantization with a custom ImageNet calibration reader (utilizing a randomized dataset buffer), resolving `QuantizeLinear` casting bottlenecks and achieving a **>3x inference speedup** on ARM architecture.
* **Thread-Safe Execution:** Implements a Producer-Consumer pattern utilizing `std::mutex` and `std::atomic` to decouple the camera capture thread from the neural network inference thread, preventing frame tearing and UI blocking.

## Performance Benchmarks (Apple ARM / CPU)

Tests were conducted using a randomized subset of 1,000 images from the ImageNet-1K validation dataset to ensure an unbiased distribution across all 1,000 classes. The evaluation compares the FP32 baseline against the QDQ-formatted Static INT8 model.

### 1. Local Dataset Benchmark
*Images loaded directly from local storage, mirroring the offline edge environment.*

| Metric | FP32 (Baseline) | INT8 (Static) | Delta / Gain |
| :--- | :---: | :---: | :---: |
| **Model Size** | 13.5 MB | 3.5 MB | **- 74.0 %** |
| **Avg Latency** | 12.19 ms | **3.86 ms** | **3.16x Faster** |
| **Accuracy** | 66.20 % | 61.80 % | - 4.40 % |
| **F1-Score** | 71.99 % | 67.41 % | - 4.58 % |
| **Absolute Match** | 100.0 % | 77.60 % | - |

### 2. In-Memory Streaming Benchmark
*Images streamed dynamically via Hugging Face API (Out-of-core computing validation).*

| Metric | FP32 (Baseline) | INT8 (Static) | Delta / Gain |
| :--- | :---: | :---: | :---: |
| **Avg Latency** | 11.52 ms | **3.64 ms** | **3.16x Faster** |
| **Accuracy** | 66.00 % | 61.60 % | - 4.40 % |
| **F1-Score** | 71.37 % | 67.40 % | - 3.97 % |

*Note: Latency metrics measure pure ONNX Session execution time, excluding network I/O. The Streaming benchmark metrics may vary depending on the randomly seeded batch during API fetch.*

## Repository Structure

```text
edge-ai-vision/
├── CMakeLists.txt              # Modern CMake configuration
├── requirements.txt            # Python dependencies for calibration/benchmarking
├── imagenet_classes.txt        # 1000-class ImageNet dictionary for C++ GUI
├── include/                    
│   ├── inference_engine.hpp    # ONNX session and tensor management API
│   └── shared_types.hpp        # Thread-safe structs and RAII wrappers
├── src/                        
│   ├── main.cpp                # Multi-threaded camera UI and state management
│   └── inference_engine.cpp    # Hardware-level memory mapping (HWC -> NCHW)
├── scripts/                    
│   ├── benchmark_local.py      # Offline evaluation script
│   ├── benchmark_streaming.py  # RAM-only streaming evaluation script
│   └── static_quantization.py  # INT8 calibration and QDQ graph generator
├── tools/                      
│   └── export_model.py         # PyTorch to FP32 ONNX exporter
└── models/                     
    ├── mobilenet_v2_fp32.onnx         # Original baseline model
    └── mobilenet_v2_int8_STATIC.onnx  # Optimized Edge artifact
```

## Prerequisites

**System & C++ Environment:**
* C++17 compatible compiler (GCC, Clang, or MSVC)
* CMake (>= 3.15)
* OpenCV (>= 4.x)
* ONNX Runtime (C++ API)

**Python Environment:**
* Python 3.8+
* `pip` and `virtualenv`

## Build & Run Instructions

### 1. C++ Edge Application
This builds the high-performance inference engine and camera GUI using an out-of-source build structure.

```bash
# Create build directory
mkdir build && cd build

# Generate Makefiles and compile
cmake ..
make

# Execute the application
./edge_ai_app
```

### 2. Python Tooling (Quantization & Benchmarking)
It is highly recommended to use a virtual environment for the Python scripts to avoid system-wide dependency conflicts.

```bash
# Set up environment and install dependencies
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt

# Run validation benchmarks
python scripts/benchmark_local.py
python scripts/benchmark_streaming.py

# Run static quantization to generate the INT8 QDQ model
python scripts/static_quantization.py

```