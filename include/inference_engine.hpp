#pragma once

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

#include "shared_types.hpp"

class InferenceEngine {
public:
    InferenceEngine(const std::string& model_path, const std::string& labels_path);
    ~InferenceEngine() = default;

    [[nodiscard]] DetectionResult runInference(const cv::Mat& input_image);

private:
    void preprocess(const cv::Mat& input_image);

    // ONNX Runtime resources
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_{nullptr};

    // Model configuration
    std::string input_node_name_{"input"};
    std::string output_node_name_{"output"};
    std::vector<int64_t> input_shape_{1, 3, 224, 224};

    // Inference buffers
    std::vector<float> input_tensor_values_;
    std::vector<std::string> labels_;
};