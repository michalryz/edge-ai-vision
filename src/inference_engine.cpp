#include "inference_engine.hpp"

#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <cstring>

InferenceEngine::InferenceEngine(const std::string& model_path, const std::string& labels_path) 
    : env_(ORT_LOGGING_LEVEL_WARNING, "EdgeAI_Env") 
{
    session_options_.SetIntraOpNumThreads(1); 
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    std::cout << "[INFO] Loading ONNX model from: " << model_path << "\n";
    session_ = Ort::Session(env_, model_path.c_str(), session_options_);
    
    // Pre-allocate memory for the input tensor
    input_tensor_values_.resize(1 * 3 * 224 * 224);

    // Load ImageNet labels
    std::ifstream file(labels_path);
    if (!file.is_open()) {
        std::cerr << "[WARNING] Labels file not found at " << labels_path << ". Using raw class IDs.\n";
    } else {
        std::string line;
        while (std::getline(file, line)) {
            labels_.push_back(line);
        }
        std::cout << "[INFO] Successfully loaded " << labels_.size() << " class labels.\n";
    }
}

void InferenceEngine::preprocess(const cv::Mat& input_image) {
    cv::Mat resized_img, float_img;

    cv::resize(input_image, resized_img, cv::Size(224, 224));
    cv::cvtColor(resized_img, resized_img, cv::COLOR_BGR2RGB);
    resized_img.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

    // Memory layout conversion: Interleaved (HWC) to Planar (NCHW)
    cv::Mat channels[3];
    cv::split(float_img, channels);

    // ImageNet standard mean and std deviations
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std[3] = {0.229f, 0.224f, 0.225f};

    const int channel_size = 224 * 224;
    for (int c = 0; c < 3; ++c) {
        channels[c] = (channels[c] - mean[c]) / std[c];
        
        std::memcpy(
            input_tensor_values_.data() + c * channel_size, 
            channels[c].data, 
            channel_size * sizeof(float)
        );
    }
}

DetectionResult InferenceEngine::runInference(const cv::Mat& input_image) {
    auto start_time = std::chrono::high_resolution_clock::now();

    preprocess(input_image);

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, 
        input_tensor_values_.data(), 
        input_tensor_values_.size(), 
        input_shape_.data(), 
        input_shape_.size()
    );

    const char* input_names[] = { input_node_name_.c_str() };
    const char* output_names[] = { output_node_name_.c_str() };

    auto output_tensors = session_.Run(
        Ort::RunOptions{nullptr}, 
        input_names, 
        &input_tensor, 
        1, 
        output_names, 
        1
    );

    auto end_time = std::chrono::high_resolution_clock::now();
    double latency = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    // Extract ArgMax
    float* floatarr = output_tensors.front().GetTensorMutableData<float>();
    int max_index = std::distance(floatarr, std::max_element(floatarr, floatarr + 1000));
    float confidence = floatarr[max_index]; 

    DetectionResult result;
    result.class_id = max_index;
    result.confidence = confidence;
    result.inference_time_ms = latency;
    
    if (!labels_.empty() && max_index < labels_.size()) {
        result.label = labels_[max_index];
    } else {
        result.label = "Class #" + std::to_string(max_index);
    }

    return result;
}