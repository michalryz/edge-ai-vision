#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <mutex>
#include <optional>

struct DetectionResult {
    int class_id;
    std::string label;
    float confidence;
    double inference_time_ms;
};

struct FrameData {
    int frame_id;
    cv::Mat image;
    std::optional<DetectionResult> latest_result; 
};

// Thread-safe wrapper for exchanging data between Camera (Producer), AI (Consumer), and GUI threads.
class SharedState {
private:
    FrameData current_state_;
    std::mutex mtx_;

public:
    SharedState() {
        current_state_.frame_id = 0;
    }

    void updateFrame(const cv::Mat& new_image, int id) {
        std::lock_guard<std::mutex> lock(mtx_);
        // Clone is mandatory here. OpenCV Mat is just a smart pointer by default.
        // We need a deep copy to prevent the camera hardware buffer from overwriting 
        // the image while the AI thread is reading it (tearing/segfault).
        current_state_.image = new_image.clone(); 
        current_state_.frame_id = id;
    }

    void updateResult(const DetectionResult& result) {
        std::lock_guard<std::mutex> lock(mtx_);
        current_state_.latest_result = result;
    }

    FrameData getLatest() {
        std::lock_guard<std::mutex> lock(mtx_);
        return current_state_; 
    }
};