#include <iostream>
#include <thread>
#include <atomic>
#include <csignal>
#include <memory>

#include <opencv2/opencv.hpp>

#include "shared_types.hpp"
#include "inference_engine.hpp"

std::atomic<bool> is_running{true};

// --- Producer Thread: Camera Capture ---
void cameraThread(SharedState* state) {
    cv::VideoCapture cap(0); 
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Failed to open camera instance.\n";
        is_running = false;
        return;
    }

    int frame_counter = 0;
    cv::Mat frame;

    while (is_running) {
        cap >> frame;
        if (frame.empty()) continue;

        state->updateFrame(frame, ++frame_counter);
        
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    
    cap.release();
    std::cout << "[INFO] Camera thread terminated gracefully.\n";
}

// --- Consumer Thread: Neural Network Inference ---
void inferenceThread(SharedState* state, InferenceEngine* engine) {
    int last_processed_id = 0;

    while (is_running) {
        FrameData current_data = state->getLatest();

        if (current_data.frame_id > last_processed_id && !current_data.image.empty()) {
            
            DetectionResult result = engine->runInference(current_data.image);
            
            state->updateResult(result);
            last_processed_id = current_data.frame_id;
            
        } else {
            // Prevent CPU spiking when AI outpaces the camera frame rate
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    std::cout << "[INFO] Inference thread terminated gracefully.\n";
}

void signalHandler(int signum) {
    std::cout << "\n[SYSTEM] Captured signal " << signum << " (Ctrl+C). Initiating graceful shutdown...\n";
    is_running = false; 
}

// --- Main Thread: GUI & Process Management ---
int main() {
    std::signal(SIGINT, signalHandler);
    std::cout << "--- Edge AI Vision Pipeline Started ---\n";

    SharedState state;

    std::string model_path = "../models/mobilenet_v2_int8_STATIC.onnx"; 
    std::string labels_path = "../imagenet_classes.txt"; 
    std::unique_ptr<InferenceEngine> engine;
    try {
        engine = std::make_unique<InferenceEngine>(model_path, labels_path);
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] Model loading failed: " << e.what() << "\n";
        return -1;
    }

    std::thread producer(cameraThread, &state);
    std::thread consumer(inferenceThread, &state, engine.get());

    const std::string window_name = "Edge AI Inference";
    cv::namedWindow(window_name, cv::WINDOW_AUTOSIZE);

    while (is_running) {
        FrameData data = state.getLatest();

        if (!data.image.empty()) {
            cv::Mat display_image = data.image;

            if (data.latest_result.has_value()) {
                auto res = data.latest_result.value();
                
                std::string text = res.label + " | Time: " + std::to_string(res.inference_time_ms).substr(0,4) + " ms";                
                
                cv::rectangle(display_image, cv::Point(10, 10), cv::Point(400, 50), cv::Scalar(0, 0, 0), cv::FILLED);
                cv::putText(display_image, text, cv::Point(15, 35), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
            }

            cv::imshow(window_name, display_image);
        }

        if (cv::waitKey(1) == 27) { // ESC key
            std::cout << "[INFO] ESC pressed. Shutting down...\n";
            is_running = false; 
        }
    }

    producer.join();
    consumer.join();
    cv::destroyAllWindows();

    std::cout << "--- System Shutdown Complete ---\n";
    return 0;
}