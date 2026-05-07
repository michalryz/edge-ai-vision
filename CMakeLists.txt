cmake_minimum_required(VERSION 3.15)
project(EdgeAIVision VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS False) 

# --- Dependencies ---

# OpenCV
find_package(OpenCV REQUIRED)

# ONNX Runtime (Custom lookup)
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime core/session)
find_library(ONNXRUNTIME_LIB NAMES onnxruntime)

if(NOT ONNXRUNTIME_LIB OR NOT ONNXRUNTIME_INCLUDE_DIR)
    message(FATAL_ERROR "ONNX Runtime not found. Ensure it is installed (e.g., via 'brew install onnxruntime').")
endif()

# --- Build Target ---

set(SOURCES 
    src/main.cpp
    src/inference_engine.cpp 
)

add_executable(edge_ai_app ${SOURCES})

# Modern CMake: Target-specific includes
target_include_directories(edge_ai_app PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${ONNXRUNTIME_INCLUDE_DIR}
)

# Modern CMake: Target-specific linking
target_link_libraries(edge_ai_app PRIVATE 
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
)