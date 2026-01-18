# Lane and Car Detection System

This project implements a lane detection and car detection system using OpenCV. It processes both images and videos to identify lane boundaries (ego lane) and detects vehicles on the road.

## Features
- **Lane Detection**: Identifies solid and dashed lane markings.
- **Ego Lane Analysis**: highlights the current lane in green.
- **Car Detection**: Uses Haar Cascades to detect vehicles in the frame.
- **Batch Processing**: Automatically processes all images in `roads/` and videos in the root directory.

## File Structure
- `main_lane_detector.py`: The main script for detection.
- `cars.xml`: Pre-trained classifier for car detection.
- `roads/`: Directory containing test images.
- `output/`: Directory where results are saved.

## Installation & Usage

### Prerequisites
- Python 3.6 or higher

### Windows

1.  **Install Python**: Download and install from [python.org](https://www.python.org/downloads/windows/). Ensure you check "Add Python to PATH" during installation.
2.  **Open Command Prompt**: Press `Win + R`, type `cmd`, and hit Enter.
3.  **Navigate to Project**:
    ```cmd
    cd path\to\lane_detector_2o
    ```
4.  **Install Dependencies**:
    ```cmd
    pip install opencv-python numpy
    ```
5.  **Run the Detector**:
    ```cmd
    python main_lane_detector.py
    ```

### Ubuntu / Linux

1.  **Open Terminal**: `Ctrl + Alt + T`
2.  **Navigate to Project**:
    ```bash
    cd /path/to/lane_detector_2o
    ```
3.  **Install Python and Pip** (if not installed):
    ```bash
    sudo apt update
    sudo apt install python3 python3-pip
    ```
4.  **Install Dependencies**:
    ```bash
    pip3 install opencv-python numpy
    ```
5.  **Run the Detector**:
    ```bash
    python3 main_lane_detector.py
    ```

## Output
- Processed images will be saved in the `output/` folder (e.g., `result_road1.png`).
- Processed videos will be saved as `output/result_video.mp4`.
