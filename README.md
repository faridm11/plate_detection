# 🚗 Real-time License Plate Detection System

A lightweight, real-time license plate detection and OCR system optimized for drones and cameras. Built with YOLOv8 for object detection and EasyOCR for text recognition.

## ✨ Features

- **Real-time Detection**: Optimized for live video streams from cameras and drones
- **Lightweight Model**: Uses YOLOv8n (nano) for fast inference
- **OCR Integration**: Automatic license plate text recognition
- **Performance Monitoring**: Real-time FPS and processing time tracking
- **Multi-platform**: Works on CPU and GPU (CUDA)
- **Easy Training**: Simple training pipeline with your own dataset

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Input Image   │───▶│  YOLOv8 Detector │───▶│   OCR Module    │
│   / Video       │    │  (License Plate)│    │  (Text Reading) │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │                        │
                              ▼                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │  Bounding Box   │    │  License Plate  │
                       │  Coordinates    │    │     Text        │
                       └─────────────────┘    └─────────────────┘
```

## 📋 Requirements

- Python 3.8+
- CUDA-compatible GPU (optional, for faster inference)
- Webcam or video input

## 🚀 Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd plate_detection
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Verify installation:**
```bash
python -c "import ultralytics; import easyocr; print('✅ Dependencies installed successfully')"
```

## 📊 Dataset Structure

Your dataset should be organized as follows:
```
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

The labels should be in YOLO format:
```
class_id x_center y_center width height
```

## 🎯 Usage

### 1. Training the Model

Train your custom license plate detector:

```bash
python train_license_plate_detector.py
```

**Training Configuration:**
- Model: YOLOv8n (nano) - lightweight for real-time
- Epochs: 100 (adjustable)
- Image size: 640x640
- Batch size: 16
- Single class detection

### 2. Testing the Model

Test on individual images or the test dataset:

```bash
# Test single image
python test_detector.py --image path/to/image.jpg --model runs/detect/license_plate_detector/weights/best.pt

# Test on dataset
python test_detector.py --dataset dataset/test/images --max-images 20
```

### 3. Real-time Detection

Run real-time detection on camera or video:

```bash
# Camera feed
python real_time_detector.py --model runs/detect/license_plate_detector/weights/best.pt --camera 0

# Video file
python real_time_detector.py --model runs/detect/license_plate_detector/weights/best.pt --video path/to/video.mp4

# Adjust confidence thresholds
python real_time_detector.py --conf 0.6 --ocr-conf 0.7 --fps 25
```

## 🎮 Controls

During real-time detection:
- **'q'**: Quit the application
- **'s'**: Save current frame with detections

## ⚙️ Configuration

### Model Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--conf` | 0.5 | Detection confidence threshold |
| `--ocr-conf` | 0.5 | OCR confidence threshold |
| `--fps` | 30 | Maximum FPS for processing |

### Performance Optimization

For better performance on edge devices:

1. **Reduce image size:**
```python
# In train_license_plate_detector.py
'imgsz': 416,  # Smaller than default 640
```

2. **Use smaller model:**
```python
# YOLOv8n is already the smallest, but you can try:
model = YOLO('yolov8n-seg.pt')  # For segmentation
```

3. **Enable GPU acceleration:**
```python
# In license_plate_ocr.py
self.ocr = LicensePlateOCR(gpu=True)
```

## 📈 Performance Metrics

The system provides real-time performance monitoring:

- **FPS**: Frames per second
- **Detection Time**: YOLO inference time
- **OCR Time**: Text recognition time
- **Total Processing Time**: Combined detection + OCR

Typical performance on different hardware:

| Hardware | FPS | Detection Time | OCR Time |
|----------|-----|----------------|----------|
| CPU (Intel i7) | 15-25 | 30-50ms | 100-200ms |
| GPU (RTX 3080) | 60+ | 5-10ms | 20-50ms |
| Edge Device | 10-15 | 50-100ms | 200-500ms |

## 🔧 Customization

### Adding New License Plate Formats

Modify the OCR text cleaning in `license_plate_ocr.py`:

```python
def clean_license_plate_text(self, text: str) -> str:
    # Add your region-specific rules
    if self.region == 'US':
        # US license plate format
        cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
    elif self.region == 'EU':
        # European license plate format
        cleaned = re.sub(r'[^A-Z0-9-]', '', text.upper())
    
    return cleaned
```

### Optimizing for Specific Use Cases

1. **Drone Applications:**
   - Reduce FPS to 15-20 for longer battery life
   - Use lower resolution (416x416)
   - Implement frame skipping

2. **Traffic Monitoring:**
   - Higher FPS (30-60)
   - Multiple camera support
   - Database logging

3. **Mobile Applications:**
   - Use TensorFlow Lite or ONNX export
   - Implement model quantization
   - Optimize for ARM processors

## 🐛 Troubleshooting

### Common Issues

1. **Low Detection Accuracy:**
   - Increase training epochs
   - Add more diverse training data
   - Adjust confidence thresholds

2. **Slow Performance:**
   - Enable GPU acceleration
   - Reduce image resolution
   - Use smaller model variant

3. **OCR Not Working:**
   - Check image quality
   - Adjust preprocessing parameters
   - Verify license plate format

### Debug Mode

Enable verbose output for debugging:

```bash
python real_time_detector.py --verbose
```

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the documentation

## 🎯 Roadmap

- [ ] Multi-language OCR support
- [ ] Cloud deployment options
- [ ] Mobile app integration
- [ ] Advanced tracking algorithms
- [ ] Database integration
- [ ] API endpoints

---

**Happy detecting! 🚗📸** 