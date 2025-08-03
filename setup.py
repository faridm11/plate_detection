#!/usr/bin/env python3
"""
Setup script for License Plate Detection System
"""

import os
import sys
import subprocess
import platform

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print(" Python 3.8+ is required")
        return False
    print(f" Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True

def install_dependencies():
    """Install required dependencies"""
    print(" Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print(" Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print(" Failed to install dependencies")
        return False

def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f" CUDA available: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print("  CUDA not available - will use CPU")
            return False
    except ImportError:
        print("  PyTorch not installed - CUDA check skipped")
        return False

def verify_installation():
    """Verify that all components are working"""
    print(" Verifying installation...")
    
    try:
        import ultralytics
        print(" Ultralytics (YOLOv8) installed")
    except ImportError:
        print(" Ultralytics not installed")
        return False
    
    try:
        import easyocr
        print(" EasyOCR installed")
    except ImportError:
        print(" EasyOCR not installed")
        return False
    
    try:
        import cv2
        print(" OpenCV installed")
    except ImportError:
        print(" OpenCV not installed")
        return False
    
    return True

def check_dataset():
    """Check if dataset is properly structured"""
    print(" Checking dataset structure...")
    
    required_dirs = [
        "dataset/train/images",
        "dataset/train/labels", 
        "dataset/valid/images",
        "dataset/valid/labels",
        "dataset/test/images",
        "dataset/test/labels"
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print("  Missing dataset directories:")
        for dir_path in missing_dirs:
            print(f"   - {dir_path}")
        print("   Please ensure your dataset is properly organized")
        return False
    else:
        print(" Dataset structure looks good")
        return True

def download_yolo_model():
    """Download YOLOv8n model if not present"""
    try:
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')
        print(" YOLOv8n model downloaded")
        return True
    except Exception as e:
        print(f" Failed to download model: {e}")
        return False

def main():
    """Main setup function"""
    print(" License Plate Detection System Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install dependencies
    if not install_dependencies():
        return False
    
    # Check CUDA
    check_cuda()
    
    # Verify installation
    if not verify_installation():
        return False
    
    # Download YOLO model
    if not download_yolo_model():
        return False
    
    # Check dataset
    check_dataset()
    
    print("\n Setup completed successfully!")
  
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 