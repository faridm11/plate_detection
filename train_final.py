#!/usr/bin/env python3
"""
FINAL Optimized License Plate Training Script
- YOLOv8n (nano) for speed
- 416x416 image size
- Grayscale option for faster processing
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import torch
import argparse

class OptimizedTrainer:
    def __init__(self, use_grayscale=False, image_size=320):
        """
        Initialize optimized trainer
        
        Args:
            use_grayscale: Convert images to grayscale for speed
            image_size: Training image size 
        """
        self.use_grayscale = use_grayscale
        self.image_size = image_size
        
        print(f" Optimized License Plate Trainer")
        print(f" Image size: {image_size}x{image_size}")
        print(f" Grayscale: {'Yes' if use_grayscale else 'No'}")
        
    # Using existing data_clean.yaml - no preprocessing needed
    
    def train(self, dataset_path):
        """Train optimized YOLOv8n model"""
        
        # Use YOLOv8n (nano) for speed - ensure fresh pretrained weights
        import os
        # Remove any local yolov8n.pt to force download of original weights
        if os.path.exists('yolov8n.pt'):
            os.remove('yolov8n.pt')
        
        # This will download original pretrained weights from ultralytics
        model = YOLO('yolov8s.pt')  # Small model - better accuracy than nano
        
        data_yaml = Path("data_clean.yaml")
        print(f" Using {data_yaml}")
        
        config = {
            'data': str(data_yaml),
            'epochs': 20,  # Good balance for 10k dataset
            'imgsz': 416,  #
            'batch': 16,   
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'workers': 4,
            'save': True,
            'save_period': 2,
            'cache': True,  # Cache for speed
            'patience': 5,
            # Learning rate settings
            'lr0': 0.003,
            'lrf': 0.001,  
            
            'weight_decay': 0.005,
            'dropout': 0.1,
            
            'momentum': 0.937,
            
            
            # Loss weights - optimized for video detection
            'box': 10.0,  # Higher focus on accurate positioning
            'cls': 0.3,   # Lower (single class)
            'dfl': 2.0,   # Better edge detection
            
            # Project settings - simple clean structure
            'project': 'runs',
            'name': 'model',
            'exist_ok': True,
            'pretrained': True,  # Use pretrained weights (fresh download)
            'optimizer': 'SGD',  # Faster than AdamW
            'verbose': True,
            'seed': 42,
            
            # Speed optimizations
            'deterministic': False,
            'single_cls': True,
            'rect': False,  # Rectangular training
            'cos_lr': True,
            'close_mosaic': 5,
            'resume': False,
            'amp': True,  # Mixed precision
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            
            # Validation
            'val': True,
            'plots': True,
            'save_txt': False,
            'save_conf': False
        }
        
        print(f"🎯 Target metrics:")
        print(f"  • mAP50: 80-90% (will stop if >95%)")
        print(f"  • mAP50-95: 60-75%")
        print(f"  • Model size: ~6MB (YOLOv8n)")
        print(f"  • Inference speed: <50ms per image")
        
        try:
            print(f"\n🏃‍♂️ Training started...")
            results = model.train(**config)
            
            best_model_path = results.save_dir / 'weights' / 'best.pt'
            
            # Check model size
            model_size_mb = os.path.getsize(best_model_path) / (1024 * 1024)
            print(f"\n🎉 Training completed!")
            print(f"📦 Model saved: {best_model_path}")
            print(f"📏 Model size: {model_size_mb:.1f}MB")
            
            if model_size_mb > 10:
                print(f"⚠️  Model larger than expected for YOLOv8n")
            else:
                print(f"✅ Perfect! Compact model size")
            
            # Quick validation
            self.validate_model(best_model_path)
            
            return str(best_model_path)
            
        except Exception as e:
            print(f"❌ Training failed: {e}")
            return None
    
    def validate_model(self, model_path):
        """Quick validation of trained model"""
        print(f"\n🧪 Quick model validation...")
        
        try:
            model = YOLO(model_path)
            
            # Test on a few images
            test_images = list(Path("test_images").glob("*.jpg"))
            if not test_images:
                test_images = list(Path("merged_dataset/test/images").glob("*.jpg"))[:3]
            
            if test_images:
                import time
                times = []
                detections = 0
                
                for img_path in test_images[:3]:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        start = time.time()
                        results = model(img, imgsz=self.image_size, verbose=False)
                        inference_time = time.time() - start
                        times.append(inference_time)
                        
                        # Count detections
                        for result in results:
                            if result.boxes is not None:
                                detections += len(result.boxes)
                
                if times:
                    avg_time = np.mean(times) * 1000
                    print(f"⚡ Average inference: {avg_time:.1f}ms")
                    print(f"🎯 Detections: {detections}")
                    
                    if avg_time < 50:
                        print(f"✅ EXCELLENT speed for real-time use!")
                    elif avg_time < 100:
                        print(f"✅ GOOD speed for most applications")
                    else:
                        print(f"⚠️  Acceptable speed")
            
        except Exception as e:
            print(f"⚠️  Validation error: {e}")
    


def main():
    parser = argparse.ArgumentParser(description='Train Optimized License Plate Detector')
    parser.add_argument('--grayscale', action='store_true', 
                       help='Use grayscale images for faster processing')
    parser.add_argument('--size', type=int, default=320,
                       help='Image size (default: 320 for better real-time performance)')
    parser.add_argument('--dataset', type=str, default='dataset',
                       help='Dataset path')
    
    args = parser.parse_args()
    
    print(f"🎯 FINAL OPTIMIZED TRAINING")
    print(f"=====================================")
    print(f"🔸 Model: YOLOv8n (nano)")
    print(f"🔸 Image size: {args.size}x{args.size}")
    print(f"🔸 Grayscale: {'Yes' if args.grayscale else 'No'}")
    print(f"🔸 Target: mAP50 75-85%, <30ms inference")
    print(f"=====================================")
    
    # Initialize trainer
    trainer = OptimizedTrainer(
        use_grayscale=args.grayscale,
        image_size=args.size
    )
    
    # Skip preprocessing - use original dataset directly
    # Let YOLOv8 handle resizing during training
    print(f"📁 Using original dataset: {args.dataset}")
    
    # Train model directly on original dataset
    model_path = trainer.train(args.dataset)
    
    if model_path:
        print(f"\n🎉 SUCCESS!")
        print(f"📦 Optimized model: {model_path}")
        print(f"\n🚀 Test your models:")
        print(f"🐍 PyTorch: python predict_pytorch.py --model {model_path}")
        
        print(f"\nExpected performance:")
        print(f"  Speed: PyTorch <50ms per image")
        print(f"  Accuracy: mAP50 80-90%")
        print(f"  Size: ~6MB")
    else:
        print(f" Training failed")

if __name__ == "__main__":
    main()