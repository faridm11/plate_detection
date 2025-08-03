#!/usr/bin/env python3
"""
PyTorch License Plate Prediction
Test the trained model on images and videos
"""

import cv2
import time
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse

def predict_images(model_path, image_folder, conf_threshold=0.5):
    """Predict license plates in images"""
    print(f"🚀 Loading model: {model_path}")
    
    # Load trained model
    model = YOLO(model_path)
    
    # Get test images (exclude already predicted ones)
    image_folder = Path(image_folder)
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for ext in image_extensions:
        files = image_folder.glob(ext)
        # Filter out files that already start with "predicted_"
        filtered_files = [f for f in files if not f.name.startswith('predicted_')]
        image_files.extend(filtered_files)
    
    if not image_files:
        print(f"❌ No images found in {image_folder}")
        return
    
    print(f"📁 Found {len(image_files)} images")
    print(f"🎯 Confidence threshold: {conf_threshold}")
    
    total_time = 0
    detections_count = 0
    
    for img_path in image_files:
        # Check if predicted version already exists
        output_path = img_path.parent / f"predicted_{img_path.name}"
        if output_path.exists():
            print(f"⏭️  Skipping {img_path.name} (predicted version exists)")
            continue
            
        print(f"\n📸 Processing: {img_path.name}")
        
        # Read image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"❌ Could not read image: {img_path}")
            continue
        
        # Predict
        start_time = time.time()
        results = model(image, conf=conf_threshold, verbose=False)
        inference_time = time.time() - start_time
        total_time += inference_time
        
        # Process results
        detections = 0
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes
                detections = len(boxes)
                detections_count += detections
                
                print(f"  ✅ Found {detections} license plate(s)")
                print(f"  ⚡ Inference: {inference_time*1000:.1f}ms")
                
                # Draw bounding boxes
                annotated = result.plot()
                
                # Save result
                output_path = img_path.parent / f"predicted_{img_path.name}"
                cv2.imwrite(str(output_path), annotated)
                print(f"  💾 Saved: {output_path.name}")
                
                # Print box details
                for i, box in enumerate(boxes):
                    conf = box.conf[0].item()
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    print(f"    📦 Box {i+1}: confidence={conf:.3f}, coords=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
        
        if detections == 0:
            print(f"  ❌ No license plates detected")
    
    # Summary
    avg_time = total_time / len(image_files) * 1000 if image_files else 0
    print(f"\n📊 SUMMARY:")
    print(f"  🎯 Total detections: {detections_count}")
    print(f"  ⚡ Average inference: {avg_time:.1f}ms")
    print(f"  📁 Results saved with 'predicted_' prefix")

def predict_videos(model_path, video_folder, conf_threshold=0.5):
    """Predict license plates in videos"""
    print(f"Loading model: {model_path}")
    
    # Load trained model
    model = YOLO(model_path)
    
    # Get test videos (exclude already predicted ones)
    video_folder = Path(video_folder)
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv']
    video_files = []
    for ext in video_extensions:
        files = video_folder.glob(ext)
        # Filter out files that already start with "predicted_"
        filtered_files = [f for f in files if not f.name.startswith('predicted_')]
        video_files.extend(filtered_files)
    
    if not video_files:
        print(f"No videos found in {video_folder}")
        return
    
    print(f"Found {len(video_files)} videos")
    print(f"Confidence threshold: {conf_threshold}")
    
    for video_path in video_files:
        # Check if predicted version already exists
        output_path = video_path.parent / f"predicted_{video_path.stem}.avi"
        if output_path.exists():
            print(f"⏭️  Skipping {video_path.name} (predicted version exists)")
            continue
            
        print(f"\nProcessing video: {video_path.name}")
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Could not open video: {video_path}")
            continue
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output video writer with compatible codec
        output_path = video_path.parent / f"predicted_{video_path.stem}.avi"
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"  Warning: Could not open video writer with XVID, trying MJPG")
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            output_path = video_path.parent / f"predicted_{video_path.stem}.avi"
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Process video frame by frame
        frame_count = 0
        total_detections = 0
        processing_times = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Predict on frame
            start_time = time.time()
            results = model(frame, conf=conf_threshold, verbose=False)
            inference_time = time.time() - start_time
            processing_times.append(inference_time)
            
            # Draw results on frame
            frame_detections = 0
            for result in results:
                if result.boxes is not None:
                    frame_detections += len(result.boxes)
                    # Draw bounding boxes
                    annotated_frame = result.plot()
                    frame = annotated_frame
            
            total_detections += frame_detections
            
            # Write frame to output video
            out.write(frame)
            
            # Progress update every 30 frames
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                avg_fps = 1.0 / np.mean(processing_times[-30:]) if processing_times else 0
                print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames}), "
                      f"Processing FPS: {avg_fps:.1f}")
        
        # Cleanup
        cap.release()
        out.release()
        
        # Final statistics
        avg_inference_time = np.mean(processing_times) * 1000
        processing_fps = 1.0 / np.mean(processing_times)
        
        print(f"  Completed: {frame_count} frames processed")
        print(f"  Total detections: {total_detections}")
        print(f"  Average inference: {avg_inference_time:.1f}ms")
        print(f"  Processing speed: {processing_fps:.1f} FPS")
        print(f"  Saved: {output_path.name}")

def main():
    parser = argparse.ArgumentParser(description='Test License Plate Detection on Images and Videos')
    parser.add_argument('--model', type=str, 
                       default='runs/yolov8s/weights/best.pt',
                       help='Path to trained model')
    parser.add_argument('--images', type=str, default='test_images',
                       help='Directory containing test images')
    parser.add_argument('--videos', type=str, default='test_videos',
                       help='Directory containing test videos')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--mode', type=str, choices=['images', 'videos', 'both'], default='both',
                       help='Processing mode: images, videos, or both')
    
    args = parser.parse_args()
    
    print("License Plate Detection Test")
    print("=" * 40)
    
    if args.mode in ['images', 'both']:
        print("\nProcessing Images:")
        print("-" * 20)
        predict_images(args.model, args.images, args.conf)
    
    if args.mode in ['videos', 'both']:
        print("\nProcessing Videos:")
        print("-" * 20)
        predict_videos(args.model, args.videos, args.conf)

if __name__ == "__main__":
    main()