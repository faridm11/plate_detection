#!/usr/bin/env python3
"""
Convert Kaggle XML annotations to YOLO format and add to dataset
"""

import xml.etree.ElementTree as ET
import os
import shutil
from pathlib import Path

def convert_xml_to_yolo(xml_path, img_width, img_height):
    """Convert XML annotation to YOLO format"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    yolo_annotations = []
    
    for obj in root.findall('object'):

        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)
        
        # Convert to YOLO format (normalized center x, center y, width, height)
        center_x = (xmin + xmax) / 2.0 / img_width
        center_y = (ymin + ymax) / 2.0 / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        
        # Class 0 for license plate
        yolo_line = f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
        yolo_annotations.append(yolo_line)
    
    return yolo_annotations

def add_kaggle_to_dataset():
    """Add Kaggle data to our dataset"""
    kaggle_path = Path("/home/ferid/.cache/kagglehub/datasets/andrewmvd/car-plate-detection/versions/1")
    
    
    # Get all images and annotations
    images = list((kaggle_path / "images").glob("*.png"))
    annotations = list((kaggle_path / "annotations").glob("*.xml"))
    
    print(f"Found {len(images)} images and {len(annotations)} annotations")
    
    converted_count = 0
    
    for img_path in images:
        # Find corresponding XML
        xml_path = kaggle_path / "annotations" / f"{img_path.stem}.xml"
        
        if not xml_path.exists():
            print(f"  No annotation for {img_path.name}")
            continue
        
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            width = int(root.find('size/width').text)
            height = int(root.find('size/height').text)
            
            yolo_annotations = convert_xml_to_yolo(xml_path, width, height)
            
            if not yolo_annotations:
                print(f" No objects found in {xml_path.name}")
                continue
            
            # Copy image to train folder (convert PNG to JPG)
            import cv2
            img = cv2.imread(str(img_path))
            new_img_name = f"kaggle_{img_path.stem}.jpg"
            new_img_path = Path("dataset/train/images") / new_img_name
            cv2.imwrite(str(new_img_path), img)
            
            # Create YOLO label file
            new_label_name = f"kaggle_{img_path.stem}.txt"
            new_label_path = Path("dataset/train/labels") / new_label_name
            
            with open(new_label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            converted_count += 1
            
            if converted_count % 50 == 0:
                print(f"  ✅ Converted {converted_count} images...")
                
        except Exception as e:
            print(f"⚠️  Error converting {img_path.name}: {e}")
            continue
    
    print(f"✅ Successfully converted {converted_count} Kaggle images to YOLO format")
    return converted_count

if __name__ == "__main__":
    print("KAGGLE TO YOLO CONVERTER")
    print("=" * 40)
    
    # Convert and add Kaggle data
    converted = add_kaggle_to_dataset()
    
    # Final statistics
    train_images = len(list(Path("dataset/train/images").glob("*.jpg")))
    train_labels = len(list(Path("dataset/train/labels").glob("*.txt")))
    
    print(f"\n FINAL DATASET STATISTICS:")
    print(f"   Train: {train_images} images, {train_labels} labels")
    print(f"   Added from Kaggle: {converted} images")
    print(f"   Total training data: {train_images} images")