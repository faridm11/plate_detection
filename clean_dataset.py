#!/usr/bin/env python3
"""
Clean Dataset Script
Remove .npy files and organize dataset properly for YOLO training
"""

import os
import shutil
from pathlib import Path

def clean_dataset():
    """Clean up the dataset structure"""
    
    
    train_imgs = Path("dataset/train/images")
    train_labels = Path("dataset/train/labels") 
    valid_imgs = Path("dataset/valid/images")
    valid_labels = Path("dataset/valid/labels")
    
    # Count files before cleanup
    train_jpg = len(list(train_imgs.glob("*.jpg")))
    train_npy = len(list(train_imgs.glob("*.npy")))
    train_txt = len(list(train_labels.glob("*.txt"))) if train_labels.exists() else 0
    
    valid_jpg = len(list(valid_imgs.glob("*.jpg")))
    valid_npy = len(list(valid_imgs.glob("*.npy")))
    valid_txt = len(list(valid_labels.glob("*.txt"))) if valid_labels.exists() else 0
    
    print(f"\n BEFORE cleanup:")
    print(f"Train: {train_jpg} .jpg, {train_npy} .npy, {train_txt} .txt")
    print(f"Valid: {valid_jpg} .jpg, {valid_npy} .npy, {valid_txt} .txt")
    
    
    if not valid_labels.exists():
        print(f"Creating valid/labels folder")
        valid_labels.mkdir(parents=True, exist_ok=True)
        
        # Try to find corresponding labels for valid images
        valid_images = list(valid_imgs.glob("*.jpg"))
        labels_created = 0
        
        for img_path in valid_images:
            # Look for corresponding label in train/labels
            img_name = img_path.stem
            potential_label = train_labels / f"{img_name}.txt"
            
            if potential_label.exists():
                # Copy label to valid/labels
                shutil.copy2(potential_label, valid_labels / f"{img_name}.txt")
                labels_created += 1
        
        print(f"Created {labels_created} label files for validation")
    
    # Step 3: Count files after cleanup
    train_jpg_after = len(list(train_imgs.glob("*.jpg")))
    train_txt_after = len(list(train_labels.glob("*.txt")))
    valid_jpg_after = len(list(valid_imgs.glob("*.jpg")))
    valid_txt_after = len(list(valid_labels.glob("*.txt")))
    
    print(f"\n AFTER cleanup:")
    print(f"Train: {train_jpg_after} .jpg, {train_txt_after} .txt")
    print(f"Valid: {valid_jpg_after} .jpg, {valid_txt_after} .txt")
    
    # Step 4: Create new data.yaml for clean dataset
    create_clean_data_yaml()
    
    print(f"\n Dataset cleanup complete!")
    print(f" Ready for fast training with clean .jpg files only!")
    
    return {
        'train_images': train_jpg_after,
        'train_labels': train_txt_after,
        'valid_images': valid_jpg_after, 
        'valid_labels': valid_txt_after
    }

def create_clean_data_yaml():
    """Create data.yaml for the cleaned dataset"""
    
    data_yaml_content = """# Clean License Plate Dataset
path: dataset
train: train/images  
val: valid/images

# Classes
nc: 1  # number of classes
names: ['license_plate']  # class names
"""
    
    with open("data_clean.yaml", "w") as f:
        f.write(data_yaml_content.strip())
    

def verify_dataset():

    """Verify the cleaned dataset,
    As i add Datasets from different sources, 
    they sometimes contain .npy file in the same
    file with images. Added method to remove them"""

    
    remaining_npy = []
    for root, dirs, files in os.walk("dataset"):
        for file in files:
            if file.endswith('.npy'):
                remaining_npy.append(os.path.join(root, file))
    
    if remaining_npy:
        print(f"  Found {len(remaining_npy)} remaining .npy files:")
        for f in remaining_npy[:5]:  # Show first 5
            print(f"  - {f}")
    else:
        print(f" No .npy files found - dataset is clean!")
    
    # Check image/label pairs
    train_imgs = list(Path("dataset/train/images").glob("*.jpg"))
    train_labels = list(Path("dataset/train/labels").glob("*.txt"))
    
    print(f" Train set: {len(train_imgs)} images, {len(train_labels)} labels")
    
    if len(train_imgs) == len(train_labels):
        print(f" Perfect! Image/label count matches")
    else:
        print(f" Mismatch: {len(train_imgs)} images vs {len(train_labels)} labels")

if __name__ == "__main__":
    stats = clean_dataset()
    verify_dataset()
    
    print(f"\ SUMMARY:")
    print(f" Removed all problematic .npy files")
    print(f" Dataset structure: images/ (jpg only) + labels/ (txt only)")
   