#!/usr/bin/env python3
"""
Download and Setup Datasets Properly
1. Roboflow dataset (if zip file exists, if not, download it manually from Roboflow
 link: https://universe.roboflow.com/yolo-pfrxw/ccpd-ms95e/dataset/1)
 Name It as 1 for no need to change anything :[ 
        "roboflow_dataset.zip",
        "roboflow.zip", 
        "zipfiledata"
    ]
2. Kaggle car-plate-detection dataset
"""

import kagglehub
import os
import zipfile
import shutil
from pathlib import Path

def download_kaggle_dataset():
    """Download Kaggle car plate detection dataset"""
    
    try:
        path = kagglehub.dataset_download("andrewmvd/car-plate-detection")
        print(f" Kaggle dataset downloaded to: {path}")
        
        kaggle_path = Path(path)
        print(f"\n Kaggle dataset contents:")
        for item in kaggle_path.iterdir():
            if item.is_file():
                size_mb = item.stat().st_size / (1024*1024)
                print(f"  {item.name} ({size_mb:.1f}MB)")
            else:
                print(f"  {item.name}/")
                try:
                    files = list(item.iterdir())[:3]
                    for f in files:
                        print(f"    - {f.name}")
                    if len(list(item.iterdir())) > 3:
                        print(f"    ... and {len(list(item.iterdir())) - 3} more")
                except:
                    pass
        
        return kaggle_path
        
    except Exception as e:
        print(f" Error downloading Kaggle dataset: {e}")
        return None

def extract_roboflow_dataset():
    """Extract roboflow dataset if zip exists"""
    
    # Check for zip files
    zip_files = [
        "roboflow_dataset.zip",
        "roboflow.zip", 
        "zipfiledata"
    ]
    
    roboflow_zip = None
    for zip_file in zip_files:
        if Path(zip_file).exists() and Path(zip_file).stat().st_size > 0:
            roboflow_zip = zip_file
            break
    
    if not roboflow_zip:
        print(" No Roboflow zip file found")
        return None
    
    print(f" Found Roboflow zip: {roboflow_zip}")
    
    try:
        # Extract to roboflow_dataset folder
        output_path = Path("roboflow_dataset")
        if output_path.exists():
            shutil.rmtree(output_path)
        output_path.mkdir()
        
        with zipfile.ZipFile(roboflow_zip, 'r') as zip_ref:
            zip_ref.extractall(output_path)
        
        print(f" Roboflow dataset extracted to: {output_path}")
        
        # Show contents
        print(f"\n Roboflow dataset contents:")
        for item in output_path.iterdir():
            if item.is_file():
                size_mb = item.stat().st_size / (1024*1024)
                print(f"   {item.name} ({size_mb:.1f}MB)")
            else:
                print(f"   {item.name}/")
        
        return output_path
        
    except Exception as e:
        print(f" Error extracting Roboflow dataset: {e}")
        return None

def analyze_datasets(roboflow_path, kaggle_path):
    """Analyze both datasets"""
    print(f"\n DATASET ANALYSIS")
    print(f"=" * 50)
    
    # Analyze Roboflow
    if roboflow_path:
        print(f"\n ROBOFLOW DATASET:")
        rf_images = list(roboflow_path.rglob("*.jpg")) + list(roboflow_path.rglob("*.png"))
        rf_labels = list(roboflow_path.rglob("*.txt"))
        print(f"    Images: {len(rf_images)}")
        print(f"   Labels: {len(rf_labels)}")
        
        # Check structure
        train_path = roboflow_path / "train"
        valid_path = roboflow_path / "valid" 
        test_path = roboflow_path / "test"
        
        if train_path.exists():
            train_imgs = len(list(train_path.rglob("*.jpg")))
            print(f"   Train: {train_imgs} images")
        if valid_path.exists():
            valid_imgs = len(list(valid_path.rglob("*.jpg")))
            print(f"   Valid: {valid_imgs} images")
        if test_path.exists():
            test_imgs = len(list(test_path.rglob("*.jpg")))
            print(f"   Test: {test_imgs} images")
    
    # Analyze Kaggle
    if kaggle_path:
        print(f"\n KAGGLE DATASET:")
        kg_images = list(kaggle_path.rglob("*.jpg")) + list(kaggle_path.rglob("*.png"))
        kg_labels = list(kaggle_path.rglob("*.txt")) + list(kaggle_path.rglob("*.xml"))
        print(f"    Images: {len(kg_images)}")
        print(f"    Labels: {len(kg_labels)}")
        
        # Check formats
        if kg_labels:
            sample_label = kg_labels[0]
            try:
                with open(sample_label, 'r') as f:
                    content = f.read()[:100]
                    if '<annotation>' in content:
                        print(f"    Format: XML (PASCAL VOC)")
                    elif content.replace('.', '').replace(' ', '').replace('\n', '').isdigit():
                        print(f"    Format: YOLO")
                    else:
                        print(f"    Format: Unknown")
            except:
                print(f"  Format: Could not read")

def main():
    print(f" DATASET DOWNLOADER & ANALYZER")
    print(f"=" * 50)
    print(f" Will download and analyze:")
    print(f"  1. Roboflow dataset (from zip)")
    print(f"  2. Kaggle car-plate-detection dataset")
    print(f"=" * 50)
    
    roboflow_path = extract_roboflow_dataset()
    
      
    kaggle_path = download_kaggle_dataset()
    
    analyze_datasets(roboflow_path, kaggle_path)
    
    print(f"\n DOWNLOAD COMPLETE!")
    print(f" Roboflow: {roboflow_path if roboflow_path else 'Not found'}")
    print(f" Kaggle: {kaggle_path if kaggle_path else 'Failed'}")
    
  

if __name__ == "__main__":
    main()