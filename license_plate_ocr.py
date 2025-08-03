#!/usr/bin/env python3
"""
License Plate OCR Module
Optimized for reading license plate text from detected regions
"""

import cv2
import numpy as np
import easyocr
import re
from typing import List, Tuple, Optional

class LicensePlateOCR:
    def __init__(self, languages=['en'], gpu=False):
        """
        Initialize OCR reader for license plates
        
        Args:
            languages: List of languages to support
            gpu: Whether to use GPU acceleration
        """
        self.reader = easyocr.Reader(languages, gpu=gpu)
        print("🔤 License Plate OCR initialized")
    
    def preprocess_plate_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess license plate image for better OCR accuracy
        
        Args:
            image: Input license plate image
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        # Apply morphological operations to clean up the image
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel)
        
        # Apply threshold to get binary image
        _, binary = cv2.threshold(cleaned, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def extract_plate_text(self, image: np.ndarray, confidence_threshold: float = 0.5) -> List[Tuple[str, float]]:
        """
        Extract text from license plate image
        
        Args:
            image: License plate image
            confidence_threshold: Minimum confidence for text detection
            
        Returns:
            List of (text, confidence) tuples
        """
        # Preprocess the image
        processed_image = self.preprocess_plate_image(image)
        
        # Read text from the image
        results = self.reader.readtext(processed_image)
        
        # Filter results by confidence and clean text
        valid_results = []
        for (bbox, text, confidence) in results:
            if confidence >= confidence_threshold:
                # Clean the text (remove special characters, normalize)
                cleaned_text = self.clean_license_plate_text(text)
                if cleaned_text:
                    valid_results.append((cleaned_text, confidence))
        
        return valid_results
    
    def clean_license_plate_text(self, text: str) -> str:
        """
        Clean and validate license plate text
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned license plate text
        """
        # Remove special characters and normalize
        cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Remove common OCR mistakes
        cleaned = cleaned.replace('O', '0')  # Common mistake
        cleaned = cleaned.replace('I', '1')  # Common mistake
        cleaned = cleaned.replace('S', '5')  # Common mistake
        cleaned = cleaned.replace('G', '6')  # Common mistake
        cleaned = cleaned.replace('B', '8')  # Common mistake
        
        # Validate license plate format (adjust based on your region)
        # This is a basic validation - modify according to your license plate format
        if len(cleaned) >= 4 and len(cleaned) <= 10:
            return cleaned
        
        return ""
    
    def get_best_plate_text(self, image: np.ndarray, confidence_threshold: float = 0.5) -> Optional[str]:
        """
        Get the best (highest confidence) license plate text
        
        Args:
            image: License plate image
            confidence_threshold: Minimum confidence threshold
            
        Returns:
            Best license plate text or None if no valid text found
        """
        results = self.extract_plate_text(image, confidence_threshold)
        
        if not results:
            return None
        
        # Return the text with highest confidence
        best_result = max(results, key=lambda x: x[1])
        return best_result[0]
    
    def extract_plate_from_bbox(self, full_image: np.ndarray, bbox: List[float], 
                               padding: int = 5) -> np.ndarray:
        """
        Extract license plate region from full image using bounding box
        
        Args:
            full_image: Full image containing the license plate
            bbox: Bounding box [x1, y1, x2, y2] or [x_center, y_center, width, height]
            padding: Extra padding around the plate region
            
        Returns:
            Cropped license plate image
        """
        h, w = full_image.shape[:2]
        
        # Convert YOLO format to pixel coordinates if needed
        if len(bbox) == 4:
            if bbox[2] <= 1 and bbox[3] <= 1:  # YOLO format (normalized)
                x_center, y_center, width, height = bbox
                x1 = int((x_center - width/2) * w)
                y1 = int((y_center - height/2) * h)
                x2 = int((x_center + width/2) * w)
                y2 = int((y_center + height/2) * h)
            else:  # Pixel coordinates
                x1, y1, x2, y2 = map(int, bbox)
        else:
            raise ValueError("Bounding box must have 4 coordinates")
        
        # Add padding
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        # Extract the region
        plate_region = full_image[y1:y2, x1:x2]
        
        return plate_region

def test_ocr():
    """
    Test the OCR functionality
    """
    # Initialize OCR
    ocr = LicensePlateOCR()
    
    # Test with a sample image (you can replace this with your test image)
    print("🧪 Testing OCR functionality...")
    print("Note: Add a test image to test the OCR functionality")
    
    return ocr

if __name__ == "__main__":
    test_ocr() 