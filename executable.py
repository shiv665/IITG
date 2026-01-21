#!/usr/bin/env python
"""
Invoice Field Extractor for Tractor Loan Quotations
Hackathon IITG - Document Layout Analysis

Extracts 6 fields from tractor quotation documents:
    1. dealer_name (text)
    2. model_name (text)  
    3. horse_power (numeric)
    4. asset_cost (numeric)
    5. signature (binary + bbox)
    6. stamp (binary + bbox)

Usage:
    python executable.py                                   # Process all images
    python executable.py --input path/to/images            # Custom input folder
    python executable.py --output results.json             # Custom output file
    python executable.py --limit 50                        # Process first N images
"""

import os
import sys
import json
import time
import re
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Cost estimation (EasyOCR is free, only compute cost)
COST_PER_IMAGE_USD = 0.0  # Free OCR, no cloud API


# ============================================================
# OCR ENGINE (EasyOCR Singleton)
# ============================================================

class OCREngine:
    """Singleton OCR engine using EasyOCR (offline, no API cost)"""
    _instance = None
    _reader = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if OCREngine._reader is None:
            try:
                import easyocr
                logger.info("Initializing OCR engine (EasyOCR)...")
                OCREngine._reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                logger.info("OCR engine ready")
            except ImportError:
                logger.error("EasyOCR not installed. Run: pip install easyocr")
                sys.exit(1)
            except Exception as e:
                logger.error(f"OCR initialization failed: {e}")
                sys.exit(1)
    
    def extract(self, image: np.ndarray, max_dim: int = 1500) -> Tuple[str, List[Dict]]:
        """Extract text and bounding boxes from image"""
        if OCREngine._reader is None:
            return "", []
        
        h, w = image.shape[:2]
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            image = cv2.resize(image, None, fx=scale, fy=scale)
        
        try:
            results = OCREngine._reader.readtext(image)
            text_parts = []
            boxes = []
            
            for bbox, text, conf in results:
                if conf > 0.2 and text.strip():
                    text_parts.append(text.strip())
                    x_coords = [p[0] for p in bbox]
                    y_coords = [p[1] for p in bbox]
                    boxes.append({
                        'text': text.strip(),
                        'confidence': conf,
                        'bbox': [
                            int(min(x_coords) / scale),
                            int(min(y_coords) / scale),
                            int(max(x_coords) / scale),
                            int(max(y_coords) / scale)
                        ]
                    })
            
            return ' '.join(text_parts), boxes
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return "", []


# ============================================================
# FIELD EXTRACTION
# ============================================================

class FieldExtractor:
    """Extract structured fields from OCR text"""
    
    # Tractor brands (handles common OCR errors)
    BRANDS = [
        'swaraj', 'swarai', 'mahindra', 'john deere', 'johndeere', 'sonalika',
        'tafe', 'eicher', 'kubota', 'massey', 'massey ferguson', 'escorts',
        'new holland', 'newholland', 'farmtrac', 'powertrac', 'indo farm',
        'force', 'captain', 'preet', 'standard', 'hmt', 'ace', 'vst'
    ]
    
    # Model to HP mapping for inference
    MODEL_HP = {
        '724': 24, '735': 39, '742': 42, '744': 48, '744 fe': 48, '855': 55,
        '843': 43, '963': 65, '969': 65, '834': 34, '265': 26, '275': 39,
        '415': 40, '475': 42, '575': 45, '585': 50, '595': 55, '755': 75,
        'arjun': 55, 'yuvo': 45, 'jivo': 24, '5045': 45, '5050': 50, '5055': 55,
        '5310': 55, '5405': 63, '35': 35, '42': 42, '50': 50, '55': 55, '60': 60,
        'di': 45, 'rx': 45, '241': 24, '738': 38, '7502': 75, '312': 30,
        '380': 38, '485': 45, '3230': 42, '3630': 55, '5500': 55, '1035': 35,
        '9500': 60
    }
    
    def extract_all(self, text: str) -> Dict[str, Any]:
        """Extract all fields from OCR text"""
        text_clean = re.sub(r'\s+', ' ', text.replace('\n', ' '))
        text_lower = text_clean.lower()
        
        result = {
            'dealer_name': self._extract_dealer(text_clean, text_lower),
            'model_name': self._extract_model(text_lower),
            'horse_power': self._extract_hp(text_lower),
            'asset_cost': self._extract_cost(text_lower),
        }
        
        # Infer HP from model if not found
        if result['model_name'] and not result['horse_power']:
            result['horse_power'] = self._infer_hp(result['model_name'])
        
        return result
    
    def _extract_dealer(self, text: str, text_lower: str) -> Optional[str]:
        """Extract dealer name"""
        patterns = [
            r'((?:the\s+)?[a-z][a-z\s]+(?:corporation|industries|enterprises|agency)\s*(?:ltd|pvt|limited)?)',
            r'((?:the\s+)?[a-z][a-z\s]+(?:tractors?|motors?|auto)\s*(?:ltd|pvt|agency)?)',
            r'm/s\.?\s+([a-z][a-z\s&\.\-]+?)(?:\s+(?:date|address|phone|gstin))',
            r'(?:dealer|showroom|authorized)\s*[:\-]?\s*([a-z][a-z\s&\.\-]{10,50})',
            r'((?:odisha|orissa|bihar)\s+(?:agro|state)\s+[a-z\s]+(?:corporation|industries)\s*(?:ltd)?)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                dealer = re.sub(r'\s+', ' ', match.group(1).strip())
                if 8 < len(dealer) < 80:
                    return dealer.title()
        
        return None
    
    def _extract_model(self, text_lower: str) -> Optional[str]:
        """Extract tractor model"""
        # Brand + number pattern
        for brand in self.BRANDS:
            pattern = rf'{brand.replace(" ", r"\s*")}\s*(\d{{2,4}})\s*([a-z]{{0,3}})?'
            match = re.search(pattern, text_lower)
            if match:
                model = f"{brand} {match.group(1)}"
                if match.group(2):
                    model += f" {match.group(2)}"
                return model.title()
        
        # Model near "tractor" keyword
        patterns = [
            r'([a-z]+\s*\d{2,4}\s*[a-z]{0,3})\s*(?:tractor|traclor)',
            r'cost\s+of\s+([a-z]+\s*\d{2,4}\s*[a-z]{0,3})\s*(?:tractor)?',
        ]
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match and any(c.isdigit() for c in match.group(1)):
                return match.group(1).strip().title()
        
        # Known model numbers
        for model_num in self.MODEL_HP:
            if re.search(rf'\b{model_num}\b', text_lower):
                for brand in self.BRANDS:
                    if brand in text_lower:
                        return f"{brand.title()} {model_num.upper()}"
                return model_num.upper()
        
        return None
    
    def _extract_hp(self, text_lower: str) -> Optional[int]:
        """Extract horse power"""
        patterns = [
            r'(\d{2,3})\s*(?:hp|h\.p\.|bhp|horse\s*power)',
            r'(?:hp|horse\s*power)\s*[:\-]?\s*(\d{2,3})',
            r'\b(\d{2})\s+hp\b',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                try:
                    hp = int(match.group(1))
                    if 15 <= hp <= 150:
                        return hp
                except ValueError:
                    continue
        
        return None
    
    def _infer_hp(self, model_name: str) -> Optional[int]:
        """Infer HP from model name"""
        if not model_name:
            return None
        model_lower = model_name.lower()
        for num in re.findall(r'\d{2,4}', model_lower):
            if num in self.MODEL_HP:
                return self.MODEL_HP[num]
        for key, hp in self.MODEL_HP.items():
            if key in model_lower:
                return hp
        return None
    
    def _extract_cost(self, text_lower: str) -> Optional[float]:
        """Extract asset cost"""
        patterns = [
            r'total\s*[:\-]?\s*(?:rs\.?|₹)?\s*(\d[\d,\.\s]*)',
            r'(\d[\d,\.\s]*)\s*(?:total|only)',
            r'(?:rs\.?|₹|rupees)\s*[:\-]?\s*(\d[\d,\.\s]*)',
            r'(\d{1,2}[,\s]?\d{2}[,\s]?\d{3}(?:\.\d{2})?)',
        ]
        
        costs = []
        for pattern in patterns:
            for match in re.findall(pattern, text_lower):
                try:
                    cost = float(re.sub(r'[,\s]', '', match))
                    if 100000 <= cost <= 5000000:
                        costs.append(cost)
                except ValueError:
                    continue
        
        return max(costs) if costs else None


# ============================================================
# VISUAL DETECTION
# ============================================================

def detect_signature(image: np.ndarray) -> Dict:
    """Detect signature in bottom portion of image"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    h, w = gray.shape
    
    # Focus on bottom 40%
    bottom = gray[int(h * 0.6):, :]
    
    # Edge detection
    edges = cv2.Canny(bottom, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    dilated = cv2.dilate(edges, kernel, iterations=2)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        if cv2.contourArea(cnt) < 200:
            continue
        
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / ch if ch > 0 else 0
        
        if 1.0 < aspect < 12 and 15 < ch < 250:
            roi = bottom[y:y+ch, x:x+cw]
            if roi.size > 0:
                density = np.sum(roi < 128) / roi.size
                if 0.03 < density < 0.6:
                    return {
                        'present': True,
                        'bbox': [x, y + int(h * 0.6), x + cw, y + int(h * 0.6) + ch]
                    }
    
    return {'present': False, 'bbox': None}


def detect_stamp(image: np.ndarray) -> Dict:
    """Detect stamp (circular pattern) in grayscale documents"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    h, w = gray.shape
    
    # Focus on bottom 50%
    bottom = gray[int(h * 0.5):, :]
    bottom_h, bottom_w = bottom.shape
    
    # Hough Circle Detection
    blurred = cv2.GaussianBlur(bottom, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
        param1=80, param2=35, minRadius=40, maxRadius=150
    )
    
    if circles is not None:
        for cx, cy, r in circles[0]:
            x1, y1 = max(0, int(cx - r)), max(0, int(cy - r))
            x2, y2 = min(bottom_w, int(cx + r)), min(bottom_h, int(cy + r))
            
            if x2 - x1 < 40 or y2 - y1 < 40:
                continue
            
            roi = bottom[y1:y2, x1:x2]
            edges = cv2.Canny(roi, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size if edges.size > 0 else 0
            
            if edge_density > 0.05 and np.std(roi) > 20:
                return {
                    'present': True,
                    'bbox': [x1, y1 + int(h * 0.5), x2, y2 + int(h * 0.5)]
                }
    
    # Contour-based fallback
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 3000 or area > bottom_w * bottom_h * 0.15:
            continue
        
        x, y, cw, ch = cv2.boundingRect(cnt)
        if 0.5 < cw / ch < 2.0:
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4 * 3.14159 * area / (perimeter ** 2) if perimeter > 0 else 0
            
            if circularity > 0.25:
                roi = bottom[y:y+ch, x:x+cw]
                edges = cv2.Canny(roi, 50, 150)
                if np.sum(edges > 0) / edges.size > 0.03:
                    return {
                        'present': True,
                        'bbox': [x, y + int(h * 0.5), x + cw, y + int(h * 0.5) + ch]
                    }
    
    return {'present': False, 'bbox': None}


# ============================================================
# MAIN EXTRACTOR
# ============================================================

class InvoiceExtractor:
    """Main extractor combining OCR and field detection"""
    
    def __init__(self):
        self.ocr = OCREngine()
        self.field_extractor = FieldExtractor()
    
    def extract(self, image_path: str) -> Dict:
        """
        Extract all fields from a single image.
        Returns result in submission format.
        """
        doc_id = Path(image_path).stem
        start = time.time()
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Cannot read image: {image_path}")
            
            # OCR
            text, _ = self.ocr.extract(image)
            
            # Field extraction
            fields = self.field_extractor.extract_all(text)
            
            # Visual detection
            signature = detect_signature(image)
            stamp = detect_stamp(image)
            
            # Calculate confidence
            field_count = sum(1 for v in fields.values() if v is not None)
            visual_count = sum(1 for d in [signature, stamp] if d['present'])
            total_fields = 6
            confidence = (field_count + visual_count) / total_fields
            
            processing_time = round(time.time() - start, 2)
            
            # Return in submission format
            return {
                "doc_id": doc_id,
                "fields": {
                    "dealer_name": fields['dealer_name'],
                    "model_name": fields['model_name'],
                    "horse_power": fields['horse_power'],
                    "asset_cost": fields['asset_cost'],
                    "signature": signature,
                    "stamp": stamp
                },
                "confidence": round(confidence, 2),
                "processing_time_sec": processing_time,
                "cost_estimate_usd": COST_PER_IMAGE_USD
            }
            
        except Exception as e:
            return {
                "doc_id": doc_id,
                "fields": {
                    "dealer_name": None,
                    "model_name": None,
                    "horse_power": None,
                    "asset_cost": None,
                    "signature": {"present": False, "bbox": None},
                    "stamp": {"present": False, "bbox": None}
                },
                "confidence": 0.0,
                "processing_time_sec": round(time.time() - start, 2),
                "cost_estimate_usd": COST_PER_IMAGE_USD,
                "error": str(e)
            }


def save_results(results: List[Dict], output_file: str):
    """Save results to JSON file"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description='Extract fields from tractor quotation invoices',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--input', '-i', default='train_data_idfc/train',
                        help='Input folder with images')
    parser.add_argument('--output', '-o', default='sample_output/result.json',
                        help='Output JSON file')
    parser.add_argument('--limit', '-l', type=int, default=None,
                        help='Process only first N images')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input folder not found: {args.input}")
        sys.exit(1)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    
    # Get image files
    extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.pdf'}
    image_files = sorted([
        str(p) for p in Path(args.input).iterdir()
        if p.suffix.lower() in extensions
    ])
    
    if args.limit:
        image_files = image_files[:args.limit]
    
    total = len(image_files)
    if total == 0:
        print(f"No images found in: {args.input}")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"INVOICE FIELD EXTRACTOR - Hackathon IITG")
    print(f"{'='*60}")
    print(f"Input: {args.input}")
    print(f"Images: {total}")
    print(f"Output: {args.output}")
    print(f"{'='*60}\n")
    
    extractor = InvoiceExtractor()
    results = []
    start_time = time.time()
    
    for idx, path in enumerate(image_files, 1):
        doc_id = Path(path).stem
        logger.info(f"[{idx}/{total}] {doc_id}")
        
        result = extractor.extract(path)
        results.append(result)
        
        # Log result
        fields = result['fields']
        extracted = []
        if fields['dealer_name']:
            extracted.append(f"Dealer:{fields['dealer_name'][:15]}")
        if fields['model_name']:
            extracted.append(f"Model:{fields['model_name']}")
        if fields['horse_power']:
            extracted.append(f"HP:{fields['horse_power']}")
        if fields['asset_cost']:
            extracted.append(f"₹{fields['asset_cost']:,.0f}")
        if fields['signature']['present']:
            extracted.append("Sig✓")
        if fields['stamp']['present']:
            extracted.append("Stamp✓")
        
        logger.info(f"  ✓ {result['confidence']:.0%} | {' | '.join(extracted) if extracted else 'No fields'}")
        
        # Progress update
        if idx % 25 == 0:
            elapsed = time.time() - start_time
            eta = elapsed / idx * (total - idx) / 60
            logger.info(f"  Progress: {idx}/{total} ({idx/total*100:.1f}%) | ETA: {eta:.1f} min")
    
    # Save results
    save_results(results, args.output)
    
    # Final summary
    elapsed = time.time() - start_time
    successful = sum(1 for r in results if r['confidence'] > 0)
    avg_conf = sum(r['confidence'] for r in results) / len(results) if results else 0
    avg_time = sum(r['processing_time_sec'] for r in results) / len(results) if results else 0
    total_cost = sum(r['cost_estimate_usd'] for r in results)
    
    # Field statistics
    stats = {
        'dealer_name': sum(1 for r in results if r['fields']['dealer_name']),
        'model_name': sum(1 for r in results if r['fields']['model_name']),
        'horse_power': sum(1 for r in results if r['fields']['horse_power']),
        'asset_cost': sum(1 for r in results if r['fields']['asset_cost']),
        'signature': sum(1 for r in results if r['fields']['signature']['present']),
        'stamp': sum(1 for r in results if r['fields']['stamp']['present']),
    }
    
    print(f"\n{'='*60}")
    print("EXTRACTION COMPLETE")
    print(f"{'='*60}")
    print(f"Total: {total} | Success: {successful} | Failed: {total - successful}")
    print(f"Average Confidence: {avg_conf*100:.1f}%")
    print(f"Average Processing Time: {avg_time:.2f}s/image")
    print(f"Total Cost: ${total_cost:.4f} USD")
    print(f"\nField Extraction Rates:")
    for field, count in stats.items():
        print(f"  {field}: {count}/{total} ({count/total*100:.1f}%)")
    print(f"\nResults saved to: {args.output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
