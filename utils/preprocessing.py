"""
Optimized Preprocessing Pipeline
Handles face detection, alignment, and normalization for production inference

Components:
1. YuNet Face Detector - Fast DNN-based detector with landmarks
2. Face Quality Checker - Blur, size, angle validation
3. Face Alignment - Similarity transform to canonical pose
4. Face Crop & Resize - Extract and resize to 112x112
5. Normalization - Prepare for ONNX model input
"""

import os
import sys
import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict
import urllib.request

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


class FaceQualityChecker:
    """
    Face quality assessment for filtering out poor quality detections
    Checks: blur, size, brightness, and face angle
    """
    
    def __init__(self):
        """Initialize quality checker with thresholds from config"""
        self.blur_threshold = getattr(config, 'QUALITY_BLUR_THRESHOLD', 100.0)
        self.min_face_size = getattr(config, 'MIN_FACE_SIZE_PIXELS', 40)
        self.min_brightness = getattr(config, 'QUALITY_MIN_BRIGHTNESS', 40)
        self.max_brightness = getattr(config, 'QUALITY_MAX_BRIGHTNESS', 220)
        self.max_angle = getattr(config, 'QUALITY_FRONTAL_ANGLE_MAX', 30)
    
    def check_quality(self, face_region: np.ndarray, landmarks: np.ndarray, bbox: Tuple) -> Dict:
        """
        Comprehensive quality check for a detected face
        
        Args:
            face_region: Cropped face image (BGR)
            landmarks: 5-point facial landmarks
            bbox: Bounding box (x, y, w, h)
        
        Returns:
            Dictionary with quality assessment:
            {
                'is_valid': bool,
                'blur_score': float,
                'size_score': float,
                'brightness_score': float,
                'angle_score': float,
                'reason': str or None
            }
        """
        result = {
            'is_valid': True,
            'blur_score': 0.0,
            'size_score': 0.0,
            'brightness_score': 0.0,
            'angle_score': 0.0,
            'reason': None
        }
        
        x, y, w, h = bbox
        
        # Check 1: Face size
        result['size_score'] = min(w, h)
        if min(w, h) < self.min_face_size:
            result['is_valid'] = False
            result['reason'] = f"Face too small ({min(w, h)}px < {self.min_face_size}px)"
            return result
        
        # Check 2: Blur detection using Laplacian variance
        if face_region is not None and face_region.size > 0:
            gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY) if len(face_region.shape) == 3 else face_region
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            result['blur_score'] = laplacian_var
            
            if laplacian_var < self.blur_threshold:
                result['is_valid'] = False
                result['reason'] = f"Face too blurry (score: {laplacian_var:.1f} < {self.blur_threshold})"
                return result
            
            # Check 3: Brightness
            mean_brightness = np.mean(gray)
            result['brightness_score'] = mean_brightness
            
            if mean_brightness < self.min_brightness:
                result['is_valid'] = False
                result['reason'] = f"Face too dark (brightness: {mean_brightness:.1f})"
                return result
            
            if mean_brightness > self.max_brightness:
                result['is_valid'] = False
                result['reason'] = f"Face overexposed (brightness: {mean_brightness:.1f})"
                return result
        
        # Check 4: Face angle (using eye landmarks)
        if landmarks is not None and len(landmarks) >= 2:
            # landmarks[0] = right eye, landmarks[1] = left eye
            right_eye = landmarks[0]
            left_eye = landmarks[1]
            
            # Calculate angle between eyes
            dy = left_eye[1] - right_eye[1]
            dx = left_eye[0] - right_eye[0]
            angle = abs(np.degrees(np.arctan2(dy, dx)))
            
            result['angle_score'] = angle
            
            if angle > self.max_angle:
                result['is_valid'] = False
                result['reason'] = f"Face tilted too much ({angle:.1f}° > {self.max_angle}°)"
                return result
        
        return result


class YuNetDetector:
    """
    YuNet face detector wrapper
    Fast DNN-based detector with 5-point landmarks
    """
    
    def __init__(self):
        """Initialize YuNet detector"""
        self.model_path = config.YUNET_MODEL_PATH
        self.detector = None
        self.quality_checker = FaceQualityChecker()
        self._load_model()
    
    def _download_model(self):
        """Download YuNet model if not present"""
        if os.path.exists(self.model_path):
            return
        
        print(f"Downloading YuNet model from {config.YUNET_MODEL_URL}...")
        try:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            urllib.request.urlretrieve(config.YUNET_MODEL_URL, self.model_path)
            print(f"✓ Model downloaded to {self.model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to download YuNet model: {e}")
    
    def _load_model(self):
        """Load YuNet model"""
        self._download_model()
        
        try:
            self.detector = cv2.FaceDetectorYN.create(
                model=self.model_path,
                config="",
                input_size=config.YUNET_INPUT_SIZE,
                score_threshold=config.YUNET_SCORE_THRESHOLD,
                nms_threshold=config.YUNET_NMS_THRESHOLD,
                top_k=config.YUNET_TOP_K
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load YuNet model: {e}")
    
    def detect(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect faces in image - returns LARGEST face only (legacy compatibility)
        
        Args:
            image: BGR image (HxWx3)
        
        Returns:
            Detection array or None if no face detected
        """
        if image is None or image.size == 0:
            return None
        
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        
        if faces is None or len(faces) == 0:
            return None
        
        # Return largest face (by area)
        if len(faces) > 1:
            areas = faces[:, 2] * faces[:, 3]
            largest_idx = np.argmax(areas)
            return faces[largest_idx]
        
        return faces[0]
    
    def detect_all(self, image: np.ndarray, apply_quality_filter: bool = True) -> List[Dict]:
        """
        Detect ALL faces in image with quality filtering
        
        Args:
            image: BGR image (HxWx3)
            apply_quality_filter: If True, filter out low-quality faces
        
        Returns:
            List of face dictionaries:
            [
                {
                    'detection': np.ndarray,  # Raw detection array
                    'bbox': (x, y, w, h),
                    'landmarks': np.ndarray,  # 5x2 landmarks
                    'confidence': float,
                    'quality': dict,  # Quality assessment
                    'face_region': np.ndarray  # Cropped face BGR
                }
            ]
        """
        if image is None or image.size == 0:
            return []
        
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        
        if faces is None or len(faces) == 0:
            return []
        
        # Limit max faces for performance
        max_faces = getattr(config, 'MAX_FACES_PER_FRAME', 35)
        if len(faces) > max_faces:
            # Sort by confidence and take top N
            sorted_indices = np.argsort(faces[:, 14])[::-1][:max_faces]
            faces = faces[sorted_indices]
        
        results = []
        
        for detection in faces:
            bbox = self.get_bbox(detection)
            landmarks = self.get_landmarks(detection)
            confidence = self.get_confidence(detection)
            
            x, y, w_box, h_box = bbox
            
            # Safely extract face region
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(image.shape[1], x + w_box)
            y2 = min(image.shape[0], y + h_box)
            
            face_region = image[y1:y2, x1:x2].copy() if (x2 > x1 and y2 > y1) else None
            
            # Quality check
            quality = self.quality_checker.check_quality(face_region, landmarks, bbox)
            
            # Skip if quality filtering enabled and face is invalid
            if apply_quality_filter and not quality['is_valid']:
                continue
            
            results.append({
                'detection': detection,
                'bbox': bbox,
                'landmarks': landmarks,
                'confidence': confidence,
                'quality': quality,
                'face_region': face_region
            })
        
        # Sort by confidence (highest first)
        results.sort(key=lambda x: x['confidence'], reverse=True)
        
        return results
    
    def get_landmarks(self, detection: np.ndarray) -> np.ndarray:
        """
        Extract 5-point landmarks from detection
        
        Args:
            detection: Detection array from detect()
        
        Returns:
            Landmarks array of shape (5, 2) in order:
            [right_eye, left_eye, nose, right_mouth, left_mouth]
        """
        landmarks = np.array([
            [detection[4], detection[5]],   # Right eye
            [detection[6], detection[7]],   # Left eye
            [detection[8], detection[9]],   # Nose
            [detection[10], detection[11]], # Right mouth
            [detection[12], detection[13]]  # Left mouth
        ], dtype=np.float32)
        
        return landmarks
    
    def get_bbox(self, detection: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Extract bounding box from detection
        
        Args:
            detection: Detection array from detect()
        
        Returns:
            (x, y, w, h) bounding box
        """
        x, y, w, h = detection[:4].astype(int)
        return x, y, w, h
    
    def get_confidence(self, detection: np.ndarray) -> float:
        """
        Extract confidence score from detection
        
        Args:
            detection: Detection array from detect()
        
        Returns:
            Confidence score (0-1)
        """
        return float(detection[14])


class FaceAligner:
    """
    Face alignment using similarity transform
    Aligns face to canonical pose using 5-point landmarks
    """
    
    def __init__(self):
        """Initialize face aligner"""
        # Reference landmarks for 112x112 face (from ArcFace)
        self.reference_landmarks = np.array(
            config.ALIGNMENT_REFERENCE_POINTS,
            dtype=np.float32
        )
    
    def align(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        Align face using similarity transform
        
        Args:
            image: Input image (BGR)
            landmarks: 5-point landmarks (5x2)
        
        Returns:
            Aligned face image (112x112x3)
        """
        # Estimate similarity transform
        transform_matrix = cv2.estimateAffinePartial2D(
            landmarks,
            self.reference_landmarks,
            method=cv2.LMEDS
        )[0]
        
        # Apply transformation
        aligned_face = cv2.warpAffine(
            image,
            transform_matrix,
            config.ALIGNMENT_TARGET_SIZE,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        
        return aligned_face


class FacePreprocessor:
    """
    Complete face preprocessing pipeline
    Detection → Alignment → Normalization
    """
    
    def __init__(self, enable_alignment: bool = True):
        """
        Initialize preprocessor
        
        Args:
            enable_alignment: Enable face alignment
        """
        self.detector = YuNetDetector()
        self.aligner = FaceAligner() if enable_alignment else None
        self.enable_alignment = enable_alignment
    
    def preprocess(self, image: np.ndarray) -> Optional[dict]:
        """
        Complete preprocessing pipeline
        
        Args:
            image: Input BGR image
        
        Returns:
            Dictionary with:
            - 'face': Preprocessed face (112x112x3, float32, normalized)
            - 'bbox': Bounding box (x, y, w, h)
            - 'landmarks': 5-point landmarks
            - 'confidence': Detection confidence
            or None if no face detected
        """
        # Detect face
        detection = self.detector.detect(image)
        
        if detection is None:
            return None
        
        # Check confidence
        confidence = self.detector.get_confidence(detection)
        if confidence < config.DETECTION_CONFIDENCE:
            return None
        
        # Extract landmarks and bbox
        landmarks = self.detector.get_landmarks(detection)
        bbox = self.detector.get_bbox(detection)
        
        # Align face if enabled
        if self.enable_alignment and self.aligner is not None:
            face = self.aligner.align(image, landmarks)
        else:
            # Simple crop and resize
            x, y, w, h = bbox
            
            # Add margin
            margin = int(max(w, h) * config.FACE_MARGIN)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(image.shape[1], x + w + margin)
            y2 = min(image.shape[0], y + h + margin)
            
            # Crop and resize
            face_crop = image[y1:y2, x1:x2]
            face = cv2.resize(face_crop, (config.FACE_SIZE, config.FACE_SIZE))
        
        # Normalize for model input
        face_normalized = self._normalize(face)
        
        return {
            'face': face_normalized,
            'bbox': bbox,
            'landmarks': landmarks,
            'confidence': confidence
        }
    
    def _normalize(self, face: np.ndarray) -> np.ndarray:
        """
        Normalize face for model input
        
        Args:
            face: Face image (112x112x3, uint8, BGR)
        
        Returns:
            Normalized face (112x112x3, float32, RGB, [0-1])
        """
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        
        # Convert to float32 and scale to [0, 1]
        face_float = face_rgb.astype(np.float32) / config.PIXEL_SCALE
        
        # Apply normalization (if configured)
        if config.NORMALIZE_MEAN != [0.0, 0.0, 0.0]:
            mean = np.array(config.NORMALIZE_MEAN, dtype=np.float32)
            std = np.array(config.NORMALIZE_STD, dtype=np.float32)
            face_float = (face_float - mean) / std
        
        return face_float
    
    def preprocess_batch(self, images: List[np.ndarray]) -> List[Optional[dict]]:
        """
        Preprocess multiple images
        
        Args:
            images: List of BGR images
        
        Returns:
            List of preprocessing results (or None for failed images)
        """
        return [self.preprocess(img) for img in images]
    
    def preprocess_all(self, image: np.ndarray, apply_quality_filter: bool = True) -> List[Dict]:
        """
        Preprocess ALL faces detected in a single image
        
        Used for multi-face recognition in classroom scenarios.
        Each face goes through: detection → quality check → alignment → normalization
        
        Args:
            image: Input BGR image (single frame)
            apply_quality_filter: If True, filter out low-quality faces
        
        Returns:
            List of preprocessing results for all valid faces:
            [
                {
                    'face': np.ndarray,  # Preprocessed face (160x160x3, float32, RGB, [0-1])
                    'bbox': (x, y, w, h),
                    'landmarks': np.ndarray,
                    'confidence': float,
                    'quality': dict  # Quality assessment scores
                }
            ]
        """
        # Detect all faces with quality filtering
        detections = self.detector.detect_all(image, apply_quality_filter=apply_quality_filter)
        
        if not detections:
            return []
        
        results = []
        
        for det in detections:
            # Check detection confidence
            if det['confidence'] < config.DETECTION_CONFIDENCE:
                continue
            
            landmarks = det['landmarks']
            bbox = det['bbox']
            
            # Align face if enabled
            if self.enable_alignment and self.aligner is not None:
                try:
                    face = self.aligner.align(image, landmarks)
                except Exception as e:
                    print(f"Alignment failed for face at {bbox}: {e}")
                    continue
            else:
                # Simple crop and resize
                x, y, w, h = bbox
                margin = int(max(w, h) * config.FACE_MARGIN)
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(image.shape[1], x + w + margin)
                y2 = min(image.shape[0], y + h + margin)
                
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                face_crop = image[y1:y2, x1:x2]
                face = cv2.resize(face_crop, (config.FACE_SIZE, config.FACE_SIZE))
            
            # Normalize for model input
            face_normalized = self._normalize(face)
            
            results.append({
                'face': face_normalized,
                'bbox': bbox,
                'landmarks': landmarks,
                'confidence': det['confidence'],
                'quality': det['quality']
            })
        
        return results


def test_preprocessing():
    """Test preprocessing pipeline"""
    print("Testing preprocessing pipeline...")
    
    # Create test image (random)
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Initialize preprocessor
    preprocessor = FacePreprocessor(enable_alignment=True)
    
    # Process image
    result = preprocessor.preprocess(test_image)
    
    if result is None:
        print("✗ No face detected (expected for random image)")
    else:
        print("✓ Face detected and preprocessed")
        print(f"  - Face shape: {result['face'].shape}")
        print(f"  - BBox: {result['bbox']}")
        print(f"  - Confidence: {result['confidence']:.3f}")
        print(f"  - Landmarks shape: {result['landmarks'].shape}")


if __name__ == '__main__':
    test_preprocessing()
