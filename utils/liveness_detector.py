"""
Liveness Detection Module (PAD - Presentation Attack Detection)
Security gate to prevent spoofing attacks (photos, videos, masks)

Uses DeepFace's anti-spoofing feature with MiniFASNet models
"""

import os
import sys
import cv2
import numpy as np
from typing import Optional, Tuple

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


class LivenessDetector:
    """
    Presentation Attack Detection (PAD) / Liveness Detection
    
    Detects spoofing attempts using:
    - Printed photos
    - Digital screen replays
    - Video playback attacks
    
    Uses MiniFASNet models via DeepFace
    """
    
    def __init__(self, threshold: float = None, enabled: bool = None):
        """
        Initialize liveness detector
        
        Args:
            threshold: Liveness score threshold (0-1). Higher = stricter
            enabled: Enable/disable liveness detection
        """
        self.threshold = threshold if threshold is not None else config.LIVENESS_THRESHOLD
        self.enabled = enabled if enabled is not None else config.LIVENESS_ENABLED
        
        if self.enabled:
            self._initialize_models()
    
    def _initialize_models(self):
        """Initialize anti-spoofing models"""
        try:
            # DeepFace will auto-download MiniFASNet models on first use
            # We just need to ensure DeepFace is available
            import deepface
            self.deepface_available = True
        except ImportError:
            print("Warning: DeepFace not available. Liveness detection disabled.")
            self.enabled = False
            self.deepface_available = False
    
    def check_liveness(self, face_image: np.ndarray) -> Tuple[bool, float, str]:
        """
        Check if face is real or spoofed
        
        Args:
            face_image: Face image (BGR, any size)
        
        Returns:
            Tuple of (is_real, confidence, message)
            - is_real: True if real face, False if spoofed
            - confidence: Liveness score (0-1, higher = more likely real)
            - message: Human-readable result
        """
        if not self.enabled:
            return True, 1.0, "Liveness detection disabled"
        
        if not self.deepface_available:
            return True, 1.0, "DeepFace not available"
        
        try:
            # Resize face to 80x80 for MiniFASNet
            face_resized = cv2.resize(face_image, (config.LIVENESS_INPUT_SIZE, config.LIVENESS_INPUT_SIZE))
            
            # Use DeepFace's anti-spoofing
            from deepface.modules import detection
            
            # DeepFace anti-spoofing expects RGB
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            
            # Run anti-spoofing check
            # Note: DeepFace's extract_faces with anti_spoofing=True
            result = detection.extract_faces(
                img=face_rgb,
                detector_backend='skip',  # We already have the face
                enforce_detection=False,
                anti_spoofing=True
            )
            
            if len(result) > 0:
                is_real = result[0].get('is_real', True)
                antispoof_score = result[0].get('antispoof_score', 1.0)
                
                # DeepFace returns is_real as boolean
                # We convert to our threshold-based system
                if is_real:
                    confidence = antispoof_score
                    is_real_final = confidence >= self.threshold
                else:
                    confidence = 1.0 - antispoof_score
                    is_real_final = False
                
                message = f"Real face (score: {confidence:.3f})" if is_real_final else f"Spoofed face (score: {confidence:.3f})"
                
                if config.LOG_LIVENESS_SCORES:
                    print(f"[Liveness] {message}")
                
                return is_real_final, confidence, message
            else:
                return False, 0.0, "No face detected for liveness check"
                
        except Exception as e:
            # Fallback: If liveness check fails, we can either:
            # 1. Reject (strict mode)
            # 2. Accept (permissive mode)
            if config.LIVENESS_STRICT_MODE:
                return False, 0.0, f"Liveness check failed: {str(e)}"
            else:
                print(f"Warning: Liveness check failed: {e}. Accepting face.")
                return True, 0.5, f"Liveness check error (accepted)"
    
    def check_liveness_simple(self, face_image: np.ndarray) -> bool:
        """
        Simplified liveness check (returns only boolean)
        
        Args:
            face_image: Face image (BGR)
        
        Returns:
            True if real, False if spoofed
        """
        is_real, _, _ = self.check_liveness(face_image)
        return is_real
    
    def check_liveness_batch(self, face_images: list) -> list:
        """
        Check liveness for multiple faces
        
        Args:
            face_images: List of face images (BGR)
        
        Returns:
            List of (is_real, confidence, message) tuples
        """
        return [self.check_liveness(face) for face in face_images]


class LivenessDetectorFallback:
    """
    Fallback liveness detector using simple heuristics
    Used when DeepFace anti-spoofing is not available
    
    Note: This is NOT production-ready and should only be used for testing
    """
    
    def __init__(self, threshold: float = 0.5):
        """Initialize fallback detector"""
        self.threshold = threshold
        print("Warning: Using fallback liveness detector. Not suitable for production!")
    
    def check_liveness(self, face_image: np.ndarray) -> Tuple[bool, float, str]:
        """
        Simple heuristic-based liveness check
        
        Checks:
        1. Color variance (printed photos have less variance)
        2. Texture analysis (screens have different texture)
        3. Sharpness (photos may be blurrier)
        
        Args:
            face_image: Face image (BGR)
        
        Returns:
            Tuple of (is_real, confidence, message)
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            
            # 1. Check color variance
            color_std = np.std(face_image)
            color_score = min(color_std / 50.0, 1.0)  # Normalize
            
            # 2. Check texture (Laplacian variance)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            texture_score = min(laplacian_var / 500.0, 1.0)  # Normalize
            
            # 3. Check sharpness
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).std()
            sharpness_score = min(sharpness / 20.0, 1.0)  # Normalize
            
            # Combine scores
            confidence = (color_score + texture_score + sharpness_score) / 3.0
            
            is_real = confidence >= self.threshold
            message = f"{'Real' if is_real else 'Spoofed'} (heuristic score: {confidence:.3f})"
            
            return is_real, confidence, message
            
        except Exception as e:
            return False, 0.0, f"Fallback liveness check failed: {str(e)}"


def test_liveness_detection():
    """Test liveness detection"""
    print("Testing liveness detection...")
    
    # Create test image (random)
    test_face = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
    
    # Initialize detector
    detector = LivenessDetector(threshold=0.5, enabled=True)
    
    # Check liveness
    is_real, confidence, message = detector.check_liveness(test_face)
    
    print(f"Result: {message}")
    print(f"  - Is Real: {is_real}")
    print(f"  - Confidence: {confidence:.3f}")
    print(f"  - Threshold: {detector.threshold}")


if __name__ == '__main__':
    test_liveness_detection()
