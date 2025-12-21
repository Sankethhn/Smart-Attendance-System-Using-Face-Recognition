"""
Edge Inference Module
Complete production inference pipeline integrating all components

Pipeline:
1. Face Detection (YuNet)
2. Face Alignment
3. Resize to 112×112
4. PAD/Liveness Check ← SECURITY GATE
5. Normalize [0,1]
6. ONNX Runtime Inference
7. 512-D Embedding Output

This module provides the main API for face recognition in production
"""

import os
import sys
import numpy as np
from typing import Optional, List, Dict
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from utils.preprocessing import FacePreprocessor
from utils.liveness_detector import LivenessDetector
from utils.onnx_inference import ONNXInferenceEngine


class EdgeInferenceEngine:
    """
    Production-ready edge inference engine
    
    Combines:
    - Face detection and preprocessing
    - Liveness detection (PAD)
    - ONNX Runtime inference
    - Performance monitoring
    """
    
    def __init__(
        self,
        model_path: str = None,
        enable_pad: bool = True,
        enable_alignment: bool = True
    ):
        """
        Initialize edge inference engine
        
        Args:
            model_path: Path to ONNX model (defaults to config)
            enable_pad: Enable liveness detection
            enable_alignment: Enable face alignment
        """
        self.enable_pad = enable_pad
        self.enable_alignment = enable_alignment
        self.use_onnx = False
        
        # Initialize components
        print("Initializing Edge Inference Engine...")
        
        # 1. Preprocessor (face detection + alignment)
        print("  - Loading face detector...")
        self.preprocessor = FacePreprocessor(enable_alignment=enable_alignment)
        
        # 2. Liveness detector
        if enable_pad:
            print("  - Loading liveness detector...")
            self.liveness_detector = LivenessDetector(enabled=True)
        else:
            self.liveness_detector = None
        
        # 3. ONNX inference engine (with fallback to DeepFace)
        print("  - Loading inference engine...")
        try:
            self.inference_engine = ONNXInferenceEngine(model_path=model_path)
            if self.inference_engine.session is not None:
                self.use_onnx = True
                print("  ✓ Using ONNX Runtime (optimized)")
            else:
                self.use_onnx = False
                print("  ✓ Using DeepFace (fallback)")
        except Exception as e:
            print(f"  ! ONNX initialization failed: {e}")
            print("  ✓ Using DeepFace (fallback)")
            self.use_onnx = False
            self.inference_engine = None
        
        print("✓ Edge Inference Engine initialized")
    
    def _generate_embedding_deepface(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Fallback embedding generation using DeepFace
        
        Args:
            img_bgr: BGR image
        
        Returns:
            512-D embedding or None
        """
        try:
            from deepface import DeepFace
            
            result = DeepFace.represent(
                img_path=img_bgr,
                model_name="Facenet512",
                detector_backend="skip",  # We already detected the face
                enforce_detection=False,
                align=False  # We already aligned
            )
            
            if len(result) > 0:
                embedding = np.array(result[0]["embedding"])
                # Normalize
                embedding = embedding / np.linalg.norm(embedding)
                return embedding
            return None
        except Exception as e:
            print(f"DeepFace embedding error: {e}")
            return None
    
    def process_frame(self, frame_bgr: np.ndarray) -> Dict:
        """
        Process single video frame
        
        Complete pipeline with all security checks
        
        Args:
            frame_bgr: Input BGR image from webcam
        
        Returns:
            Dictionary with:
            {
                'success': bool,
                'embedding': list[512] or None,
                'liveness_passed': bool,
                'liveness_score': float,
                'face_detected': bool,
                'confidence': float,
                'processing_time_ms': float,
                'error': str or None
            }
        """
        start_time = time.time()
        
        result = {
            'success': False,
            'embedding': None,
            'liveness_passed': False,
            'liveness_score': 0.0,
            'face_detected': False,
            'confidence': 0.0,
            'processing_time_ms': 0.0,
            'error': None
        }
        
        try:
            # Step 1: Face Detection & Preprocessing
            preprocess_result = self.preprocessor.preprocess(frame_bgr)
            
            if preprocess_result is None:
                result['error'] = "No face detected"
                return result
            
            result['face_detected'] = True
            result['confidence'] = preprocess_result['confidence']
            
            # Extract preprocessed face
            face_normalized = preprocess_result['face']
            
            # Step 2: Liveness Detection (SECURITY GATE)
            if self.enable_pad and self.liveness_detector is not None:
                # Convert back to BGR uint8 for liveness check
                face_bgr = (face_normalized * 255).astype(np.uint8)
                face_bgr = cv2.cvtColor(face_bgr, cv2.COLOR_RGB2BGR)
                
                is_real, liveness_score, liveness_msg = self.liveness_detector.check_liveness(face_bgr)
                
                result['liveness_passed'] = is_real
                result['liveness_score'] = liveness_score
                
                if not is_real:
                    result['error'] = f"Liveness check failed: {liveness_msg}"
                    return result
            else:
                result['liveness_passed'] = True
                result['liveness_score'] = 1.0
            
            # Step 3: Embedding Generation (ONNX or DeepFace fallback)
            if self.use_onnx and self.inference_engine is not None:
                embedding = self.inference_engine.generate_embedding(face_normalized)
            else:
                # Fallback to DeepFace
                # Convert normalized RGB back to BGR uint8
                face_bgr_uint8 = (face_normalized[:, :, ::-1] * 255).astype(np.uint8)
                embedding = self._generate_embedding_deepface(face_bgr_uint8)
            
            if embedding is None:
                result['error'] = "Failed to generate embedding"
                return result
            
            # Success!
            result['success'] = True
            result['embedding'] = embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
            
        except Exception as e:
            result['error'] = f"Processing error: {str(e)}"
        
        finally:
            # Record processing time
            result['processing_time_ms'] = (time.time() - start_time) * 1000
        
        return result
    
    def process_frame_multi(self, frame_bgr: np.ndarray) -> Dict:
        """
        Process single video frame for MULTIPLE faces
        
        Complete multi-face pipeline with quality filtering:
        1. Detect all faces
        2. Apply quality filtering (blur, size, angle)
        3. Generate embeddings for each valid face
        
        Args:
            frame_bgr: Input BGR image from webcam
        
        Returns:
            Dictionary with:
            {
                'success': bool,
                'faces': [
                    {
                        'embedding': list[512],
                        'bbox': (x, y, w, h),
                        'confidence': float,
                        'quality_score': float
                    }
                ],
                'total_detected': int,  # Total faces detected before filtering
                'rejected_count': int,  # Faces rejected by quality filter
                'processing_time_ms': float,
                'error': str or None
            }
        """
        import cv2
        start_time = time.time()
        
        result = {
            'success': False,
            'faces': [],
            'total_detected': 0,
            'rejected_count': 0,
            'processing_time_ms': 0.0,
            'error': None
        }
        
        try:
            # Check if multi-face is enabled
            if not getattr(config, 'MULTI_FACE_ENABLED', True):
                result['error'] = "Multi-face detection is disabled"
                return result
            
            # Step 1: Preprocess all faces (detection + quality filter + alignment)
            # Get both filtered and unfiltered count for stats
            all_faces_raw = self.preprocessor.detector.detect_all(frame_bgr, apply_quality_filter=False)
            result['total_detected'] = len(all_faces_raw)
            
            # Now get quality-filtered faces
            preprocessed_faces = self.preprocessor.preprocess_all(frame_bgr, apply_quality_filter=True)
            result['rejected_count'] = result['total_detected'] - len(preprocessed_faces)
            
            if not preprocessed_faces:
                result['error'] = "No valid faces detected after quality filtering"
                return result
            
            # Step 2: Generate embeddings for each face
            for face_data in preprocessed_faces:
                face_normalized = face_data['face']
                
                # Skip liveness for multi-face (too slow, requires individual PAD)
                # In production, could add selective liveness for suspicious faces
                
                # Generate embedding
                if self.use_onnx and self.inference_engine is not None:
                    embedding = self.inference_engine.generate_embedding(face_normalized)
                else:
                    # Fallback to DeepFace
                    face_bgr_uint8 = (face_normalized[:, :, ::-1] * 255).astype(np.uint8)
                    embedding = self._generate_embedding_deepface(face_bgr_uint8)
                
                if embedding is None:
                    continue
                
                # Calculate overall quality score
                quality = face_data.get('quality', {})
                quality_score = self._calculate_quality_score(quality)
                
                result['faces'].append({
                    'embedding': embedding.tolist() if isinstance(embedding, np.ndarray) else embedding,
                    'bbox': face_data['bbox'],
                    'confidence': face_data['confidence'],
                    'quality_score': quality_score
                })
            
            result['success'] = len(result['faces']) > 0
            
        except Exception as e:
            result['error'] = f"Multi-face processing error: {str(e)}"
        
        finally:
            result['processing_time_ms'] = (time.time() - start_time) * 1000
        
        return result
    
    def _calculate_quality_score(self, quality: Dict) -> float:
        """
        Calculate normalized quality score from quality metrics
        
        Args:
            quality: Quality assessment dictionary
        
        Returns:
            Normalized score 0.0 to 1.0
        """
        if not quality or not quality.get('is_valid', False):
            return 0.0
        
        # Weighted combination of quality factors
        blur_score = min(quality.get('blur_score', 0) / 500.0, 1.0)  # Normalize blur
        size_score = min(quality.get('size_score', 0) / 100.0, 1.0)  # Normalize size
        angle_score = max(0, 1.0 - quality.get('angle_score', 0) / 45.0)  # Invert angle
        
        # Weighted average (blur most important for recognition)
        return 0.5 * blur_score + 0.3 * size_score + 0.2 * angle_score
    
    def process_enrollment(
        self,
        frames_bgr: List[np.ndarray],
        min_frames: int = None,
        max_frames: int = None
    ) -> Dict:
        """
        Process multiple frames for enrollment
        
        Generates embeddings from multiple frames and returns average + individual
        
        Args:
            frames_bgr: List of BGR images from webcam
            min_frames: Minimum valid frames required
            max_frames: Maximum frames to process
        
        Returns:
            Dictionary with:
            {
                'success': bool,
                'embedding': list[512] or None (averaged),
                'individual_embeddings': list of {embedding, quality_score, angle},
                'valid_frames': int,
                'total_frames': int,
                'liveness_failures': int,
                'average_liveness_score': float,
                'error': str or None
            }
        """
        min_frames = min_frames or config.MIN_ENROLLMENT_FRAMES
        max_frames = max_frames or config.MAX_ENROLLMENT_FRAMES
        
        # Limit frames
        frames_to_process = frames_bgr[:max_frames]
        
        valid_embeddings = []
        individual_embeddings = []
        liveness_scores = []
        liveness_failures = 0
        
        for i, frame in enumerate(frames_to_process):
            result = self.process_frame(frame)
            
            if result['success']:
                embedding = np.array(result['embedding'])
                valid_embeddings.append(embedding)
                liveness_scores.append(result['liveness_score'])
                
                # Store individual embedding with metadata
                individual_embeddings.append({
                    'embedding': embedding.tolist(),
                    'quality_score': result.get('confidence', 1.0),
                    'angle': 'front'  # Could be enhanced with angle detection
                })
            else:
                if not result['liveness_passed']:
                    liveness_failures += 1
        
        # Check if we have enough valid frames
        if len(valid_embeddings) < min_frames:
            return {
                'success': False,
                'embedding': None,
                'individual_embeddings': [],
                'valid_frames': len(valid_embeddings),
                'total_frames': len(frames_to_process),
                'liveness_failures': liveness_failures,
                'average_liveness_score': np.mean(liveness_scores) if liveness_scores else 0.0,
                'error': f"Not enough valid frames ({len(valid_embeddings)}/{min_frames} required)"
            }
        
        # Average embeddings
        avg_embedding = np.mean(valid_embeddings, axis=0)
        
        # Re-normalize
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        
        return {
            'success': True,
            'embedding': avg_embedding.tolist(),
            'individual_embeddings': individual_embeddings,
            'valid_frames': len(valid_embeddings),
            'total_frames': len(frames_to_process),
            'liveness_failures': liveness_failures,
            'average_liveness_score': np.mean(liveness_scores),
            'error': None
        }
    
    def get_engine_info(self) -> Dict:
        """
        Get engine configuration and status
        
        Returns:
            Dictionary with engine metadata
        """
        return {
            'face_detector': config.FACE_DETECTOR,
            'face_size': config.FACE_SIZE,
            'liveness_enabled': self.enable_pad,
            'liveness_threshold': config.LIVENESS_THRESHOLD if self.enable_pad else None,
            'alignment_enabled': self.enable_alignment,
            'onnx_model': config.ONNX_MODEL_PATH,
            'embedding_size': config.EMBEDDING_SIZE,
            'cosine_threshold': config.COSINE_THRESHOLD
        }


# Import cv2 here to avoid circular import
import cv2


def test_edge_inference():
    """Test edge inference engine"""
    print("=" * 80)
    print("EDGE INFERENCE ENGINE TEST")
    print("=" * 80)
    
    try:
        # Initialize engine
        engine = EdgeInferenceEngine(
            enable_pad=True,
            enable_alignment=True
        )
        
        # Print engine info
        print("\nEngine Configuration:")
        info = engine.get_engine_info()
        for key, value in info.items():
            print(f"  - {key}: {value}")
        
        # Create test frame (random)
        print("\nProcessing test frame...")
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        result = engine.process_frame(test_frame)
        
        print("\nResult:")
        for key, value in result.items():
            if key == 'embedding' and value is not None:
                print(f"  - {key}: [512-D vector]")
            else:
                print(f"  - {key}: {value}")
        
        if result['success']:
            print("\n✓ Test PASSED")
        else:
            print(f"\n✗ Test FAILED: {result['error']}")
            print("  (Expected for random image - no face detected)")
        
    except FileNotFoundError as e:
        print(f"\n✗ {e}")
        print("\nPlease run the model converter first:")
        print("  python utils/model_converter.py")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    test_edge_inference()
