"""
Face Recognition Module
Production-optimized face recognition using edge inference pipeline

This module provides the main API for face recognition in the application.
It uses the optimized edge inference pipeline with:
- YuNet face detection
- Face alignment
- Liveness detection (PAD)
- ONNX Runtime inference with INT8 quantization
"""

import numpy as np
import json
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

# Global engine instance (lazy initialization)
_engine = None


def _get_engine():
    """Get or create global edge inference engine"""
    global _engine
    if _engine is None:
        from utils.edge_inference import EdgeInferenceEngine
        _engine = EdgeInferenceEngine(
            enable_pad=config.LIVENESS_ENABLED,
            enable_alignment=config.ALIGNMENT_ENABLED
        )
    return _engine


def generate_embedding(img_array):
    """
    Generate 512-D embedding for the given image array
    
    Uses optimized edge inference pipeline with:
    - YuNet face detection
    - Face alignment
    - Liveness detection (if enabled)
    - ONNX Runtime inference
    
    Args:
        img_array: BGR image (numpy array)
    
    Returns:
        512-D embedding list or None if failed
    """
    try:
        engine = _get_engine()
        result = engine.process_frame(img_array)
        
        if result['success']:
            return result['embedding']
        else:
            print(f"Error generating embedding: {result['error']}")
            return None
            
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None


def generate_embedding_batch(img_arrays, enable_liveness=True):
    """
    Generate embeddings for multiple images (enrollment)
    
    Args:
        img_arrays: List of BGR images
        enable_liveness: Enable liveness detection
    
    Returns:
        Dictionary with:
        - 'success': bool
        - 'embedding': Average embedding or None
        - 'valid_frames': Number of valid frames
        - 'error': Error message or None
    """
    try:
        engine = _get_engine()
        
        # Temporarily override liveness setting if needed
        original_liveness = engine.enable_pad
        engine.enable_pad = enable_liveness
        
        result = engine.process_enrollment(img_arrays)
        
        # Restore original setting
        engine.enable_pad = original_liveness
        
        return result
        
    except Exception as e:
        return {
            'success': False,
            'embedding': None,
            'valid_frames': 0,
            'error': str(e)
        }


def find_match(target_embedding, students):
    """
    Find the best match for the target embedding among students
    
    Args:
        target_embedding: 512-D embedding (list or numpy array)
        students: List of Student objects (with 'embedding' attribute)
    
    Returns:
        Tuple of (student, score) or (None, None)
    """
    best_match = None
    min_distance = float('inf')
    
    # Threshold from config
    THRESHOLD = config.COSINE_THRESHOLD
    
    target_vector = np.array(target_embedding)
    
    for student in students:
        if not student.embedding:
            continue
        
        try:
            db_vector = np.array(json.loads(student.embedding))
            
            # Cosine Distance
            a = target_vector
            b = db_vector
            
            # Ensure vectors are not zero-length
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            
            if norm_a == 0 or norm_b == 0:
                continue
                
            cosine_distance = 1 - (np.dot(a, b) / (norm_a * norm_b))
            
            if cosine_distance < THRESHOLD and cosine_distance < min_distance:
                min_distance = cosine_distance
                best_match = student
        except Exception as e:
            print(f"Error comparing with student {student.id}: {e}")
            continue
            
    return best_match, min_distance


def find_matches_batch(embeddings_with_metadata, students):
    """
    Find matches for MULTIPLE embeddings with confidence zone classification
    
    Uses FAISS vector store for O(log n) search instead of O(n) linear scan.
    
    Implements zero-false-positive policy:
    - HIGH confidence (distance < 0.30): Safe to auto-mark
    - MEDIUM confidence (0.30 <= distance < 0.50): Needs teacher review
    - LOW confidence (distance >= 0.50): No match
    
    Args:
        embeddings_with_metadata: List of dicts with 'embedding', 'bbox', etc.
        students: List of Student objects (with 'embedding' attribute)
    
    Returns:
        Dictionary with categorized matches
    """
    
    # Get thresholds from config
    HIGH_THRESHOLD = getattr(config, 'CONFIDENCE_HIGH_THRESHOLD', 0.30)
    MEDIUM_THRESHOLD = getattr(config, 'CONFIDENCE_MEDIUM_THRESHOLD', 0.50)
    
    result = {
        'auto_mark': [],
        'needs_review': [],
        'no_match_count': 0,
        'already_matched_ids': set()
    }
    
    if not embeddings_with_metadata:
        return result
    
    # Always rebuild FAISS index from current students to ensure fresh data
    # (handles delete + re-register scenarios)
    from utils.vector_store import get_vector_store, rebuild_index
    store = get_vector_store()
    count = rebuild_index(students)
    
    if count == 0:
        result['no_match_count'] = len(embeddings_with_metadata)
        return result
    
    # Extract embeddings for batch search
    query_embeddings = []
    valid_indices = []
    
    for i, face_data in enumerate(embeddings_with_metadata):
        embedding = face_data.get('embedding')
        if embedding is not None:
            query_embeddings.append(embedding)
            valid_indices.append(i)
        else:
            result['no_match_count'] += 1
    
    if not query_embeddings:
        return result
    
    # Batch FAISS search
    all_matches = store.search_batch(
        query_embeddings, 
        k=3,  # Top 3 matches per face
        threshold=MEDIUM_THRESHOLD
    )
    
    # Process matches with confidence zones
    for query_idx, (matches, orig_idx) in enumerate(zip(all_matches, valid_indices)):
        if not matches:
            result['no_match_count'] += 1
            continue
        
        # Get best match that hasn't been matched yet
        best_match = None
        for match in matches:
            if match['student_id'] not in result['already_matched_ids']:
                best_match = match
                break
        
        if best_match is None:
            result['no_match_count'] += 1
            continue
        
        face_data = embeddings_with_metadata[orig_idx]
        distance = best_match['distance']
        
        # Classify by confidence zone
        if distance < HIGH_THRESHOLD:
            # HIGH confidence - auto-mark
            result['auto_mark'].append({
                'student_id': best_match['student_id'],
                'student_name': best_match['name'],
                'roll_number': best_match['roll_number'],
                'distance': distance,
                'confidence_zone': 'HIGH',
                'bbox': face_data.get('bbox', (0, 0, 0, 0))
            })
            result['already_matched_ids'].add(best_match['student_id'])
        else:
            # MEDIUM confidence - needs review
            result['needs_review'].append({
                'student_id': best_match['student_id'],
                'student_name': best_match['name'],
                'roll_number': best_match['roll_number'],
                'distance': distance,
                'confidence_zone': 'MEDIUM',
                'bbox': face_data.get('bbox', (0, 0, 0, 0))
            })
    
    return result


def generate_embeddings_multi(img_array):
    """
    Generate embeddings for ALL faces in a single image frame
    
    Args:
        img_array: BGR image (numpy array)
    
    Returns:
        Dictionary with:
        {
            'success': bool,
            'faces': [{'embedding': list, 'bbox': tuple, ...}],
            'total_detected': int,
            'rejected_count': int,
            'processing_time_ms': float,
            'error': str or None
        }
    """
    try:
        engine = _get_engine()
        return engine.process_frame_multi(img_array)
    except Exception as e:
        return {
            'success': False,
            'faces': [],
            'total_detected': 0,
            'rejected_count': 0,
            'processing_time_ms': 0,
            'error': str(e)
        }


# Backward compatibility: Keep old function name
def generate_embedding_legacy(img_array):
    """
    Legacy function for backward compatibility
    Uses DeepFace (slower but available as fallback)
    """
    try:
        from deepface import DeepFace
        
        embedding_objs = DeepFace.represent(
            img_path=img_array,
            model_name="Facenet512",
            detector_backend="opencv",
            enforce_detection=True,
            align=True
        )
        
        if len(embedding_objs) > 0:
            return embedding_objs[0]["embedding"]
        return None
    except Exception as e:
        print(f"Error generating embedding (legacy): {e}")
        return None
