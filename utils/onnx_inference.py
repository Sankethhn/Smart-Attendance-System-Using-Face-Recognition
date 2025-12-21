"""
ONNX Runtime Inference Engine
High-performance embedding generation using ONNX model

Optimizations:
- FP32 ONNX model
- CPU execution provider with optimizations
- Thread management for multi-core CPUs
- L2 normalization of embeddings
"""

import os
import sys
import numpy as np
from typing import Optional
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


class ONNXInferenceEngine:
    """
    ONNX Runtime inference engine for Facenet512
    Optimized for CPU inference
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize ONNX inference engine
        
        Args:
            model_path: Path to ONNX model (defaults to config)
        """
        self.model_path = model_path or config.ONNX_MODEL_PATH
        self.session = None
        self.input_name = None
        self.output_name = None
        
        self._load_model()
    
    def _load_model(self):
        """Load ONNX model and configure session"""
        try:
            import onnxruntime as ort
            
            # Check if model exists
            if not os.path.exists(self.model_path):
                print(f"Warning: ONNX model not found at {self.model_path}")
                print("Using DeepFace fallback.")
                self.session = None
                return
            
            # Configure session options
            session_options = ort.SessionOptions()
            
            # Thread configuration
            session_options.intra_op_num_threads = config.ONNX_THREADS_INTRA
            session_options.inter_op_num_threads = config.ONNX_THREADS_INTER
            
            # Graph optimization level
            if config.ONNX_GRAPH_OPTIMIZATION == 'all':
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            elif config.ONNX_GRAPH_OPTIMIZATION == 'extended':
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            elif config.ONNX_GRAPH_OPTIMIZATION == 'basic':
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            else:
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            
            # Execution mode
            if config.ONNX_EXECUTION_MODE == 'parallel':
                session_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
            else:
                session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            
            # Create inference session
            self.session = ort.InferenceSession(
                self.model_path,
                sess_options=session_options,
                providers=config.ONNX_PROVIDERS
            )
            
            # Get input/output names
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            
            # Get input shape
            input_shape = self.session.get_inputs()[0].shape
            output_shape = self.session.get_outputs()[0].shape
            
            print(f"✓ ONNX model loaded: {self.model_path}")
            if config.LOG_LEVEL == 'DEBUG':
                print(f"  - Input: {self.input_name} {input_shape}")
                print(f"  - Output: {self.output_name} {output_shape}")
                print(f"  - Providers: {self.session.get_providers()}")
            
        except ImportError:
            print("Warning: onnxruntime not installed. Using DeepFace fallback.")
            self.session = None
        except Exception as e:
            print(f"Warning: Failed to load ONNX model: {e}")
            print("Using DeepFace fallback.")
            self.session = None
    
    def generate_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate 512-D embedding from face image
        
        Args:
            face_image: Preprocessed face image (160x160x3, float32, RGB, [0-1])
        
        Returns:
            512-D embedding vector (L2 normalized) or None if error
        """
        try:
            # Ensure correct rank (3D: height, width, channels)
            if len(face_image.shape) != 3 or face_image.shape[2] != 3:
                raise ValueError(f"Expected 3D RGB image (H, W, 3), got {face_image.shape}")
            
            # Add batch dimension
            input_data = np.expand_dims(face_image, axis=0).astype(np.float32)
            
            # Run inference
            start_time = time.time()
            
            outputs = self.session.run(
                [self.output_name],
                {self.input_name: input_data}
            )
            
            inference_time = (time.time() - start_time) * 1000  # ms
            
            if config.LOG_INFERENCE_TIME:
                print(f"[ONNX Inference] {inference_time:.1f}ms")
            
            # Extract embedding
            embedding = outputs[0][0]  # Remove batch dimension
            
            # L2 normalize if configured
            if config.EMBEDDING_NORMALIZE:
                embedding = self._normalize_embedding(embedding)
            
            return embedding
            
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None
    
    def _normalize_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """
        L2 normalize embedding
        
        Args:
            embedding: Raw embedding vector
        
        Returns:
            L2 normalized embedding
        """
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        return embedding / norm
    
    def generate_embedding_batch(self, face_images: list) -> list:
        """
        Generate embeddings for multiple faces
        
        Args:
            face_images: List of preprocessed face images
        
        Returns:
            List of embeddings (or None for failed images)
        """
        return [self.generate_embedding(face) for face in face_images]
    
    def get_model_info(self) -> dict:
        """
        Get model information
        
        Returns:
            Dictionary with model metadata
        """
        if self.session is None:
            return {}
        
        return {
            'model_path': self.model_path,
            'input_name': self.input_name,
            'output_name': self.output_name,
            'input_shape': self.session.get_inputs()[0].shape,
            'output_shape': self.session.get_outputs()[0].shape,
            'providers': self.session.get_providers(),
            'embedding_size': config.EMBEDDING_SIZE
        }


def test_onnx_inference():
    """Test ONNX inference engine"""
    print("Testing ONNX inference engine...")
    
    try:
        # Initialize engine
        engine = ONNXInferenceEngine()
        
        # Print model info
        info = engine.get_model_info()
        print("\nModel Info:")
        for key, value in info.items():
            print(f"  - {key}: {value}")
        
        # Create test input (160x160 for Facenet512)
        test_face = np.random.rand(160, 160, 3).astype(np.float32)
        
        # Generate embedding
        print("\nGenerating embedding...")
        embedding = engine.generate_embedding(test_face)
        
        if embedding is not None:
            print(f"✓ Embedding generated successfully")
            print(f"  - Shape: {embedding.shape}")
            print(f"  - Norm: {np.linalg.norm(embedding):.6f}")
            print(f"  - Min: {embedding.min():.6f}")
            print(f"  - Max: {embedding.max():.6f}")
        else:
            print("✗ Failed to generate embedding")
            
    except FileNotFoundError as e:
        print(f"\n✗ {e}")
        print("\nPlease run the model converter first:")
        print("  python utils/model_converter.py")
    except Exception as e:
        print(f"\n✗ Error: {e}")


if __name__ == '__main__':
    test_onnx_inference()
