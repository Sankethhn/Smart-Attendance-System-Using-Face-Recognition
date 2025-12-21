# AttenFace Production Configuration
# Step 3: Production Hardening Settings

import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'ml_models')
UTILS_DIR = os.path.join(BASE_DIR, 'utils')

# Ensure directories exist
os.makedirs(MODELS_DIR, exist_ok=True)

# ============================================================================
# FACE DETECTION CONFIGURATION
# ============================================================================

FACE_DETECTOR = 'yunet'  # Options: 'yunet', 'ssd', 'haar'
FACE_SIZE = 160  # Input size for Facenet512 (160x160)
FACE_MARGIN = 0.25  # 25% padding around detected face (increased for distant faces)
MIN_FACE_SIZE = 20  # Minimum face size - VERY SMALL for distant students
DETECTION_CONFIDENCE = 0.4  # LOW threshold - catch all possible faces

# YuNet Model Configuration
YUNET_MODEL_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
YUNET_MODEL_PATH = os.path.join(MODELS_DIR, 'face_detection_yunet_2023mar.onnx')
YUNET_INPUT_SIZE = (320, 320)  # YuNet input size
YUNET_SCORE_THRESHOLD = 0.4  # LOW - detect all possible faces
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 5000

# ============================================================================
# LIVENESS DETECTION (PAD) CONFIGURATION
# ============================================================================

LIVENESS_ENABLED = False  # Temporarily disabled due to DeepFace API compatibility
LIVENESS_THRESHOLD = 0.5  # Threshold for liveness score (0.0-1.0)
LIVENESS_INPUT_SIZE = 80  # MiniFASNet expects 80x80 input
LIVENESS_STRICT_MODE = False  # If True, reject on any doubt

# ============================================================================
# ONNX RUNTIME CONFIGURATION
# ============================================================================

# Model Paths
ONNX_MODEL_PATH = os.path.join(MODELS_DIR, 'facenet512_fp32.onnx')
ONNX_MODEL_FP32_PATH = ONNX_MODEL_PATH  # Alias for compatibility

# ONNX Runtime Session Options
ONNX_THREADS_INTRA = 4  # Parallel operations within a layer
ONNX_THREADS_INTER = 2  # Parallel layers
ONNX_GRAPH_OPTIMIZATION = 'all'  # Options: 'disable', 'basic', 'extended', 'all'
ONNX_EXECUTION_MODE = 'sequential'  # Options: 'sequential', 'parallel'

# Execution Provider
ONNX_PROVIDERS = ['CPUExecutionProvider']  # Can add 'CUDAExecutionProvider' for GPU

# ============================================================================
# EMBEDDING CONFIGURATION
# ============================================================================

EMBEDDING_SIZE = 512  # Facenet512 output dimension
EMBEDDING_NORMALIZE = True  # L2 normalize embeddings
COSINE_THRESHOLD = 0.50  # Max threshold for any match consideration

# ============================================================================
# PREPROCESSING CONFIGURATION
# ============================================================================

# Image Normalization
NORMALIZE_MEAN = [0.0, 0.0, 0.0]  # RGB mean for normalization
NORMALIZE_STD = [1.0, 1.0, 1.0]  # RGB std for normalization
PIXEL_SCALE = 255.0  # Scale factor for pixel values

# Face Alignment
ALIGNMENT_ENABLED = True  # Enable face alignment
ALIGNMENT_TARGET_SIZE = (160, 160)  # Target size after alignment (Facenet512 expects 160x160)

# Reference points for alignment (5-point landmarks)
# Left eye, right eye, nose, left mouth corner, right mouth corner
ALIGNMENT_REFERENCE_POINTS = [
    [38.2946, 51.6963],  # Left eye
    [73.5318, 51.5014],  # Right eye
    [56.0252, 71.7366],  # Nose
    [41.5493, 92.3655],  # Left mouth
    [70.7299, 92.2041]   # Right mouth
]

# ============================================================================
# MODEL DOWNLOAD CONFIGURATION
# ============================================================================

AUTO_DOWNLOAD_MODELS = True  # Download models on first run
MODEL_CACHE_DIR = MODELS_DIR

# DeepFace Model Paths (for extraction)
DEEPFACE_HOME = os.path.join(os.path.expanduser('~'), '.deepface')
DEEPFACE_WEIGHTS_DIR = os.path.join(DEEPFACE_HOME, 'weights')

# ============================================================================
# PERFORMANCE CONFIGURATION
# ============================================================================

# Batch Processing
BATCH_SIZE = 1  # Process one frame at a time for real-time
MAX_ENROLLMENT_FRAMES = 5  # Maximum frames to process during enrollment
MIN_ENROLLMENT_FRAMES = 3  # Minimum valid frames required

# Timeouts
INFERENCE_TIMEOUT = 5.0  # Maximum time for single inference (seconds)
FRAME_PROCESSING_TIMEOUT = 10.0  # Maximum time for frame processing

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOG_LEVEL = 'INFO'  # Options: 'DEBUG', 'INFO', 'WARNING', 'ERROR'
LOG_INFERENCE_TIME = True  # Log inference timing
LOG_LIVENESS_SCORES = True  # Log liveness detection scores

# ============================================================================
# QUANTIZATION CONFIGURATION
# ============================================================================

QUANTIZATION_TYPE = 'dynamic'  # Options: 'dynamic', 'static'
QUANTIZATION_FORMAT = 'QDQ'  # Quantize-DeQuantize format
QUANTIZATION_WEIGHT_TYPE = 'QInt8'  # Weight quantization type

# ============================================================================
# SECURITY CONFIGURATION
# ============================================================================

# PAD Security Levels
PAD_SECURITY_LEVEL = 'medium'  # Options: 'low', 'medium', 'high'

PAD_THRESHOLDS = {
    'low': 0.3,     # More permissive, fewer false rejections
    'medium': 0.5,  # Balanced
    'high': 0.7     # Strict, more false rejections but better security
}

# Get threshold based on security level
LIVENESS_THRESHOLD = PAD_THRESHOLDS.get(PAD_SECURITY_LEVEL, 0.5)

# ============================================================================
# DEVELOPMENT/DEBUG CONFIGURATION
# ============================================================================

DEBUG_MODE = False  # Enable debug logging and visualizations
SAVE_DEBUG_IMAGES = False  # Save intermediate processing images
DEBUG_OUTPUT_DIR = os.path.join(BASE_DIR, 'debug_output')

if SAVE_DEBUG_IMAGES:
    os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)

# ============================================================================
# FEATURE FLAGS
# ============================================================================

USE_ONNX_INFERENCE = True  # Use ONNX Runtime (False = fallback to DeepFace)
USE_OPTIMIZED_PREPROCESSING = True  # Use optimized preprocessing pipeline
ENABLE_PERFORMANCE_METRICS = True  # Collect and log performance metrics

# ============================================================================
# MULTI-FACE RECOGNITION CONFIGURATION
# ============================================================================

MULTI_FACE_ENABLED = True  # Enable multi-face detection
MAX_FACES_PER_FRAME = 35   # Safety limit for faces per frame
MIN_FACE_SIZE_PIXELS = 40  # Minimum face size in pixels

# Face Quality Thresholds - VERY RELAXED for classroom corner camera
# Students are far away, faces may be small, angled, and slightly blurry
QUALITY_BLUR_THRESHOLD = 15.0     # VERY LOW - allow distant/slightly blurry faces
QUALITY_MIN_BRIGHTNESS = 10       # VERY LOW - allow darker conditions
QUALITY_MAX_BRIGHTNESS = 250      # HIGH - allow bright lighting
QUALITY_FRONTAL_ANGLE_MAX = 60    # HIGH - allow side-angled faces (seated students)

# ============================================================================
# CONFIDENCE ZONES - OPTIMIZED FOR CLASSROOM ACCURACY
# ============================================================================
# Strategy: Permissive detection + Strict matching = Accuracy
# - Detect all faces (even small/distant)
# - Only auto-mark VERY confident matches (distance < 0.30)
# - Send uncertain matches (0.30-0.50) to teacher for review
# - This prevents false positives while catching distant faces

CONFIDENCE_HIGH_THRESHOLD = 0.30    # distance < 0.30 → AUTO-MARK (very confident, ~97%+)
CONFIDENCE_MEDIUM_THRESHOLD = 0.50  # 0.30 <= distance < 0.50 → TEACHER REVIEW (uncertain)
# distance >= 0.50 → REJECT (no match)

# ============================================================================
# PERFORMANCE SETTINGS
# ============================================================================

AUTO_SCAN_INTERVAL_SECONDS = 6  # Time between auto-scans (user approved: 6s)
CAMERA_RESOLUTION = (640, 480)  # Default camera resolution

