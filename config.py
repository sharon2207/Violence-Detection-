"""
Configuration file for Violence Detection System
Tuned for ELEVATOR / LIFT violence detection specifically.
"""

# ===== DEPLOYMENT CONTEXT =====
ELEVATOR_MODE = True  # Optimized for confined fixed-camera lift environments

# ===== CAMERA SETTINGS =====
CAMERA_ID = 0  # 0 for default webcam, or use video file path
FRAME_WIDTH = 480  # Smaller = MUCH faster (was 640)
FRAME_HEIGHT = 360
FPS = 30
YOLO_SKIP_FRAMES = 2  # Process every 3rd frame for people (faster)
UI_UPDATE_FREQUENCY = 5 # Update stats on dashboard every 5 frames

# ===== YOLO SETTINGS =====
YOLO_MODEL_SIZE = 'yolov8n.pt'  # Nano model for speed (n=nano, s=small, m=medium)
YOLO_CONFIDENCE = 0.6  # Higher = faster (skip low confidence detections)

# ===== MOTION DETECTION SETTINGS (OPTIMIZED FOR SPEED) =====
# Basic motion detection
GAUSSIAN_BLUR_SIZE = (11, 11)  # Smaller = faster (was 15x15)
MOTION_THRESHOLD = 30  # Higher = faster (less sensitive = less processing)
MIN_CONTOUR_AREA = 2000  # Smaller for faster (was 3000)
DILATION_ITERATIONS = 1  # Minimal processing

# ===== VIOLENCE DETECTION THRESHOLDS =====
# Elevator-specific: heuristic is tuned not to fire on casual proximity,
# so we can use a lower threshold without excessive false positives.
MOTION_ALERT_THRESHOLD  = 10    # Consecutive frames with motion (shorter for tight space)
STILL_RESET_THRESHOLD   = 15    # Frames of stillness to reset

# Level 2: Motion intensity
HIGH_INTENSITY_THRESHOLD  = 20000  # Lower threshold for confined space
INTENSITY_ALERT_FRAMES    = 8      # Fewer frames needed in elevator

# Level 3: Core violence threshold
# ELEVATOR NOTE: Lower than outdoor (0.70) because proximity penalty is removed.
# The score will now genuinely reflect aggression, not mere closeness.
RAPID_MOVEMENT_THRESHOLD   = 30    # Pixel displacement (smaller space)
ERRATIC_MOVEMENT_COUNT     = 6
VIOLENCE_SCORE_THRESHOLD   = 0.55  # Alert threshold — tuned for elevator (was 0.7)

# ===== ALERT SETTINGS =====
ALERT_COOLDOWN = 30  # Frames between repeated alerts
SAVE_ALERT_CLIPS = True
ALERT_CLIP_DURATION = 5  # Seconds before and after alert

# ===== DISPLAY SETTINGS =====
SHOW_MOTION_MASK = True
SHOW_DEBUG_INFO = True
ENABLE_RECORDING = False

# ===== FILE PATHS =====
OUTPUT_DIR = "output"
ALERTS_DIR = "output/alerts"
LOGS_DIR = "output/logs"

# ===== DETECTION MODES =====
# Choose detection level: 'basic', 'intermediate', 'advanced'
DETECTION_MODE = 'basic'

# ===== DATABASE SETTINGS =====
DB_PATH = "output/violence_detection.db"
