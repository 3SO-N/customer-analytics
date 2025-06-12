"""
Person detection module — DetectionAgent
Uses YOLOv8/YOLO11 to detect persons in frames
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

# Class ID for persons in the YOLO model (0 = person)
PERSON_CLASS_ID = 0

# Minimum confidence threshold to accept a detection
MIN_CONFIDENCE = 0.4


class DetectionAgent:
    """Agent for detecting persons using a YOLO model"""

    def __init__(self, model_path="yolo11n.pt"):
        """
        Initialize the YOLO model for person detection.
        Parameter model_path: path to the model file or name for auto-download
        """
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the YOLO model with error handling"""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            logger.info(f"YOLO model loaded successfully: {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self.model = None

    def detect_persons(self, frame):
        """
        Detect persons in the given frame.
        Returns: list of [(x1, y1, x2, y2, confidence)]
        """
        if self.model is None:
            logger.warning("Model is not loaded — cannot perform detection")
            return []

        if frame is None or frame.size == 0:
            logger.warning("Frame is empty or invalid")
            return []

        try:
            # Run YOLO model on the frame
            results = self.model(frame, verbose=False, device='cpu')
            detections = []

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue

                for box in boxes:
                    # Extract class ID and confidence
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])

                    # Filter: persons only with sufficient confidence
                    if class_id == PERSON_CLASS_ID and confidence >= MIN_CONFIDENCE:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        detections.append((
                            int(x1), int(y1), int(x2), int(y2), round(confidence, 3)
                        ))

            logger.debug(f"Detected {len(detections)} person(s) in frame")
            return detections

        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return []

    def is_ready(self):
        """Check whether the model is ready to use"""
        return self.model is not None
