"""
Demographics analysis module — DemographicsAgent
Uses DeepFace to analyze age and gender from face images
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

# Analyze every 10 frames only to reduce computational load
ANALYZE_EVERY_N_FRAMES = 10


class DemographicsAgent:
    """Agent for analyzing demographic attributes (age and gender) from face images"""

    def __init__(self):
        """Initialize the agent and frame counter"""
        self.frame_counter = 0
        self._deepface_available = self._check_deepface()

    def _check_deepface(self):
        """Check if the DeepFace library is available"""
        try:
            import deepface  # noqa: F401
            logger.info("DeepFace library is available and ready to use")
            return True
        except ImportError:
            logger.warning("DeepFace library is not installed — demographic analysis will be disabled")
            return False

    def should_analyze(self):
        """Determine whether this frame should be analyzed"""
        return self.frame_counter % ANALYZE_EVERY_N_FRAMES == 0

    def increment_frame(self):
        """Increment the frame counter"""
        self.frame_counter += 1

    def analyze_person(self, face_crop):
        """
        Analyze age and gender from a face image.
        Parameter face_crop: numpy array representing the cropped face image
        Returns: dict {'age': int, 'gender': str, 'confidence': float}
                 or None if analysis failed
        """
        if not self._deepface_available:
            return None

        if face_crop is None or face_crop.size == 0:
            logger.debug("Face image is empty — analysis skipped")
            return None

        # Check that the image is large enough for analysis
        h, w = face_crop.shape[:2]
        if h < 20 or w < 20:
            logger.debug(f"Face image is too small ({w}x{h}) — analysis skipped")
            return None

        try:
            from deepface import DeepFace

            # Analyze age and gender with detection enforcement disabled
            result = DeepFace.analyze(
                face_crop,
                actions=["age", "gender"],
                enforce_detection=False,
                silent=True,
            )

            # DeepFace may return a list or a single dict
            if isinstance(result, list):
                result = result[0]

            # Extract age
            age = int(result.get("age", 0))

            # Extract gender with confidence
            gender_data = result.get("gender", {})
            if isinstance(gender_data, dict):
                # Find the gender with the highest confidence
                gender = max(gender_data, key=gender_data.get)
                confidence = round(gender_data[gender] / 100.0, 3)
            else:
                gender = str(gender_data)
                confidence = result.get("gender_confidence", 0.0)

            # Normalize gender classification to a unified format
            gender = "Male" if "man" in gender.lower() else "Female"

            logger.debug(f"Analysis complete: age={age}, gender={gender}, confidence={confidence}")
            return {"age": age, "gender": gender, "confidence": confidence}

        except Exception as e:
            logger.debug(f"DeepFace could not analyze the face: {e}")
            return None

    def analyze_from_detection(self, frame, bbox):
        """
        Crop the person region from the frame and analyze the face.
        Parameter frame: full frame
        Parameter bbox: person bounding box (x1, y1, x2, y2, conf)
        """
        if frame is None:
            return None

        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

        # Crop the upper portion (face) from the person bounding box
        height = y2 - y1
        face_y2 = y1 + int(height * 0.4)  # Top ~40% is approximately the face region
        face_crop = frame[max(0, y1):face_y2, max(0, x1):x2]

        return self.analyze_person(face_crop)
