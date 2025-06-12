"""
Display and saving module — OutputAgent
Draws annotations on frames, displays them, and saves video output
"""

import os
import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Annotation colors (BGR)
COLOR_BOX = (0, 255, 0)        # Green for bounding box
COLOR_MALE = (255, 100, 0)     # Blue for males
COLOR_FEMALE = (0, 100, 255)   # Red for females
COLOR_UNKNOWN = (200, 200, 200)  # Gray for unknown
COLOR_TEXT = (255, 255, 255)   # White for text

# Display window name
WINDOW_NAME = "Customer Analytics"


class OutputAgent:
    """Agent for display, annotation, and video saving"""

    def __init__(self):
        """Initialize the output agent"""
        self.video_writer = None
        self.frame_count = 0
        logger.info("OutputAgent initialized")

    def annotate_frame(self, frame, detections, demographics_map=None):
        """
        Draw detection boxes and demographic labels on the frame.
        Parameter frame: video frame
        Parameter detections: list of [(x1,y1,x2,y2,conf)] or [(x1,y1,x2,y2,conf,track_id)]
        Parameter demographics_map: dict {track_id: {'age':int, 'gender':str}}
        Returns: frame with annotations
        """
        if frame is None:
            return frame

        annotated = frame.copy()
        demographics_map = demographics_map or {}

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            conf = det[4] if len(det) > 4 else 0.0
            track_id = det[5] if len(det) > 5 else i

            # Retrieve demographic data for this person
            dem = demographics_map.get(track_id, {})
            gender = dem.get("gender", "Unknown") if dem else "Unknown"
            age = dem.get("age", "?") if dem else "?"

            # Choose color based on gender
            if gender == "Male":
                color = COLOR_MALE
            elif gender == "Female":
                color = COLOR_FEMALE
            else:
                color = COLOR_UNKNOWN

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Build label text
            label = f"ID:{track_id} | {gender} | Age:{age}"
            conf_label = f"Conf:{conf:.2f}"

            # Draw text background
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - lh - 10), (x1 + lw, y1), color, -1)

            # Draw text
            cv2.putText(
                annotated, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA
            )
            cv2.putText(
                annotated, conf_label, (x1, y2 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
            )

        # Person counter in the corner
        count_text = f"Persons: {len(detections)}"
        cv2.putText(
            annotated, count_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA
        )

        # Frame counter
        self.frame_count += 1
        cv2.putText(
            annotated, f"Frame: {self.frame_count}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA
        )

        return annotated

    def display(self, frame):
        """
        Display the frame in an OpenCV window.
        Returns: False if the user pressed Q, True to continue
        """
        if frame is None:
            return True
        try:
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q"):
                logger.info("Q pressed — stopping playback")
                return False
        except Exception as e:
            logger.error(f"Error while displaying frame: {e}")
        return True

    def init_video_writer(self, output_path, fps=30, frame_size=(640, 480)):
        """
        Initialize the video file writer.
        Parameter output_path: path to the video file
        Parameter fps: frames per second
        Parameter frame_size: (width, height)
        """
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
            if self.video_writer.isOpened():
                logger.info(f"Video writer initialized: {output_path}")
            else:
                logger.error(f"Failed to initialize video writer: {output_path}")
                self.video_writer = None
        except Exception as e:
            logger.error(f"Error while initializing video writer: {e}")

    def write_frame(self, frame):
        """Write a frame to the video file"""
        if self.video_writer is not None and frame is not None:
            self.video_writer.write(frame)

    def save_video(self, frames, output_path, fps=30):
        """
        Save a list of frames as a video file.
        Parameter frames: list of numpy arrays
        Parameter output_path: output file path
        Parameter fps: frames per second
        """
        if not frames:
            logger.warning("No frames to save")
            return False

        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

            for frame in frames:
                writer.write(frame)

            writer.release()
            logger.info(f"Video saved: {output_path} ({len(frames)} frame(s))")
            return True

        except Exception as e:
            logger.error(f"Error while saving video: {e}")
            return False

    def close(self):
        """Close the display window and release the video writer"""
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            logger.info("Video writer released")
