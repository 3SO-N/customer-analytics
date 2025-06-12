"""
Video capture module — VideoCaptureAgent
Supports live camera or video files
"""

import logging
import cv2

logger = logging.getLogger(__name__)


class VideoCaptureAgent:
    """Agent for capturing frames from a camera or video file"""

    def __init__(self, source=0):
        """
        Initialize the video source.
        Parameter source: 0 for live camera, or path to a video file
        """
        self.source = source
        self.cap = None
        self._initialize()

    def _initialize(self):
        """Attempt to open the video source with graceful error handling"""
        try:
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                logger.warning(
                    f"Could not open video source: {self.source} — program will run without a camera"
                )
                self.cap = None
            else:
                logger.info(f"Video source opened successfully: {self.source}")
        except Exception as e:
            logger.warning(f"Error during camera initialization: {e}")
            self.cap = None

    def read_frame(self):
        """
        Read a single frame from the video source.
        Returns: (True, frame) on success, or (False, None) on failure
        """
        if self.cap is None:
            return False, None
        success, frame = self.cap.read()
        if not success:
            logger.debug("Frame could not be read — video ended or camera unavailable")
            return False, None
        return True, frame

    def get_fps(self):
        """Get the frames per second rate"""
        if self.cap is None:
            return 30  # default value
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps > 0 else 30

    def get_resolution(self):
        """Get the video resolution (width x height)"""
        if self.cap is None:
            return (640, 480)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)

    def release(self):
        """Release camera resources and close the connection"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Camera resources released")

    def is_opened(self):
        """Check whether the video source is open"""
        return self.cap is not None and self.cap.isOpened()
