"""
Heatmap module — HeatmapAgent
Tracks person positions and generates heatmaps with Gaussian effect
"""

import os
import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)


class HeatmapAgent:
    """Agent for building a heatmap from detected person positions"""

    def __init__(self, frame_shape=(480, 640)):
        """
        Initialize the position accumulator and heatmap.
        Parameter frame_shape: frame shape (height, width)
        """
        self.frame_shape = frame_shape
        self.accumulator = np.zeros(
            (frame_shape[0], frame_shape[1]), dtype=np.float32
        )
        self.total_updates = 0
        logger.info(f"HeatmapAgent initialized with size {frame_shape[1]}x{frame_shape[0]}")

    def _resize_accumulator(self, new_shape):
        """Resize the accumulator if the frame size has changed"""
        if (new_shape[0], new_shape[1]) != (
            self.accumulator.shape[0],
            self.accumulator.shape[1],
        ):
            self.accumulator = cv2.resize(
                self.accumulator,
                (new_shape[1], new_shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            self.frame_shape = new_shape

    def update(self, positions):
        """
        Add person positions to the accumulator.
        Parameter positions: list of (cx, cy) or (cx, cy, track_id)
        """
        if not positions:
            return

        for pos in positions:
            cx, cy = int(pos[0]), int(pos[1])
            # Check bounds
            if 0 <= cy < self.accumulator.shape[0] and 0 <= cx < self.accumulator.shape[1]:
                self.accumulator[cy, cx] += 1.0

        self.total_updates += len(positions)
        logger.debug(f"Heatmap updated with {len(positions)} position(s)")

    def get_heatmap(self, frame_shape=None):
        """
        Generate a colored heatmap image.
        Returns: numpy array representing the heatmap image (BGR)
        """
        if frame_shape is not None:
            self._resize_accumulator(frame_shape)

        # Apply Gaussian blur to smooth the heatmap
        blurred = cv2.GaussianBlur(self.accumulator, (51, 51), 0)

        # Normalize to 0-255 range
        if blurred.max() > 0:
            normalized = (blurred / blurred.max() * 255).astype(np.uint8)
        else:
            normalized = blurred.astype(np.uint8)

        # Apply JET colormap
        heatmap_colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

        return heatmap_colored

    def get_overlay(self, frame, alpha=0.4):
        """
        Blend the heatmap over the original frame.
        Parameter alpha: heatmap transparency (0.0 - 1.0)
        Returns: frame blended with the heatmap
        """
        heatmap = self.get_heatmap(frame.shape[:2])

        # Ensure size matches
        if heatmap.shape[:2] != frame.shape[:2]:
            heatmap = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))

        # Blend with transparency
        overlay = cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
        return overlay

    def save_heatmap(self, output_path):
        """
        Save the heatmap as a PNG image.
        Parameter output_path: output file path
        """
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            heatmap = self.get_heatmap()
            success = cv2.imwrite(output_path, heatmap)
            if success:
                logger.info(f"Heatmap saved: {output_path}")
            else:
                logger.error(f"Failed to save heatmap: {output_path}")
            return success
        except Exception as e:
            logger.error(f"Error while saving heatmap: {e}")
            return False

    def reset(self):
        """Reset the accumulator"""
        self.accumulator = np.zeros_like(self.accumulator)
        self.total_updates = 0
        logger.info("Heatmap has been reset")
