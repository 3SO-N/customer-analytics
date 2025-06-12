"""
Main entry point — CustomerAnalytics Pipeline
Real-time demographic analysis for retail customers
"""

import sys
import os
import argparse
import logging
from datetime import datetime

# Configure output encoding to support UTF-8 on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# Add the src directory to the Python path
sys.path.insert(0, os.path.dirname(__file__))

from utils import setup_logging, ensure_dirs, get_timestamp
from video_capture import VideoCaptureAgent
from detection import DetectionAgent
from demographics import DemographicsAgent
from heatmap import HeatmapAgent
from report import ReportAgent
from output_display import OutputAgent

logger = logging.getLogger(__name__)

# Project root directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_smoke_test():
    """Smoke test to verify all modules are functioning correctly without a camera"""
    print("=" * 60)
    print("Running smoke test — no camera required")
    print("=" * 60)

    errors = []

    # Test VideoCaptureAgent
    try:
        agent = VideoCaptureAgent(source=99)  # dummy source
        assert not agent.is_opened(), "Dummy camera should be closed"
        success, frame = agent.read_frame()
        assert not success, "Should return False for unavailable camera"
        assert frame is None, "Frame should be None"
        agent.release()
        print("[OK] VideoCaptureAgent — working correctly")
    except Exception as e:
        errors.append(f"VideoCaptureAgent: {e}")
        print(f"[FAIL] VideoCaptureAgent: {e}")

    # Test DetectionAgent
    try:
        import numpy as np
        agent = DetectionAgent()
        # Test with empty frame
        result = agent.detect_persons(None)
        assert result == [], "Should return an empty list for None frame"
        # Test with a small dummy frame
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = agent.detect_persons(dummy_frame)
        assert isinstance(result, list), "Should return a list"
        print("[OK] DetectionAgent — working correctly")
    except Exception as e:
        errors.append(f"DetectionAgent: {e}")
        print(f"[FAIL] DetectionAgent: {e}")

    # Test DemographicsAgent
    try:
        import numpy as np
        agent = DemographicsAgent()
        # Test with empty image
        result = agent.analyze_person(None)
        assert result is None, "Should return None for empty image"
        # Test with a tiny dummy image
        tiny = np.zeros((5, 5, 3), dtype=np.uint8)
        result = agent.analyze_person(tiny)
        assert result is None, "Should return None for image that is too small"
        agent.increment_frame()
        print("[OK] DemographicsAgent — working correctly")
    except Exception as e:
        errors.append(f"DemographicsAgent: {e}")
        print(f"[FAIL] DemographicsAgent: {e}")

    # Test HeatmapAgent
    try:
        import numpy as np
        agent = HeatmapAgent(frame_shape=(480, 640))
        agent.update([(100, 200), (300, 150)])
        heatmap = agent.get_heatmap()
        assert heatmap is not None, "Should return a heatmap image"
        assert heatmap.shape == (480, 640, 3), f"Wrong shape: {heatmap.shape}"
        print("[OK] HeatmapAgent — working correctly")
    except Exception as e:
        errors.append(f"HeatmapAgent: {e}")
        print(f"[FAIL] HeatmapAgent: {e}")

    # Test ReportAgent
    try:
        agent = ReportAgent()
        agent.update(track_id=1, demographics={"age": 30, "gender": "Male", "confidence": 0.9})
        agent.update(track_id=2, demographics={"age": 25, "gender": "Female", "confidence": 0.85})
        report = agent.generate_report()
        assert report["total_visitors"] == 2, f"Wrong visitor count: {report['total_visitors']}"
        assert report["gender_counts"]["Male"] == 1
        assert report["gender_counts"]["Female"] == 1
        print("[OK] ReportAgent — working correctly")
    except Exception as e:
        errors.append(f"ReportAgent: {e}")
        print(f"[FAIL] ReportAgent: {e}")

    # Test OutputAgent
    try:
        import numpy as np
        agent = OutputAgent()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = [(100, 100, 200, 300, 0.8)]
        annotated = agent.annotate_frame(dummy_frame, detections)
        assert annotated is not None, "Should return an annotated frame"
        assert annotated.shape == dummy_frame.shape, "Frame shape changed"
        print("[OK] OutputAgent — working correctly")
    except Exception as e:
        errors.append(f"OutputAgent: {e}")
        print(f"[FAIL] OutputAgent: {e}")

    # Test utils
    try:
        ts = get_timestamp()
        assert len(ts) > 0, "Should return a non-empty timestamp"
        ensure_dirs()
        print("[OK] utils — working correctly")
    except Exception as e:
        errors.append(f"utils: {e}")
        print(f"[FAIL] utils: {e}")

    print("=" * 60)
    if errors:
        print(f"{len(errors)} test(s) failed:")
        for err in errors:
            print(f"  - {err}")
        return False
    else:
        print("All tests passed with no errors!")
        return True


def run_pipeline(source=0):
    """
    Run the full demographic analysis pipeline.
    Parameter source: 0 for live camera or path to a video file
    """
    print("=" * 60)
    print("Starting Customer Analytics System")
    print(f"Source: {'live camera' if source == 0 else source}")
    print("Press Q to stop")
    print("=" * 60)

    # Setup utilities
    ensure_dirs()
    timestamp = get_timestamp()

    # Initialize agents
    capture_agent = VideoCaptureAgent(source=source)
    detection_agent = DetectionAgent()
    demographics_agent = DemographicsAgent()
    heatmap_agent = HeatmapAgent()
    report_agent = ReportAgent()
    output_agent = OutputAgent()

    # Check camera availability
    if not capture_agent.is_opened():
        print(f"Warning: Cannot open video source '{source}'")
        print("Please check that the camera is connected or that the file path is correct")
        return False

    # Initialize video writer
    video_output_path = os.path.join(
        BASE_DIR, "outputs", "videos", f"session_{timestamp}.mp4"
    )
    fps = capture_agent.get_fps()
    res = capture_agent.get_resolution()
    output_agent.init_video_writer(video_output_path, fps=fps, frame_size=res)

    # Dictionary to store demographic data for each person
    demographics_cache = {}
    frame_num = 0

    print("Analysis started...")

    try:
        while True:
            # Read frame
            success, frame = capture_agent.read_frame()
            if not success or frame is None:
                print("Video source ended or camera connection lost")
                break

            frame_num += 1
            demographics_agent.increment_frame()

            # Detect persons
            detections = detection_agent.detect_persons(frame)

            # Collect person centers for heatmap
            positions = []
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = det[0], det[1], det[2], det[3]
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                positions.append((cx, cy))

                # Demographic analysis every 10 frames
                if demographics_agent.should_analyze():
                    dem = demographics_agent.analyze_from_detection(frame, det)
                    if dem:
                        demographics_cache[i] = dem

                # Update report
                dem_data = demographics_cache.get(i)
                report_agent.update(track_id=i, demographics=dem_data)

            # Update heatmap
            if positions:
                heatmap_agent.update(positions)

            # Annotate frame
            annotated = output_agent.annotate_frame(frame, detections, demographics_cache)

            # Write frame to video file
            output_agent.write_frame(annotated)

            # Display frame (Q to stop)
            should_continue = output_agent.display(annotated)
            if not should_continue:
                break

    except KeyboardInterrupt:
        print("\nStopped by user (Ctrl+C)")

    finally:
        # Save final results
        print("\nSaving results...")

        # Save heatmap
        heatmap_path = os.path.join(
            BASE_DIR, "outputs", "heatmaps", f"heatmap_{timestamp}.png"
        )
        heatmap_agent.save_heatmap(heatmap_path)
        print(f"Heatmap saved: {heatmap_path}")

        # Save report
        report_path = os.path.join(
            BASE_DIR, "outputs", "reports", f"report_{timestamp}"
        )
        report_agent.save_report(report_path)
        print(f"Report saved: {report_path}.csv")

        # Print summary
        summary = report_agent.generate_report()
        print("\n--- Session Summary ---")
        print(f"Total visitors: {summary['total_visitors']}")
        print(f"Gender distribution: {summary['gender_counts']}")
        print(f"Average dwell time: {summary['avg_dwell_time_seconds']} seconds")
        print(f"Session duration: {summary['session_duration_seconds']} seconds")

        # Release resources
        capture_agent.release()
        output_agent.close()
        print("All resources released — goodbye!")

    return True


def main():
    """Main entry point — parse arguments and run the appropriate mode"""
    parser = argparse.ArgumentParser(
        description="Customer demographic analysis system"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Video source: camera number (0) or path to a video file",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the smoke test without a camera",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level",
    )

    args = parser.parse_args()

    # Set up logging
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    setup_logging(log_level=log_level)

    if args.test:
        # Smoke test mode
        success = run_smoke_test()
        sys.exit(0 if success else 1)
    else:
        # Normal run mode
        if args.source is None:
            source = 0  # default camera
        else:
            # Convert to integer if it is a number
            try:
                source = int(args.source)
            except ValueError:
                source = args.source

        success = run_pipeline(source=source)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
