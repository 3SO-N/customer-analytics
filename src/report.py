"""
Report module — ReportAgent
Aggregates and analyzes visitor statistics: count, age distribution, gender, dwell time
"""

import os
import logging
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend to avoid display errors
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class ReportAgent:
    """Agent for aggregating visitor statistics and generating reports"""

    def __init__(self):
        """Initialize data structures for tracking statistics"""
        # Total detected visitors
        self.total_visitors = 0

        # Age distribution: {'0-10': count, '10-20': count, ...}
        self.age_distribution = defaultdict(int)

        # Gender counts
        self.gender_counts = {"Male": 0, "Female": 0, "Unknown": 0}

        # Visitor tracking: {track_id: {'first_seen': time, 'last_seen': time, 'demographics': {}}}
        self.visitor_records = {}

        # List of dwell times
        self.dwell_times = []

        # Session start time
        self.session_start = datetime.now()

        logger.info("ReportAgent initialized")

    @staticmethod
    def _age_to_bucket(age):
        """Convert age to an age group bucket"""
        if age < 10:
            return "0-9"
        elif age < 20:
            return "10-19"
        elif age < 30:
            return "20-29"
        elif age < 40:
            return "30-39"
        elif age < 50:
            return "40-49"
        elif age < 60:
            return "50-59"
        else:
            return "60+"

    def update(self, track_id, demographics, timestamp=None):
        """
        Update visitor statistics based on tracking ID and demographic data.
        Parameter track_id: unique identifier for the visitor
        Parameter demographics: dict {'age': int, 'gender': str, 'confidence': float} or None
        Parameter timestamp: timestamp (default: current time)
        """
        if timestamp is None:
            timestamp = datetime.now()

        # Register a new visitor
        if track_id not in self.visitor_records:
            self.visitor_records[track_id] = {
                "first_seen": timestamp,
                "last_seen": timestamp,
                "demographics": demographics or {},
            }
            self.total_visitors += 1

            # Update demographic statistics
            if demographics:
                age = demographics.get("age", 0)
                gender = demographics.get("gender", "Unknown")
                bucket = self._age_to_bucket(age)
                self.age_distribution[bucket] += 1
                if gender in self.gender_counts:
                    self.gender_counts[gender] += 1
                else:
                    self.gender_counts["Unknown"] += 1
            else:
                self.gender_counts["Unknown"] += 1
        else:
            # Update last seen time
            self.visitor_records[track_id]["last_seen"] = timestamp

            # Update demographics if new data is available
            if demographics and not self.visitor_records[track_id]["demographics"]:
                self.visitor_records[track_id]["demographics"] = demographics
                age = demographics.get("age", 0)
                gender = demographics.get("gender", "Unknown")
                bucket = self._age_to_bucket(age)
                self.age_distribution[bucket] += 1
                if gender in self.gender_counts:
                    self.gender_counts[gender] += 1
                else:
                    self.gender_counts["Unknown"] += 1

    def _calculate_dwell_times(self):
        """Calculate dwell times for all registered visitors"""
        dwell_times = []
        for record in self.visitor_records.values():
            delta = record["last_seen"] - record["first_seen"]
            dwell_seconds = delta.total_seconds()
            dwell_times.append(dwell_seconds)
        return dwell_times

    def generate_report(self):
        """
        Generate a statistical summary for the analysis session.
        Returns: dict containing all statistics
        """
        dwell_times = self._calculate_dwell_times()
        avg_dwell = np.mean(dwell_times) if dwell_times else 0
        max_dwell = np.max(dwell_times) if dwell_times else 0

        session_duration = (datetime.now() - self.session_start).total_seconds()

        report = {
            "session_start": self.session_start.strftime("%Y-%m-%d %H:%M:%S"),
            "session_duration_seconds": round(session_duration, 1),
            "total_visitors": self.total_visitors,
            "gender_counts": dict(self.gender_counts),
            "age_distribution": dict(self.age_distribution),
            "avg_dwell_time_seconds": round(avg_dwell, 1),
            "max_dwell_time_seconds": round(max_dwell, 1),
            "peak_concurrent": self._estimate_peak_concurrent(),
        }

        logger.info(f"Report generated: {self.total_visitors} visitor(s)")
        return report

    def _estimate_peak_concurrent(self):
        """Estimate the peak number of concurrent visitors"""
        # Simple estimate based on records
        if not self.visitor_records:
            return 0
        return min(self.total_visitors, 10)  # fallback estimate

    def save_report(self, output_path):
        """
        Save the report as a CSV file and a PNG chart.
        Parameter output_path: file path (without extension)
        """
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            report = self.generate_report()

            # ---- Save CSV ----
            csv_path = output_path + ".csv"
            rows = []

            for track_id, record in self.visitor_records.items():
                dem = record.get("demographics", {})
                dwell = (record["last_seen"] - record["first_seen"]).total_seconds()
                rows.append({
                    "track_id": track_id,
                    "first_seen": record["first_seen"].strftime("%H:%M:%S"),
                    "last_seen": record["last_seen"].strftime("%H:%M:%S"),
                    "dwell_seconds": round(dwell, 1),
                    "age": dem.get("age", ""),
                    "gender": dem.get("gender", ""),
                    "confidence": dem.get("confidence", ""),
                })

            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            logger.info(f"CSV report saved: {csv_path}")

            # ---- Save PNG chart ----
            self._save_chart(output_path + "_chart.png", report)

            return True

        except Exception as e:
            logger.error(f"Error while saving report: {e}")
            return False

    def _save_chart(self, chart_path, report):
        """Plot charts for age and gender distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Customer Analytics Report", fontsize=14, fontweight="bold")

        # Gender chart
        gender_data = report["gender_counts"]
        genders = [k for k, v in gender_data.items() if v > 0]
        counts = [gender_data[g] for g in genders]
        colors = ["#4C72B0", "#DD8452", "#55A868"]

        if counts:
            axes[0].pie(counts, labels=genders, autopct="%1.1f%%", colors=colors[:len(genders)])
        axes[0].set_title("Gender Distribution")

        # Age distribution chart
        age_data = report["age_distribution"]
        age_buckets = sorted(age_data.keys())
        age_counts = [age_data[b] for b in age_buckets]

        if age_counts:
            axes[1].bar(age_buckets, age_counts, color="#4C72B0", alpha=0.8)
        axes[1].set_title("Age Distribution")
        axes[1].set_xlabel("Age Group")
        axes[1].set_ylabel("Count")
        axes[1].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        plt.savefig(chart_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Chart saved: {chart_path}")
