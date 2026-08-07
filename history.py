"""
Stress History & CSV Persistence Module
Logs, reads, and aggregates physiological stress predictions to CSV storage.
"""

import os
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional, List

DEFAULT_CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "stress_history.csv"
)

CSV_COLUMNS = [
    "Timestamp",
    "Emotion",
    "Emotion Confidence",
    "Pitch (Hz)",
    "RMS Energy",
    "Voice Score",
    "Stress Score",
    "Stress Level"
]


class HistoryManager:
    """Manages CSV database operations for physiological stress logs."""

    def __init__(self, csv_filepath: str = DEFAULT_CSV_PATH):
        self.csv_filepath = csv_filepath
        self._ensure_csv_exists()

    def _ensure_csv_exists(self):
        """Ensures data directory and CSV header schema exist."""
        os.makedirs(os.path.dirname(self.csv_filepath), exist_ok=True)
        if not os.path.exists(self.csv_filepath):
            df = pd.DataFrame(columns=CSV_COLUMNS)
            df.to_csv(self.csv_filepath, index=False)

    def log_entry(
        self,
        emotion: str,
        confidence: float,
        pitch: float,
        rms: float,
        voice_score: float,
        stress_score: float,
        stress_level: str,
        timestamp: Optional[str] = None
    ) -> bool:
        """Appends a new prediction record to the CSV file."""
        try:
            if timestamp is None:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            new_record = {
                "Timestamp": timestamp,
                "Emotion": emotion.capitalize(),
                "Emotion Confidence": round(confidence, 1),
                "Pitch (Hz)": round(pitch, 1),
                "RMS Energy": round(rms, 4),
                "Voice Score": round(voice_score, 1),
                "Stress Score": round(stress_score, 1),
                "Stress Level": stress_level
            }

            df = self.load_history()
            df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=False)
            df.to_csv(self.csv_filepath, index=False)
            return True
        except Exception as e:
            print(f"[HistoryManager] Error logging entry: {e}")
            return False

    def load_history(self) -> pd.DataFrame:
        """Reads stress history from CSV as a Pandas DataFrame."""
        try:
            if not os.path.exists(self.csv_filepath):
                self._ensure_csv_exists()
            df = pd.read_csv(self.csv_filepath)
            # Ensure correct column schema
            for col in CSV_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            return df[CSV_COLUMNS]
        except Exception as e:
            print(f"[HistoryManager] Error loading history: {e}")
            return pd.DataFrame(columns=CSV_COLUMNS)

    def clear_history(self) -> bool:
        """Clears all records in CSV history."""
        try:
            df = pd.DataFrame(columns=CSV_COLUMNS)
            df.to_csv(self.csv_filepath, index=False)
            return True
        except Exception as e:
            print(f"[HistoryManager] Error clearing history: {e}")
            return False
