"""
Multimodal Stress Score Fusion Module
Combines Facial Emotion Score (50%) + Voice Acoustic Score (50%) into a unified 0-100 score.
"""

from typing import Dict, Any, Tuple

# Color Palette Definitions
COLOR_LOW_STRESS = "#10B981"      # Emerald Green
COLOR_MODERATE_STRESS = "#F59E0B" # Amber Yellow
COLOR_HIGH_STRESS = "#EF4444"     # Rose Red


class StressCalculator:
    """Computes multimodal physiological stress score and classifies stress state."""

    @staticmethod
    def compute_stress_score(face_score: float, voice_score: float) -> Dict[str, Any]:
        """
        Combines facial emotion stress score and voice acoustic score with equal weights (50/50).
        Returns comprehensive stress object.
        """
        # Clamp inputs
        face_score = max(0.0, min(100.0, float(face_score)))
        voice_score = max(0.0, min(100.0, float(voice_score)))

        # Weighted calculation (50% Face, 50% Voice)
        final_score = (0.50 * face_score) + (0.50 * voice_score)
        final_score = round(max(0.0, min(100.0, final_score)), 1)

        # Classification into 3 standard bands
        if final_score <= 30.0:
            level = "Low Stress"
            color = COLOR_LOW_STRESS
            badge_class = "badge-low"
            description = "Physiological markers indicate calm and stable mental state."
        elif final_score <= 60.0:
            level = "Moderate Stress"
            color = COLOR_MODERATE_STRESS
            badge_class = "badge-moderate"
            description = "Elevated emotional or acoustic tension detected. Consider taking a brief pause."
        else:
            level = "High Stress"
            color = COLOR_HIGH_STRESS
            badge_class = "badge-high"
            description = "High physiological stress indicators present. Rest and recovery recommended."

        return {
            "stress_score": final_score,
            "stress_level": level,
            "color_code": color,
            "badge_class": badge_class,
            "description": description,
            "face_weight": 50,
            "voice_weight": 50,
            "face_score": round(face_score, 1),
            "voice_score": round(voice_score, 1)
        }
