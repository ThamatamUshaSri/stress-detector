"""
Custom Facial Expression Learning & Calibration Module
Enables real-time capture of facial landmarks to train a personalized on-device facial expression model.
"""

import os
import sys
import pickle
import json
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

# UTF-8 stdout fix for Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass


class ExpressionLearner:
    """
    On-Device Personalized Facial Expression Learner.
    Extracts scale-invariant 3D FACS geometric feature vectors from MediaPipe face mesh landmarks,
    stores user-captured samples, and predicts expressions using distance-weighted k-Nearest Neighbors.
    """

    SUPPORTED_EMOTIONS = ["neutral", "fear", "surprise", "happy", "angry", "sad", "disgust"]

    def __init__(self, model_path: str = "data/user_expression_model.pkl"):
        self.model_path = model_path
        self.samples: List[Dict[str, Any]] = [] # List of {"features": np.ndarray, "label": str}
        self.is_trained = False
        self.load_profile()

    def extract_features(self, landmarks: Any) -> Optional[np.ndarray]:
        """
        Extracts 14 normalized, scale-invariant facial landmark geometric features.
        """
        if landmarks is None or not hasattr(landmarks, 'landmark') or len(landmarks.landmark) < 400:
            return None

        try:
            lm = landmarks.landmark
            # Key landmark indices (MediaPipe 468 mesh)
            # Nose bridge (1), Nose tip (4), Chin (152)
            # Lips: Upper center (0), Lower center (17), Left corner (61), Right corner (291)
            # Brows: Left inner (70), Right inner (300), Left outer (107), Right outer (336)
            # Eyes: Left pupil/center (468/33), Right pupil/center (473/263), Left top (159), Left bottom (145), Right top (386), Right bottom (374)
            pts = {i: (lm[i].x, lm[i].y, lm[i].z) for i in [0, 1, 17, 33, 61, 70, 107, 145, 159, 263, 291, 300, 336, 374, 386]}

            # 1. Scale normalization: Interocular distance (distance between outer eye corners)
            interocular_dist = np.hypot(pts[263][0] - pts[33][0], pts[263][1] - pts[33][1]) + 1e-5

            # 2. Eye Aspect Ratio (EAR) & Eye Openness
            left_eye_h = np.hypot(pts[159][0] - pts[145][0], pts[159][1] - pts[145][1])
            right_eye_h = np.hypot(pts[386][0] - pts[374][0], pts[386][1] - pts[374][1])
            ear = ((left_eye_h + right_eye_h) / 2.0) / interocular_dist

            # 3. Mouth Aspect Ratio (MAR) & Lip Width Ratio
            mouth_w = np.hypot(pts[291][0] - pts[61][0], pts[291][1] - pts[61][1])
            mouth_h = np.hypot(pts[17][0] - pts[0][0], pts[17][1] - pts[0][1])
            mar = mouth_h / (mouth_w + 1e-5)
            mouth_w_ratio = mouth_w / interocular_dist

            # 4. Lip Corner Elevation
            corner_avg_y = (pts[61][1] + pts[291][1]) / 2.0
            lip_elevation = (pts[0][1] - corner_avg_y) / interocular_dist

            # 5. Eyebrow Elevation (AU1/2) relative to Eye Center
            left_brow_h = pts[159][1] - pts[70][1] # y increases downwards
            right_brow_h = pts[386][1] - pts[300][1]
            brow_height = ((left_brow_h + right_brow_h) / 2.0) / interocular_dist

            # 6. Inner Eyebrow Distance (AU4 - Brow Furrow)
            brow_dist = np.hypot(pts[300][0] - pts[70][0], pts[300][1] - pts[70][1]) / interocular_dist

            # 7. Outer Brow Elevation
            left_outer_brow_h = pts[159][1] - pts[107][1]
            right_outer_brow_h = pts[386][1] - pts[336][1]
            outer_brow_height = ((left_outer_brow_h + right_outer_brow_h) / 2.0) / interocular_dist

            # 8. Asymmetry features & Upper Lid Aperture (AU5)
            lid_aperture = (left_eye_h / interocular_dist, right_eye_h / interocular_dist)

            features = np.array([
                ear,
                mar,
                mouth_w_ratio,
                lip_elevation,
                brow_height,
                brow_dist,
                outer_brow_height,
                lid_aperture[0],
                lid_aperture[1],
                left_brow_h / interocular_dist,
                right_brow_h / interocular_dist,
                mouth_h / interocular_dist,
                (pts[0][1] - pts[1][1]) / interocular_dist, # Nose-to-lip distance
                (pts[17][1] - pts[0][1]) / interocular_dist # Upper-to-lower lip height ratio
            ], dtype=np.float32)

            return features
        except Exception as e:
            print(f"[ExpressionLearner] Feature extraction error: {e}")
            return None

    def add_sample(self, landmarks: Any, label: str) -> bool:
        """
        Extracts features from landmarks and saves sample with label.
        """
        label = label.lower().strip()
        if label not in self.SUPPORTED_EMOTIONS:
            print(f"[ExpressionLearner] Unsupported emotion label: {label}")
            return False

        feats = self.extract_features(landmarks)
        if feats is None:
            return False

        self.samples.append({
            "features": feats.tolist(),
            "label": label
        })
        self.is_trained = len(self.samples) >= 3
        self.save_profile()
        return True

    def train_model(self) -> bool:
        """Forces model status update and saves profile."""
        if len(self.samples) > 0:
            self.is_trained = True
            return self.save_profile()
        return False

    def predict(self, landmarks: Any) -> Optional[Dict[str, Any]]:
        """
        Predicts emotion for given landmarks using distance-weighted nearest neighbor search on user samples.
        Returns emotion, confidence, probabilities, and engine name.
        """
        if not self.is_trained or not self.samples:
            return None

        test_feats = self.extract_features(landmarks)
        if test_feats is None:
            return None

        # Build feature matrix and label vector
        X = np.array([s["features"] for s in self.samples], dtype=np.float32)
        labels = [s["label"] for s in self.samples]

        # Standardize features using dataset std
        std = np.std(X, axis=0) + 1e-5
        X_norm = X / std
        test_norm = test_feats / std

        # Compute Euclidean distances
        distances = np.linalg.norm(X_norm - test_norm, axis=1)

        # Inverse-distance weighting (k = min(7, num_samples))
        k = min(7, len(self.samples))
        top_k_indices = np.argsort(distances)[:k]

        weights = 1.0 / (distances[top_k_indices] + 1e-5)
        top_labels = [labels[i] for i in top_k_indices]

        # Accumulate weights per emotion
        emotion_weights: Dict[str, float] = {e: 0.0 for e in self.SUPPORTED_EMOTIONS}
        for label, w in zip(top_labels, weights):
            emotion_weights[label] += float(w)

        total_weight = sum(emotion_weights.values())
        if total_weight <= 0:
            return None

        probs = {e: round((w / total_weight) * 100.0, 1) for e, w in emotion_weights.items()}

        dominant_emotion = max(probs, key=probs.get)
        confidence = probs[dominant_emotion]

        # Require a minimum threshold for custom prediction confidence
        if confidence < 35.0:
            return None

        return {
            "emotion": dominant_emotion,
            "confidence": round(confidence, 1),
            "probabilities": probs,
            "engine_used": "🎯 Custom Personalized Face Model",
            "success": True
        }

    def get_sample_counts(self) -> Dict[str, int]:
        """Returns the number of captured samples per emotion."""
        counts = {e: 0 for e in self.SUPPORTED_EMOTIONS}
        for s in self.samples:
            lbl = s.get("label", "").lower()
            if lbl in counts:
                counts[lbl] += 1
        return counts

    def save_profile(self) -> bool:
        """Saves samples to disk."""
        try:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            with open(self.model_path, "wb") as f:
                pickle.dump({"samples": self.samples, "is_trained": self.is_trained}, f)
            return True
        except Exception as e:
            print(f"[ExpressionLearner] Save error: {e}")
            return False

    def load_profile(self) -> bool:
        """Loads samples from disk if existing."""
        if not os.path.exists(self.model_path):
            return False

        try:
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
                self.samples = data.get("samples", [])
                self.is_trained = data.get("is_trained", len(self.samples) >= 3)
            return True
        except Exception as e:
            print(f"[ExpressionLearner] Load error: {e}")
            return False

    def reset_profile(self) -> bool:
        """Clears all stored samples and removes saved profile file."""
        self.samples = []
        self.is_trained = False
        if os.path.exists(self.model_path):
            try:
                os.remove(self.model_path)
            except Exception as e:
                print(f"[ExpressionLearner] Reset remove error: {e}")
        return True
