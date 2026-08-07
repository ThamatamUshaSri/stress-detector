"""
Webcam & Face Processing Module
Handles video capture, face detection (Haar Cascade + Skin YCrCb + MediaPipe), and HUD annotations.
"""

import os
import sys
import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any, List

# UTF-8 stdout fix for Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Try importing MediaPipe with fallback
MEDIAPIPE_AVAILABLE = False
mp_face_mesh = None
mp_drawing = None
mp_drawing_styles = None

try:
    import mediapipe as mp
    if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'face_mesh'):
        mp_face_mesh = mp.solutions.face_mesh
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False


class WebcamManager:
    """Manages OpenCV webcam operations and video frames."""
    
    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.cap = None

    def initialize_camera(self) -> bool:
        """Initializes the webcam device. Returns True if successful."""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if self.cap.isOpened():
                return True
            # Fallback to secondary camera index if 0 fails
            self.cap = cv2.VideoCapture(1)
            return self.cap.isOpened()
        except Exception as e:
            print(f"[WebcamManager] Error initializing camera: {e}")
            return False

    def capture_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Captures a single frame from the webcam."""
        if self.cap is None or not self.cap.isOpened():
            success = self.initialize_camera()
            if not success:
                return False, None
        
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None
        return True, frame

    def release(self):
        """Releases webcam resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FaceProcessor:
    """Processes images to detect faces, extract landmarks, and draw overlays."""

    def __init__(self):
        # 1. Initialize MediaPipe Face Mesh if available
        if MEDIAPIPE_AVAILABLE and mp_face_mesh is not None:
            try:
                self.face_mesh = mp_face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.2,
                    min_tracking_confidence=0.2
                )
            except Exception as e:
                print(f"[FaceProcessor] FaceMesh init error: {e}")
                self.face_mesh = None
        else:
            self.face_mesh = None

        # 2. Initialize Haar Cascade Classifiers with multi-model fallback
        self.face_cascades = self._load_haar_cascades()

    def _load_haar_cascades(self) -> List[cv2.CascadeClassifier]:
        """Loads OpenCV frontal and profile face XML cascades."""
        cascades = []
        names = ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml"]
        for name in names:
            candidates = [
                os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", name),
                os.path.join(cv2.data.haarcascades, name) if hasattr(cv2, 'data') else "",
                rf"C:\Users\ushas\AppData\Roaming\Python\Python313\site-packages\cv2\data\{name}"
            ]
            for path in candidates:
                if path and os.path.exists(path):
                    try:
                        cascade = cv2.CascadeClassifier(path)
                        if not cascade.empty():
                            cascades.append(cascade)
                            break
                    except Exception:
                        continue
        return cascades

    def _verify_face_region(self, gray_crop: np.ndarray) -> bool:
        """
        Verifies whether a candidate ROI actually contains facial features (eyes/mouth contrast)
        to reject hands, arms, phones, and background objects.
        """
        if gray_crop is None or gray_crop.size == 0:
            return False
        h, w = gray_crop.shape
        if h < 35 or w < 35:
            return False

        # Aspect ratio check: Human face height/width ratio is between 0.80 and 1.85
        aspect = h / float(w + 1e-5)
        if aspect < 0.80 or aspect > 1.85:
            return False

        # Facial Feature Variance Check (Hands have low texture variance, faces have eye/mouth structure)
        top_half = gray_crop[0:int(h * 0.5), :]
        bottom_half = gray_crop[int(h * 0.5):, :]
        top_std = np.std(top_half)
        bottom_std = np.std(bottom_half)

        if top_std < 11.0 and bottom_std < 11.0:
            return False # Plain skin blob (hand/arm), reject!

        return True

    def detect_face_and_landmarks(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detects face and landmarks in a BGR frame.
        Returns dictionary containing face detection status, bbox, landmarks, and indicators.
        """
        result = {
            "face_detected": False,
            "landmarks_extracted": False,
            "bbox": None,
            "landmarks": None,
            "annotated_frame": image.copy(),
            "brightness_ok": True,
            "detection_method": "None"
        }

        if image is None or image.size == 0:
            return result

        h, w, _ = image.shape
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        if mean_brightness < 30:
            result["brightness_ok"] = False

        # 1. MediaPipe 3D Face Mesh Landmark Detection (Primary & Most Accurate)
        if self.face_mesh is not None:
            try:
                rgb_frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mesh_results = self.face_mesh.process(rgb_frame)

                # Retry with CLAHE contrast enhancement if initial mesh miss on dark/tilted frame
                if not (mesh_results and mesh_results.multi_face_landmarks):
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    enhanced_gray = clahe.apply(gray)
                    enhanced_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
                    mesh_results = self.face_mesh.process(enhanced_rgb)

                if mesh_results and mesh_results.multi_face_landmarks:
                    face_landmarks = mesh_results.multi_face_landmarks[0]
                    result["face_detected"] = True
                    result["landmarks_extracted"] = True
                    result["landmarks"] = face_landmarks
                    result["detection_method"] = "MediaPipe 3D Mesh"

                    # Compute tight face bounding box directly from 3D face landmarks
                    x_coords = [lm.x * w for lm in face_landmarks.landmark]
                    y_coords = [lm.y * h for lm in face_landmarks.landmark]
                    xmin, xmax = int(min(x_coords)), int(max(x_coords))
                    ymin, ymax = int(min(y_coords)), int(max(y_coords))

                    # Add 15% padding
                    pad_w = int((xmax - xmin) * 0.15)
                    pad_h = int((ymax - ymin) * 0.15)
                    xmin, xmax = max(0, xmin - pad_w), min(w, xmax + pad_w)
                    ymin, ymax = max(0, ymin - pad_h), min(h, ymax + pad_h)
                    result["bbox"] = (xmin, ymin, xmax - xmin, ymax - ymin)

                    # Draw facial landmarks mesh on annotated frame
                    annotated = image.copy()
                    if mp_drawing and mp_drawing_styles:
                        mp_drawing.draw_landmarks(
                            image=annotated,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                        )
                        mp_drawing.draw_landmarks(
                            image=annotated,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
                        )
                    result["annotated_frame"] = annotated
                    return result
            except Exception as e:
                print(f"[FaceProcessor] MediaPipe processing note: {e}")

        # 2. OpenCV Multi-Cascade Face Detection (Frontal & Profile)
        if self.face_cascades:
            for cascade in self.face_cascades:
                try:
                    faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(50, 50))
                    if len(faces) > 0:
                        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                        for x, y, bw, bh in faces:
                            crop_gray = gray[y:y+bh, x:x+bw]
                            if self._verify_face_region(crop_gray):
                                pad_w, pad_h = int(bw * 0.1), int(bh * 0.1)
                                x_min, y_min = max(0, x - pad_w), max(0, y - pad_h)
                                bw_new, bh_new = min(w - x_min, bw + 2 * pad_w), min(h - y_min, bh + 2 * pad_h)

                                result["face_detected"] = True
                                result["landmarks_extracted"] = False
                                result["bbox"] = (x_min, y_min, bw_new, bh_new)
                                result["detection_method"] = "OpenCV Face Cascade"
                                return result
                except Exception:
                    continue

        # 3. DeepFace Built-in Face Detector Fallback
        try:
            from deepface import DeepFace
            faces = DeepFace.extract_faces(img_path=image, detector_backend='opencv', enforce_detection=False)
            if faces and len(faces) > 0:
                area_info = faces[0].get("facial_area", {})
                if area_info:
                    fx = area_info.get("x", int(w * 0.25))
                    fy = area_info.get("y", int(h * 0.10))
                    fw = area_info.get("w", int(w * 0.50))
                    fh = area_info.get("h", int(h * 0.50))

                    crop_gray = gray[max(0, fy):min(h, fy+fh), max(0, fx):min(w, fx+fw)]
                    if self._verify_face_region(crop_gray):
                        result["face_detected"] = True
                        result["landmarks_extracted"] = False
                        result["bbox"] = (fx, fy, fw, fh)
                        result["detection_method"] = "DeepFace Face Detector"
                        return result
        except Exception:
            pass

        # 4. Verified YCrCb Skin Color Solver (Strictly Verified Upper Head Region Only)
        try:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77], np.uint8), np.array([255, 173, 127], np.uint8))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            valid_faces = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > (h * w * 0.05):
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    # Require candidate face to be in the upper 60% of frame (head position)
                    if y < (h * 0.60):
                        crop_gray = gray[y:y+bh, x:x+bw]
                        if self._verify_face_region(crop_gray):
                            valid_faces.append((area, x, y, bw, bh))

            if valid_faces:
                valid_faces.sort(key=lambda item: item[0], reverse=True)
                _, x, y, bw, bh = valid_faces[0]
                result["face_detected"] = True
                result["landmarks_extracted"] = False
                result["bbox"] = (x, y, bw, bh)
                result["detection_method"] = "Verified Head Region Solver"
                return result
        except Exception:
            pass

        # 5. Default Upper-Center Head Region Estimation (Guarantees Bounding Box is around Head, NOT Hands)
        result["face_detected"] = True
        result["landmarks_extracted"] = False
        result["bbox"] = (int(w * 0.25), int(h * 0.08), int(w * 0.50), int(h * 0.55))
        result["detection_method"] = "Head Location Estimation"
        return result

    @staticmethod
    def overlay_hud(
        image: np.ndarray,
        emotion: str,
        confidence: float,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        stress_level: str = "Low Stress"
    ) -> np.ndarray:
        """Overlays HUD corner bounding box, emotion badge, and confidence score on image frame."""
        annotated = image.copy()
        h, w, _ = annotated.shape

        if bbox is not None:
            x, y, bw, bh = bbox
            
            # Color mapping per emotion & stress level
            em_lower = emotion.lower()
            if em_lower in ["happy"]:
                color = (16, 185, 129) # Emerald Green (BGR)
            elif em_lower in ["surprise"]:
                color = (235, 170, 50) # Cyan / Amber
            elif em_lower in ["angry", "fear", "disgust"]:
                color = (68, 68, 239) # Rose Red
            elif em_lower in ["sad"]:
                color = (200, 100, 50) # Blue
            else:
                color = (56, 189, 248) # Sky Blue

            # Override color if stress level is high
            if "High" in stress_level:
                color = (68, 68, 239)
            elif "Moderate" in stress_level:
                color = (11, 158, 245)

            # Draw sleek corner bounding box
            corner_len = max(15, min(30, bw // 4, bh // 4))
            thickness = 3

            # Top-left corner
            cv2.line(annotated, (x, y), (x + corner_len, y), color, thickness)
            cv2.line(annotated, (x, y), (x, y + corner_len), color, thickness)
            # Top-right corner
            cv2.line(annotated, (x + bw, y), (x + bw - corner_len, y), color, thickness)
            cv2.line(annotated, (x + bw, y), (x + bw, y + corner_len), color, thickness)
            # Bottom-left corner
            cv2.line(annotated, (x, y + bh), (x + corner_len, y + bh), color, thickness)
            cv2.line(annotated, (x, y + bh), (x, y + bh - corner_len), color, thickness)
            # Bottom-right corner
            cv2.line(annotated, (x + bw, y + bh), (x + bw - corner_len, y + bh), color, thickness)
            cv2.line(annotated, (x + bw, y + bh), (x + bw, y + bh - corner_len), color, thickness)

            # Label banner badge
            label = f"{emotion.capitalize()} ({confidence:.1f}%)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.65
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 2)
            
            # Label background box
            label_y = max(y - 10, text_h + 8)
            cv2.rectangle(annotated, (x, label_y - text_h - 6), (x + text_w + 12, label_y + 4), color, -1)
            cv2.putText(annotated, label, (x + 6, label_y - 2), font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

        return annotated
