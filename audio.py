"""
Voice Acoustics Analysis Module
Handles audio recording (SoundDevice/SoundFile) and spectral feature extraction (Librosa).
"""

import os
import tempfile
import numpy as np
from typing import Dict, Any, Tuple, Optional

# Sound Device & Sound File imports
SOUNDDEVICE_AVAILABLE = False
try:
    import sounddevice as sd
    import soundfile as sf
    SOUNDDEVICE_AVAILABLE = True
except Exception:
    SOUNDDEVICE_AVAILABLE = False

# Librosa import
LIBROSA_AVAILABLE = False
try:
    import librosa
    LIBROSA_AVAILABLE = True
except Exception:
    LIBROSA_AVAILABLE = False


class VoiceAnalyzer:
    """Records audio clips and extracts acoustic stress indicators using Librosa."""

    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate

    def record_audio(self, duration_seconds: float = 4.0) -> Tuple[bool, Optional[str], Optional[np.ndarray]]:
        """
        Records audio from default microphone for specified duration.
        Saves clip to temporary WAV file.
        Returns: (success_bool, wav_file_path, raw_audio_data)
        """
        if not SOUNDDEVICE_AVAILABLE:
            return False, None, None

        try:
            num_samples = int(duration_seconds * self.sample_rate)
            # Record mono audio channel
            audio_data = sd.rec(num_samples, samplerate=self.sample_rate, channels=1, dtype='float32')
            sd.wait() # Block until recording finishes
            audio_flat = audio_data.flatten()

            # Save to temp wav file
            temp_dir = tempfile.gettempdir()
            temp_wav_path = os.path.join(temp_dir, "temp_stress_recording.wav")
            sf.write(temp_wav_path, audio_flat, self.sample_rate)

            return True, temp_wav_path, audio_flat
        except Exception as e:
            print(f"[VoiceAnalyzer] Recording error: {e}")
            return False, None, None

    def analyze_audio_file(self, wav_path: str) -> Dict[str, Any]:
        """
        Analyzes a WAV audio file using Librosa.
        Extracts Pitch, RMS Energy, Zero Crossing Rate (ZCR), and MFCCs.
        Estimates voice stress score (0-100).
        """
        if not LIBROSA_AVAILABLE or not os.path.exists(wav_path):
            return self._fallback_audio_analysis("Librosa unavailable or file missing")

        try:
            y, sr = librosa.load(wav_path, sr=self.sample_rate)
            
            # Check for empty or silent clip
            if len(y) == 0 or np.max(np.abs(y)) < 0.001:
                return self._fallback_audio_analysis("Silent audio clip detected")

            # 1. Pitch (Fundamental Frequency F0)
            try:
                pitches, mag = librosa.piptrack(y=y, sr=sr, fmin=75, fmax=400)
                pitch_values = []
                for t in range(pitches.shape[1]):
                    index = mag[:, t].argmax()
                    p = pitches[index, t]
                    if p > 0:
                        pitch_values.append(p)

                mean_pitch = float(np.mean(pitch_values)) if len(pitch_values) > 0 else 150.0
                pitch_std = float(np.std(pitch_values)) if len(pitch_values) > 1 else 10.0
            except Exception:
                mean_pitch = 150.0
                pitch_std = 10.0

            # 2. RMS Energy
            rms_frames = librosa.feature.rms(y=y)[0]
            mean_rms = float(np.mean(rms_frames))
            rms_std = float(np.std(rms_frames))

            # 3. Zero Crossing Rate (ZCR)
            zcr_frames = librosa.feature.zero_crossing_rate(y=y)[0]
            mean_zcr = float(np.mean(zcr_frames))

            # 4. MFCC Features (13 coefficients)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mean_mfccs = [float(val) for val in np.mean(mfccs, axis=1)]

            # 5. Vocal Stress Level Calculation
            voice_stress_score = self._estimate_voice_stress(
                pitch=mean_pitch,
                pitch_std=pitch_std,
                rms=mean_rms,
                zcr=mean_zcr
            )

            return {
                "pitch_hz": round(mean_pitch, 1),
                "pitch_std": round(pitch_std, 1),
                "rms_energy": round(mean_rms, 4),
                "rms_std": round(rms_std, 4),
                "zero_crossing_rate": round(mean_zcr, 4),
                "mfccs": mean_mfccs,
                "voice_stress_score": round(voice_stress_score, 1),
                "success": True
            }

        except Exception as e:
            print(f"[VoiceAnalyzer] Analysis error: {e}")
            return self._fallback_audio_analysis(f"Analysis error: {str(e)}")

    def _estimate_voice_stress(self, pitch: float, pitch_std: float, rms: float, zcr: float) -> float:
        """
        Calculates voice stress score (0-100) based on acoustic markers:
        - Pitch elevation & high variance (micro-tremors)
        - Higher RMS energy spikes
        - High Zero Crossing Rate (friction/breathiness)
        """
        # Baseline reference values for normal human speech
        base_pitch_stress = min(100.0, max(0.0, ((pitch - 130.0) / 120.0) * 40.0 + (pitch_std / 30.0) * 30.0))
        base_rms_stress = min(100.0, max(0.0, (rms / 0.15) * 30.0))
        base_zcr_stress = min(100.0, max(0.0, (zcr / 0.20) * 30.0))

        combined = (0.5 * base_pitch_stress) + (0.3 * base_rms_stress) + (0.2 * base_zcr_stress)
        return min(100.0, max(5.0, combined))

    def _fallback_audio_analysis(self, reason: str) -> Dict[str, Any]:
        """Provides simulated baseline voice data if microphone or librosa fails."""
        return {
            "pitch_hz": 145.0,
            "pitch_std": 12.0,
            "rms_energy": 0.035,
            "rms_std": 0.005,
            "zero_crossing_rate": 0.065,
            "mfccs": [-150.0, 45.0, 12.0, 5.0, -2.0, 4.0, 1.0, -3.0, 2.0, 0.5, -1.0, 2.0, 0.0],
            "voice_stress_score": 25.0,
            "success": False,
            "reason": reason
        }
