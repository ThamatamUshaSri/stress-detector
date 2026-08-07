"""
On-Device Recommendation Engine Module
Integrates Small Language Models (SLM via Hugging Face Transformers) with intelligent rule-based fallback.
"""

from typing import Dict, Any, List

# Try importing Hugging Face Transformers
TRANSFORMERS_AVAILABLE = False
try:
    from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
    import torch
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False


# Rule-based fallback recommendations repository
RULE_BASED_RECOMMENDATIONS = {
    "Low Stress": {
        "title": "Optimal Balance & Well-being",
        "actions": [
            "Keep maintaining your current healthy routine.",
            "Stay hydrated by drinking water regularly throughout the day.",
            "Continue taking scheduled micro-breaks during focus periods.",
            "Maintain ergonomics and posture to prevent physical strain."
        ],
        "slm_prompt_summary": "Patient exhibits low stress markers. Focus on habit maintenance and light hydration."
    },
    "Moderate Stress": {
        "title": "Stress Mitigation & Reset",
        "actions": [
            "Take a short 5 to 10-minute walk to clear your mind.",
            "Practice the 4-7-8 deep breathing technique (Inhale 4s, Hold 7s, Exhale 8s).",
            "Drink a refreshing glass of water or herbal tea.",
            "Step away from digital screens and gaze at a distant horizon."
        ],
        "slm_prompt_summary": "Patient shows moderate stress elevation. Focus on active relaxation and brief physical step-away."
    },
    "High Stress": {
        "title": "Immediate De-escalation & Recovery",
        "actions": [
            "Pause your current task and rest immediately in a quiet area.",
            "Try a guided 3-minute grounding meditation or deep breathing exercise.",
            "Reduce workload or delegate urgent pressing tasks.",
            "Reach out and talk with a colleague, friend, or trusted person."
        ],
        "slm_prompt_summary": "Patient is experiencing high stress levels. Prioritize immediate rest, workload reduction, and social support."
    }
}


class SLMRecommendationEngine:
    """Manages SLM inference with fallback to rule-based engine."""

    def __init__(self, model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        self.model_name = model_name
        self.generator = None
        self.is_slm_loaded = False

    def load_slm_model(self) -> bool:
        """
        Attempts to initialize local SLM pipeline.
        Returns True if SLM is loaded, False if fallback should be used.
        """
        if not TRANSFORMERS_AVAILABLE:
            return False

        try:
            # Check for GPU or CPU
            device = 0 if torch.cuda.is_available() else -1
            self.generator = pipeline(
                "text-generation",
                model=self.model_name,
                device=device,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                max_new_tokens=120
            )
            self.is_slm_loaded = True
            return True
        except Exception as e:
            print(f"[SLMRecommendationEngine] SLM initialization error ({self.model_name}): {e}")
            self.is_slm_loaded = False
            return False

    def generate_recommendation(
        self,
        stress_level: str,
        stress_score: float,
        emotion: str,
        pitch: float,
        rms: float
    ) -> Dict[str, Any]:
        """
        Generates personalized recommendations using local SLM if available, else rule-based engine.
        """
        rule_data = RULE_BASED_RECOMMENDATIONS.get(
            stress_level,
            RULE_BASED_RECOMMENDATIONS["Low Stress"]
        )

        # 1. Attempt SLM Generation if loaded
        if self.is_slm_loaded and self.generator is not None:
            try:
                prompt = (
                    f"<|system|>\nYou are a professional wellness AI. Provide 3 short, comforting recommendations for a user with {stress_level} ({stress_score}% stress), feeling {emotion}.</s>\n"
                    f"<|user|>\nGive me actionable stress relief advice.</s>\n"
                    f"<|assistant|>\n"
                )
                output = self.generator(prompt, do_sample=True, temperature=0.7, top_k=50)[0]['generated_text']
                # Parse generated response text
                slm_text = output.split("<|assistant|>")[-1].strip()
                return {
                    "source": f"On-Device SLM ({self.model_name.split('/')[-1]})",
                    "title": f"AI Guidance ({stress_level})",
                    "text": slm_text,
                    "actions": rule_data["actions"], # Include structured bullets
                    "is_slm": True
                }
            except Exception as e:
                print(f"[SLMRecommendationEngine] Inference failed, falling back to rules: {e}")

        # 2. Rule-Based Fallback Engine
        return {
            "source": "Rule-Based Recommendation Engine",
            "title": rule_data["title"],
            "text": f"Based on your current physiological metrics (Stress: {stress_score}%, Emotion: {emotion.capitalize()}, Pitch: {pitch}Hz), here are key actions:",
            "actions": rule_data["actions"],
            "is_slm": False
        }
