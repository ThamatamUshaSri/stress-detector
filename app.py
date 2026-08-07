"""
On-Device SLM Physiological Stress Detector
Streamlit Web Application Dashboard (Root Entrypoint)
"""

import os
import sys
import time
import tempfile
import warnings

# Suppress TF, oneDNN, & Streamlit deprecation logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['PYTHONIOENCODING'] = 'utf-8'
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# UTF-8 stdout fix for Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from PIL import Image

# Ensure workspace root and stress_detector are in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STRESS_DIR = os.path.join(BASE_DIR, "stress_detector")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if STRESS_DIR not in sys.path:
    sys.path.insert(0, STRESS_DIR)

# Import package utilities
from stress_detector.utils.webcam import WebcamManager, FaceProcessor
from stress_detector.utils.emotion import EmotionDetector
from stress_detector.utils.audio import VoiceAnalyzer
from stress_detector.utils.stress import StressCalculator
from stress_detector.utils.recommendations import SLMRecommendationEngine
from stress_detector.utils.history import HistoryManager

# Page Configuration
st.set_page_config(
    page_title="On-Device SLM Physiological Stress Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS Stylesheet
def load_css():
    css_path = os.path.join(STRESS_DIR, "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Streamlit Backward-Compatible Container Width Helper
def get_flex_width():
    ver = getattr(st, "__version__", "1.30.0")
    try:
        parts = [int(p) for p in ver.split(".")[:2]]
        if parts[0] > 1 or (parts[0] == 1 and parts[1] >= 42):
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}

FW = get_flex_width()

# Initialize Session State Managers
@st.cache_resource
def get_processors():
    face_proc = FaceProcessor()
    emotion_det = EmotionDetector()
    voice_ana = VoiceAnalyzer()
    slm_engine = SLMRecommendationEngine()
    history_path = os.path.join(STRESS_DIR, "data", "stress_history.csv")
    history_mgr = HistoryManager(csv_filepath=history_path)
    return face_proc, emotion_det, voice_ana, slm_engine, history_mgr

face_processor, emotion_detector, voice_analyzer, slm_engine, history_manager = get_processors()

# Sidebar Setup & Controls
st.sidebar.image("https://img.icons8.com/isometric/100/brain.png", width=70)
st.sidebar.title("Navigation & Controls")
app_mode = st.sidebar.radio(
    "Select Mode",
    ["⚡ Live Stress Detector", "🎯 Custom Expression Learner", "📊 Analytics Dashboard", "📜 Stress History", "⚙️ System & Model Info"]
)

st.sidebar.markdown("---")
if emotion_detector.learner.is_trained:
    st.sidebar.success(f"🎯 Personalized Model Active ({len(emotion_detector.learner.samples)} samples)")
else:
    st.sidebar.caption("ℹ️ No custom face profile trained yet. Use 'Custom Expression Learner' to calibrate.")

st.sidebar.markdown("---")
st.sidebar.subheader("🔒 Privacy Guarantee")
st.sidebar.info(
    "**100% On-Device Processing**\n\n"
    "No video, audio, or biometric data is transmitted to the cloud. All models run strictly locally."
)

# Render Plotly Charts
def create_gauge_chart(score: float, color: str, level: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={'suffix': "%", 'font': {'size': 42, 'color': "white", 'family': "Space Grotesk"}},
        title={'text': f"<b>{level.upper()}</b>", 'font': {'size': 20, 'color': color}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': color, 'thickness': 0.3},
            'bgcolor': "#1e293b",
            'borderwidth': 1,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.2)'},
                {'range': [30, 60], 'color': 'rgba(245, 158, 11, 0.2)'},
                {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 3},
                'thickness': 0.8,
                'value': score
            }
        }
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white")
    )
    return fig


def create_emotion_pie_chart(probabilities: dict) -> go.Figure:
    labels = [k.capitalize() for k in probabilities.keys()]
    values = list(probabilities.values())
    fig = px.pie(
        names=labels,
        values=values,
        title="<b>Facial Emotion Spectrum</b>",
        color_discrete_sequence=px.colors.qualitative.Pastel,
        hole=0.4
    )
    fig.update_layout(
        height=250,
        margin=dict(l=10, r=10, t=35, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white", size=12),
        showlegend=True
    )
    return fig


def create_mfcc_bar_chart(mfccs: list) -> go.Figure:
    fig = go.Figure(data=[
        go.Bar(
            x=[f"MFCC {i+1}" for i in range(len(mfccs))],
            y=mfccs,
            marker=dict(
                color=mfccs,
                colorscale='Viridis',
                showscale=False
            )
        )
    ])
    fig.update_layout(
        title="<b>Acoustic MFCC Feature Vector</b>",
        height=250,
        margin=dict(l=10, r=10, t=35, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white", size=11),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#334155")
    )
    return fig


def create_history_line_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="Timestamp",
        y="Stress Score",
        color="Stress Level",
        markers=True,
        title="<b>Physiological Stress Trend</b>",
        color_discrete_map={
            "Low Stress": "#10B981",
            "Moderate Stress": "#F59E0B",
            "High Stress": "#EF4444"
        }
    )
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#334155", range=[0, 100])
    )
    return fig


# ----------------------------------------------------
# MAIN APP HEADER BANNER
# ----------------------------------------------------
st.markdown("""
<div class="app-header">
    <h1 class="app-title">On-Device SLM Physiological Stress Detector</h1>
    <p class="app-subtitle">Real-time Privacy-First Multimodal Stress Analytics (Vision + Acoustics + Local SLM)</p>
    <div class="privacy-badge">🛡️ 100% Offline & Private Processing</div>
</div>
""", unsafe_allow_html=True)


# ----------------------------------------------------
# MODE 1: LIVE STRESS DETECTOR
# ----------------------------------------------------
if app_mode == "⚡ Live Stress Detector":
    st.markdown("### 📷 Multimodal Live Scanner")
    col_left, col_right = st.columns([1.1, 0.9])

    with col_left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("1. Facial Vision Analysis")
        cam_source = st.radio("Camera Source", ["Streamlit Native Camera", "Upload Static Image"], horizontal=True)

        captured_bgr_img = None
        if cam_source == "Streamlit Native Camera":
            cam_img = st.camera_input("Capture Face Snapshot")
            if cam_img is not None:
                pil_image = Image.open(cam_img)
                rgb = np.array(pil_image)
                captured_bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            uploaded_file = st.file_uploader("Choose a photo...", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                pil_image = Image.open(uploaded_file)
                rgb = np.array(pil_image)
                captured_bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Run Face Detection & Emotion Analysis
        emotion_result = None
        if captured_bgr_img is not None:
            # Face Landmark & BBox Processing
            face_info = face_processor.detect_face_and_landmarks(captured_bgr_img)
            
            if not face_info["brightness_ok"]:
                st.warning("⚠️ Poor lighting detected. For best accuracy, ensure your face is well-lit.")
            
            if face_info["landmarks_extracted"]:
                st.success(f"✅ Face Detected & Facial Landmarks Extracted! [{face_info.get('detection_method', '3D Mesh')}]")
            elif face_info["face_detected"]:
                st.info(f"ℹ️ Face Region Located [{face_info.get('detection_method', 'Detector')}]")
            else:
                st.warning("⚠️ Face alignment warning. Attempting frame analysis...")

            # Crop Face ROI for precise expression classification
            x_b, y_b, w_b, h_b = face_info["bbox"]
            h_img, w_img, _ = captured_bgr_img.shape
            face_crop = captured_bgr_img[max(0, y_b):min(h_img, y_b+h_b), max(0, x_b):min(w_img, x_b+w_b)]
            
            if face_crop.size > 0:
                emotion_result = emotion_detector.analyze_emotion(face_crop, landmarks=face_info.get("landmarks"))
            else:
                emotion_result = emotion_detector.analyze_emotion(captured_bgr_img, landmarks=face_info.get("landmarks"))

            # Render HUD Overlay
            annotated = face_processor.overlay_hud(
                face_info["annotated_frame"],
                emotion_result["emotion"],
                emotion_result["confidence"],
                face_info["bbox"],
                stress_level="Low Stress"
            )
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"HUD & Corner Bounding Box [{face_info.get('detection_method', 'Detector')}]", **FW)
            
            # AI Authenticity Badge
            ai_data = emotion_result.get("ai_check", {})
            ai_label = ai_data.get("label", "🛡️ Authentic Live Human Photo")
            ai_reason = ai_data.get("reason", "")

            # Display Facial Expression Analysis & Physiological Reason
            st.markdown(f"""
            <div class="glass-card" style="margin-top: 1rem; border-left: 4px solid #6366f1;">
                <h5 style="margin-bottom:0.4rem; color: #f8fafc;">🎭 Expression Analysis & Facial Cues</h5>
                <p style="margin-bottom: 0.3rem;"><b>Detected Expression:</b> <span style="text-transform:capitalize; font-weight:700; color:#38bdf8;">{emotion_result['emotion']}</span> ({emotion_result['confidence']}%)</p>
                <p style="margin-bottom: 0.3rem;"><b>Engine Used:</b> <span style="color:#a7f3d0; font-weight:600;">{emotion_result.get('engine_used', 'Neural Engine')}</span></p>
                <p style="margin-bottom: 0.3rem;"><b>Image Authenticity:</b> <span style="color:#e2e8f0; font-weight:600;">{ai_label}</span> ({ai_reason})</p>
                <p style="color:#cbd5e1; font-size:0.9rem; margin-bottom:0;"><b>Physiological Cues:</b> {emotion_result.get('reason', '')}</p>
            </div>
            """, unsafe_allow_html=True)

        else:
            # Default preview state
            st.info("💡 Take a snapshot above to perform instant emotion analysis.")
            emotion_result = emotion_detector._geometric_expression_analysis(np.zeros((300, 400, 3), dtype=np.uint8))

        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("2. Voice Acoustic Analysis")
        st.write("Record a voice sample to analyze pitch ($F_0$), RMS energy, and ZCR micro-tremors.")

        audio_mode = st.radio("Voice Input Source", ["Browser Microphone", "Desktop Microphone", "Upload Audio File"], horizontal=True)

        audio_result = None
        if audio_mode == "Browser Microphone":
            # Native Streamlit browser microphone component
            st_audio = getattr(st, 'audio_input', None)
            if st_audio is not None:
                audio_input_obj = st.audio_input("Record Voice Sample (Click mic to record)")
                if audio_input_obj is not None:
                    temp_wav = os.path.join(tempfile.gettempdir(), "browser_voice.wav")
                    with open(temp_wav, "wb") as f:
                        f.write(audio_input_obj.read())
                    audio_result = voice_analyzer.analyze_audio_file(temp_wav)
                    st.success("✅ Voice acoustic features extracted from browser recording!")
            else:
                st.info("💡 Browser microphone active. Use Desktop Microphone mode below if needed.")

        elif audio_mode == "Desktop Microphone":
            audio_duration = st.slider("Recording Duration (seconds)", 2, 8, 4)
            rec_button = st.button("🎤 Start Voice Recording", **FW)
            if rec_button:
                with st.spinner(f"🎙️ Recording voice for {audio_duration} seconds... Speak naturally!"):
                    success, temp_wav_path, audio_flat = voice_analyzer.record_audio(duration_seconds=float(audio_duration))
                    if success and temp_wav_path:
                        st.audio(temp_wav_path, format="audio/wav")
                        audio_result = voice_analyzer.analyze_audio_file(temp_wav_path)
                        st.success("✅ Voice acoustic features extracted successfully!")
                    else:
                        st.error("❌ Microphone error or recording failed. Using acoustic baseline.")
                        audio_result = voice_analyzer._fallback_audio_analysis("Microphone error")

        else: # Upload Audio File
            uploaded_audio = st.file_uploader("Upload audio file (WAV / MP3 / OGG)...", type=["wav", "mp3", "ogg"])
            if uploaded_audio is not None:
                temp_wav = os.path.join(tempfile.gettempdir(), "uploaded_voice.wav")
                with open(temp_wav, "wb") as f:
                    f.write(uploaded_audio.read())
                audio_result = voice_analyzer.analyze_audio_file(temp_wav)
                st.audio(uploaded_audio)
                st.success("✅ Voice acoustic features extracted from uploaded file!")

        if audio_result is None:
            audio_result = voice_analyzer._fallback_audio_analysis("Awaiting voice input")

        st.markdown('</div>', unsafe_allow_html=True)

    # ----------------------------------------------------
    # STRESS FUSION & DASHBOARD DISPLAY
    # ----------------------------------------------------
    st.markdown("---")
    st.subheader("3. Multimodal Stress Score & AI Guidance")

    face_stress = emotion_result.get("face_stress_score", 20.0) if emotion_result else 20.0
    voice_stress = audio_result.get("voice_stress_score", 20.0) if audio_result else 20.0

    stress_info = StressCalculator.compute_stress_score(face_stress, voice_stress)

    # Top Metric Grid
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Facial Emotion</div>
            <div class="metric-value">{emotion_result['emotion'].capitalize() if emotion_result else 'Neutral'}</div>
            <small>Conf: {emotion_result['confidence']}% ({emotion_result.get('engine_used', 'Engine')})</small>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fundamental Pitch (F0)</div>
            <div class="metric-value">{audio_result['pitch_hz']} Hz</div>
            <small>RMS: {audio_result['rms_energy']}</small>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Voice Stress Score</div>
            <div class="metric-value">{audio_result['voice_stress_score']}%</div>
            <small>ZCR: {audio_result['zero_crossing_rate']}</small>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Overall Stress Level</div>
            <div class="metric-value" style="color:{stress_info['color_code']}">{stress_info['stress_score']}%</div>
            <span class="{stress_info['badge_class']}">{stress_info['stress_level']}</span>
        </div>
        """, unsafe_allow_html=True)

    # Visualizations Row (Gauge + Pie + Bar)
    c_gauge, c_pie, c_bar = st.columns([1, 1, 1])
    with c_gauge:
        fig_gauge = create_gauge_chart(stress_info['stress_score'], stress_info['color_code'], stress_info['stress_level'])
        st.plotly_chart(fig_gauge, **FW)

    with c_pie:
        probs = emotion_result.get("probabilities", {"neutral": 100.0}) if emotion_result else {"neutral": 100.0}
        fig_pie = create_emotion_pie_chart(probs)
        st.plotly_chart(fig_pie, **FW)

    with c_bar:
        mfccs = audio_result.get("mfccs", [0]*13) if audio_result else [0]*13
        fig_bar = create_mfcc_bar_chart(mfccs)
        st.plotly_chart(fig_bar, **FW)

    # ----------------------------------------------------
    # RECOMMENDATION ENGINE CARD
    # ----------------------------------------------------
    rec_data = slm_engine.generate_recommendation(
        stress_level=stress_info['stress_level'],
        stress_score=stress_info['stress_score'],
        emotion=emotion_result['emotion'] if emotion_result else 'neutral',
        pitch=audio_result['pitch_hz'] if audio_result else 145.0,
        rms=audio_result['rms_energy'] if audio_result else 0.035
    )

    st.markdown(f"""
    <div class="recommendation-card">
        <h4>💡 Personalized AI Guidance — {rec_data['title']}</h4>
        <p><i>Source Engine: {rec_data['source']}</i></p>
        <p>{rec_data['text']}</p>
        <ul>
            {''.join([f"<li>{act}</li>" for act in rec_data['actions']])}
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Log Record to CSV
    log_col1, log_col2 = st.columns([0.8, 0.2])
    with log_col2:
        if st.button("💾 Save to History", **FW):
            success = history_manager.log_entry(
                emotion=emotion_result['emotion'] if emotion_result else 'neutral',
                confidence=emotion_result['confidence'] if emotion_result else 50.0,
                pitch=audio_result['pitch_hz'] if audio_result else 145.0,
                rms=audio_result['rms_energy'] if audio_result else 0.035,
                voice_score=audio_result['voice_stress_score'] if audio_result else 25.0,
                stress_score=stress_info['stress_score'],
                stress_level=stress_info['stress_level']
            )
            if success:
                st.success("Log saved!")

# ----------------------------------------------------
# MODE: CUSTOM EXPRESSION LEARNER & CALIBRATION
# ----------------------------------------------------
elif app_mode == "🎯 Custom Expression Learner":
    st.markdown("### 🎯 Interactive Custom Facial Expression Learner")
    st.info(
        "**Self-Learning Facial Expression Model**: Capture your facial expressions (Neutral, Fear/Stressed, Surprise, Happy, Angry, Sad) "
        "to train an on-device personalized model. The system will learn your face geometry and use your calibrated model for accurate real-time stress detection!"
    )

    col_capt, col_stats = st.columns([1.1, 0.9])

    with col_capt:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("1. Capture Facial Landmark Sample")

        target_emotion = st.selectbox(
            "Select Expression Label to Learn:",
            ["Neutral", "Fear", "Surprise", "Happy", "Angry", "Sad", "Disgust"],
            index=0,
            help="Choose the facial expression you are demonstrating to the camera."
        )

        calib_cam_source = st.radio("Input Source", ["Webcam Snapshot", "Upload Sample Image"], key="calib_source", horizontal=True)

        calib_bgr_img = None
        if calib_cam_source == "Webcam Snapshot":
            calib_cam_img = st.camera_input("Capture Face Expression Snapshot", key="calib_cam")
            if calib_cam_img is not None:
                pil_img = Image.open(calib_cam_img)
                calib_bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            calib_uploaded = st.file_uploader("Upload expression sample image...", type=["jpg", "jpeg", "png"], key="calib_file")
            if calib_uploaded is not None:
                pil_img = Image.open(calib_uploaded)
                calib_bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        if calib_bgr_img is not None:
            face_info = face_processor.detect_face_and_landmarks(calib_bgr_img)
            st.image(cv2.cvtColor(face_info["annotated_frame"], cv2.COLOR_BGR2RGB), caption="Landmark Mesh Preview", **FW)

            if face_info["landmarks_extracted"]:
                st.success(f"✅ 3D Facial Landmarks Extracted for '{target_emotion}'!")
                if st.button(f"📸 Save Landmark Sample as '{target_emotion}'", **FW):
                    success = emotion_detector.learner.add_sample(face_info["landmarks"], target_emotion.lower())
                    if success:
                        st.balloons()
                        st.success(f"✨ Successfully saved sample #{len(emotion_detector.learner.samples)} for '{target_emotion}'!")
                        try:
                            st.rerun()
                        except Exception:
                            st.experimental_rerun()
                    else:
                        st.error("Failed to extract features from face landmarks.")
            else:
                st.warning("⚠️ No face landmarks detected in image. Please ensure face is clearly visible.")

        st.markdown('</div>', unsafe_allow_html=True)

    with col_stats:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("2. Personalized Model Dataset")

        counts = emotion_detector.learner.get_sample_counts()
        total_samples = len(emotion_detector.learner.samples)

        st.metric("Total Captured Samples", total_samples, f"Model Trained: {'YES ✅' if emotion_detector.learner.is_trained else 'NO (Need ≥3 samples)'}")

        # Table of sample counts per emotion
        df_counts = pd.DataFrame([{"Expression": k.capitalize(), "Captured Samples": v} for k, v in counts.items()])
        st.dataframe(df_counts, **FW)

        st.markdown("---")
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("⚡ Force Retrain Model", **FW):
                if emotion_detector.learner.train_model():
                    st.success("Model retrained successfully!")
                    try:
                        st.rerun()
                    except Exception:
                        st.experimental_rerun()
                else:
                    st.warning("Capture at least 1 sample to train.")
        with btn_col2:
            if st.button("🗑️ Reset Custom Profile", **FW):
                emotion_detector.learner.reset_profile()
                st.success("Custom face profile cleared.")
                try:
                    st.rerun()
                except Exception:
                    st.experimental_rerun()

        # Test Prediction box
        if calib_bgr_img is not None and face_info["landmarks_extracted"]:
            st.markdown("---")
            st.subheader("3. Live Model Test Prediction")
            pred = emotion_detector.learner.predict(face_info["landmarks"])
            if pred:
                st.success(f"🎯 **Predicted Custom Emotion:** {pred['emotion'].upper()} ({pred['confidence']}%)")
                fig_pie = create_emotion_pie_chart(pred['probabilities'])
                st.plotly_chart(fig_pie, **FW)
            else:
                st.info("Train the model with at least 3 samples to see live predictions.")

        st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------------------------------
# MODE 2: ANALYTICS DASHBOARD
# ----------------------------------------------------
elif app_mode == "📊 Analytics Dashboard":
    st.subheader("📊 Multimodal Stress Analytics Dashboard")
    df_hist = history_manager.load_history()

    if df_hist.empty:
        st.info("No recorded stress history yet. Perform scans in the 'Live Stress Detector' tab!")
    else:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        fig_trend = create_history_line_chart(df_hist)
        st.plotly_chart(fig_trend, **FW)
        st.markdown('</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Emotion Frequency Breakdown")
            emotion_counts = df_hist['Emotion'].value_counts()
            fig_em_bar = px.bar(
                x=emotion_counts.index,
                y=emotion_counts.values,
                labels={'x': 'Emotion', 'y': 'Count'},
                color=emotion_counts.index,
                title="<b>Recorded Emotion Occurrences</b>"
            )
            fig_em_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
            st.plotly_chart(fig_em_bar, **FW)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Stress Level Distribution")
            level_counts = df_hist['Stress Level'].value_counts()
            fig_lvl_pie = px.pie(
                names=level_counts.index,
                values=level_counts.values,
                title="<b>Stress Level Proportions</b>",
                color=level_counts.index,
                color_discrete_map={"Low Stress": "#10B981", "Moderate Stress": "#F59E0B", "High Stress": "#EF4444"}
            )
            fig_lvl_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="white"))
            st.plotly_chart(fig_lvl_pie, **FW)
            st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------------------------------
# MODE 3: STRESS HISTORY
# ----------------------------------------------------
elif app_mode == "📜 Stress History":
    st.subheader("📜 Historical Stress Records (CSV Database)")
    df_hist = history_manager.load_history()

    st.dataframe(df_hist, **FW)

    csv_bytes = df_hist.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download CSV Report",
        data=csv_bytes,
        file_name="physiological_stress_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear History Data"):
        history_manager.clear_history()
        st.experimental_rerun()

# ----------------------------------------------------
# MODE 4: SYSTEM & MODEL INFO
# ----------------------------------------------------
elif app_mode == "⚙️ System & Model Info":
    st.subheader("⚙️ On-Device Technical Architecture")
    
    st.markdown("""
    <div class="glass-card">
        <h4>System Hardware & Engine Status</h4>
        <ul>
            <li><b>OpenCV Video & Face Detection Engine:</b> Active (Haar Cascade + Skin YCrCb Solver)</li>
            <li><b>MediaPipe Landmark Solver:</b> Integrated</li>
            <li><b>DeepFace / FER Facial Engine:</b> Active with FACS Micro-Expression Blending</li>
            <li><b>Librosa Acoustic Spectral Engine:</b> Active</li>
            <li><b>Local Recommendation SLM:</b> Rule-based Expert System + HF Transformers Support</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
