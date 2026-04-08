"""
Emotion-Aware Food Recommendation System — Streamlit + FER.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

# FER class lives in fer.fer (fer>=25 no longer re-exports it from fer.__init__)
from fer.fer import FER


# Emotion (FER labels) → recommended foods with emojis
EMOTION_FOODS: dict[str, list[str]] = {
    "happy": [
        "🍦 Ice cream sundae",
        "🍰 Chocolate cake",
        "🍓 Fresh fruit bowl",
    ],
    "sad": [
        "🍲 Comfort soup",
        "🍝 Warm pasta",
        "☕ Hot chocolate",
    ],
    "angry": [
        "🥤 Cooling smoothie",
        "🥒 Cucumber salad",
        "🍵 Mint tea",
    ],
    "surprise": [
        "🌮 Spicy tacos",
        "🍣 Sushi platter",
        "🧋 Bubble tea",
    ],
    "fear": [
        "🥣 Gentle oatmeal",
        "🍌 Banana & toast",
        "🫖 Herbal tea",
    ],
    "disgust": [
        "🍋 Lemon water",
        "🫓 Light crackers",
        "🥗 Fresh green salad",
    ],
    "neutral": [
        "🍚 Grain bowl",
        "🥙 Grilled vegetables",
        "🥛 Yogurt parfait",
    ],
}

# Badge styling per FER label: face emoji + accent + soft background
EMOTION_BADGE: dict[str, dict[str, str]] = {
    "happy": {"face": "😄", "accent": "#E67E22", "soft": "#FEF5E7"},
    "sad": {"face": "😢", "accent": "#2980B9", "soft": "#EBF5FB"},
    "angry": {"face": "😠", "accent": "#E74C3C", "soft": "#FDEDEC"},
    "surprise": {"face": "😮", "accent": "#9B59B6", "soft": "#F4ECF7"},
    "fear": {"face": "😨", "accent": "#5D6D7E", "soft": "#EAECEE"},
    "disgust": {"face": "🤢", "accent": "#16A085", "soft": "#E8F8F5"},
    "neutral": {"face": "😐", "accent": "#566573", "soft": "#F4F6F6"},
}


def badge_for_emotion(emotion: str) -> dict[str, str]:
    return EMOTION_BADGE.get(emotion, EMOTION_BADGE["neutral"])


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
            .demo-hero {
                font-size: 2.1rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                margin-bottom: 0.35rem;
            }
            .demo-sub {
                color: #5c6370;
                font-size: 1.05rem;
                margin-bottom: 1.25rem;
            }
            .emotion-chip {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.65rem 1.1rem;
                border-radius: 999px;
                font-size: 1.35rem;
                font-weight: 800;
                letter-spacing: 0.04em;
                margin: 0.5rem 0 0.75rem 0;
                border: 2px solid;
            }
            div[data-testid="stVerticalBlockBorderWrapper"] {
                border-radius: 14px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_emotion_detector() -> FER:
    """Load FER once (pretrained CNN). MTCNN improves face localization."""
    return FER(mtcnn=True)


def camera_bytes_to_bgr_numpy(image_bytes: bytes | io.BytesIO) -> np.ndarray | None:
    """Decode webcam/camera bytes into OpenCV **BGR** ``uint8`` (H, W, 3).

    FER expects numpy arrays in the same layout as ``cv2.imread``: **BGR**, 3 channels,
    ``uint8``. Streamlit's ``camera_input`` returns encoded bytes (typically JPEG);
    ``cv2.imdecode`` turns those bytes into a BGR array without extra color swaps.

    Args:
        image_bytes: Raw bytes from ``UploadedFile.getvalue()`` or a ``BytesIO`` buffer.

    Returns:
        Contiguous BGR image, or ``None`` if decoding fails.
    """
    if isinstance(image_bytes, io.BytesIO):
        data = image_bytes.getvalue()
    else:
        data = image_bytes
    if not data:
        return None

    buf = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is not None:
        return np.ascontiguousarray(bgr)

    # Rare encodings: decode with PIL → RGB numpy → convert to BGR for OpenCV/FER.
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    except (UnidentifiedImageError, OSError, ValueError):
        return None


# --- Image preprocessing pipeline (runs before FER) ---------------------------------
# Grayscale:        Expression cues are mostly shape + local contrast; one luminance
#                   channel drops color confounds (WB, makeup, background hue).
# Histogram eq.:    Spreads cramped intensity ranges → stronger contrast under dim or
#                   harsh light without manual exposure tuning.
# Gaussian blur:    Equalization boosts high-frequency noise; blur low-pass filters
#                   speckle/JPEG artifacts while keeping coarse facial structure.
# Robustness:       Together, these steps stabilize faces from arbitrary uploads under
#                   varying lighting (core requirement for a real-world demo).
# Novelty:          Fixed off-the-shelf FER; the distinctive engineering here is this
#                   explicit OpenCV front-end + emotion→food mapping—not retraining FER.
# ------------------------------------------------------------------------------------


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Apply OpenCV preprocessing before FER emotion detection.

    **Key novelty:** Raw webcams and phone photos vary widely in exposure, shadows,
    and color cast. This pipeline standardizes luminance and suppresses sensor
    speckle *before* the pretrained FER model sees the face, improving robustness
    under varying lighting and making emotion + food recommendations more stable
    than feeding the RGB image alone.

    **Why grayscale?** FER’s emotion cues (mouth curvature, eye openness, brow
    tension) are primarily **shape and local contrast**, not skin hue. Collapsing
    BGR to a single luminance channel removes irrelevant color variation (e.g.
    white balance, makeup, background color) so later steps operate on a single,
    interpretable intensity map and reduce degrees of freedom for the detector.

    **Why histogram equalization?** Under poor lighting, faces occupy a narrow
    slice of the 0–255 range, so features look washed out or crushed. Global
    histogram equalization **spreads pixel intensities** across that range,
    boosting local contrast (wrinkles, shadows around the eyes) that classifiers
    rely on—without needing scene-specific exposure settings.

    **Why Gaussian blur?** Equalization can amplify high-frequency sensor noise
    and JPEG artifacts. A small **Gaussian kernel** acts as a low-pass filter:
    it smooths isolated noisy pixels while preserving broader facial structure,
    trading a little sharpness for cleaner input to the neural net.

    Expects ``image`` as **BGR** ``uint8`` (H, W, 3), OpenCV’s default (same as
    ``cv2.imdecode`` / ``cv2.imread``). Returns BGR ``uint8`` (H, W, 3) with identical
    channels so ``FER.detect_emotions`` receives a valid 3-channel frame (FER uses
    ``BGR2GRAY`` internally).

    Args:
        image: BGR uint8 array from ``camera_bytes_to_bgr_numpy``.

    Returns:
        BGR image whose three channels duplicate the blurred, equalized grayscale.
    """
    # Single luminance channel from OpenCV BGR (matches FER / OpenCV conventions).
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Remap intensities to use the full dynamic range → stronger edges under dim light.
    equalized = cv2.equalizeHist(gray)

    # Suppress salt-and-pepper / compression noise amplified by equalization.
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)

    # FER expects BGR; replicate gray on all channels so BGR2GRAY inside FER
    # recovers this exact preprocessed luminance.
    return cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)


def first_face_top_emotion(result: list[dict]) -> tuple[str | None, float | None, dict[str, float]]:
    """Top label and confidence for the first face, plus the full score dict."""
    if not result:
        return None, None, {}
    emotions = result[0].get("emotions") or {}
    if not emotions:
        return None, None, {}
    label = max(emotions, key=emotions.get)
    return label, float(emotions[label]), dict(emotions)


def render_captured_and_preprocessed(img_bgr: np.ndarray, img_for_fer: np.ndarray) -> None:
    """Side-by-side: captured BGR frame vs preprocessed BGR for FER (display as RGB)."""
    img_cap_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pre_rgb = cv2.cvtColor(img_for_fer, cv2.COLOR_BGR2RGB)

    st.markdown("#### 🖼️ Captured vs preprocessed")
    st.caption(
        "**Key novelty:** OpenCV preprocessing before FER improves **illumination robustness** "
        "for live webcam frames (see details below)."
    )
    with st.expander("📖 Why this preprocessing pipeline? (demo notes)", expanded=False):
        st.markdown(
            """
            **Grayscale** — Facial expressions are driven mainly by **shape and local
            contrast** (mouth, eyes, brows), not skin color. Converting BGR → gray removes
            irrelevant color variation (white balance, makeup, background hues) so the
            model focuses on a single luminance map.

            **Histogram equalization** — In dim or harsh light, face pixels often sit in
            a narrow brightness band, so features look flat. Equalization **spreads
            intensities** across 0–255, improving contrast so subtle expressions remain
            visible without manual exposure correction.

            **Gaussian blur (5×5)** — Equalization can amplify **sensor noise** and JPEG
            artifacts. A small Gaussian filter smooths high-frequency speckle while
            keeping larger facial structure—reducing noise before the neural net.

            **Robustness** — Together, these steps stabilize inputs under **varying
            lighting conditions**, which matters for **webcam** capture in uncontrolled rooms.

            **Novelty** — Off-the-shelf FER is generic; this **explicit preprocessing
            pipeline** is the main engineering contribution for reliable mood → food suggestions.
            """
        )

    col_cap, col_pre = st.columns(2, gap="large")

    with col_cap:
        st.markdown("##### 📷 Captured image")
        st.caption("Decoded with **OpenCV** (`imdecode`) as BGR → shown here as RGB for display.")
        with st.container(border=True):
            st.image(
                img_cap_rgb,
                caption="BGR → RGB for Streamlit",
                use_container_width=True,
            )

    with col_pre:
        st.markdown("##### ⚙️ Preprocessed image")
        st.caption(
            "**Step 1:** BGR → grayscale  ·  **Step 2:** histogram equalization  ·  "
            "**Step 3:** Gaussian blur (5×5). **FER input:** BGR 3-channel (gray replicated)."
        )
        with st.container(border=True):
            st.image(
                img_pre_rgb,
                caption="After grayscale + equalize + blur (shown as RGB)",
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="Illumination-Robust FER & Food Recommendation",
        page_icon="🍽️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()

    st.markdown(
        '<p class="demo-hero">Illumination-Robust Facial Emotion Detection using Image Processing '
        "for Context-Aware Food Recommendation</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="demo-sub"><strong>Novelty:</strong> OpenCV preprocessing (grayscale, histogram '
        "equalization, Gaussian blur) stabilizes **live webcam** faces under uneven lighting before "
        "a pretrained FER model; predictions map to context-aware meal suggestions.</p>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("#### 📷 Webcam")
        picture = st.camera_input(
            "Take a photo",
            label_visibility="collapsed",
            help="Allow camera access, preview live video, then tap to capture.",
        )
        st.caption("💡 Face the camera; use **Retake** to capture again.")

    if picture is None:
        st.info("👆 Use the camera above to capture a frame, then wait for analysis.")
        return

    # Encoded JPEG/PNG bytes → BytesIO → OpenCV BGR numpy (matches FER / cv2.imread).
    buf = io.BytesIO(picture.getvalue())
    img_bgr = camera_bytes_to_bgr_numpy(buf)

    if img_bgr is None:
        with st.container(border=True):
            st.markdown("### ⚠️ Invalid capture")
            st.error("Could not decode the camera image. Try taking another photo.")
        return

    # OpenCV preprocessing → BGR tensor for FER (see preprocess_image).
    img_for_fer = preprocess_image(img_bgr)

    detector = get_emotion_detector()
    try:
        faces_orig = detector.detect_emotions(img_bgr)
        faces_pre = detector.detect_emotions(img_for_fer)
    except Exception as e:
        with st.container(border=True):
            st.markdown("### 🔧 Detection error")
            st.error(f"Emotion detection failed: {e}")
        st.divider()
        render_captured_and_preprocessed(img_bgr, img_for_fer)
        return

    label_o, conf_o, _ = first_face_top_emotion(faces_orig)
    label_p, conf_p, _ = first_face_top_emotion(faces_pre)

    if not faces_orig and not faces_pre:
        with st.container(border=True):
            st.markdown("### 👤 No face found")
            st.warning(
                "No face was detected on **either** the original or the preprocessed image. "
                "Try better lighting and center your face in the frame."
            )
        st.divider()
        render_captured_and_preprocessed(img_bgr, img_for_fer)
        return

    if label_o is None and label_p is None:
        with st.container(border=True):
            st.markdown("### ❓ Incomplete result")
            st.warning("Faces were not scored on either path. Try capturing again.")
        st.divider()
        render_captured_and_preprocessed(img_bgr, img_for_fer)
        return

    # Food mapping: prefer preprocessed top emotion when available.
    primary = label_p if label_p is not None else label_o
    assert primary is not None

    foods = EMOTION_FOODS.get(primary, EMOTION_FOODS["neutral"])
    b = badge_for_emotion(primary)

    st.divider()
    st.markdown("## 📊 Results")

    render_captured_and_preprocessed(img_bgr, img_for_fer)

    st.markdown("#### 🎯 Emotion & confidence (FER)")
    st.caption("Same model on **original BGR** vs **preprocessed BGR** — confidence is for each path’s top class.")

    c_orig, c_pre = st.columns(2, gap="large")

    with c_orig:
        st.markdown("##### 📷 Original image")
        if label_o is not None and conf_o is not None:
            bo = badge_for_emotion(label_o)
            st.metric("Top emotion", label_o.upper())
            st.metric("Confidence (top class)", f"{conf_o:.1%}")
            st.markdown(
                f"""
                <div class="emotion-chip" style="
                    background: {bo['soft']};
                    color: {bo['accent']};
                    border-color: {bo['accent']};
                ">
                    <span style="font-size:1.6rem;">{bo['face']}</span>
                    <span>{label_o.upper()}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.metric("Top emotion", "—")
            st.metric("Confidence (top class)", "—")
            st.caption("No face or no scores on the original frame.")

    with c_pre:
        st.markdown("##### ⚙️ Preprocessed image")
        if label_p is not None and conf_p is not None:
            bp = badge_for_emotion(label_p)
            st.metric("Top emotion", label_p.upper())
            st.metric("Confidence (top class)", f"{conf_p:.1%}")
            st.markdown(
                f"""
                <div class="emotion-chip" style="
                    background: {bp['soft']};
                    color: {bp['accent']};
                    border-color: {bp['accent']};
                ">
                    <span style="font-size:1.6rem;">{bp['face']}</span>
                    <span>{label_p.upper()}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.metric("Top emotion", "—")
            st.metric("Confidence (top class)", "—")
            st.caption("No face or no scores on the preprocessed frame.")

    st.markdown("#### 🥗 Food recommendation")
    with st.container(border=True):
        st.markdown(
            f"**Mapped from:** **{primary.upper()}** "
            f"({'preprocessed' if label_p is not None else 'original'} path)."
        )
        for item in foods:
            st.markdown(f"- **{item}**")
        st.caption("Mapped from mood → food rules for this demo 🎓")


if __name__ == "__main__":
    main()
