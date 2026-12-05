
import io
from datetime import datetime

import streamlit as st
import torch
from PIL import Image, ImageOps
from diffusers import StableDiffusionImg2ImgPipeline


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Avatar Creator AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PREMIUM PURPLE THEME
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --purple: #7c3aed;
    --purple-dark: #5b21b6;
    --purple-light: #ede9fe;
    --text: #24163f;
    --muted: #756b8a;
    --border: #e7defa;
}

.stApp {
    background: linear-gradient(135deg, #faf7ff, #f2edff, #fff8ff);
    font-family: 'Inter', sans-serif;
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(250, 247, 255, 0.9);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f0e9ff, #faf7ff);
    border-right: 1px solid #e3d7fb;
}

[data-testid="stSidebar"] * {
    color: #34205e;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 1.7rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #2e1065, #6d28d9, #a855f7);
    padding: 38px 35px;
    border-radius: 26px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 16px 38px rgba(91, 33, 182, 0.20);
}

.hero h1 {
    color: white !important;
    font-size: 39px;
    font-weight: 800;
    margin: 0 0 12px 0;
    letter-spacing: -1.3px;
}

.hero p {
    color: #ede9fe !important;
    font-size: 16px;
    line-height: 1.7;
    margin: 0;
    max-width: 690px;
}

.hero-tag {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    color: white;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 16px;
}

.section-title {
    color: #3b176e;
    font-size: 21px;
    font-weight: 800;
    margin: 5px 0 15px 0;
}

.info-card {
    background: rgba(255,255,255,0.92);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 6px 20px rgba(91, 33, 182, 0.06);
    margin-bottom: 18px;
}

.feature-card {
    background: white;
    border: 1px solid #e7defa;
    border-radius: 17px;
    padding: 17px;
    min-height: 105px;
}

.feature-icon {
    font-size: 25px;
    margin-bottom: 8px;
}

.feature-title {
    font-weight: 800;
    color: #4c1d95;
    font-size: 14px;
}

.feature-description {
    color: #786b91;
    font-size: 12px;
    margin-top: 5px;
    line-height: 1.5;
}

h1, h2, h3, h4 {
    color: #3b176e !important;
}

.stButton > button {
    background: linear-gradient(100deg, #6d28d9, #9333ea);
    color: white !important;
    border: none;
    border-radius: 13px;
    min-height: 48px;
    font-weight: 700;
    box-shadow: 0 5px 14px rgba(109, 40, 217, 0.20);
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #5b21b6, #7e22ce);
    border: none;
    transform: translateY(-1px);
}

.stDownloadButton > button {
    background: #f3e8ff;
    color: #6b21a8 !important;
    border: 1px solid #d8b4fe;
    border-radius: 12px;
    min-height: 45px;
    font-weight: 700;
}

.stDownloadButton > button:hover {
    background: #e9d5ff;
    border-color: #a855f7;
}

.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background: white !important;
    border: 1px solid #ded0f7 !important;
    border-radius: 11px !important;
    color: #24163f !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: white;
    border-color: #ded0f7;
    border-radius: 11px;
}

[data-testid="stFileUploader"] {
    background: #faf7ff;
    border: 1.5px dashed #b69ae9;
    border-radius: 15px;
    padding: 12px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stImage"] img {
    border-radius: 16px;
}

hr {
    border-color: #e8def9;
}

.small-note {
    color: #7c6b94;
    font-size: 12px;
    line-height: 1.6;
}

.success-banner {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    color: #166534;
    border-radius: 12px;
    padding: 13px 16px;
    font-weight: 600;
    margin: 10px 0 16px 0;
}

.footer {
    text-align: center;
    color: #897b9f;
    font-size: 12px;
    padding: 28px 0 8px 0;
}

@media (max-width: 700px) {
    .hero {
        padding: 26px 21px;
    }

    .hero h1 {
        font-size: 29px;
    }

    .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ AI-POWERED CREATIVE STUDIO</div>
    <h1>🎨 Avatar Creator AI</h1>
    <p>
        Transform your photo into a beautiful AI avatar.
        Explore artistic styles, personalize your results,
        and download your creation in a few simple steps.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# LOAD AI MODEL
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model():
    model_id = "Lykon/dreamshaper-8"

    if torch.cuda.is_available():
        dtype = torch.float16
        device = "cuda"
    else:
        dtype = torch.float32
        device = "cpu"

    # Keep the model's default safety checker enabled.
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype
    )

    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

    return pipe, device


# =========================================================
# STYLE PROMPTS
# =========================================================

STYLE_PROMPTS = {
    "3D Cartoon": (
        "beautiful 3D cartoon avatar, polished animated character, "
        "expressive eyes, smooth detailed skin, professional 3D render, "
        "soft cinematic lighting, vibrant colors, high quality portrait"
    ),
    "Anime": (
        "beautiful anime portrait, detailed anime illustration, "
        "expressive eyes, clean line art, vibrant colors, "
        "soft shading, polished anime character design"
    ),
    "Digital Art": (
        "high quality digital art portrait, detailed artistic rendering, "
        "beautiful lighting, refined colors, professional digital painting, "
        "clean background, detailed face"
    ),
    "Professional": (
        "professional stylized portrait, elegant modern illustration, "
        "studio lighting, refined appearance, clean composition, "
        "subtle colors, premium digital portrait"
    ),
    "Fantasy": (
        "magical fantasy character portrait, enchanting atmosphere, "
        "beautiful cinematic lighting, luminous details, artistic colors, "
        "fantasy illustration, intricate details"
    )
}


# =========================================================
# SESSION STATE
# =========================================================

if "avatar_history" not in st.session_state:
    st.session_state.avatar_history = []

if "generated_avatar" not in st.session_state:
    st.session_state.generated_avatar = None

if "source_image" not in st.session_state:
    st.session_state.source_image = None


def reset_previous_avatar():
    """Clear an old result when a new upload is selected."""
    st.session_state.generated_avatar = None
    st.session_state.source_image = None


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## ✨ Creative Studio")
    st.caption("Your personal AI avatar workspace")

    st.markdown("---")

    st.markdown("### 🪄 How it works")
    st.markdown(
        "1. Upload your photo\n\n"
        "2. Choose an art style\n\n"
        "3. Customize the result\n\n"
        "4. Generate your avatar\n\n"
        "5. Download your image"
    )

    st.markdown("---")

    st.markdown("### 🎨 Available styles")
    st.markdown(
        "- 🧸 3D Cartoon\n"
        "- 🌸 Anime\n"
        "- 🖌️ Digital Art\n"
        "- 💼 Professional\n"
        "- 🧙 Fantasy"
    )

    st.markdown("---")

    st.markdown("### 💡 Tips")
    st.markdown(
        "Use a clear, well-lit photo with your face visible "
        "for the best results."
    )

    st.markdown(
        '<p class="small-note">Model: DreamShaper 8<br>'
        'Generation runs on the app server.</p>',
        unsafe_allow_html=True
    )


# =========================================================
# FEATURE CARDS
# =========================================================

feature_cols = st.columns(3)

features = [
    ("📸", "Your Photo", "Start with an image you upload."),
    ("✨", "AI Transformation", "Explore different creative styles."),
    ("⬇️", "Instant Download", "Save your creation as a PNG.")
]

for col, feature in zip(feature_cols, features):
    icon, title, description = feature

    with col:
        st.markdown(
            f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <div class="feature-title">{title}</div>
                <div class="feature-description">{description}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("---")


# =========================================================
# MAIN WORKSPACE
# =========================================================

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown(
        '<div class="section-title">📤 Upload Your Photo</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a clear portrait for avatar generation.",
        key="avatar_photo_uploader",
        on_change=reset_previous_avatar
    )

    original_image = None

    if uploaded_file is not None:
        try:
            original_image = Image.open(uploaded_file).convert("RGB")
            st.session_state.source_image = original_image.copy()

            st.image(
                original_image,
                caption="Your uploaded photo",
                use_container_width=True
            )

            st.caption(
                f"Image size: {original_image.width} × "
                f"{original_image.height} pixels"
            )

        except Exception as error:
            st.error(f"Could not open this image: {error}")

    else:
        st.markdown(
            """
            <div class="info-card">
                <div style="font-size:36px;text-align:center;">🖼️</div>
                <h4 style="text-align:center;">Your photo goes here</h4>
                <p style="text-align:center;color:#786b91;">
                    Upload a portrait using the box above to get started.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


with right:
    st.markdown(
        '<div class="section-title">🎨 Customize Your Avatar</div>',
        unsafe_allow_html=True
    )

    selected_style = st.selectbox(
        "Choose your avatar style",
        [
            "3D Cartoon",
            "Anime",
            "Digital Art",
            "Professional",
            "Fantasy"
        ]
    )

    extra_details = st.text_area(
        "Additional details (optional)",
        placeholder="Example: purple background, smiling, soft lighting...",
        height=100,
        max_chars=250
    )

    strength = st.slider(
        "Artistic transformation",
        min_value=0.25,
        max_value=0.75,
        value=0.45,
        step=0.05,
        help="Lower values preserve more of the original photo."
    )

    steps = st.slider(
        "Generation quality",
        min_value=10,
        max_value=30,
        value=20,
        step=5,
        help="More steps may improve detail but take longer."
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=9999999,
        value=42,
        step=1,
        help="Use the same seed and settings to help reproduce a result."
    )

    generate_button = st.button(
        "✨ Generate My AI Avatar",
        use_container_width=True,
        type="primary"
    )


# =========================================================
# GENERATE AVATAR
# =========================================================

if generate_button:
    if original_image is None:
        st.warning("Please upload a photo before generating your avatar.")

    else:
        try:
            # Clear any old avatar before starting another generation.
            st.session_state.generated_avatar = None

            with st.spinner(
                "Loading the AI model and creating your avatar... "
                "The first run can take several minutes."
            ):
                pipe, device = load_model()

                # Keep the original photo for preview.
                # Use a square copy as the AI model input.
                model_image = ImageOps.fit(
                    original_image,
                    (384, 384),
                    method=Image.Resampling.LANCZOS
                )

                prompt = (
                    STYLE_PROMPTS[selected_style]
                    + ", centered head and shoulders portrait, "
                    "preserve the original person's identity, "
                    "preserve recognizable facial features, "
                    "natural facial proportions, clean composition, "
                    "high quality, detailed face"
                )

                if extra_details.strip():
                    prompt += ", " + extra_details.strip()

                negative_prompt = (
                    "blurry, low quality, distorted face, malformed eyes, "
                    "extra fingers, extra limbs, duplicate face, "
                    "deformed features, text, watermark, cropped head"
                )

                generator = torch.Generator(
                    device=device
                ).manual_seed(int(seed))

                with torch.inference_mode():
                    result = pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=model_image,
                        strength=float(strength),
                        guidance_scale=7.0,
                        num_inference_steps=int(steps),
                        generator=generator
                    )

                avatar = result.images[0].convert("RGB")

                # Reject only a nearly completely black output.
                # Dark artwork should otherwise remain valid.
                stats = avatar.resize((32, 32))
                pixels = list(stats.getdata())

                average_brightness = (
                    sum(sum(pixel) / 3 for pixel in pixels)
                    / len(pixels)
                )

                if average_brightness < 2:
                    st.error(
                        "The AI returned an almost-black image. "
                        "Please try another seed or settings."
                    )

                else:
                    st.session_state.generated_avatar = avatar.copy()

                    st.session_state.avatar_history.insert(
                        0,
                        {
                            "image": avatar.copy(),
                            "style": selected_style,
                            "created": datetime.now().strftime(
                                "%d %b %Y, %I:%M %p"
                            )
                        }
                    )

                    st.session_state.avatar_history = (
                        st.session_state.avatar_history[:5]
                    )

                    st.success("Your AI avatar has been generated!")

        except Exception as error:
            st.error(
                "Avatar generation failed. Please check the error details "
                "below and try again."
            )
            st.exception(error)


# =========================================================
# AVATAR RESULT AND DOWNLOAD
# =========================================================

avatar = st.session_state.generated_avatar

if avatar is not None:
    st.markdown("---")

    st.markdown(
        '<div class="section-title">💜 Your AI Creation</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="success-banner">'
        '✓ Your avatar is ready! Preview it and download your image below.'
        '</div>',
        unsafe_allow_html=True
    )

    original_col, avatar_col = st.columns(2, gap="large")

    with original_col:
        st.markdown("#### 📷 Original Photo")

        if st.session_state.source_image is not None:
            st.image(
                st.session_state.source_image,
                use_container_width=True
            )

    with avatar_col:
        st.markdown("#### ✨ Generated Avatar")

        st.image(
            avatar,
            use_container_width=True
        )

    image_buffer = io.BytesIO()
    avatar.save(image_buffer, format="PNG")
    image_bytes = image_buffer.getvalue()

    st.download_button(
        label="⬇️ Download Your Avatar (PNG)",
        data=image_bytes,
        file_name="my_ai_avatar.png",
        mime="image/png",
        use_container_width=True
    )

    st.caption("Your avatar is provided as a high-quality PNG image.")


# =========================================================
# RECENT AVATARS
# =========================================================

if st.session_state.avatar_history:
    st.markdown("---")

    st.markdown(
        '<div class="section-title">🕘 Recent Creations</div>',
        unsafe_allow_html=True
    )

    history_cols = st.columns(
        min(3, len(st.session_state.avatar_history))
    )

    for index, item in enumerate(st.session_state.avatar_history):
        with history_cols[index % len(history_cols)]:
            st.image(
                item["image"],
                use_container_width=True
            )

            st.markdown(f"**{item['style']}**")
            st.caption(item["created"])

            history_buffer = io.BytesIO()
            item["image"].save(history_buffer, format="PNG")

            st.download_button(
                label="Download",
                data=history_buffer.getvalue(),
                file_name=f"avatar_{index + 1}.png",
                mime="image/png",
                key=f"history_download_{index}"
            )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <div style="font-size:20px;margin-bottom:8px;">✦</div>
    <strong>Avatar Creator AI</strong><br>
    Create • Transform • Express Yourself<br><br>
    <span>Made with Streamlit and Stable Diffusion</span>
</div>
""", unsafe_allow_html=True)
