
import io
from datetime import datetime

import streamlit as st
import torch
from PIL import Image, ImageOps, ImageStat
from diffusers import StableDiffusionImg2ImgPipeline


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Avatar Creator AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# PURPLE THEME
# ==================================================

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f8f5ff, #eee7ff, #f5f0ff);
        color: #281747;
    }

    [data-testid="stHeader"] {
        background: rgba(248, 245, 255, 0.85);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eee5ff, #faf7ff);
        border-right: 1px solid #ded0ff;
    }

    .hero {
        background: linear-gradient(120deg, #5521a8, #8849df, #b084f5);
        color: white;
        padding: 32px 24px;
        border-radius: 24px;
        text-align: center;
        margin-bottom: 24px;
        box-shadow: 0 12px 30px rgba(91, 33, 182, 0.20);
    }

    .hero h1 {
        color: white;
        font-size: 38px;
    }

    .hero p {
        color: #f4eaff;
        font-size: 16px;
    }

    .panel {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #e5d8ff;
        border-radius: 18px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 6px 20px rgba(91, 33, 182, 0.06);
    }

    div.stButton > button,
    div.stDownloadButton > button {
        background: linear-gradient(100deg, #6728bd, #9857e8);
        color: white;
        border: none;
        border-radius: 12px;
        min-height: 45px;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: linear-gradient(100deg, #4c169b, #7b36d0);
        color: white;
        border: none;
    }

    h1, h2, h3 {
        color: #51218f;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5d8ff;
        padding: 14px;
        border-radius: 14px;
    }

    .footer {
        text-align: center;
        color: #765e99;
        padding: 24px;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# MODEL AND AVATAR STYLES
# ==================================================

MODEL_ID = "Lykon/dreamshaper-8"

AVATAR_STYLES = {
    "3D Cartoon": (
        "3D cartoon character portrait, stylized 3D face, "
        "expressive eyes, smooth detailed rendering, "
        "vibrant colors, polished animated movie character artwork"
    ),
    "Anime": (
        "high quality anime portrait illustration, "
        "beautiful anime character, clean line art, "
        "expressive illustrated eyes, detailed anime shading"
    ),
    "Digital Art": (
        "high quality digital painting portrait, "
        "artistic brushwork, detailed face, "
        "beautiful color grading, refined digital illustration"
    ),
    "Professional": (
        "professional illustrated headshot, elegant appearance, "
        "polished digital portrait, subtle artistic rendering, "
        "clean background, soft studio lighting"
    ),
    "Fantasy": (
        "fantasy character portrait, magical atmosphere, "
        "beautiful fantasy illustration, cinematic lighting, "
        "intricate artistic details, enchanting colors"
    ),
}

NEGATIVE_PROMPT = (
    "completely black image, blank image, empty image, "
    "underexposed, extremely dark, blurry, low quality, "
    "deformed face, distorted eyes, extra eyes, "
    "duplicate face, malformed features, disfigured, "
    "bad anatomy, artifacts, text, watermark"
)


# ==================================================
# SESSION STATE
# ==================================================

if "generated_avatar" not in st.session_state:
    st.session_state.generated_avatar = None

if "avatar_history" not in st.session_state:
    st.session_state.avatar_history = []

if "photo_signature" not in st.session_state:
    st.session_state.photo_signature = None

if "last_style" not in st.session_state:
    st.session_state.last_style = None

if "last_strength" not in st.session_state:
    st.session_state.last_strength = None

if "last_steps" not in st.session_state:
    st.session_state.last_steps = None

if "last_seed" not in st.session_state:
    st.session_state.last_seed = None


def reset_avatar():
    st.session_state.generated_avatar = None
    st.session_state.photo_signature = None
    st.session_state.avatar_history = []


def normalize_history():
    valid_entries = []

    for item in st.session_state.avatar_history:
        if not isinstance(item, dict):
            continue

        if not isinstance(item.get("image"), Image.Image):
            continue

        item.setdefault("style", "AI Avatar")
        item.setdefault("created", "Previous generation")

        valid_entries.append(item)

    st.session_state.avatar_history = valid_entries[:5]


normalize_history()


# ==================================================
# LOAD MODEL ONLY ONCE
# ==================================================

@st.cache_resource(show_spinner=False)
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32
        torch.set_num_threads(2)

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    pipe = pipe.to(device)

    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)

    return pipe, device


# ==================================================
# PREPARE INPUT PHOTO
# ==================================================

def prepare_photo(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image = ImageOps.fit(
        image,
        (512, 512),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )

    return image


# ==================================================
# CHECK IMAGE QUALITY
# ==================================================

def inspect_image(image):
    grayscale = image.convert("L")
    stats = ImageStat.Stat(grayscale)

    mean_brightness = stats.mean[0]
    brightness_variation = stats.stddev[0]

    if mean_brightness < 8 or brightness_variation < 1:
        return False, (
            "The generated image is nearly black or almost uniform. "
            "The model returned an invalid-looking image. "
            "Please try again and check the deployment logs."
        )

    return True, "Image passed the basic brightness check."


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <h1>🎨 Avatar Creator AI</h1>
        <p>Transform your photo into a creative AI avatar.</p>
        <p>Choose a style, generate your avatar, and download it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:
    st.markdown("## ✨ Avatar Studio")
    st.write("Create a personalized avatar from your photo.")

    st.markdown("---")
    st.markdown("### Available Styles")

    for style_name in AVATAR_STYLES:
        st.write(f"🎨 {style_name}")

    st.markdown("---")
    st.markdown("### How to Use")

    st.write("1. Upload a clear photo.")
    st.write("2. Choose an avatar style.")
    st.write("3. Adjust transformation strength.")
    st.write("4. Generate your avatar.")
    st.write("5. Download the result.")

    st.info(
        "First-time model loading and CPU generation can take several "
        "minutes. Keep this page open while generating."
    )


# ==================================================
# UPLOAD AND CUSTOMIZATION
# ==================================================

left_col, right_col = st.columns([1, 1], gap="large")

original_image = None

with left_col:
    st.markdown("## 📷 Your Photo")

    uploaded_file = st.file_uploader(
        "Upload a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        key="avatar_photo_uploader",
        on_change=reset_avatar,
    )

    if uploaded_file is not None:
        try:
            original_image = Image.open(uploaded_file)
            original_image = ImageOps.exif_transpose(original_image)
            original_image = original_image.convert("RGB")

            st.image(
                original_image,
                caption="Original Photo",
                use_container_width=True,
            )

            st.caption(
                f"Dimensions: {original_image.width} × "
                f"{original_image.height} pixels"
            )

        except Exception as exc:
            st.error(f"Could not open the uploaded image: {exc}")
            original_image = None

with right_col:
    st.markdown("## 🪄 Customize Avatar")

    selected_style = st.selectbox(
        "Choose Avatar Style",
        list(AVATAR_STYLES.keys()),
    )

    strength = st.slider(
        "Transformation Strength",
        min_value=0.35,
        max_value=0.75,
        value=0.60,
        step=0.05,
        help=(
            "Higher values produce greater artistic changes, "
            "but may change the person's facial features."
        ),
    )

    steps = st.slider(
        "AI Generation Steps",
        min_value=15,
        max_value=30,
        value=20,
        step=5,
    )

    seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=999999,
        value=42,
        step=1,
    )

    st.markdown(
        """
        <div class="panel">
            <strong>Personalize your result</strong>
            <p>
                Create an artistic portrait from your photo using
                the selected AI style.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    generate_button = st.button(
        "✨ Generate My Avatar",
        type="primary",
        use_container_width=True,
    )


# ==================================================
# GENERATE AVATAR
# ==================================================

if generate_button:
    if original_image is None:
        st.warning("Please upload a photo before generating an avatar.")

    else:
        try:
            with st.spinner(
                "Loading the AI model and creating your avatar. "
                "Please wait..."
            ):
                pipe, device = load_model()

                input_image = prepare_photo(original_image)

                prompt = (
                    f"{AVATAR_STYLES[selected_style]}, "
                    "artistic transformation of the person in the reference "
                    "photo, preserve the person's recognizable identity, "
                    "similar face shape, similar hairstyle, similar skin tone, "
                    "single person, centered head and shoulders portrait, "
                    "clear facial features, detailed eyes, "
                    "balanced exposure, bright soft lighting, "
                    "beautiful colors, high quality artwork"
                )

                generator = torch.Generator(
                    device=device
                ).manual_seed(int(seed))

                with torch.inference_mode():
                    result = pipe(
                        prompt=prompt,
                        negative_prompt=NEGATIVE_PROMPT,
                        image=input_image,
                        strength=float(strength),
                        guidance_scale=7.0,
                        num_inference_steps=int(steps),
                        generator=generator,
                    )

                if not result.images:
                    raise RuntimeError(
                        "The model completed without returning an image."
                    )

                generated_image = result.images[0].convert("RGB")

                is_valid, validation_message = inspect_image(
                    generated_image
                )

                if not is_valid:
                    st.error(validation_message)
                    st.image(
                        generated_image,
                        caption="Invalid model output",
                        use_container_width=True,
                    )

                else:
                    created_time = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )

                    st.session_state.generated_avatar = (
                        generated_image.copy()
                    )

                    st.session_state.last_style = selected_style
                    st.session_state.last_strength = float(strength)
                    st.session_state.last_steps = int(steps)
                    st.session_state.last_seed = int(seed)

                    st.session_state.avatar_history.insert(
                        0,
                        {
                            "image": generated_image.copy(),
                            "style": selected_style,
                            "created": created_time,
                        },
                    )

                    st.session_state.avatar_history = (
                        st.session_state.avatar_history[:5]
                    )

                    st.success("Your AI avatar has been generated!")

        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            st.error(
                "The AI model ran out of GPU memory. Try fewer steps "
                "or use a smaller model configuration."
            )

        except Exception as exc:
            st.error("Avatar generation failed.")
            st.code(f"{type(exc).__name__}: {exc}")


# ==================================================
# DISPLAY GENERATED AVATAR
# ==================================================

st.markdown("---")
st.markdown("## 🖼️ Your Generated Avatar")

generated_avatar = st.session_state.generated_avatar

if generated_avatar is not None:
    result_col, details_col = st.columns([1, 1], gap="large")

    with result_col:
        st.image(
            generated_avatar,
            caption="Your AI-Generated Avatar",
            use_container_width=True,
        )

    with details_col:
        st.markdown("### Your Result")
        st.write("Your generated avatar is ready to download.")

        output_buffer = io.BytesIO()
        generated_avatar.save(output_buffer, format="PNG")

        st.download_button(
            label="⬇️ Download Avatar (PNG)",
            data=output_buffer.getvalue(),
            file_name="my_ai_avatar.png",
            mime="image/png",
            use_container_width=True,
        )

        st.write(f"**Style:** {st.session_state.last_style}")
        st.write(f"**Strength:** {st.session_state.last_strength}")
        st.write(f"**Generation Steps:** {st.session_state.last_steps}")
        st.write(f"**Seed:** {st.session_state.last_seed}")

else:
    st.info(
        "Your avatar will appear here after you generate it."
    )


# ==================================================
# RECENT AVATARS
# ==================================================

if st.session_state.avatar_history:
    st.markdown("---")
    st.markdown("## 🕘 Recent Avatars")

    history_count = len(st.session_state.avatar_history)
    history_cols = st.columns(min(history_count, 3))

    for index, item in enumerate(st.session_state.avatar_history):
        with history_cols[index % len(history_cols)]:
            style_name = item.get("style", "AI Avatar")
            created_time = item.get("created", "Previous generation")
            history_image = item.get("image")

            if isinstance(history_image, Image.Image):
                st.image(
                    history_image,
                    caption=f"{style_name} · {created_time}",
                    use_container_width=True,
                )

                history_buffer = io.BytesIO()
                history_image.save(history_buffer, format="PNG")

                st.download_button(
                    label="⬇️ Download Avatar",
                    data=history_buffer.getvalue(),
                    file_name=f"avatar_{index + 1}.png",
                    mime="image/png",
                    key=f"history_download_{index}",
                    use_container_width=True,
                )


# ==================================================
# FOOTER
# ==================================================

st.markdown(
    """
    <div class="footer">
        🎨 Avatar Creator AI · Made with Python and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
