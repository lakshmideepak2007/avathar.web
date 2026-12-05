
import io
import random
from datetime import datetime

import streamlit as st
import torch
from PIL import Image, ImageOps
from diffusers import StableDiffusionImg2ImgPipeline


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Avatar Creator AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# PURPLE THEME
# --------------------------------------------------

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
        margin-bottom: 8px;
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


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_ID = "Lykon/dreamshaper-8"


@st.cache_resource(show_spinner=False)
def load_model():
    """Load and cache the image-to-image model."""

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    pipe = pipe.to(device)

    # Reduce memory usage.
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

    # Use full precision for VAE decoding to help prevent
    # numerical problems that can produce dark images.
    if device == "cuda":
        pipe.vae.to(dtype=torch.float32)

    pipe.set_progress_bar_config(disable=True)

    return pipe, device


# --------------------------------------------------
# AVATAR STYLES
# --------------------------------------------------

AVATAR_STYLES = {
    "3D Cartoon": (
        "3D cartoon avatar, stylized character, smooth detailed rendering, "
        "expressive eyes, attractive colors, polished 3D artwork"
    ),
    "Anime": (
        "beautiful anime portrait, detailed anime illustration, "
        "clean line art, expressive eyes, vibrant colors"
    ),
    "Digital Art": (
        "high quality digital art portrait, professional digital painting, "
        "detailed face, beautiful lighting, refined artistic finish"
    ),
    "Professional": (
        "professional illustrated profile portrait, smart elegant appearance, "
        "clean background, soft studio lighting, polished digital artwork"
    ),
    "Fantasy": (
        "fantasy character portrait, magical atmosphere, detailed artistic face, "
        "cinematic lighting, elegant fantasy digital painting"
    ),
}


NEGATIVE_PROMPT = (
    "black image, completely dark image, blank image, empty image, "
    "low quality, blurry, distorted face, deformed eyes, extra eyes, "
    "extra fingers, duplicate face, poorly drawn face, artifacts, "
    "text, watermark, oversaturated, unrealistic proportions"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "avatar_history" not in st.session_state:
    st.session_state.avatar_history = []

if "generated_avatar" not in st.session_state:
    st.session_state.generated_avatar = None

if "source_photo" not in st.session_state:
    st.session_state.source_photo = None

if "generation_id" not in st.session_state:
    st.session_state.generation_id = 0


def reset_previous_avatar():
    """Clear the old result when a new upload is selected."""

    st.session_state.generated_avatar = None
    st.session_state.source_photo = None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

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


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## ✨ Avatar Studio")
    st.write("Create a personalized avatar from your photo.")

    st.markdown("---")

    st.markdown("### Available styles")

    for style_name in AVATAR_STYLES:
        st.write(f"🎨 {style_name}")

    st.markdown("---")

    st.markdown("### How to use")

    st.write("1. Upload a clear photo.")
    st.write("2. Select an avatar style.")
    st.write("3. Adjust the transformation strength.")
    st.write("4. Generate and download your avatar.")

    st.info(
        "AI generation downloads model files and may take several minutes, "
        "especially on CPU-only hosting."
    )


# --------------------------------------------------
# MAIN LAYOUT
# --------------------------------------------------

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown("## 📷 Your Photo")

    uploaded_file = st.file_uploader(
        "Upload a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        key="avatar_photo_uploader",
        on_change=reset_previous_avatar,
    )

    if uploaded_file is not None:
        try:
            original_image = Image.open(uploaded_file)
            original_image = ImageOps.exif_transpose(original_image)
            original_image = original_image.convert("RGB")

            st.session_state.source_photo = original_image.copy()

            st.image(
                original_image,
                caption="Original photo",
                use_container_width=True,
            )

            st.caption(
                f"Image dimensions: {original_image.width} × "
                f"{original_image.height} pixels"
            )

        except Exception as exc:
            st.error(f"Could not open this image: {exc}")
            original_image = None
    else:
        original_image = None
        st.markdown(
            """
            <div class="panel">
                <h3>Start with your photo</h3>
                <p>Upload a clear, front-facing photo for best results.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


with right_col:
    st.markdown("## 🪄 Customize Avatar")

    selected_style = st.selectbox(
        "Choose avatar style",
        list(AVATAR_STYLES.keys()),
        index=0,
    )

    strength = st.slider(
        "Transformation strength",
        min_value=0.35,
        max_value=0.75,
        value=0.55,
        step=0.05,
        help=(
            "Lower values preserve more of the original photo. "
            "Higher values allow more artistic changes."
        ),
    )

    steps = st.slider(
        "AI quality steps",
        min_value=15,
        max_value=30,
        value=20,
        step=5,
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=999999,
        value=42,
        step=1,
        help="Use the same seed and settings to help reproduce a result.",
    )

    st.markdown(
        """
        <div class="panel">
            <strong>Selected style</strong>
            <p>Your photo will be transformed into a new artistic portrait.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    generate_button = st.button(
        "✨ Generate My Avatar",
        type="primary",
        use_container_width=True,
    )


# --------------------------------------------------
# GENERATE AVATAR
# --------------------------------------------------

if generate_button:
    if uploaded_file is None or original_image is None:
        st.warning("Please upload a photo before generating your avatar.")

    else:
        try:
            st.session_state.generated_avatar = None

            with st.spinner(
                "Loading the AI model and generating your avatar. "
                "Please wait..."
            ):
                pipe, device = load_model()

                # Prepare a square input image.
                # This prevents incompatible image dimensions.
                input_image = ImageOps.fit(
                    original_image,
                    (512, 512),
                    method=Image.Resampling.LANCZOS,
                    centering=(0.5, 0.5),
                ).convert("RGB")

                prompt = (
                    f"{AVATAR_STYLES[selected_style]}, "
                    "portrait of the same person in the reference photo, "
                    "recognizable facial features, detailed face, "
                    "well-lit face, balanced exposure, "
                    "bright soft lighting, clear visible eyes, "
                    "high quality, clean composition"
                )

                # Create a deterministic generator for the selected device.
                generator = torch.Generator(
                    device=device
                ).manual_seed(int(seed))

                with torch.inference_mode():
                    result = pipe(
                        prompt=prompt,
                        negative_prompt=NEGATIVE_PROMPT,
                        image=input_image,
                        strength=float(strength),
                        guidance_scale=6.5,
                        num_inference_steps=int(steps),
                        generator=generator,
                    )

                # Read the generated image.
                generated_image = result.images[0].convert("RGB")

                # Check the actual output rather than automatically
                # discarding every image that has dark areas.
                grayscale = generated_image.convert("L")
                brightness = sum(grayscale.getdata()) / (
                    generated_image.width * generated_image.height
                )

                if brightness < 5:
                    st.error(
                        "The model generated an almost-black image. "
                        "The generation completed, but its output is invalid. "
                        "Check model precision, installed package versions, "
                        "and deployment resources."
                    )
                    st.image(
                        generated_image,
                        caption="Almost-black model output",
                        use_container_width=True,
                    )
                    st.stop()

                # Save the generated result.
                st.session_state.generated_avatar = generated_image
                st.session_state.generation_id += 1

                st.session_state.avatar_history.insert(
                    0,
                    {
                        "image": generated_image.copy(),
                        "style": selected_style,
                        "created": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                    },
                )

                st.session_state.avatar_history = (
                    st.session_state.avatar_history[:5]
                )

            st.success("Your avatar has been generated!")

        except Exception as exc:
            st.error(
                "Avatar generation failed. Review the details below."
            )
            st.exception(exc)


# --------------------------------------------------
# DISPLAY GENERATED AVATAR
# --------------------------------------------------

st.markdown("---")
st.markdown("## 🖼️ Your Generated Avatar")

generated_avatar = st.session_state.generated_avatar

if generated_avatar is not None:
    result_col, details_col = st.columns([1, 1], gap="large")

    with result_col:
        st.image(
            generated_avatar,
            caption="Your AI-generated avatar",
            use_container_width=True,
        )

    with details_col:
        st.markdown("### Your result")
        st.write("Your generated avatar is ready.")

        output_buffer = io.BytesIO()
        generated_avatar.save(output_buffer, format="PNG")
        output_buffer.seek(0)

        st.download_button(
            label="⬇️ Download Avatar (PNG)",
            data=output_buffer.getvalue(),
            file_name="my_ai_avatar.png",
            mime="image/png",
            use_container_width=True,
        )

        st.write(f"**Style:** {selected_style}")
        st.write(f"**Transformation strength:** {strength}")
        st.write(f"**Generation steps:** {steps}")

else:
    st.info(
        "Your avatar will appear here after you click "
        "'Generate My Avatar'."
    )


# --------------------------------------------------
# PREVIOUS GENERATIONS
# --------------------------------------------------

if st.session_state.avatar_history:
    st.markdown("---")
    st.markdown("## 🕘 Recent Avatars")

    history_cols = st.columns(
        min(len(st.session_state.avatar_history), 3)
    )

    for index, item in enumerate(st.session_state.avatar_history):
        with history_cols[index % len(history_cols)]:
            st.image(
                item["image"],
                caption=f"{item['style']} · {item['created']}",
                use_container_width=True,
            )

            history_buffer = io.BytesIO()
            item["image"].save(history_buffer, format="PNG")
            history_buffer.seek(0)

            st.download_button(
                label="Download",
                data=history_buffer.getvalue(),
                file_name=f"avatar_{index + 1}.png",
                mime="image/png",
                key=f"history_download_{index}",
                use_container_width=True,
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        🎨 Avatar Creator AI · Made with Python and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
