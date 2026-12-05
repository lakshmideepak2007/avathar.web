
import io
import os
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
    initial_sidebar_state="expanded",
)

MODEL_ID = os.getenv(
    "AVATAR_MODEL_ID",
    "Lykon/dreamshaper-8",
)

IMAGE_SIZE = 384

# =========================================================
# AVATAR STYLES
# =========================================================

STYLES = {
    "3D Cartoon": (
        "high quality 3D cartoon portrait of the person in the "
        "reference photograph, recognizable facial features, "
        "expressive eyes, smooth 3D character rendering, "
        "detailed face, professional character design"
    ),
    "Anime": (
        "anime portrait of the person in the reference photograph, "
        "recognizable facial features and hairstyle, expressive "
        "anime eyes, clean line art, detailed anime illustration"
    ),
    "Digital Art": (
        "stylized digital art portrait of the person in the "
        "reference photograph, recognizable facial features, "
        "detailed illustration, vibrant artistic colors"
    ),
    "Professional": (
        "professional illustrated portrait of the person in the "
        "reference photograph, recognizable facial features, "
        "smart casual clothing, clean studio background, "
        "soft professional lighting"
    ),
    "Fantasy": (
        "fantasy character portrait of the person in the "
        "reference photograph, recognizable facial features, "
        "elegant fantasy clothing, cinematic lighting, "
        "detailed fantasy character art"
    ),
}

NEGATIVE_PROMPT = (
    "blurry, low quality, distorted face, malformed eyes, "
    "duplicate face, deformed features, bad anatomy, extra limbs, "
    "text, watermark, logo, cropped head, poorly lit face"
)

# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {
    "generated_avatar": None,
    "original_photo": None,
    "selected_style": None,
    "generation_time": None,
    "avatar_history": [],
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =========================================================
# LOAD MODEL
# The model is cached between Streamlit reruns.
# Float32 is used to avoid half-precision decoding issues.
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        use_safetensors=True,
    )

    pipe = pipe.to(device)

    # Keep VAE calculations in float32.
    pipe.vae.to(dtype=torch.float32)
    pipe.vae.config.force_upcast = True

    try:
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
    except Exception:
        pass

    pipe.set_progress_bar_config(disable=True)

    return pipe, device

# =========================================================
# PREPARE PHOTO
# =========================================================

def prepare_photo(uploaded_file):
    photo = Image.open(uploaded_file)
    photo = ImageOps.exif_transpose(photo).convert("RGB")

    width, height = photo.size
    side = min(width, height)

    left = (width - side) // 2
    top = (height - side) // 2

    photo = photo.crop(
        (left, top, left + side, top + side)
    )

    photo = photo.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS,
    )

    return photo


def image_to_bytes(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def image_is_black(image):
    grayscale = image.convert("L")
    minimum, maximum = grayscale.getextrema()

    # Treat a uniformly near-black image as a failed result.
    return maximum < 8

# =========================================================
# GENERATE AI AVATAR
# =========================================================

def generate_avatar(
    original_image,
    style,
    extra_details,
    strength,
    steps,
    seed,
):
    pipe, device = load_model()

    prompt = STYLES[style]

    if extra_details.strip():
        prompt += ", " + extra_details.strip()

    prompt += (
        ", centered head and shoulders portrait, "
        "clearly visible face, natural bright lighting, "
        "detailed eyes, vibrant colors, clean composition, "
        "high quality digital artwork"
    )

    image = original_image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS,
    )

    generator = torch.Generator(
        device=device
    ).manual_seed(int(seed))

    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=image,
            strength=float(strength),
            guidance_scale=5.0,
            num_inference_steps=int(steps),
            generator=generator,
        )

    avatar = result.images[0].convert("RGB")

    if image_is_black(avatar):
        raise RuntimeError(
            "The model returned an almost-black image. "
            "Check the model files and installed PyTorch and "
            "Diffusers versions. Restart the app and try again."
        )

    return avatar

# =========================================================
# THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        135deg, #f5f3ff, #eff6ff, #fff1f2
    );
}

.hero {
    padding: 28px;
    border-radius: 22px;
    background: linear-gradient(
        120deg, #312e81, #7c3aed, #be185d
    );
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: 2.3rem;
}

.hero p {
    color: #f3e8ff;
    font-size: 1.05rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.96);
    border-radius: 18px;
}

.stButton > button,
.stDownloadButton > button {
    min-height: 44px;
    border-radius: 10px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🎨 Avatar Creator AI</h1>
    <p>
        Transform your photo into an AI-generated character.
        Upload, customize, generate, and download.
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# MAIN LAYOUT
# =========================================================

left, right = st.columns(
    [1, 1.15],
    gap="large",
)

# =========================================================
# LEFT PANEL
# =========================================================

with left:
    with st.container(border=True):
        st.subheader("① Upload your photo")

        uploaded_file = st.file_uploader(
            "Choose your photograph",
            type=["jpg", "jpeg", "png"],
            help="Choose a clear photograph with one visible face.",
        )

        original_image = None

        if uploaded_file is not None:
            try:
                original_image = prepare_photo(uploaded_file)

                st.image(
                    original_image,
                    caption="Your original photo",
                    use_container_width=True,
                )

            except Exception as error:
                st.error(f"Could not read photo: {error}")

        st.divider()
        st.subheader("② Customize your avatar")

        style = st.selectbox(
            "Choose avatar style",
            list(STYLES.keys()),
        )

        extra_details = st.text_input(
            "Additional details (optional)",
            placeholder="Example: blue hoodie, purple background",
        )

        strength = st.slider(
            "Transformation strength",
            min_value=0.45,
            max_value=0.85,
            value=0.65,
            step=0.05,
            help=(
                "Higher values change the photo more, "
                "but may reduce resemblance."
            ),
        )

        steps = st.slider(
            "AI generation steps",
            min_value=5,
            max_value=20,
            value=10,
            step=1,
            help="Fewer steps are generally faster.",
        )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2147483647,
            value=42,
            step=1,
        )

        generate_button = st.button(
            "✨ Generate AI Avatar",
            type="primary",
            use_container_width=True,
            disabled=original_image is None,
        )

        st.caption(
            "Uses a local model after download. "
            "No Hugging Face API token is required."
        )

# =========================================================
# GENERATION ACTION
# =========================================================

if generate_button and original_image is not None:
    try:
        with st.spinner(
            "Loading the AI model if needed and generating your avatar..."
        ):
            generated_image = generate_avatar(
                original_image=original_image,
                style=style,
                extra_details=extra_details,
                strength=strength,
                steps=steps,
                seed=int(seed),
            )

            generated_bytes = image_to_bytes(generated_image)
            original_bytes = image_to_bytes(original_image)

            st.session_state.generated_avatar = generated_bytes
            st.session_state.original_photo = original_bytes
            st.session_state.selected_style = style
            st.session_state.generation_time = (
                datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            )

            st.session_state.avatar_history.insert(
                0,
                {
                    "image": generated_bytes,
                    "style": style,
                    "seed": int(seed),
                },
            )

            st.session_state.avatar_history = (
                st.session_state.avatar_history[:8]
            )

        st.success("Your AI avatar has been generated!")

    except Exception as error:
        st.session_state.generated_avatar = None

        st.error("AI generation failed.")
        st.write(
            "The model could not produce a valid avatar. "
            "Check the error details below."
        )
        st.code(str(error))

# =========================================================
# RIGHT PANEL
# =========================================================

with right:
    with st.container(border=True):
        st.subheader("③ Your generated avatar")

        generated_bytes = st.session_state.generated_avatar

        if generated_bytes:
            original_col, avatar_col = st.columns(2)

            with original_col:
                st.image(
                    st.session_state.original_photo,
                    caption="Original photo",
                    use_container_width=True,
                )

            with avatar_col:
                st.image(
                    generated_bytes,
                    caption="AI-generated avatar",
                    use_container_width=True,
                )

            st.success(
                f"Generated style: {st.session_state.selected_style}"
            )

            st.caption(
                f"Created: {st.session_state.generation_time}"
            )

            st.download_button(
                "⬇️ Download AI Avatar",
                data=generated_bytes,
                file_name="my_ai_avatar.png",
                mime="image/png",
                use_container_width=True,
            )

        else:
            st.markdown("""
            <div style="
                min-height:330px;
                border-radius:16px;
                background:linear-gradient(145deg,#e0e7ff,#ffffff);
                border:1px solid #d9e0ec;
                display:flex;
                align-items:center;
                justify-content:center;
                text-align:center;
                padding:25px;
            ">
                <div>
                    <div style="font-size:4rem;color:#7c3aed;">✦</div>
                    <h3>Your avatar awaits</h3>
                    <p>
                        Upload your photo, choose a style,
                        and click Generate AI Avatar.
                    </p>
                </div>
            </div>
            """, unsafe_allow_html=True)

# =========================================================
# RECENT AVATARS
# =========================================================

st.divider()
st.subheader("🖼️ Recently generated avatars")

history = st.session_state.avatar_history

if history:
    columns = st.columns(min(4, len(history)))

    for index, item in enumerate(history[:4]):
        with columns[index]:
            st.image(
                item["image"],
                caption=f"{item['style']} · Seed {item['seed']}",
                use_container_width=True,
            )
else:
    st.caption(
        "Your generated avatars will appear here during this session."
    )

st.markdown("---")
st.caption("AVATAR CREATOR AI · LOCAL IMAGE-TO-IMAGE DIFFUSION")
