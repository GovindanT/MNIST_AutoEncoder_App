import io
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "denoising_intelligence_file.h5"

st.set_page_config(
    page_title="MNIST Denoising Autoencoder",
    page_icon="🧠",
    layout="wide",
)

@st.cache_resource
def load_denoising_model():
    """Load the trained Keras model once and reuse it between reruns."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Place it in the same folder as app.py."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def preprocess_image(uploaded_file):
    """Convert an uploaded image to the model's 28x28 grayscale input."""
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("L")
    image = ImageOps.fit(image, (28, 28), method=Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array.reshape(1, 28, 28, 1)


def add_gaussian_noise(clean_image, noise_level, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=clean_image.shape).astype(np.float32)
    noisy = clean_image + noise_level * noise
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


st.title("🧠 MNIST Image Denoising with a Convolutional Autoencoder")
st.write(
    "Upload a handwritten-digit image, add Gaussian noise, and let the "
    "trained convolutional autoencoder reconstruct a cleaner version."
)

with st.sidebar:
    st.header("Experiment settings")
    noise_level = st.slider(
        "Gaussian noise level",
        min_value=0.0,
        max_value=0.8,
        value=0.30,
        step=0.05,
        help="This follows the notebook's approach: image + noise_level × Gaussian noise.",
    )
    seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
    st.caption("The notebook used a noise level of 0.30.")

uploaded_file = st.file_uploader(
    "Upload an image (PNG, JPG, or JPEG)",
    type=["png", "jpg", "jpeg"],
    help="The image will be converted to grayscale and resized to 28 × 28 pixels.",
)

st.info(
    "For best results, upload a clear, centered handwritten digit on a plain "
    "background. The model was trained on MNIST: 28 × 28 grayscale digit images."
)

if uploaded_file is not None:
    try:
        clean = preprocess_image(uploaded_file)
        noisy = add_gaussian_noise(clean, float(noise_level), int(seed))

        with st.spinner("Loading model and reconstructing image..."):
            model = load_denoising_model()
            prediction = model.predict(noisy, verbose=0)

        if prediction.shape[1:] != (28, 28, 1):
            st.error(
                f"Unexpected model output shape: {prediction.shape}. "
                "Expected (batch, 28, 28, 1)."
            )
            st.stop()

        # The model's final ReLU can produce values above 1. Clip only for display.
        reconstructed = np.clip(prediction[0, :, :, 0], 0.0, 1.0)
        clean_display = clean[0, :, :, 0]
        noisy_display = noisy[0, :, :, 0]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("Input image")
            st.image(clean_display, clamp=True, use_container_width=True)
        with col2:
            st.subheader("Noisy image")
            st.image(noisy_display, clamp=True, use_container_width=True)
        with col3:
            st.subheader("Denoised output")
            st.image(reconstructed, clamp=True, use_container_width=True)

        st.success("Reconstruction completed.")
        st.caption(
            "Note: the uploaded image is resized to 28 × 28. "
            "The model is trained on MNIST digits, so results on other image "
            "types may be poor. The first panel is the resized input, not a "
            "ground-truth clean target for arbitrary uploads."
        )

        comparison = np.concatenate(
            [clean_display, noisy_display, reconstructed], axis=1
        )
        buffer = io.BytesIO()
        Image.fromarray((comparison * 255).astype(np.uint8)).save(buffer, format="PNG")
        st.download_button(
            "Download image comparison",
            data=buffer.getvalue(),
            file_name="mnist_denoising_comparison.png",
            mime="image/png",
        )

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
        st.exception(exc)
else:
    st.markdown("### How to use")
    st.markdown(
        "1. Upload a handwritten digit image.  \n"
        "2. Choose the Gaussian noise level in the sidebar.  \n"
        "3. Compare the input, noisy image, and denoised output."
    )

with st.expander("About the trained model"):
    st.markdown(
        """
        - Dataset: MNIST
        - Input shape: `28 × 28 × 1`
        - Architecture: convolutional encoder and decoder
        - Optimizer: Adam
        - Training loss: mean squared error
        - Training epochs in the supplied notebook: 5
        - Saved model: `denoising_intelligence_file.h5`
        """
    )
