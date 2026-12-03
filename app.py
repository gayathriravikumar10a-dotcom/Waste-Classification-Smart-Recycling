import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
import sys

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_best.keras"

sys.path.insert(0, str(PROJECT_DIR / "src"))
from recycling_guide import get_recycling_recommendation

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

IMAGE_SIZE = (224, 224)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Recycling Waste Classifier",
    page_icon="♻️",
    layout="wide"
)

st.title("♻️ Smart Recycling Waste Classifier")

st.markdown(
    """
    Upload an image of waste to identify its category and receive
    a suitable recycling recommendation.
    """
)

st.divider()

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    st.success("MobileNetV2 model loaded successfully!")
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload Waste Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left_column, right_column = st.columns(2)

    with left_column:
        st.image(
            image,
            caption="Uploaded Waste Image",
            use_container_width=True
        )

    # --------------------------------------------------
    # IMAGE PREPROCESSING
    # --------------------------------------------------

    resized_image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Model already contains MobileNetV2 rescaling.
    # Do not apply preprocess_input again.

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if st.button("Classify Waste", type="primary"):

        with st.spinner("Analyzing image..."):

            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            predicted_index = int(np.argmax(predictions))
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = float(predictions[predicted_index]) * 100

            top_indices = np.argsort(predictions)[::-1][:3]

        # --------------------------------------------------
        # DISPLAY RESULTS
        # --------------------------------------------------

        with right_column:

            st.subheader("Classification Result")

            st.success(
                f"Predicted Category: {predicted_class.title()}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.subheader("Top 3 Predictions")

            for index in top_indices:
                category = CLASS_NAMES[int(index)]
                score = float(predictions[index]) * 100

                st.write(
                    f"**{category.title()}** — {score:.2f}%"
                )

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

        # --------------------------------------------------
        # RECYCLING RECOMMENDATION
        # --------------------------------------------------

        recommendation = get_recycling_recommendation(
            predicted_class
        )

        st.divider()
        st.subheader("♻️ Recycling Recommendation")

        st.info(
            f"**Recommended Action:** {recommendation['action']}"
        )

        st.write(recommendation["instructions"])

        st.caption(
            "Note: Actual recycling eligibility depends on local "
            "collection rules and available facilities."
        )

else:
    st.info("Upload an image to begin waste classification.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Developed using TensorFlow, MobileNetV2 and Streamlit | "
    "Smart Recycling Project"
)
