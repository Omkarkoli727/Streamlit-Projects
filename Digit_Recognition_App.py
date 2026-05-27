import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
import os

st.set_page_config(
    page_title="Digit Recognition App",
    page_icon="✍️",
    layout="centered"
)

MODEL_PATH = "mnist_model.h5"

@st.cache_resource
def load_or_train_model():

    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train / 255.0
    x_test = x_test / 255.0

    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    model = tf.keras.models.Sequential([

        tf.keras.layers.Conv2D(
            32,
            (3,3),
            activation='relu',
            input_shape=(28,28,1)
        ),

        tf.keras.layers.MaxPooling2D(2,2),

        tf.keras.layers.Conv2D(
            64,
            (3,3),
            activation='relu'
        ),

        tf.keras.layers.MaxPooling2D(2,2),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation='relu'
        ),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            10,
            activation='softmax'
        )
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    with st.spinner("Training model for first time..."):
        model.fit(
            x_train,
            y_train,
            epochs=3,
            validation_data=(x_test, y_test),
            verbose=1
        )

    model.save(MODEL_PATH)

    return model

model = load_or_train_model()

st.title("✍️ Handwritten Digit Recognition")
st.write("Draw a digit or upload an image")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=12,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas"
)

uploaded_file = st.file_uploader(
    "Upload Digit Image",
    type=["png", "jpg", "jpeg"]
)

def preprocess_image(img):

    img = img.convert('L')

    img = img.resize((28, 28))

    img = np.array(img)

    img = 255 - img

    img = img / 255.0

    img = img.reshape(1, 28, 28, 1)

    return img

image = None

if (
    canvas_result.image_data is not None and
    np.sum(canvas_result.image_data) > 0
):
    image = Image.fromarray(
        canvas_result.image_data.astype('uint8')
    )

if uploaded_file is not None:
    image = Image.open(uploaded_file)

if image is not None:

    st.image(
        image,
        caption="Input Image",
        width=150
    )

    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image)

    predicted_digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    st.subheader(f"Predicted Digit: {predicted_digit}")

    st.success(f"Confidence: {confidence:.2f}%")

    st.subheader("Prediction Probabilities")

    probabilities = prediction[0]

    st.bar_chart(probabilities)

else:
    st.info("Draw a digit or upload an image to start prediction.")