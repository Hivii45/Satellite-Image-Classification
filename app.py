import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("satellite_model.h5")
class_names = ['Barren', 'Urban', 'Vegetation', 'Water']

st.title("Satellite Image Classification System")

uploaded_file = st.file_uploader("Upload Satellite Image", type=["jpg","png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image")

    img = img.resize((128,128))
    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    st.success(f"Predicted Class: {predicted_class}")
