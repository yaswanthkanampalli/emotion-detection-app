from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
from PIL import Image
import io

app = FastAPI()

# Allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# NOTE_POINT : “ALL COMMENTED CODE, IS CNN USED TO TRAIN MODEL LATER UPGRADED TO MOBILENETV2 NETWORK”


# Load model
# model = tf.keras.models.load_model("../models/emotion_model.keras")
model = tf.keras.models.load_model("best_model.keras")

# Class labels (must match training order)
classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# def preprocess_image(image):
#     image = image.convert("L")          # grayscale
#     image = image.resize((48, 48))      # match training size

#     img_array = np.array(image)
#     img_array = img_array / 255.0       # normalize

#     img_array = img_array.reshape(1, 48, 48, 1)
#     return img_array

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((96,96))

    img_array = np.array(image)
    img_array = img_array / 255.0

    img_array = img_array.reshape(1,96,96,3)

    return img_array


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    image = Image.open(io.BytesIO(contents))

    processed = preprocess_image(image)

    prediction = model.predict(processed)[0]

    class_index = int(np.argmax(prediction))

    return {
        "emotion": classes[class_index],
        "confidence": float(prediction[class_index])
    }