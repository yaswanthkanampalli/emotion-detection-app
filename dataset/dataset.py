import tensorflow as tf
import numpy as np
import os
from tensorflow.keras import layers, regularizers, Model
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATASET_PATH

BASE_PATH = Path(DATASET_PATH)

traindata_set = BASE_PATH/"train"
testdata_set = BASE_PATH/"test"

# NOTE_POINT : “ALL COMMENTED CODE, IS CNN USED TO TRAIN MODEL LATER UPGRADED TO MOBILENETV2 NETWORK”


traindata = tf.keras.preprocessing.image_dataset_from_directory(
    traindata_set,
    image_size = (96,96),
    # image_size = (48, 48),
    # color_mode = "grayscale",
    batch_size=32
)

testdata = tf.keras.preprocessing.image_dataset_from_directory(
    testdata_set,
    image_size =(96,96),
#     image_size = (48, 48),
#     color_mode = "grayscale",
    batch_size=32
)
print(traindata.class_names)

traindata = traindata.map(lambda x, y: (x/255.0, y))
testdata = testdata.map(lambda x, y: (x/255.0, y))

# data_augmentation = tf.keras.Sequential([
#     layers.RandomFlip("horizontal"),
#     layers.RandomRotation(0.1),
#     layers.RandomZoom(0.1),
# ])

# model = tf.keras.Sequential([
#     # data_augmentation,
#     layers.Conv2D(32,(3,3), padding='same', activation='relu', input_shape = (48,48,1)),
#     layers.BatchNormalization(),
#     layers.MaxPooling2D(),
#     layers.Dropout(0.2),

#     layers.Conv2D(64,(3,3), activation='relu'),
#     layers.BatchNormalization(),
#     layers.MaxPooling2D(),
#     layers.Dropout(0.2),

#     layers.Conv2D(128,(3,3), activation='relu'),
#     layers.BatchNormalization(),
#     layers.MaxPooling2D(),
#     layers.Dropout(0.2),

#     layers.GlobalAveragePooling2D(),

#     layers.Dense(256, activation='relu',kernel_regularizer=regularizers.l2(0.001)),
#     layers.Dropout(0.4),
#     layers.Dense(7, activation='softmax')

# ])


# model.compile(
#     optimizer = tf.keras.optimizers.Adam(learning_rate=0.001),
#     loss = 'sparse_categorical_crossentropy',
#     metrics = ['accuracy']
# )

# early_stop = tf.keras.callbacks.EarlyStopping(
#     monitor='val_loss',
#     patience=3,
#     restore_best_weights=True
# )

# model.fit(
#     traindata,
#     validation_data = testdata,
#     epochs = 10,
#     callbacks = [early_stop]
# )

# model.evaluate(testdata)

# model.save("../models/emotion_model.keras")

IMG_SIZE = 96

base_model = tf.keras.applications.MobileNetV2(
    input_shape = (IMG_SIZE, IMG_SIZE, 3),
    include_top = False,
    weights = "imagenet"
)

# freeze basemodel 

base_model.trainable = True

# frreze early layers, train last layers only

for layer in base_model.layers[:50]:
    layer.trainable = False

inputs = layers.Input(shape = (IMG_SIZE, IMG_SIZE, 3))

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

x = data_augmentation(inputs)

x = base_model(x, training = False)
x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)

x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.4)(x)

outputs = layers.Dense(7, activation="softmax")(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate =1e-4),
    loss = "sparse_categorical_crossentropy",
    metrics = ["accuracy"]
)

def preprocess_image(image):
    image =image.convert("RGB")
    image = image.resize((96,96))
    img = np.array(image) / 255.0
    img = img.reshape(1,96,96,3)

    return img


early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    mode='min'
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "best_model.keras",
    monitor="val_loss",
    save_best_only=True
)


history = model.fit(    
    traindata,
    validation_data=testdata,
    epochs = 20,
    callbacks=[early_stop, checkpoint]
)

model.save("models/emotion_mobilenetv2.keras")