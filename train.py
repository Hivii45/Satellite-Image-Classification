import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------
# 1️⃣ Load Dataset FIRST
# ----------------------------

dataset_path = "dataset"

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(150,150),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(150,150),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

print("Classes:", train_data.class_indices)
print("Number of classes:", train_data.num_classes)

# ----------------------------
# 2️⃣ Build Model AFTER loading dataset
# ----------------------------

model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),

    # ✅ KEEP IT HERE (LAST LAYER)
    tf.keras.layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(train_data, validation_data=val_data, epochs=5)

model.save("satellite_model.h5")

print("Model Saved Successfully!")
