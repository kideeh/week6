# main.py
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os

# 1️⃣ Prepare data (use a small simulated dataset)
train_data_dir = "dataset/train"
val_data_dir = "dataset/val"

# Create folders & dummy images if not exist
os.makedirs(train_data_dir + "/recyclable", exist_ok=True)
os.makedirs(train_data_dir + "/non_recyclable", exist_ok=True)
os.makedirs(val_data_dir + "/recyclable", exist_ok=True)
os.makedirs(val_data_dir + "/non_recyclable", exist_ok=True)

# 2️⃣ Image data generator
train_gen = ImageDataGenerator(rescale=1.0/255)
val_gen = ImageDataGenerator(rescale=1.0/255)

train_data = train_gen.flow_from_directory(
    train_data_dir,
    target_size=(64, 64),
    batch_size=8,
    class_mode='binary'
)

val_data = val_gen.flow_from_directory(
    val_data_dir,
    target_size=(64, 64),
    batch_size=8,
    class_mode='binary'
)

# 3️⃣ Define a lightweight CNN
model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

# 4️⃣ Compile
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 5️⃣ Train
history = model.fit(train_data, validation_data=val_data, epochs=5)

# 6️⃣ Evaluate
loss, acc = model.evaluate(val_data)
print(f"\nValidation Accuracy: {acc*100:.2f}%")

# 7️⃣ Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite model
with open("recycle_classifier.tflite", "wb") as f:
    f.write(tflite_model)

print("\n✅ Model converted and saved as recycle_classifier.tflite")

# 8️⃣ Run inference simulation
interpreter = tf.lite.Interpreter(model_path="recycle_classifier.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Dummy test image (random noise)
test_img = np.random.rand(1, 64, 64, 3).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], test_img)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])
prediction = "Recyclable" if output[0][0] > 0.5 else "Non-Recyclable"
print(f"♻️  Inference Prediction: {prediction}")
