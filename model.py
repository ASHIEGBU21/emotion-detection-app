# model.py
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.optimizers import Adam

# Use a small pretrained model (weights downloaded automatically ~14 MB)
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(96, 96, 3))

# Freeze the base to keep it lightweight
base_model.trainable = False

# Add a small emotion-detection head
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dense(7, activation="softmax")   # 7 emotion classes
])

model.compile(optimizer=Adam(), loss="categorical_crossentropy", metrics=["accuracy"])
model.save("emotion_model.h5")

print("✅ Lightweight pretrained model created and saved as emotion_model.h5")