import cv2
from tensorflow.keras.models import load_model
import numpy as np

# Load your trained model
model = load_model("emotion_model.h5")

# Emotion labels
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Open webcam
cap = cv2.VideoCapture(1)

while True:
    success, frame = cap.read()
    if not success:
        break

    # Convert to grayscale (optional)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Load face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = frame[y:y + h, x:x + w]
        roi = cv2.resize(roi, (96, 96))
        roi = roi / 255.0
        roi = np.expand_dims(roi, axis=0)

        # Predict emotion
        pred = model.predict(roi)
        emotion = emotions[np.argmax(pred)]

        # Draw rectangle & emotion text
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show the webcam feed
    cv2.imshow('Emotion Detection', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()