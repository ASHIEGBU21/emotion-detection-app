from flask import Flask, render_template, Response
from keras.models import load_model
import cv2
import numpy as np
import sqlite3
from database import init_db

app = Flask(__name__)

# Initialize database
init_db()

# Load the trained model
model = load_model("emotion_model.h5")

# Define emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Initialize webcam
camera = cv2.VideoCapture(0)


def save_result(name, image_path, emotion):
    """Save user detection result into database."""
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute("INSERT INTO users (name, image_path, emotion) VALUES (?, ?, ?)",
                   (name, image_path, emotion))
    conn.commit()
    conn.close()


def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y + h, x:x + w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                img_pixels = np.expand_dims(roi_gray, axis=0)
                img_pixels = np.expand_dims(img_pixels, axis=-1)
                img_pixels = img_pixels / 255.0

                predictions = model.predict(img_pixels)
                max_index = np.argmax(predictions[0])
                emotion = emotion_labels[max_index]

                # Draw rectangle & emotion label
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

                # Save result into database
                save_result("Guest", "webcam_frame", emotion)

            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)