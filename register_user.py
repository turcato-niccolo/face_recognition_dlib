import cv2
import dlib
import os
import time
import numpy as np
import tkinter as tk
from tkinter import simpledialog

# -------------------- LOAD MODELS --------------------

detector = dlib.get_frontal_face_detector()

sp = dlib.shape_predictor("models/shape_predictor_5_face_landmarks.dat")
facerec = dlib.face_recognition_model_v1(
    "models/dlib_face_recognition_resnet_model_v1.dat"
)

# -------------------- USERNAME INPUT --------------------

root = tk.Tk()
root.withdraw()  # hide main window

username = simpledialog.askstring("User Registration", "Enter username:")

if not username:
    print("No username entered. Exiting.")
    exit()

user_dir = os.path.join("users", username)
os.makedirs(user_dir, exist_ok=True)

print(f"Saving data to: {user_dir}")

# -------------------- CAMERA --------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Starting capture... Look at the camera.")

saved_embeddings = []
count = 0

last_capture_time = 0

while count < 10:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = detector(rgb)

    for face in faces:
        shape = sp(rgb, face)

        # Align face
        face_chip = dlib.get_face_chip(rgb, shape, size=150)

        # Show rectangle
        cv2.rectangle(frame,
                      (face.left(), face.top()),
                      (face.right(), face.bottom()),
                      (0, 255, 0), 2)

        current_time = time.time()

        # Capture every 1 second
        if current_time - last_capture_time >= 1.0:
            filename = os.path.join(user_dir, f"{count}.jpg")

            # Save image
            cv2.imwrite(filename, cv2.cvtColor(face_chip, cv2.COLOR_RGB2BGR))

            # Compute embedding
            face_descriptor = facerec.compute_face_descriptor(face_chip)
            saved_embeddings.append(np.array(face_descriptor))

            print(f"Captured image {count + 1}/10")

            count += 1
            last_capture_time = current_time

        break  # only first face

    cv2.imshow("Register Face", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()

# -------------------- SAVE EMBEDDINGS --------------------

if saved_embeddings:
    embeddings = np.array(saved_embeddings)

    # Save as numpy file
    np.save(os.path.join(user_dir, "embeddings.npy"), embeddings)

    # Also save mean embedding (useful for recognition)
    mean_embedding = np.mean(embeddings, axis=0)
    np.save(os.path.join(user_dir, "mean_embedding.npy"), mean_embedding)

    print("Embeddings saved successfully.")

print("Done.")