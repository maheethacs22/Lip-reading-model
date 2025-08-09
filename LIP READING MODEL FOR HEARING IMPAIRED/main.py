from flask import Flask, render_template, request, redirect, url_for, flash
import os
import cv2
import numpy as np
import dlib
import imutils
from imutils import face_utils
from tensorflow.keras.preprocessing import image
from keras.models import load_model
from gtts import gTTS
from statistics import mode

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'supersecretkey'  # Required for using flash messages

# Define project paths relative to the current file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
AUDIO_FOLDER = os.path.join(BASE_DIR, 'static', 'audio')
IMAGE_FOLDER = os.path.join(BASE_DIR, 'static', 'img')
FRAME_FOLDER = os.path.join(BASE_DIR, 'static', 'frames')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['AUDIO_FOLDER'] = AUDIO_FOLDER

# Ensure necessary directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)
os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(FRAME_FOLDER, exist_ok=True)

# Load the pre-trained model
model = load_model(os.path.join(BASE_DIR, 'trained_model.h5'))
classes = ['Hi', 'How Are You', 'Thank You']  # Extend this list based on your model

# Helper function to extract frames from a video
def to_frames(vid, saved_path):
    vidcap = cv2.VideoCapture(vid)
    success, image = vidcap.read()
    count = 0
    while success:
        if image is not None:
            cv2.imwrite(os.path.join(saved_path, f'frame_{count}.jpg'), image)
        success, image = vidcap.read()
        count += 1

# Helper function for mouth detection and image saving
def mouth_detection(shape_predictor, img, saved_name, saved_path):
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(shape_predictor)
    image = cv2.imread(img)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 1)

    for (i, rect) in enumerate(rects):
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        for (name, (i, j)) in face_utils.FACIAL_LANDMARKS_IDXS.items():
            if name == 'mouth':
                (x, y, w, h) = cv2.boundingRect(np.array([shape[i:j]]))
                roi = image[y-12:y + h + 12, x-5:x + w + 5]
                roi = imutils.resize(roi, width=125, inter=cv2.INTER_CUBIC)
                cv2.imwrite(os.path.join(saved_path, saved_name), roi)

# Helper function for image classification
def predict_image(filename, model):
    img_ = image.load_img(filename, target_size=(227, 227))
    img_array = image.img_to_array(img_)
    img_processed = np.expand_dims(img_array, axis=0)
    img_processed /= 255.0
    prediction = model.predict(img_processed)
    index = np.argmax(prediction)
    return classes[index]

# Helper function to convert text to speech and save as an audio file
def speech(text, output_path=os.path.join(AUDIO_FOLDER, "result.mp3")):
    myobj = gTTS(text=text, lang='en', slow=False)
    myobj.save(output_path)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Check if video file is provided
        if 'video' not in request.files:
            flash("No file part in the request.")
            return redirect(request.url)

        video = request.files['video']
        
        if video.filename == '':
            flash("No selected file.")
            return redirect(request.url)

        if video:
            video_path = os.path.join(UPLOAD_FOLDER, video.filename)
            video.save(video_path)

            try:
                # Extract frames from video
                to_frames(video_path, IMAGE_FOLDER)
                frame_dir = FRAME_FOLDER
                os.makedirs(frame_dir, exist_ok=True)

                # Mouth detection on frames
                shape_predictor_path = os.path.join(BASE_DIR, 'shape_predictor_68_face_landmarks.dat')
                if not os.path.exists(shape_predictor_path):
                    flash("Shape predictor file is missing!")
                    return redirect(request.url)

                for file in os.listdir(IMAGE_FOLDER):
                    file_path = os.path.join(IMAGE_FOLDER, file)
                    mouth_detection(shape_predictor_path, file_path, file, frame_dir)

                # Classify each frame and get the most common prediction
                result = []
                for i in os.listdir(frame_dir):
                    if i.endswith('.jpg'):  # Ensure only image files are processed
                        result.append(predict_image(os.path.join(frame_dir, i), model))

                most_common_word = mode(result)
                audio_path = os.path.join(AUDIO_FOLDER, "result.mp3")
                speech(most_common_word, audio_path)

                # Return result to template
                return render_template("index.html", audio_path="static/audio/result.mp3", word=most_common_word)

            except Exception as e:
                flash(f"An error occurred: {e}")
                return redirect(request.url)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
