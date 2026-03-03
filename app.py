from flask import Flask, render_template, Response, jsonify, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import cv2
import mediapipe as mp
import joblib
import numpy as np

app = Flask(__name__)
app.secret_key = "signasense_secret"

# ---------------- DATABASE CONFIG ---------------- #

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# ---------------- DATABASE MODELS ---------------- #

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)

class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    gesture = db.Column(db.String(100))
    detection_type = db.Column(db.String(50))   # Live / Upload
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# Create DB
with app.app_context():
    db.create_all()

# ---------------- ML SETUP ---------------- #

model = joblib.load("gesture_model.pkl")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

camera = cv2.VideoCapture(0)
current_gesture = "Detecting..."

# ---------------- CAMERA FUNCTION ---------------- #

def generate_frames():
    global current_gesture

    while True:
        success, frame = camera.read()
        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        gesture = "No Hand Detected"

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y])

                prediction = model.predict([landmarks])
                gesture = prediction[0]

        current_gesture = gesture

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ---------------- ROUTES ---------------- #

@app.route('/')
def home():
    if 'user' in session:
        return render_template("home.html", username=session['user'])
    return redirect(url_for('login'))

@app.route('/live')
def live():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_gesture')
def get_gesture():
    if 'user' in session:
        if current_gesture not in ["Detecting...", "No Hand Detected"]:
            new_entry = History(
                username=session['user'],
                gesture=current_gesture,
                detection_type="Live"
            )
            db.session.add(new_entry)
            db.session.commit()

    return jsonify({"gesture": current_gesture})

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        file = request.files['image']
        image = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(image, cv2.IMREAD_COLOR)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        gesture = "No Hand Detected"

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y])

                prediction = model.predict([landmarks])
                gesture = prediction[0]

        new_entry = History(
            username=session['user'],
            gesture=gesture,
            detection_type="Upload"
        )
        db.session.add(new_entry)
        db.session.commit()

        return render_template("upload.html", prediction=gesture)

    return render_template("upload.html", prediction=None)

# ---------------- HISTORY ---------------- #

@app.route('/history')
def history():
    if 'user' not in session:
        return redirect(url_for('login'))

    records = History.query.filter_by(
        username=session['user']
    ).order_by(History.timestamp.desc()).all()

    total = len(records)

    return render_template("history.html", records=records, total=total)

@app.route('/clear_history')
def clear_history():
    if 'user' not in session:
        return redirect(url_for('login'))

    History.query.filter_by(username=session['user']).delete()
    db.session.commit()

    return redirect(url_for('history'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            return "Username already exists!"

        new_user = User(username=username, password=password)
        db.session.add(new_user)
        db.session.commit()

        return redirect(url_for('login'))

    return render_template("register.html")

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user = User.query.filter_by(
            username=username,
            password=password
        ).first()

        if user:
            session['user'] = username
            return redirect(url_for('home'))

        return "Invalid credentials"

    return render_template("login.html")

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

# ---------------- RUN ---------------- #

if __name__ == "__main__":
    app.run()