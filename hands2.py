import cv2
import mediapipe as mp
from gtts import gTTS
import os
from playsound import playsound
import threading

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

actions = {
    5: "Halo Gays",
    2: "perkenalkan aku Hans (Hanif Irza Saputra)",
    3: "Aku dari kelompok BADUY",
    4: "aku dari prodi AKUNTANSI",
    1: "berikut adalah proses persiapan menuju PKKMB FEB"
}

if not os.path.exists("voice_cache"):
    os.makedirs("voice_cache")

is_playing = False
lock = threading.Lock()

def speak_google(text, index):
    global is_playing
    filename = f"voice_cache/{index}.mp3"
    if not os.path.exists(filename):
        tts = gTTS(text=text, lang="id")
        tts.save(filename)

    def _play():
        global is_playing
        with lock:
            is_playing = True
        try:
            playsound(filename)
        finally:
            with lock:
                is_playing = False

    threading.Thread(target=_play, daemon=True).start()

def count_fingers(handl):
    tips_ids = [4, 8, 12, 16, 20]
    fingers = []

    # ibu jari
    if handl.landmark[tips_ids[0]].x < handl.landmark[tips_ids[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # jari telunjuk sampai kelingking
    for id in range(1, 5):
        if handl.landmark[tips_ids[id]].y < handl.landmark[tips_ids[id]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1000)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
cap.set(cv2.CAP_PROP_FPS, 30)
prev_fingers = None

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                finger_count = count_fingers(hand_landmarks)

                if finger_count != prev_fingers and finger_count in actions and not is_playing:
                    speak_google(actions[finger_count], finger_count)
                    prev_fingers = finger_count

        cv2.imshow("kamera", frame)

        if cv2.waitKey(5) & 0xFF == 27: 
            break

cap.release()
cv2.destroyAllWindows()
