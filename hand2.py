import cv2
import mediapipe as mp
from gtts import gTTS
import os
from playsound import playsound
import threading

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

actions = {
    2: "berikut adalah proses persiapan menuju PKKMB FEB",
    3: "Aku dari kelompok BADUY",
    4: "perkenalkan",
    6: "Hanif Irza Saputra",
    8: "nama aku",
    10: "halo gays"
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

finger_names = ["jempol", "telunjuk", "tengah", "manis", "kelingking"]
finger_tips = [4, 8, 12, 16, 20]
finger_mcp = [2, 5, 9, 13, 17] 

def count_fingers(handl, label):
    tips_ids = [4, 8, 12, 16, 20]
    fingers = []

    if label == "Right":  
        if handl.landmark[tips_ids[0]].x < handl.landmark[tips_ids[0]-1].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:  
        if handl.landmark[tips_ids[0]].x > handl.landmark[tips_ids[0]-1].x:
            fingers.append(1)
        else:
            fingers.append(0)

    for id in range(1, 5):
        if handl.landmark[tips_ids[id]].y < handl.landmark[tips_ids[id]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers.count(1), fingers

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_BRIGHTNESS, 1.7)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1000)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
cap.set(cv2.CAP_PROP_FPS, 30)
prev_fingers = None

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7) as hands:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        total_fingers = 0
        h, w, _ = frame.shape

        if results.multi_hand_landmarks:
            for hand_index, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                label = handedness.classification[0].label
                finger_count, finger_status = count_fingers(hand_landmarks, label)
                total_fingers += finger_count
                cv2.putText(frame, f"Tangan {label} : {finger_count}", 
                            (10, 30 + hand_index*30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                start_y = 80 + hand_index*120
                for i, tip_id in enumerate([4, 8, 12, 16, 20]):
                    lm = hand_landmarks.landmark[tip_id]
                    x, y, z = int(lm.x * w), int(lm.y * h), round(lm.z, 3)
                    text = f"{finger_names[i]}: ({x},{y},{z})"
                    cv2.putText(frame, text, (10, start_y + i*23), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                for i, lm in enumerate(hand_landmarks.landmark):
                    x, y, z = int(lm.x * w), int(lm.y * h), round(lm.z, 3)
                    cv2.putText(frame, f"{x},{y},{z}", (x + 5, y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
                    cv2.putText(frame, f"TOTAL JARI: {total_fingers}", (240, 45),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                if total_fingers != prev_fingers and total_fingers in actions and not is_playing:
                    speak_google(actions[total_fingers], total_fingers)
                    prev_fingers = total_fingers
                if total_fingers in actions:
                    action_text = actions[total_fingers]
                    cv2.putText(frame, action_text, (240, 80),
                                cv2.FONT_ITALIC, 1, (255, 255, 0), 2)

        cv2.imshow("Hans Camera", frame)

        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
