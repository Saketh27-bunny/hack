import cv2
import numpy as np
import threading
import pygame

fire_reported = 0
alarm_status = False

def play_audio():
    pygame.mixer.init()
    pygame.mixer.music.load("C:/Users/msake/OneDrive/Desktop/hack1/hack/Alarm.mp3")
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        continue

# Use live webcam (0 for default webcam)
video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1000, 600))
    blur = cv2.GaussianBlur(frame, (15, 15), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # Fire-like color range in HSV (yellowish)
    lower = np.array([22, 50, 50], dtype='uint8')
    upper = np.array([35, 255, 255], dtype='uint8')

    mask = cv2.inRange(hsv, lower, upper)
    output = cv2.bitwise_and(frame, frame, mask=mask)

    number_of_total = cv2.countNonZero(mask)
    if number_of_total > 2000:
        fire_reported += 1

    cv2.imshow("Live Fire Detection", output)

    if fire_reported >= 1 and not alarm_status:
        threading.Thread(target=play_audio).start()
        alarm_status = True

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
