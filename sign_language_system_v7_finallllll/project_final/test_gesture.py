#!/usr/bin/env python3
# test_gesture.py
# Run standalone to test ONLY gesture detection (no speech, no GIFs).
# Usage:  python test_gesture.py

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
from sign_to_text.detector import GestureDetector

print("Gesture Detection Test")
print("Press Q to quit")

cap      = cv2.VideoCapture(0)
detector = GestureDetector()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Cannot read webcam")
        break

    frame = cv2.flip(frame, 1)
    word, frame = detector.detect(frame)

    if word:
        label = word.replace("_", " ").upper()
        cv2.putText(frame, label, (30, 60),
                    cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 255, 120), 3)

    cv2.imshow("Gesture Test – press Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.release()
cv2.destroyAllWindows()
print("Done.")
