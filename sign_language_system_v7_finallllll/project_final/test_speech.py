#!/usr/bin/env python3
# test_speech.py
# Run standalone to test ONLY speech recognition.
# Usage:  python test_speech.py

import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

from speech_to_text.speech import SpeechListener

print("Speech Recognition Test")
print("Speak into your microphone.  Press Ctrl+C to quit.\n")

listener = SpeechListener()
listener.start()

try:
    while True:
        text = listener.get_latest()
        if text:
            print(f"Heard: \"{text}\"")
        elif listener.error_message:
            print(f"Error: {listener.error_message}")
        time.sleep(0.2)
except KeyboardInterrupt:
    pass
finally:
    listener.stop()
    print("\nDone.")
