#!/usr/bin/env python3
# main.py — upgraded entry point for Sign Language System v2

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from ui.interface import App

def main():
    print("=" * 60)
    print("  Sign Language Communication System  v2  —  starting…")
    print("=" * 60)
    print()
    print("MODES:")
    print("  Sign Mode        — webcam gestures → text + speech + avatar")
    print("  Speech Mode      — microphone → text + avatar animation")
    print("  Conversation     — both inputs active simultaneously")
    print()
    print("GESTURES: hello, yes, no, thanks, help, stop,")
    print("          please, good, bad, ok, iloveyou, call_me")
    print()
    print("ML MODEL:")
    if os.path.exists(os.path.join("ml_model", "model.pkl")):
        print("  model.pkl found — using ML predictions with confidence scores")
    else:
        print("  No model trained yet — using rule-based detection")
        print("  To train ML model:")
        print("    python ml_model/train.py collect")
        print("    python ml_model/train.py train")
    print()

    app = App()
    app.run()

if __name__ == "__main__":
    main()
