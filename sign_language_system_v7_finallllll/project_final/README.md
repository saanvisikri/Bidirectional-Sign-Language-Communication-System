# 🤟 Real-Time Bidirectional Sign Language Communication System

A complete, locally-running system that bridges sign language and spoken language using
your webcam and microphone — no paid APIs, no external hardware.

---

## 📁 Project Structure

```
project/
├── main.py                    ← Run this to start everything
├── generate_assets.py         ← Run once to create GIF animations
├── requirements.txt
├── README.md
│
├── sign_to_text/
│   ├── __init__.py
│   ├── detector.py            ← MediaPipe hand tracking + gesture rules
│   └── utils.py               ← Landmark helpers, finger state logic
│
├── speech_to_text/
│   ├── __init__.py
│   └── speech.py              ← Background microphone listener (threading)
│
├── text_to_sign/
│   ├── __init__.py
│   ├── player.py              ← GIF loader + Tkinter animation player
│   └── assets/                ← GIF files (auto-generated or real ASL GIFs)
│       ├── hello.gif
│       ├── yes.gif
│       ├── no.gif
│       ├── thanks.gif
│       ├── help.gif
│       ├── stop.gif
│       ├── please.gif
│       ├── good.gif
│       ├── bad.gif
│       ├── ok.gif
│       ├── iloveyou.gif
│       └── call_me.gif
│
├── ui/
│   ├── __init__.py
│   └── interface.py           ← Tkinter window, layout, event wiring
│
├── test_gesture.py            ← Test gesture detection alone
├── test_speech.py             ← Test speech recognition alone
└── test_gif.py                ← Test GIF playback alone
```

---

## ⚙️ Setup Instructions (Step by Step)

### Step 1 — Install Python 3.10 or 3.11

Download from https://www.python.org/downloads/  
Make sure you tick **"Add Python to PATH"** during installation.

Verify:
```bash
python --version   # should print Python 3.10.x or 3.11.x
```

### Step 2 — Open the project folder in VS Code

1. Open VS Code
2. `File → Open Folder` → select the `project/` folder
3. Open the built-in terminal: `` Ctrl + ` ``

### Step 3 — Create a virtual environment

```bash
python -m venv venv
```

Activate it:
- **Windows:**  `venv\Scripts\activate`
- **macOS/Linux:**  `source venv/bin/activate`

You should see `(venv)` at the start of your prompt.

### Step 4 — Install dependencies

```bash
pip install --upgrade pip
pip install opencv-python mediapipe numpy pyttsx3 SpeechRecognition Pillow
```

#### Installing PyAudio (needed for microphone):

**Windows:**
```bash
pip install pyaudio
```
If that fails:
```bash
pip install pipwin
pipwin install pyaudio
```

**macOS:**
```bash
brew install portaudio
pip install pyaudio
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install python3-pyaudio portaudio19-dev
pip install pyaudio
```

### Step 5 — Generate GIF assets

```bash
python generate_assets.py
```

This creates animated placeholder GIFs in `text_to_sign/assets/`.  
You can replace them later with real ASL GIFs (see "Upgrading GIFs" below).

### Step 6 — Run the project!

```bash
python main.py
```

---

## 🎮 How to Use

### Sign Mode (default)
1. Sit facing your webcam with good lighting
2. Hold your hand up so it's clearly visible
3. Make one of the gestures listed below
4. Hold the gesture steady for ~0.5 seconds
5. The word appears on screen and is spoken aloud

### Speech Mode
1. Click **"Switch Mode"** button
2. Speak clearly into your microphone
3. Your words appear in the speech panel
4. Matching sign GIFs play automatically

### Sentence Builder
- Every detected word (gesture or speech) is added to the sentence bar at the bottom
- Click **"Speak Sentence"** to hear the whole sentence read aloud
- Click **"Clear"** to start a new sentence

---

## 🤚 Gesture Reference

| Gesture | Word Detected |
|---------|--------------|
| Open palm (all 5 fingers out) | **hello** |
| Closed fist | **no** |
| Thumb up, other fingers curled | **yes** |
| Thumb + index up | **help** |
| Four fingers up, thumb in | **stop** |
| Index + middle up (peace/V) | **thanks** |
| Only middle finger up | **please** |
| Index + middle + ring up | **good** |
| Only pinky up | **bad** |
| Thumb+index circle + middle/ring/pinky up | **ok** |
| Thumb + index + pinky up | **i love you** |
| Thumb + pinky up | **call me** |

### Tips for better detection:
- Use good, even lighting (avoid backlight from a window)
- Keep your hand 30–60 cm from the webcam
- Face the camera with your palm toward it
- Hold the gesture steady; it needs 8 consecutive frames to confirm

---

## 🧪 Testing Individual Modules

Test only gesture detection (no speech, no GIFs):
```bash
python test_gesture.py
```

Test only speech recognition:
```bash
python test_speech.py
```

Test only GIF playback:
```bash
python test_gif.py
```

---

## 🖼 Upgrading to Real ASL GIFs

The auto-generated GIFs are coloured placeholders.  Replace them with real sign language animations:

1. Visit https://www.signingsavvy.com/ and search for each word
2. Use a browser GIF downloader extension to save the animation
3. Save the file as e.g. `hello.gif` in `text_to_sign/assets/`

Or download free ASL GIFs from:
- https://www.handspeak.com/
- https://asl.ms/

---

## 🐛 Common Errors & Fixes

### `ModuleNotFoundError: No module named 'cv2'`
```bash
pip install opencv-python
```

### `ModuleNotFoundError: No module named 'mediapipe'`
```bash
pip install mediapipe
```

### `OSError: [Errno -9996] Invalid input device` (microphone)
- Check your microphone is connected and set as default input in Windows/macOS sound settings
- On Linux: `sudo apt-get install portaudio19-dev && pip install pyaudio`

### `No webcam found`
- Make sure no other app (Zoom, Teams) is using the webcam
- Change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in `ui/interface.py` line if you have multiple cameras

### Speech recognition returns nothing
- Check your internet connection (Google Speech API requires internet)
- Speak louder/clearer, closer to the mic
- Reduce background noise

### GIFs not showing
```bash
python generate_assets.py   # re-run to regenerate
```

### `RuntimeError: main thread is not in main loop` (macOS)
Add this at the very top of `main.py`:
```python
import matplotlib
matplotlib.use('TkAgg')
```

---

## 📦 requirements.txt

```
opencv-python==4.9.0.80
mediapipe==0.10.11
numpy==1.26.4
pyttsx3==2.90
SpeechRecognition==3.10.4
Pillow==10.3.0
pyaudio==0.2.14
```

---

## 🏗 Architecture Overview

```
┌─────────────┐    landmarks    ┌──────────────┐   word    ┌─────────┐
│  Webcam     │ ─────────────→ │ GestureDetec │ ────────→ │   TTS   │
│ (OpenCV)    │                 │ (MediaPipe)  │           │(pyttsx3)│
└─────────────┘                 └──────────────┘           └─────────┘
                                       │ word
                                       ↓
┌─────────────┐    audio        ┌──────────────┐   word    ┌─────────┐
│ Microphone  │ ─────────────→ │SpeechListener│ ────────→ │GifPlayer│
│(SpeechRecog)│                 │  (threaded)  │           │(Pillow) │
└─────────────┘                 └──────────────┘           └─────────┘
                                                                 │
                                                                 ↓
                                                         ┌──────────────┐
                                                         │  Tkinter UI  │
                                                         │  (interface) │
                                                         └──────────────┘
```

---

## 📄 License
MIT — free for academic and personal use.
