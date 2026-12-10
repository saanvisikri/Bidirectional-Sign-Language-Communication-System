# Sign Language Communication System

A two-way translator between sign language and speech that runs entirely on your own machine. It uses the webcam to read hand gestures and the microphone to pick up speech. No paid APIs and no extra hardware.

- **Sign to text/speech:** MediaPipe tracks your hand, a set of rules maps finger positions to a word, and the word is shown on screen and read out with pyttsx3.
- **Speech to sign:** your speech is converted to text, and a GIF for each recognised word is played.
- **Sentence bar:** every word from either side gets added to a sentence you can read back out loud.

## Why I built this

Many people who are deaf, hard of hearing or unable to speak find phone and video calls hard, even with the people closest to them. A family member who doesn't know sign language can't follow along, and the person signing ends up relying on typing or on someone to interpret. That gap is what this project is about.

I started with the core problem of getting a computer to understand signs and speech in real time on a normal laptop, with no special hardware and nothing paid. The longer goal is to take it out of its own window and make it useful inside the calls people already make.

## Project layout

```
project/
├── main.py                  entry point
├── generate_assets.py       creates the placeholder GIFs (run once)
├── requirements.txt
├── sign_to_text/
│   ├── detector.py          hand tracking and gesture rules
│   └── utils.py             landmark helpers, finger up/down logic
├── speech_to_text/
│   └── speech.py            microphone listener (runs in a thread)
├── text_to_sign/
│   ├── player.py            loads GIFs and plays them in Tkinter
│   └── assets/              hello.gif, yes.gif, no.gif, ...
├── ui/
│   └── interface.py         Tkinter window and event wiring
├── test_gesture.py
├── test_speech.py
└── test_gif.py
```

## Setup

You need Python 3.10 or 3.11. When installing on Windows, tick "Add Python to PATH".

1. Open the `project/` folder in VS Code and open a terminal.

2. Make and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # macOS / Linux
   ```

3. Install the packages:

   ```bash
   pip install --upgrade pip
   pip install opencv-python mediapipe numpy pyttsx3 SpeechRecognition Pillow
   ```

4. PyAudio is needed for the microphone and is the one that usually causes trouble.

   Windows:
   ```bash
   pip install pyaudio
   # if that fails
   pip install pipwin
   pipwin install pyaudio
   ```

   macOS:
   ```bash
   brew install portaudio
   pip install pyaudio
   ```

   Ubuntu/Debian:
   ```bash
   sudo apt-get install python3-pyaudio portaudio19-dev
   pip install pyaudio
   ```

5. Generate the GIFs (only needed the first time):

   ```bash
   python generate_assets.py
   ```

6. Run it:

   ```bash
   python main.py
   ```

If you would rather install exact versions, use `requirements.txt`:

```
opencv-python==4.9.0.80
mediapipe==0.10.11
numpy==1.26.4
pyttsx3==2.90
SpeechRecognition==3.10.4
Pillow==10.3.0
pyaudio==0.2.14
```

## Using it

**Sign mode (default).** Sit facing the webcam in decent light and hold a gesture steady in front of it. Once it has been recognised for 8 frames in a row, the word shows up and is spoken.

**Speech mode.** Press "Switch Mode", then talk. Your words appear in the speech panel and the matching sign GIFs play.

**Sentence bar.** Detected words collect at the bottom. "Speak Sentence" reads the whole thing out, and "Clear" empties it.

## Gestures

| Gesture | Word |
|---|---|
| Open palm, all five fingers out | hello |
| Closed fist | no |
| Thumb up, other fingers curled | yes |
| Thumb and index up | help |
| Four fingers up, thumb tucked in | stop |
| Index and middle up (V) | thanks |
| Only middle finger up | please |
| Index, middle and ring up | good |
| Only pinky up | bad |
| Thumb and index in a circle, other three up | ok |
| Thumb, index and pinky up | i love you |
| Thumb and pinky up | call me |

Detection works best when:
- the light is even and there is no window behind you
- your hand is about 30 to 60 cm from the camera
- your palm faces the camera
- you keep the gesture still for a moment

## Testing the parts separately

```bash
python test_gesture.py    # webcam and gesture detection only
python test_speech.py     # microphone and speech recognition only
python test_gif.py        # GIF playback only
```

## Using real ASL GIFs

The generated GIFs are just coloured placeholders. To swap in real ones, find the sign on a site like https://www.signingsavvy.com/, https://www.handspeak.com/ or https://asl.ms/, save the GIF, and drop it into `text_to_sign/assets/` with the same file name (for example `hello.gif`).

## Troubleshooting

**`No module named 'cv2'` or `'mediapipe'`**: install the missing package with pip (`opencv-python` or `mediapipe`).

**`OSError: [Errno -9996] Invalid input device`**: your mic isn't set as the default input. Check the sound settings. On Linux, install `portaudio19-dev` and reinstall pyaudio.

**Webcam not found**: close anything else that might be using it (Zoom, Teams). If you have more than one camera, change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in `ui/interface.py`.

**Speech recognition returns nothing**: the Google speech service needs an internet connection, so check that first. Then try speaking closer to the mic with less background noise.

**GIFs not showing**: run `python generate_assets.py` again.

## How it fits together

```
Webcam -> OpenCV -> MediaPipe landmarks -> gesture rules -> word -> pyttsx3 (speech) + sentence bar

Microphone -> SpeechRecognition (own thread) -> word -> GIF player -> Tkinter UI
```

## Where I want to take it

None of this is built yet. It's the direction I'm working towards.

**A layer on top of everyday calls.** Right now this is a standalone app. I want to turn it into an extension that sits on top of the services people already use, starting with Google Meet in the browser and then looking at WhatsApp calls. The signer would sign as usual, and the other person would see and hear the translated words during the call. In the other direction, what the other person says would show up as signs.

**A much bigger sign vocabulary.** It currently recognises 12 gestures with hand-written rules. That is fine for a demo but far too small for a real conversation. I plan to expand the dataset a lot and move from rules to a trained model that can handle many more signs.

**Working in poor lighting.** Webcam-based tracking falls apart in dim rooms, which is exactly when people make video calls. I want to look at ways to fix that, such as brightness and contrast correction before tracking, and using depth information so the hand can be separated from the background even when the image is dark. I haven't decided yet whether that would come from a depth camera or from a depth-estimation model running on a normal webcam.

## License

MIT. Free for academic and personal use.
