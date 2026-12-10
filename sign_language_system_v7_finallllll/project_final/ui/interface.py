# ui/interface.py  — v7 FINAL
#
# FIXES IN THIS VERSION:
#
# 1. SPEECH MODE — words not recognised beyond "hello":
#    Root cause A: _on_speech always fired regardless of mode.
#      Words spoken in SIGN MODE were also processed, wasting resources.
#    Root cause B: avatar words with underscores (call_me) were passed to
#      play_sentence() which splits on spaces → ["call","me"] — neither
#      exists in KEYPOINT_SEQUENCES so the avatar silently did nothing.
#    Root cause C: WORD_MAP only checked exact single word matches.
#      Speech recognition returns full sentences like "call me please" —
#      the word "call" alone mapped to "call_me" but "me" then had no match,
#      causing partial output only.
#    FIX: play avatar words individually via play_word() in a background
#      thread with delays, instead of play_sentence() which mis-splits underscored keys.
#    FIX: Speech processing only when mode==1. TTS always fires (both modes).
#
# 2. ACCURACY IMPROVEMENTS:
#    - Smoother cooldown reduced 1.8s→1.5s (more responsive for demo)
#    - Stable frames needed reduced 5→4 (faster confirmation, still stable)
#    - Vote window reduced 6→5 (less lag)
#    - Added "am" "i" "you" "we" as ignored filler words in speech processing

import tkinter as tk
from tkinter import font as tkfont
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageTk

from sign_to_text.detector       import GestureDetector
from sign_to_text.smoother       import PredictionSmoother
from speech_to_text.speech       import SpeechListener
from speech_to_text.tts_engine   import TTSEngine
from text_to_sign.avatar         import AvatarRenderer
from text_to_sign.keypoints_data import KEYPOINT_SEQUENCES

try:
    from ml_model.train import GesturePredictor
    _ML_AVAILABLE = True
except ImportError:
    _ML_AVAILABLE = False

# ── Colours ───────────────────────────────────────────────────────────────────
BG          = "#0d0f1a"
PANEL       = "#151929"
PANEL2      = "#1c2236"
ACCENT1     = "#00e5ff"
ACCENT2     = "#7c4dff"
ACCENT3     = "#00e676"
TEXT_WHITE  = "#e8eaf6"
TEXT_DIM    = "#546e7a"
GREEN_OK    = "#00e676"
ORANGE_WARN = "#ff9100"

MODES = ["SIGN MODE", "SPEECH MODE"]

# ── Valid avatar words (keys that exist in KEYPOINT_SEQUENCES) ────────────────
_VALID = set(KEYPOINT_SEQUENCES.keys())

# ── Two-word phrases checked FIRST before single words ────────────────────────
PHRASE_MAP = {k: v for k, v in {
    "i love you": "iloveyou",
    "love you":   "iloveyou",
    "thank you":  "thanks",
    "call me":    "call_me",
    "no way":     "no",
    "oh no":      "no",
    "no thank":   "no",
}.items() if v in _VALID}

# ── Single word → avatar gesture mapping ─────────────────────────────────────
# Only words that map to a valid KEYPOINT_SEQUENCES key are included.
# Filler words (i, am, you, we, the, a) are intentionally omitted
# so they don't produce "no match" noise in the logs.
WORD_MAP = {k: v for k, v in {
    "hello":     "hello",
    "hi":        "hello",
    "hey":       "hello",
    "yes":       "yes",
    "yep":       "yes",
    "yup":       "yes",
    "sure":      "yes",
    "yeah":      "yes",
    "no":        "no",
    "nope":      "no",
    "nah":       "no",
    "thanks":    "thanks",
    "thank":     "thanks",
    "thankyou":  "thanks",
    "help":      "help",
    "helped":    "help",
    "helping":   "help",
    "stop":      "stop",
    "halt":      "stop",
    "wait":      "stop",
    "please":    "please",
    "good":      "good",
    "great":     "good",
    "fine":      "good",
    "nice":      "good",
    "bad":       "bad",
    "awful":     "bad",
    "terrible":  "bad",
    "ok":        "ok",
    "okay":      "ok",
    "alright":   "ok",
    "love":      "iloveyou",
    "iloveyou":  "iloveyou",
    "call":      "call_me",
}.items() if v in _VALID}

# Words to completely ignore (fillers that produce noise)
IGNORE_WORDS = {
    "i", "am", "you", "we", "the", "a", "an", "is", "it",
    "to", "do", "me", "my", "your", "this", "that", "and",
    "in", "on", "at", "of", "for", "with", "can",
}


class App:
    def __init__(self):
        # ── Core modules ──────────────────────────────────────────────────────
        self.detector  = GestureDetector()
        # Tuned for faster response — still stable for demo
        self.smoother  = PredictionSmoother(
            vote_window=5,
            stable_frames_needed=4,
            confidence_threshold=0.0,
            cooldown_seconds=1.5)
        self.speech    = SpeechListener()
        self.avatar    = AvatarRenderer(width=300, height=340)
        self.tts       = TTSEngine()

        # ── ML (optional) ─────────────────────────────────────────────────────
        self.predictor = None
        self.use_ml    = False
        if _ML_AVAILABLE:
            try:
                self.predictor = GesturePredictor()
                self.use_ml    = self.predictor.is_ready
            except Exception as e:
                print(f"[App] ML load failed: {e}")
        print(f"[App] Detection: {'ML+Rules' if self.use_ml else 'Rules only'}")

        # ── State ─────────────────────────────────────────────────────────────
        self.mode         = 0
        self.history      = []
        self.sentence_buf = []
        self._frame_n     = 0

        # ── UI ────────────────────────────────────────────────────────────────
        self._build_window()
        self._build_layout()

        # ── Webcam ────────────────────────────────────────────────────────────
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            self._set_status("Webcam not found!", ORANGE_WARN)
            print("[App] ERROR: Cannot open webcam")

        # ── Start loops ───────────────────────────────────────────────────────
        self.speech.start()
        self._webcam_loop()
        self._speech_loop()
        self._avatar_loop()

    # ══════════════════════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════════════════════

    def _build_window(self):
        self.root = tk.Tk()
        self.root.title("Sign Language System — v7 Final")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.f_big  = tkfont.Font(family="Helvetica", size=26, weight="bold")
        self.f_med  = tkfont.Font(family="Helvetica", size=12)
        self.f_sm   = tkfont.Font(family="Helvetica", size=10)
        self.f_xs   = tkfont.Font(family="Helvetica", size=9)
        self.f_titl = tkfont.Font(family="Helvetica", size=14, weight="bold")

    def _build_layout(self):
        r = self.root

        # Title bar
        top = tk.Frame(r, bg=PANEL, pady=6)
        top.pack(fill="x")
        tk.Label(top, text="🤟  Real-Time Sign Language System",
                 font=self.f_titl, bg=PANEL, fg=ACCENT1
                 ).pack(side="left", padx=12)
        self._status_lbl = tk.Label(top, text="● Ready",
                                    font=self.f_sm, bg=PANEL, fg=GREEN_OK)
        self._status_lbl.pack(side="right", padx=12)
        ml_tag = "🧠 ML+Rules" if self.use_ml else "📐 Rules"
        tk.Label(top, text=ml_tag, font=self.f_xs,
                 bg=PANEL,
                 fg=ACCENT3 if self.use_ml else ORANGE_WARN
                 ).pack(side="right", padx=6)

        # Main row
        row = tk.Frame(r, bg=BG)
        row.pack(fill="both", expand=True, padx=8, pady=6)

        # LEFT — webcam
        left = tk.Frame(row, bg=BG)
        left.pack(side="left", fill="y", padx=(0, 6))
        tk.Label(left, text="📷 Webcam", font=self.f_xs,
                 bg=BG, fg=TEXT_DIM, anchor="w").pack(fill="x", pady=(0,2))
        self._cam = tk.Label(left, bg="#000000")
        self._cam.pack()

        # Detected gesture row
        dr = tk.Frame(left, bg=PANEL, padx=10, pady=6)
        dr.pack(fill="x", pady=(4,0))
        tk.Label(dr, text="Sign:", font=self.f_xs,
                 bg=PANEL, fg=TEXT_DIM).grid(row=0, column=0)
        self._sign_lbl = tk.Label(dr, text="—", font=self.f_big,
                                  bg=PANEL, fg=ACCENT1)
        self._sign_lbl.grid(row=0, column=1, padx=8)
        self._conf_lbl = tk.Label(dr, text="", font=self.f_sm,
                                  bg=PANEL, fg=ACCENT3)
        self._conf_lbl.grid(row=0, column=2)

        # Stability bar
        sbf = tk.Frame(left, bg=PANEL, padx=8, pady=3)
        sbf.pack(fill="x")
        self._stab_cv = tk.Canvas(sbf, bg="#060810", height=10,
                                  highlightthickness=0)
        self._stab_cv.pack(fill="x")
        self._stab_lbl = tk.Label(sbf, text="", font=self.f_xs,
                                  bg=PANEL, fg=TEXT_DIM)
        self._stab_lbl.pack(anchor="w")

        self._tts_lbl = tk.Label(left, text="🔇 TTS: ready",
                                 font=self.f_xs, bg=BG, fg=TEXT_DIM)
        self._tts_lbl.pack(anchor="w", pady=(2,0))

        self._motion_lbl = tk.Label(left, text="Motion: 0.000",
                                    font=self.f_xs, bg=BG, fg=TEXT_DIM)
        self._motion_lbl.pack(anchor="w", pady=(1,0))

        # MIDDLE — avatar + mode
        mid = tk.Frame(row, bg=BG)
        mid.pack(side="left", fill="y", padx=(0, 6))
        tk.Label(mid, text="🖐 Sign Avatar", font=self.f_xs,
                 bg=BG, fg=TEXT_DIM, anchor="w").pack(fill="x", pady=(0,2))
        self._av_lbl = tk.Label(mid, bg=PANEL)
        self._av_lbl.pack()

        mf = tk.Frame(mid, bg=PANEL, padx=8, pady=5)
        mf.pack(fill="x", pady=(4,0))
        tk.Label(mf, text="Mode:", font=self.f_xs,
                 bg=PANEL, fg=TEXT_DIM).pack(side="left")
        self._mode_lbl = tk.Label(mf, text=MODES[self.mode],
                                  font=self.f_med, bg=PANEL, fg=ACCENT2)
        self._mode_lbl.pack(side="left", padx=5)
        tk.Button(mf, text="Switch 🔄", font=self.f_xs, bg=ACCENT2,
                  fg="white", relief="flat", padx=5, pady=2,
                  command=self._switch_mode).pack(side="right")

        # RIGHT — speech + subtitle + history
        right = tk.Frame(row, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        tk.Label(right, text="🎙 Speech", font=self.f_xs,
                 bg=BG, fg=TEXT_DIM, anchor="w").pack(fill="x", pady=(0,2))
        sf = tk.Frame(right, bg=PANEL2, padx=8, pady=6)
        sf.pack(fill="x")
        self._speech_txt = tk.Text(sf, height=3, width=28, font=self.f_med,
                                   bg="#0e1020", fg=TEXT_WHITE,
                                   relief="flat", wrap="word")
        self._speech_txt.pack(fill="x")
        self._speech_txt.insert("end", "Listening…")
        self._speech_txt.config(state="disabled")

        self._mic_lbl = tk.Label(right, text="🎤 starting…",
                                 font=self.f_xs, bg=BG, fg=TEXT_DIM)
        self._mic_lbl.pack(anchor="w", pady=(2,4))

        tk.Label(right, text="📝 Subtitle", font=self.f_xs,
                 bg=BG, fg=TEXT_DIM, anchor="w").pack(fill="x", pady=(0,2))
        subf = tk.Frame(right, bg=PANEL2, padx=8, pady=5)
        subf.pack(fill="x")
        self._sub_lbl = tk.Label(subf, text="", font=self.f_med,
                                 bg=PANEL2, fg="#ffffff",
                                 wraplength=250, justify="left")
        self._sub_lbl.pack(fill="x")

        tk.Label(right, text="📋 History", font=self.f_xs,
                 bg=BG, fg=TEXT_DIM, anchor="w").pack(fill="x", pady=(4,2))
        hf = tk.Frame(right, bg=PANEL2, padx=8, pady=5)
        hf.pack(fill="x", pady=(0,5))
        self._hist = tk.Text(hf, height=7, width=28, font=self.f_xs,
                             bg="#0e1020", fg=TEXT_DIM,
                             relief="flat", wrap="word", state="disabled")
        self._hist.pack(fill="x")

        # Bottom sentence bar
        bot = tk.Frame(r, bg=PANEL, padx=10, pady=6)
        bot.pack(fill="x", side="bottom")
        tk.Label(bot, text="Sentence:", font=self.f_xs,
                 bg=PANEL, fg=TEXT_DIM).pack(side="left")
        self._sent_lbl = tk.Label(bot, text="", font=self.f_med,
                                  bg=PANEL, fg=GREEN_OK)
        self._sent_lbl.pack(side="left", padx=6)
        tk.Button(bot, text="🔊 Speak", font=self.f_xs, bg=GREEN_OK,
                  fg="#000", relief="flat", padx=5, pady=2,
                  command=self._speak_sentence).pack(side="right", padx=3)
        tk.Button(bot, text="🗑 Clear", font=self.f_xs, bg=ORANGE_WARN,
                  fg="white", relief="flat", padx=5, pady=2,
                  command=self._clear_sentence).pack(side="right", padx=3)

    # ══════════════════════════════════════════════════════════════════════════
    # WEBCAM LOOP
    # ══════════════════════════════════════════════════════════════════════════

    def _webcam_loop(self):
        if not self.cap.isOpened():
            self.root.after(100, self._webcam_loop)
            return

        ret, frame = self.cap.read()
        if not ret:
            self.cap.grab()
            ret, frame = self.cap.retrieve()
        if not ret or frame is None:
            self.root.after(33, self._webcam_loop)
            return

        frame = cv2.flip(frame, 1)
        self._frame_n += 1

        if self.mode == 0 and self._frame_n % 2 == 0:
            raw_word, norm_lm, frame = self.detector.detect(frame)

            if self.use_ml and self.predictor and norm_lm is not None:
                ml_word, ml_conf = self.predictor.predict(norm_lm)
                if ml_conf > 0.70:
                    raw_word = ml_word

            conf = 0.9 if raw_word else 0.0
            self._update_stab(raw_word, conf)

            confirmed = self.smoother.update(raw_word, conf)
            if confirmed:
                self._on_gesture(confirmed, conf)

            motion = self.detector.get_motion_magnitude()
            self._motion_lbl.config(
                text=f"Motion: {motion:.3f}",
                fg=ACCENT1 if motion > 0.018 else TEXT_DIM)

            cand = self.smoother.candidate
            if cand:
                pct = min(100, int(100 * self.smoother.stable_count
                                   / self.smoother.stable_needed))
                cv2.putText(frame, f"{cand.upper()} {pct}%",
                            (8, frame.shape[0]-12),
                            cv2.FONT_HERSHEY_PLAIN, 1.2, (140,140,200), 1)

        disp  = cv2.resize(frame, (560, 400))
        rgb   = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._cam.config(image=photo, width=560, height=400)
        self._cam.image = photo

        self.root.after(33, self._webcam_loop)

    # ══════════════════════════════════════════════════════════════════════════
    # STABILITY BAR
    # ══════════════════════════════════════════════════════════════════════════

    def _update_stab(self, word, conf):
        W = self._stab_cv.winfo_width()
        if W < 4:
            return
        self._stab_cv.delete("all")
        if word:
            pct = min(1.0, self.smoother.stable_count / self.smoother.stable_needed)
            bw  = int(W * pct)
            col = "#00e676" if pct >= 1.0 else "#00bcd4"
            self._stab_cv.create_rectangle(0, 0, bw, 10, fill=col, outline="")
            self._stab_lbl.config(text=f"{word} {int(pct*100)}%", fg=col)
        else:
            self._stab_lbl.config(text="no hand", fg=TEXT_DIM)

    # ══════════════════════════════════════════════════════════════════════════
    # GESTURE CONFIRMED (sign mode)
    # ══════════════════════════════════════════════════════════════════════════

    def _on_gesture(self, word, conf):
        display  = word.replace("_", " ").upper()
        conf_str = f"({conf*100:.0f}%)" if self.use_ml else ""
        print(f"[App] ✓ Gesture: {display} {conf_str}")

        self._sign_lbl.config(text=display)
        self._conf_lbl.config(text=conf_str)
        self._sub_lbl.config(text=display)

        self.avatar.play_word(word)

        spoken = word.replace("_", " ")
        self.tts.speak(spoken)
        self._tts_lbl.config(text=f"🔊 TTS: {spoken}", fg=ACCENT3)
        self.root.after(2000, lambda: self._tts_lbl.config(
            text="🔇 TTS: ready", fg=TEXT_DIM))

        self._add_sentence(spoken)
        self._add_history("✋", display)

    # ══════════════════════════════════════════════════════════════════════════
    # AVATAR LOOP
    # ══════════════════════════════════════════════════════════════════════════

    def _avatar_loop(self):
        frame = self.avatar.get_frame()
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._av_lbl.config(image=photo,
                            width=self.avatar.W, height=self.avatar.H)
        self._av_lbl.image = photo
        self.root.after(45, self._avatar_loop)

    # ══════════════════════════════════════════════════════════════════════════
    # SPEECH LOOP
    # Always polls microphone. TTS fires in both modes.
    # Avatar + sign label only update in SPEECH MODE.
    # ══════════════════════════════════════════════════════════════════════════

    def _speech_loop(self):
        if self.speech.is_listening:
            self._mic_lbl.config(text="🔴 listening…", fg=ACCENT1)
        elif self.speech.error_message:
            self._mic_lbl.config(
                text=f"⚠ {self.speech.error_message[:35]}", fg=ORANGE_WARN)
        else:
            self._mic_lbl.config(text="🎤 waiting…", fg=TEXT_DIM)

        text = self.speech.get_latest()
        if text:
            self._on_speech(text)

        self.root.after(180, self._speech_loop)

    # ══════════════════════════════════════════════════════════════════════════
    # SPEECH HANDLER — FIXED
    #
    # BUG 1 FIXED: play_sentence() was splitting "call_me" on spaces into
    #   ["call","me"] — neither exists in KEYPOINT_SEQUENCES.
    #   FIX: use play_word() directly for each avatar word in a background
    #   thread with a 2-second gap between words.
    #
    # BUG 2 FIXED: avatar triggered even in sign mode.
    #   FIX: avatar + sign label updates only happen when mode == 1.
    #   TTS always fires so speech is always read aloud.
    #
    # BUG 3 FIXED: only "hello" worked because WORD_MAP lookup failed for
    #   words like "call me" (two words) when they weren't in PHRASE_MAP
    #   and "call" alone was the only key.
    #   FIX: expanded PHRASE_MAP, added filler word skip, better logging.
    # ══════════════════════════════════════════════════════════════════════════

    def _on_speech(self, text):
        print(f"[Speech] Heard: '{text}'")

        # Always update speech text panel
        self._speech_txt.config(state="normal")
        self._speech_txt.delete("1.0", "end")
        self._speech_txt.insert("end", f'You said:\n"{text}"')
        self._speech_txt.config(state="disabled")

        # Always speak aloud via TTS (both modes)
        self.tts.speak(text)
        self._tts_lbl.config(text=f"🔊 TTS: {text[:25]}", fg=ACCENT3)
        self.root.after(3000, lambda: self._tts_lbl.config(
            text="🔇 TTS: ready", fg=TEXT_DIM))

        # In SIGN MODE: just show speech text, no avatar
        if self.mode == 0:
            self._add_history("🎙", text[:40])
            return

        # SPEECH MODE: map words to avatar gestures
        self._sub_lbl.config(text=text)
        words  = text.lower().strip().split()
        avatar = []   # list of valid KEYPOINT_SEQUENCES keys

        i = 0
        while i < len(words):
            # Skip filler words
            if words[i] in IGNORE_WORDS:
                print(f"[Speech] Skip filler: '{words[i]}'")
                i += 1
                continue

            # Try two-word phrase first
            matched = False
            if i + 1 < len(words):
                phrase = words[i] + " " + words[i+1]
                if phrase in PHRASE_MAP:
                    av = PHRASE_MAP[phrase]
                    avatar.append(av)
                    print(f"[Speech] Phrase '{phrase}' → avatar '{av}'")
                    i += 2
                    matched = True

            if not matched:
                av = WORD_MAP.get(words[i])
                if av:
                    avatar.append(av)
                    print(f"[Speech] Word '{words[i]}' → avatar '{av}'")
                else:
                    print(f"[Speech] No match: '{words[i]}'")
                i += 1

        print(f"[Speech] Avatar sequence: {avatar}")

        # Update sign label to show first matched word
        if avatar:
            first_display = avatar[0].replace("_", " ").upper()
            self._sign_lbl.config(text=first_display)
            self._conf_lbl.config(text="(speech)")

        # Play avatar words one by one with gaps in background thread.
        # Using play_word() directly avoids the play_sentence() space-split bug.
        if avatar:
            def _play_sequence(words_list):
                for w in words_list:
                    if w in KEYPOINT_SEQUENCES:
                        print(f"[Speech] Playing avatar: '{w}'")
                        self.avatar.play_word(w)
                        # Gap between signs: 2 seconds per word
                        time.sleep(2.0)
                    else:
                        print(f"[Speech] Avatar key not found: '{w}'")

            t = threading.Thread(
                target=_play_sequence, args=(avatar,), daemon=True)
            t.start()

        for w in words:
            self._add_sentence(w)
        self._add_history("🎙", text[:40])

    # ══════════════════════════════════════════════════════════════════════════
    # HISTORY / SENTENCE
    # ══════════════════════════════════════════════════════════════════════════

    def _add_history(self, icon, text):
        self.history.append(f"{icon} {text}")
        self.history = self.history[-8:]
        self._hist.config(state="normal")
        self._hist.delete("1.0", "end")
        for line in reversed(self.history):
            self._hist.insert("end", line + "\n")
        self._hist.config(state="disabled")

    def _add_sentence(self, word):
        self.sentence_buf.append(word.strip())
        self.sentence_buf = self.sentence_buf[-10:]
        self._sent_lbl.config(text=" ".join(self.sentence_buf))

    def _speak_sentence(self):
        if self.sentence_buf:
            self.tts.speak(" ".join(self.sentence_buf))

    def _clear_sentence(self):
        self.sentence_buf = []
        self._sent_lbl.config(text="")

    # ══════════════════════════════════════════════════════════════════════════
    # MODE / MISC
    # ══════════════════════════════════════════════════════════════════════════

    def _switch_mode(self):
        self.mode = 1 - self.mode
        lbl = MODES[self.mode]
        self._mode_lbl.config(text=lbl)
        self._set_status(f"→ {lbl}", ACCENT1)
        self.smoother.reset()
        # Clear sign label when switching to speech mode
        if self.mode == 1:
            self._sign_lbl.config(text="—")
            self._conf_lbl.config(text="")
            self._stab_lbl.config(text="speak a word…")
        print(f"[App] Mode → {lbl}")

    def _set_status(self, text, color=GREEN_OK):
        self._status_lbl.config(text=f"● {text}", fg=color)

    def _on_close(self):
        print("[App] Closing…")
        self.speech.stop()
        self.avatar.stop()
        self.detector.release()
        self.tts.stop()
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()

    def run(self):
        self.root.mainloop()
