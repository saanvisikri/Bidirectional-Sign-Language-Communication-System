# text_to_sign/player.py
# Fixed GIF player - properly animates GIFs frame by frame using Pillow.
# Handles single words and sequential word queues.

import os
import threading
import time
from PIL import Image, ImageTk
import tkinter as tk

# ── Word → GIF filename mapping ───────────────────────────────────────────────
WORD_TO_GIF = {
    "hello":     "hello.gif",
    "yes":       "yes.gif",
    "no":        "no.gif",
    "thanks":    "thanks.gif",
    "help":      "help.gif",
    "stop":      "stop.gif",
    "please":    "please.gif",
    "good":      "good.gif",
    "bad":       "bad.gif",
    "ok":        "ok.gif",
    "iloveyou":  "iloveyou.gif",
    "call_me":   "call_me.gif",
    # Speech aliases
    "i love you":  "iloveyou.gif",
    "thank you":   "thanks.gif",
    "okay":        "ok.gif",
    "fine":        "good.gif",
    "hi":          "hello.gif",
    "hey":         "hello.gif",
    "yep":         "yes.gif",
    "yup":         "yes.gif",
    "nah":         "no.gif",
    "nope":        "no.gif",
}

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


class GifPlayer:
    """
    Plays GIF animations inside a Tkinter Label widget.
    - load_gif()     : loads all frames from a .gif file
    - play_word()    : play GIF for one word immediately
    - play_sequence(): play a list of words one after another
    - stop()         : stop animation and show blank
    """

    def __init__(self, label: tk.Label, gif_size=(280, 280)):
        self.label    = label
        self.gif_size = gif_size

        # Animation state
        self._frames       = []      # list of ImageTk.PhotoImage
        self._delays       = []      # delay per frame in ms
        self._frame_idx    = 0
        self._after_id     = None    # ID from label.after() so we can cancel it
        self._current_word = ""

        # Sequence queue: list of words waiting to be played
        self._sequence      = []
        self._seq_lock      = threading.Lock()
        self._seq_thread    = None

        # Blank placeholder
        self._blank = self._make_blank()
        self._show_image(self._blank)

    # ── Public API ─────────────────────────────────────────────────────────────

    def play_word(self, word: str):
        """
        Look up word, load its GIF, and start animating immediately.
        Safe to call from any thread.
        """
        word = word.lower().strip()
        gif_name = WORD_TO_GIF.get(word)

        if not gif_name:
            print(f"[GifPlayer] No GIF mapping for word: '{word}'")
            return

        gif_path = os.path.join(ASSETS_DIR, gif_name)

        if not os.path.exists(gif_path):
            print(f"[GifPlayer] File not found: {gif_path}")
            # Show word as text fallback
            self.label.after(0, lambda: self.label.config(
                image="", text=f"[{word.upper()}]",
                font=("Helvetica", 22, "bold"), fg="#00e5ff", bg="#151929"
            ))
            return

        print(f"[GifPlayer] Playing GIF: {gif_name}")
        frames, delays = self._load_gif(gif_path)

        if not frames:
            print(f"[GifPlayer] Could not load frames from: {gif_path}")
            return

        # Schedule the animation start on the Tkinter main thread
        self.label.after(0, self._start_animation, frames, delays, word)

    def play_sequence(self, words: list):
        """
        Play GIFs for a list of words one after another.
        Each word plays for (sum of its frame delays * loops) or at least 2 seconds.
        Runs in a background thread so it never blocks the UI.
        """
        if not words:
            return

        print(f"[GifPlayer] Starting sequence: {words}")

        # Cancel any existing sequence thread
        with self._seq_lock:
            self._sequence = list(words)

        t = threading.Thread(target=self._sequence_worker, daemon=True)
        t.start()

    def stop(self):
        """Stop animation and show blank placeholder."""
        if self._after_id:
            try:
                self.label.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self._frames = []
        self._show_image(self._blank)

    # ── Internal animation engine ──────────────────────────────────────────────

    def _start_animation(self, frames, delays, word):
        """
        Called on the Tkinter main thread.
        Cancels any running animation and starts the new one.
        """
        # Cancel previous animation
        if self._after_id:
            try:
                self.label.after_cancel(self._after_id)
            except Exception:
                pass

        self._frames    = frames
        self._delays    = delays
        self._frame_idx = 0
        self._current_word = word
        self._animate_frame()

    def _animate_frame(self):
        """
        Show the current frame, then schedule the next one.
        This is the core animation loop — runs entirely on the Tkinter main thread
        using after() so it NEVER blocks the UI.
        """
        if not self._frames:
            return

        idx = self._frame_idx % len(self._frames)
        self._show_image(self._frames[idx])

        delay_ms = self._delays[idx] if self._delays else 100
        # Clamp delay: at least 40ms (25fps max), at most 500ms
        delay_ms = max(40, min(delay_ms, 500))

        self._frame_idx += 1

        # Schedule next frame on Tkinter main thread
        self._after_id = self.label.after(delay_ms, self._animate_frame)

    def _sequence_worker(self):
        """
        Background thread that plays words one by one.
        For each word: triggers play_word(), then waits for the GIF duration.
        """
        with self._seq_lock:
            words = list(self._sequence)

        for word in words:
            self.play_word(word)

            # Wait long enough for the GIF to play through ~2 loops (min 2s)
            gif_name = WORD_TO_GIF.get(word.lower().strip())
            if gif_name:
                gif_path = os.path.join(ASSETS_DIR, gif_name)
                try:
                    img = Image.open(gif_path)
                    n_frames  = getattr(img, "n_frames", 10)
                    frame_dur = img.info.get("duration", 100) / 1000.0
                    wait_time = max(2.0, n_frames * frame_dur * 2)
                except Exception:
                    wait_time = 2.0
            else:
                wait_time = 2.0

            print(f"[GifPlayer] Waiting {wait_time:.1f}s for word: {word}")
            time.sleep(wait_time)

        print("[GifPlayer] Sequence complete.")

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _load_gif(self, path):
        """
        Load every frame of a GIF into a list of ImageTk.PhotoImage objects.
        Returns (frames_list, delays_list).
        """
        frames = []
        delays = []
        w, h   = self.gif_size

        try:
            img      = Image.open(path)
            n_frames = getattr(img, "n_frames", 1)
            print(f"[GifPlayer] Loading {n_frames} frames from {os.path.basename(path)}")

            for i in range(n_frames):
                img.seek(i)
                frame   = img.copy().convert("RGBA").resize((w, h), Image.LANCZOS)
                photo   = ImageTk.PhotoImage(frame)
                frames.append(photo)

                raw_delay = img.info.get("duration", 100)
                delays.append(int(raw_delay))

        except EOFError:
            pass   # normal — means we've read all frames
        except Exception as e:
            print(f"[GifPlayer] Error loading {path}: {e}")
            return [], []

        print(f"[GifPlayer] Loaded {len(frames)} frames OK")
        return frames, delays

    def _show_image(self, photo):
        """Update the label with a PhotoImage (must be called on main thread)."""
        try:
            self.label.config(image=photo, text="", bg="#151929")
            self.label.image = photo   # IMPORTANT: prevent garbage collection
        except Exception as e:
            print(f"[GifPlayer] Label update error: {e}")

    def _make_blank(self):
        """Create a small dark placeholder image."""
        w, h  = self.gif_size
        blank = Image.new("RGBA", (w, h), (21, 25, 41, 255))
        return ImageTk.PhotoImage(blank)
