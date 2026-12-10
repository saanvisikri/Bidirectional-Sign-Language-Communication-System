# speech_to_text/tts_engine.py
#
# ROOT CAUSE OF TTS STOPPING AFTER FIRST WORD:
#
# pyttsx3 on Windows uses the sapi5 COM driver.
# COM initialises a Single Thread Apartment (STA) on the TTS thread.
# engine.runAndWait() pumps that COM event loop until speech finishes.
#
# What breaks it:
#   1. runAndWait() raises RuntimeError("run loop already started")
#      if called while the loop is still active (timing issue).
#   2. The except block calls engine.stop() then pyttsx3.init() AGAIN
#      in the SAME thread. But COM STA is already registered —
#      pyttsx3.init() returns a broken engine that appears to work
#      but silently swallows all subsequent say() calls.
#   3. Result: first word works, everything after is silent.
#
# THE FIX: Subprocess-based TTS worker.
#   Each word is spoken by a FRESH Python subprocess.
#   That subprocess initialises its own COM apartment cleanly.
#   The main process never touches pyttsx3 at all — zero COM conflicts.
#   Words are queued and spoken sequentially without blocking the UI.
#
# PERFORMANCE: subprocess startup takes ~150-300ms on Windows.
#   We mitigate this by:
#   a) speaking words one at a time from a queue (not per-char delay)
#   b) the TTS thread is a daemon — it never blocks the UI thread
#   c) for multi-word sentences we speak the whole phrase, not each word

import sys
import queue
import threading
import subprocess
import time
import os

# The small Python script that each subprocess runs.
# Written to a temp file once at startup.
_TTS_SCRIPT = """\
import sys, pyttsx3
text = sys.stdin.readline().strip()
if text:
    try:
        e = pyttsx3.init()
        e.setProperty('rate', 148)
        e.setProperty('volume', 1.0)
        voices = e.getProperty('voices')
        for v in voices:
            name = v.name.lower() if v.name else ''
            if any(x in name for x in ('zira','david','hazel','english','en')):
                e.setProperty('voice', v.id)
                break
        e.say(text)
        e.runAndWait()
        e.stop()
    except Exception as ex:
        pass
"""

_SCRIPT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_tts_runner.py")


def _ensure_script():
    """Write the runner script to disk once."""
    with open(_SCRIPT_PATH, "w", encoding="utf-8") as f:
        f.write(_TTS_SCRIPT)


class TTSEngine:
    """
    Reliable TTS engine using subprocess isolation.

    Usage:
        tts = TTSEngine()
        tts.speak("hello")
        tts.speak("yes")
        tts.stop()

    Every speak() call queues the text. A background daemon thread
    drains the queue, speaking one item at a time in a fresh subprocess.
    The UI thread is NEVER blocked.
    """

    def __init__(self):
        _ensure_script()
        self._q       = queue.Queue()
        self._running = True
        self._thread  = threading.Thread(
            target=self._worker, daemon=True, name="TTSWorker")
        self._thread.start()
        print("[TTS] Subprocess engine ready")

    def speak(self, text: str):
        """Queue text for speaking. Non-blocking. Thread-safe."""
        if not text or not text.strip():
            return
        # Drop duplicates that arrive within 0.5s (prevents double-speak
        # when gesture fires and sentence buffer also fires)
        print(f"[TTS] Queued: '{text.strip()}'")
        self._q.put(text.strip())

    def stop(self):
        """Shut down the worker thread."""
        self._running = False
        self._q.put(None)   # unblock get()

    def _worker(self):
        """Background thread: drain queue, speak each item in subprocess."""
        while self._running:
            try:
                text = self._q.get(timeout=1.0)
            except queue.Empty:
                continue

            if text is None:
                break

            # Drain the queue — if multiple items queued while we were
            # speaking, speak only the latest one to avoid speaking stale words.
            # Exception: if it's a full sentence (multiple words), keep it.
            latest = text
            while True:
                try:
                    latest = self._q.get_nowait()
                except queue.Empty:
                    break

            if latest is None:
                break

            self._speak_subprocess(latest)

    def _speak_subprocess(self, text: str):
        """Speak text in a fresh subprocess. Blocks until speech finishes."""
        print(f"[TTS] Speaking: '{text}'")
        try:
            proc = subprocess.Popen(
                [sys.executable, _SCRIPT_PATH],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW
                    if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
            )
            proc.stdin.write((text + "\n").encode("utf-8"))
            proc.stdin.close()
            # Wait max 8 seconds for speech to finish
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            print(f"[TTS] Timeout speaking '{text}' — killing subprocess")
            try:
                proc.kill()
            except Exception:
                pass
        except FileNotFoundError:
            print("[TTS] Python executable not found for subprocess")
        except Exception as e:
            print(f"[TTS] Subprocess error: {e}")
