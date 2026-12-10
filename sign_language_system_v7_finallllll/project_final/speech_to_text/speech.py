# speech_to_text/speech.py
# Listens to the microphone and converts speech to text in a background thread.

import threading
import queue
import speech_recognition as sr


class SpeechListener:
    """
    Runs speech recognition in a background thread so it never blocks the UI.

    Usage:
        listener = SpeechListener()
        listener.start()

        # In your main loop:
        text = listener.get_latest()   # returns str or None
        ...
        listener.stop()
    """

    def __init__(self):
        self.recognizer   = sr.Recognizer()
        self.microphone   = sr.Microphone()

        # Tune these for your environment
        self.recognizer.dynamic_energy_threshold  = True
        self.recognizer.energy_threshold          = 300
        self.recognizer.pause_threshold           = 0.8   # seconds of silence before phrase ends

        self._result_queue   = queue.Queue()
        self._stop_event     = threading.Event()
        self._thread         = None
        self.is_listening    = False
        self.error_message   = ""

    # ──────────────────────────────────────────────────────────────────
    def start(self):
        """Start the background listening thread."""
        if self._thread and self._thread.is_alive():
            return   # already running
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    # ──────────────────────────────────────────────────────────────────
    def stop(self):
        """Signal the background thread to stop."""
        self._stop_event.set()
        self.is_listening = False

    # ──────────────────────────────────────────────────────────────────
    def get_latest(self):
        """
        Return the most recent recognised text (str), or None if nothing new.
        Clears the queue so each result is returned only once.
        """
        latest = None
        while not self._result_queue.empty():
            latest = self._result_queue.get_nowait()
        return latest

    # ──────────────────────────────────────────────────────────────────
    def _listen_loop(self):
        """
        Continuously listen and recognise.  Runs in its own thread.
        Uses Google's free speech recognition (no API key required for
        modest usage – it hits the public Google endpoint).
        """
        with self.microphone as source:
            # Calibrate for ambient noise once at startup (~1 second)
            try:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
            except Exception:
                pass

        while not self._stop_event.is_set():
            try:
                self.is_listening = True
                self.error_message = ""

                with self.microphone as source:
                    # listen() blocks until a phrase is detected or timeout
                    audio = self.recognizer.listen(
                        source,
                        timeout=5,          # wait up to 5 s for speech to start
                        phrase_time_limit=8 # cap phrase at 8 s
                    )

                # Recognise (uses Google free web API)
                text = self.recognizer.recognize_google(audio)
                if text:
                    self._result_queue.put(text.lower())

            except sr.WaitTimeoutError:
                # No speech detected in timeout window – loop again silently
                pass

            except sr.UnknownValueError:
                # Speech detected but couldn't understand it
                self.error_message = "Could not understand audio"

            except sr.RequestError as e:
                # Network / API issue
                self.error_message = f"Speech API error: {e}"

            except Exception as e:
                self.error_message = f"Mic error: {e}"

        self.is_listening = False
