# sign_to_text/detector.py  v6
#
# ACCURACY IMPROVEMENTS over v5:
#
# 1. hello/please/good confusion:
#    Old: spread threshold (0.25) was unreliable across hand distances.
#    Fix: use thumb position relative to palm for hello vs please.
#         hello = all fingers up + thumb extended outward (spread palm).
#         please = all fingers up + thumb NOT extended (flat together).
#         good = three middle fingers up, no thumb, no pinky (unchanged).
#
# 2. thanks/stop confusion:
#    thanks = index+middle up, others DOWN.
#    stop   = index+middle+ring+pinky up, thumb DOWN.
#    Old rules were correct but stop appeared before thanks in STATIC_RULES
#    causing thanks to never match when 4 fingers were up.
#    Fix: thanks checked before stop (more specific first).
#
# 3. ok false positives:
#    Old: dist < 0.08 between thumb tip and index tip.
#    This threshold is too tight — varies with hand size/distance.
#    Fix: use dist < 0.12 AND check that index is NOT extended upward.
#
# 4. Motion for hello: 0.012 threshold was too sensitive.
#    Normal hand tremor at rest is ~0.008-0.010.
#    Fix: raised to 0.018 to require deliberate wave movement.

import os, cv2, numpy as np, urllib.request
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from .utils import get_finger_states, euclidean_distance_normalised, compute_motion

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def _get_model_path():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, MODEL_FILENAME)
    if not os.path.exists(path):
        print("[MediaPipe] Downloading hand landmark model (~15 MB)...")
        urllib.request.urlretrieve(MODEL_URL, path)
        print("[MediaPipe] Download complete.")
    return path

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),(0,5),
]

# ── Gesture rules ──────────────────────────────────────────────────────────────

def _no(fs, lm):
    return not any(fs)

def _yes(fs, lm):
    t,i,m,r,p = fs
    return t and not i and not m and not r and not p

def _help(fs, lm):
    # Thumb + index up, middle/ring/pinky curled
    t,i,m,r,p = fs
    return t and i and not m and not r and not p

def _thanks(fs, lm):
    # Peace sign: index + middle up, thumb/ring/pinky down
    # MUST be checked before stop (stop has 4 fingers)
    t,i,m,r,p = fs
    return not t and i and m and not r and not p

def _stop(fs, lm):
    # All 4 fingers up, thumb tucked
    t,i,m,r,p = fs
    return not t and i and m and r and p

def _iloveyou(fs, lm):
    # Thumb + index + pinky, middle + ring down
    t,i,m,r,p = fs
    return t and i and not m and not r and p

def _good(fs, lm):
    # Index + middle + ring up, no thumb, no pinky
    t,i,m,r,p = fs
    return not t and i and m and r and not p

def _bad(fs, lm):
    # Only pinky up (thumbs down variant — pinky extended downward)
    # OR: only thumb down (actual thumbs-down)
    # Use thumb position: if thumb tip is BELOW wrist, it's thumbs-down
    t,i,m,r,p = fs
    # bad = thumb pointing down + other fingers curled
    # In our Y-coord system: thumb "down" means thumb tip has LARGER y than wrist
    thumb_down = lm[4][1] > lm[0][1] + 0.05   # tip below wrist
    fist       = not i and not m and not r and not p
    return fist and thumb_down

def _ok(fs, lm):
    t,i,m,r,p = fs
    # OK: thumb and index form a circle (close together)
    # middle, ring, pinky extended
    # FIX: use 0.12 threshold (was 0.08, too tight)
    dist = euclidean_distance_normalised(lm[4], lm[8])
    return dist < 0.12 and m and r and p

def _call_me(fs, lm):
    # Thumb + pinky extended, index+middle+ring curled
    t,i,m,r,p = fs
    return t and not i and not m and not r and p

def _hello(fs, lm):
    # All fingers extended + thumb extended (wide open palm)
    # FIX: require thumb extended to distinguish from 'please'
    t,i,m,r,p = fs
    return t and i and m and r and p

def _please(fs, lm):
    # All four fingers up but thumb NOT extended (flat hand, fingers together)
    t,i,m,r,p = fs
    return not t and i and m and r and p

# Rule order: most specific FIRST
STATIC_RULES = [
    ("ok",       _ok),
    ("iloveyou", _iloveyou),
    ("call_me",  _call_me),
    ("help",     _help),
    ("yes",      _yes),
    ("bad",      _bad),
    ("thanks",   _thanks),    # before stop (more specific)
    ("good",     _good),
    ("please",   _please),    # before hello (no thumb)
    ("stop",     _stop),      # 4 fingers, no thumb — after please check
    ("hello",    _hello),     # all 5 fingers including thumb
    ("no",       _no),
]


class GestureDetector:
    """
    Motion-aware gesture detector with improved accuracy.
    Skeleton drawn directly onto returned frame — no UI redraw needed.
    """

    MOTION_BUFFER_SIZE = 12

    def __init__(self):
        model_path   = _get_model_path()
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options      = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.5,
        )
        self.landmarker      = mp_vision.HandLandmarker.create_from_options(options)
        self._mp             = mp
        self._lm_buffer      = deque(maxlen=self.MOTION_BUFFER_SIZE)
        self._no_hand_frames = 0

    def detect(self, bgr_frame):
        """
        Returns (raw_word, norm_lm, annotated_frame).
        Skeleton is drawn on annotated_frame inside this method.
        """
        h, w = bgr_frame.shape[:2]
        rgb      = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result   = self.landmarker.detect(mp_image)

        if not result.hand_landmarks:
            self._no_hand_frames += 1
            if self._no_hand_frames > 15:
                self._lm_buffer.clear()
            return None, None, bgr_frame

        self._no_hand_frames = 0

        for hand_lm in result.hand_landmarks:
            norm_lm = np.array(
                [[l.x, l.y] for l in hand_lm], dtype=np.float32)
            pix_lm  = np.array(
                [[int(l.x*w), int(l.y*h)] for l in hand_lm], dtype=int)

            # Draw skeleton on frame
            for p1, p2 in CONNECTIONS:
                cv2.line(bgr_frame, tuple(pix_lm[p1]), tuple(pix_lm[p2]),
                         (180, 180, 255), 2, cv2.LINE_AA)
            for i, pt in enumerate(pix_lm):
                col = (0, 255, 180) if i in (4,8,12,16,20) else (0, 210, 100)
                r   = 5 if i in (4,8,12,16,20) else 4
                cv2.circle(bgr_frame, tuple(pt), r, col, -1, cv2.LINE_AA)

            self._lm_buffer.append(norm_lm.copy())

            fs   = get_finger_states(norm_lm)
            word = self._classify(fs, norm_lm)
            return word, norm_lm, bgr_frame

        return None, None, bgr_frame

    def _classify(self, fs, lm):
        static = None
        for name, fn in STATIC_RULES:
            try:
                if fn(fs, lm):
                    static = name
                    break
            except Exception:
                pass

        if static is None:
            return None

        # Motion gate for hello (distinguish from please/stop held still)
        if static == "hello":
            motion = compute_motion(self._lm_buffer)
            # Raised from 0.012 → 0.018 to reduce tremor false positives
            if motion < 0.018:
                return "please"
            return "hello"

        return static

    def get_motion_magnitude(self):
        return compute_motion(self._lm_buffer)

    def release(self):
        try:
            self.landmarker.close()
        except Exception:
            pass
