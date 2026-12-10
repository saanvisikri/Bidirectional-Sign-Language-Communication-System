# text_to_sign/avatar.py
# Fixed: cached idle frame (no busy-loop redraw), cleaner thread management.

import cv2, numpy as np, threading, time
from .keypoints_data import HAND_CONNECTIONS, get_sequence, REST_POSE

BG_COLOR    = (18, 20, 36)
BONE_COLOR  = (180, 180, 255)
JOINT_COLOR = (0, 230, 110)
TIP_COLOR   = (0, 255, 200)
LABEL_COLOR = (0, 220, 255)
FINGERTIPS  = {4, 8, 12, 16, 20}


class AvatarRenderer:
    def __init__(self, width=300, height=340):
        self.W = width
        self.H = height

        self._lock       = threading.Lock()
        self._idle_frame = self._draw(REST_POSE, "", "")   # cached once
        self._cur_frame  = self._idle_frame.copy()
        self._queue      = []          # words waiting to animate
        self._animating  = False
        self._stop_flag  = False

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def play_word(self, word: str):
        word = word.lower().strip()
        if not word:
            return
        print(f"[Avatar] Queue: '{word}'")
        with self._lock:
            self._queue.append(word)

    def play_sentence(self, sentence: str):
        words = [w for w in sentence.lower().split() if w]
        if not words:
            return
        print(f"[Avatar] Queue sentence: {words}")
        with self._lock:
            self._queue.extend(words)

    def get_frame(self):
        with self._lock:
            return self._cur_frame.copy()

    def stop(self):
        self._stop_flag = True

    def _worker(self):
        while not self._stop_flag:
            # Pick next word
            word = None
            with self._lock:
                if self._queue:
                    word = self._queue.pop(0)

            if word is None:
                # FIX: idle — just sleep, don't redraw every 50ms
                # Only update frame if not already showing idle
                with self._lock:
                    is_idle = np.array_equal(self._cur_frame, self._idle_frame)
                if not is_idle:
                    with self._lock:
                        self._cur_frame = self._idle_frame.copy()
                time.sleep(0.1)   # check queue 10x/sec when idle
                continue

            print(f"[Avatar] Animating: '{word}'")
            self._animating = True
            sequence = get_sequence(word)
            label    = word.replace("_", " ").upper()

            for i, pose in enumerate(sequence):
                if self._stop_flag:
                    break

                next_pose = sequence[i+1] if i+1 < len(sequence) else None

                if next_pose:
                    # 3 sub-frames between keyframes for smooth animation
                    for sub in range(3):
                        t      = sub / 3.0
                        interp = _lerp(pose, next_pose, t)
                        frame  = self._draw(interp, label, f"{i+1}/{len(sequence)}")
                        with self._lock:
                            self._cur_frame = frame
                        time.sleep(0.05)
                else:
                    frame = self._draw(pose, label, "")
                    with self._lock:
                        self._cur_frame = frame
                    time.sleep(0.05)

            # Hold final pose briefly
            time.sleep(0.3)
            self._animating = False

    def _draw(self, pose, label, sublabel):
        canvas = np.full((self.H, self.W, 3), BG_COLOR, dtype=np.uint8)

        pad_l, pad_r = 35, 35
        pad_t, pad_b = 50, 18
        dw = self.W - pad_l - pad_r
        dh = self.H - pad_t - pad_b

        def px(nx, ny):
            return (int(pad_l + nx * dw), int(pad_t + ny * dh))

        pts = [px(p[0], p[1]) for p in pose]

        # Palm fill
        palm_pts = np.array([pts[i] for i in [0,5,9,13,17]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, palm_pts, (28, 34, 58))

        # Bones
        for p1, p2 in HAND_CONNECTIONS:
            if p1 < len(pts) and p2 < len(pts):
                cv2.line(canvas, pts[p1], pts[p2], BONE_COLOR, 3, cv2.LINE_AA)

        # Joints
        for i, pt in enumerate(pts):
            if i in FINGERTIPS:
                cv2.circle(canvas, pt, 9, TIP_COLOR, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 10, (255,255,255), 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, pt, 6, JOINT_COLOR, -1, cv2.LINE_AA)

        # Label
        if label:
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.70, 2)
            tx = (self.W - tw) // 2
            cv2.rectangle(canvas, (tx-8, 6), (tx+tw+8, 38), (28,38,72), -1)
            cv2.putText(canvas, label, (tx, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.70, LABEL_COLOR, 2, cv2.LINE_AA)

        if sublabel:
            cv2.putText(canvas, sublabel, (6, self.H-6),
                        cv2.FONT_HERSHEY_PLAIN, 0.9, (60,60,100), 1)

        return canvas


def _lerp(a, b, t):
    return [[a[i][0]*(1-t)+b[i][0]*t, a[i][1]*(1-t)+b[i][1]*t]
            for i in range(len(a))]
