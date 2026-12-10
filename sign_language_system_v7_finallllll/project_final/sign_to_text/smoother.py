# sign_to_text/smoother.py
# Lightweight prediction smoother — tuned for speed AND stability.
#
# Previous version was over-engineered:
# - 10-frame vote window was too large (333ms delay at 30fps)
# - 8 stable frames needed = another 267ms delay
# - Total: ~600ms before any gesture confirmed = "takes too long"
#
# New tuning:
# - 6-frame vote window (200ms)
# - 5 stable frames needed (167ms)  
# - Total confirmation time: ~200-370ms — feels instant
# - Cooldown: 1.8s (was 2.5s — still prevents repeats but less frustrating)

import time
from collections import Counter, deque


class PredictionSmoother:
    def __init__(
        self,
        vote_window          = 6,
        stable_frames_needed = 5,
        confidence_threshold = 0.0,  # rule-based always returns 0.9, ML varies
        cooldown_seconds     = 1.8,
    ):
        self._vote_w      = vote_window
        self._stable_need = stable_frames_needed
        self.conf_threshold = confidence_threshold
        self._cooldown    = cooldown_seconds

        self._buf         = deque(maxlen=vote_window)
        self._stable_cnt  = 0
        self._stable_cand = None
        self._last_fired  = {}
        self._hold_fired  = False

    def update(self, word, confidence=1.0):
        """
        word:       str|None raw prediction this frame
        confidence: float 0-1 (pass 1.0 for rule-based)
        Returns confirmed gesture name or None.
        """
        # Confidence gate (skip for rule-based where conf=0.9 always)
        if not word:
            self._buf.append(None)
            self._advance_stable(None)
            return None

        self._buf.append(word)

        # Majority vote over buffer
        non_none = [w for w in self._buf if w is not None]
        if len(non_none) < 2:
            self._advance_stable(None)
            return None

        winner, cnt = Counter(non_none).most_common(1)[0]
        if cnt / len(non_none) < 0.5:
            self._advance_stable(None)
            return None

        # Stable frame gate
        confirmed = self._advance_stable(winner)
        if not confirmed:
            return None

        # Cooldown
        now  = time.monotonic()
        last = self._last_fired.get(confirmed, 0.0)
        if now - last < self._cooldown:
            self._hold_fired = True
            return None

        # Same hold — don't re-fire
        if self._hold_fired:
            return None

        # FIRE
        self._last_fired[confirmed] = now
        self._hold_fired  = True
        self._stable_cnt  = 0
        return confirmed

    def reset(self):
        self._buf.clear()
        self._stable_cnt  = 0
        self._stable_cand = None
        self._hold_fired  = False

    @property
    def stable_count(self):
        return self._stable_cnt

    @property
    def stable_needed(self):
        return self._stable_need

    @property
    def candidate(self):
        return self._stable_cand

    def _advance_stable(self, candidate):
        if candidate != self._stable_cand:
            self._stable_cand = candidate
            self._stable_cnt  = 1
            self._hold_fired  = False   # new candidate resets hold
        else:
            self._stable_cnt += 1

        if self._stable_cnt >= self._stable_need and candidate is not None:
            return candidate
        return None
