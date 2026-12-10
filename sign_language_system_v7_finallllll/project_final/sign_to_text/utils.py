# sign_to_text/utils.py
# REWRITTEN: finger detection now uses tip-vs-pip Y coordinate comparison.
# This is the MediaPipe standard approach and is far more reliable than
# wrist-distance, which gave false positives for pinky/ring fingers.
#
# ROOT CAUSE OF call_me→yes confusion:
#   Wrist-distance method: pinky tip can appear far from wrist even when curled
#   sideways, causing pinky=True when it should be False.
#   This broke call_me (needs pinky=True) and iloveyou (needs middle+ring=False).
#
# FIX: tip.y < pip.y means finger points UP (smaller y = higher on screen).
# For thumb we use x-axis comparison since thumb moves sideways.

import numpy as np


def finger_extended_by_angle(lm, tip_id, pip_id, dip_id=None):
    """
    A finger is extended if its tip is ABOVE its PIP joint in image space.
    (y increases downward, so smaller y = higher = extended)
    
    Uses a margin of 0.02 in normalised coords to avoid borderline flicker.
    lm: (21,2) normalised numpy array.
    """
    tip_y = lm[tip_id][1]
    pip_y = lm[pip_id][1]
    # Tip must be meaningfully above PIP (0.02 = ~2% of frame height)
    return tip_y < pip_y - 0.02


def thumb_extended(lm):
    """
    Thumb detection using horizontal x-distance.
    For a right hand facing camera: thumb tip (4) should be to the LEFT of
    thumb IP (3), meaning a smaller x value.
    We also verify the thumb tip is away from index MCP (5).
    lm: (21,2) normalised numpy array.
    """
    # Method 1: thumb tip farther from palm centre than thumb IP
    palm_center = np.mean(lm[[0, 5, 9, 13, 17]], axis=0)
    tip_d = np.linalg.norm(lm[4] - palm_center)
    ip_d  = np.linalg.norm(lm[3] - palm_center)
    
    # Method 2: tip not too close to index base (avoids fist false positive)
    tip_to_index = np.linalg.norm(lm[4] - lm[5])
    
    return tip_d > ip_d * 1.1 and tip_to_index > 0.05


def get_finger_states(lm):
    """
    Returns [thumb, index, middle, ring, pinky] — True = extended.
    Uses Y-coordinate comparison for fingers (reliable for any hand distance).
    Uses palm-center distance for thumb (moves horizontally).
    lm: (21,2) normalised numpy array.
    """
    thumb  = thumb_extended(lm)
    index  = finger_extended_by_angle(lm, 8,  6)
    middle = finger_extended_by_angle(lm, 12, 10)
    ring   = finger_extended_by_angle(lm, 16, 14)
    pinky  = finger_extended_by_angle(lm, 20, 18)
    return [thumb, index, middle, ring, pinky]


def euclidean_distance_normalised(p1, p2):
    """Distance between two normalised landmark points."""
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def extract_features(norm_lm):
    """
    Convert normalised (21,2) landmark array into 63-dim feature vector.
    42 relative coords + 21 wrist distances.
    Must match training feature extraction exactly.
    """
    wrist     = norm_lm[0]
    relative  = (norm_lm - wrist).flatten()
    distances = np.linalg.norm(norm_lm - wrist, axis=1)
    return np.concatenate([relative, distances]).astype(np.float32)


def compute_motion(lm_buffer):
    """
    Compute motion magnitude from a deque of recent landmark arrays.
    Returns float: mean displacement of all landmarks between first and last frame.
    Used for motion-aware gesture detection (hello wave, call_me shake).
    lm_buffer: list/deque of (21,2) arrays, oldest first.
    """
    if len(lm_buffer) < 2:
        return 0.0
    first = np.array(lm_buffer[0])
    last  = np.array(lm_buffer[-1])
    return float(np.mean(np.linalg.norm(last - first, axis=1)))


def wrist_velocity(lm_buffer):
    """
    Horizontal velocity of wrist across recent frames.
    Positive = moving right, negative = moving left.
    Used to detect waving motion for 'hello'.
    """
    if len(lm_buffer) < 2:
        return 0.0
    return float(lm_buffer[-1][0][0] - lm_buffer[0][0][0])
