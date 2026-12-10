# text_to_sign/keypoints_data.py
# Hand pose keypoint sequences for the 2D avatar.
#
# COORDINATE SYSTEM:
#   x: 0.0 = left edge,  1.0 = right edge
#   y: 0.0 = TOP,        1.0 = BOTTOM  (screen coords, y increases downward)
#
# So a finger pointing UP has its tip at a SMALLER y than its base.
# Wrist sits near y=0.85 (bottom of canvas), fingertips near y=0.15 (top).
#
# Landmark indices (MediaPipe order):
#   0=wrist
#   1=thumb_cmc, 2=thumb_mcp, 3=thumb_ip,  4=thumb_tip
#   5=index_mcp, 6=index_pip, 7=index_dip, 8=index_tip
#   9=mid_mcp,  10=mid_pip,  11=mid_dip,  12=mid_tip
#  13=ring_mcp, 14=ring_pip, 15=ring_dip, 16=ring_tip
#  17=pinky_mcp,18=pinky_pip,19=pinky_dip,20=pinky_tip

import math

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),(0,5),
]

# ─────────────────────────────────────────────────────────────────────────────
# BASE POSES
# Each pose = 21 [x, y] pairs, normalised 0..1
# ─────────────────────────────────────────────────────────────────────────────

def _fist():
    """All fingers curled tight."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.40, 0.74],  # 1  thumb cmc
        [0.34, 0.66],  # 2  thumb mcp
        [0.34, 0.60],  # 3  thumb ip  (curled over)
        [0.38, 0.56],  # 4  thumb tip (resting on index)
        [0.46, 0.65],  # 5  index mcp
        [0.45, 0.58],  # 6  index pip (curled)
        [0.45, 0.54],  # 7  index dip
        [0.45, 0.51],  # 8  index tip
        [0.50, 0.64],  # 9  middle mcp
        [0.50, 0.57],  # 10 middle pip
        [0.50, 0.53],  # 11 middle dip
        [0.50, 0.50],  # 12 middle tip
        [0.54, 0.65],  # 13 ring mcp
        [0.54, 0.58],  # 14 ring pip
        [0.54, 0.54],  # 15 ring dip
        [0.54, 0.51],  # 16 ring tip
        [0.58, 0.67],  # 17 pinky mcp
        [0.59, 0.62],  # 18 pinky pip
        [0.60, 0.58],  # 19 pinky dip
        [0.61, 0.55],  # 20 pinky tip
    ]

def _open_palm():
    """All 5 fingers fully extended upward — HELLO."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.37, 0.76],  # 1  thumb cmc
        [0.28, 0.65],  # 2  thumb mcp
        [0.22, 0.54],  # 3  thumb ip
        [0.17, 0.44],  # 4  thumb tip (out to left)
        [0.44, 0.64],  # 5  index mcp
        [0.41, 0.48],  # 6  index pip
        [0.40, 0.35],  # 7  index dip
        [0.39, 0.22],  # 8  index tip (pointing up)
        [0.50, 0.62],  # 9  middle mcp
        [0.50, 0.46],  # 10 middle pip
        [0.50, 0.33],  # 11 middle dip
        [0.50, 0.20],  # 12 middle tip (pointing up)
        [0.56, 0.63],  # 13 ring mcp
        [0.57, 0.48],  # 14 ring pip
        [0.58, 0.35],  # 15 ring dip
        [0.59, 0.23],  # 16 ring tip (pointing up)
        [0.62, 0.66],  # 17 pinky mcp
        [0.64, 0.53],  # 18 pinky pip
        [0.66, 0.43],  # 19 pinky dip
        [0.68, 0.34],  # 20 pinky tip (pointing up)
    ]

def _thumbs_up():
    """Thumb up, all other fingers curled — YES."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.40, 0.72],  # 1  thumb cmc
        [0.33, 0.58],  # 2  thumb mcp
        [0.27, 0.44],  # 3  thumb ip
        [0.23, 0.30],  # 4  thumb tip (pointing up-left)
        [0.48, 0.68],  # 5  index mcp
        [0.47, 0.63],  # 6  index pip (curled)
        [0.47, 0.60],  # 7  index dip
        [0.47, 0.57],  # 8  index tip
        [0.52, 0.67],  # 9  middle mcp
        [0.52, 0.62],  # 10 middle pip
        [0.52, 0.59],  # 11 middle dip
        [0.52, 0.56],  # 12 middle tip
        [0.56, 0.68],  # 13 ring mcp
        [0.56, 0.63],  # 14 ring pip
        [0.56, 0.60],  # 15 ring dip
        [0.56, 0.57],  # 16 ring tip
        [0.60, 0.70],  # 17 pinky mcp
        [0.61, 0.66],  # 18 pinky pip
        [0.62, 0.63],  # 19 pinky dip
        [0.63, 0.61],  # 20 pinky tip
    ]

def _thumbs_down():
    """Thumb pointing down — BAD."""
    return [
        [0.50, 0.20],  # 0  wrist (at top now, hand inverted)
        [0.40, 0.32],  # 1  thumb cmc
        [0.33, 0.46],  # 2  thumb mcp
        [0.27, 0.60],  # 3  thumb ip
        [0.23, 0.74],  # 4  thumb tip (pointing down)
        [0.48, 0.36],  # 5  index mcp
        [0.47, 0.41],  # 6  index pip (curled)
        [0.47, 0.44],  # 7  index dip
        [0.47, 0.47],  # 8  index tip
        [0.52, 0.37],  # 9  middle mcp
        [0.52, 0.42],  # 10 middle pip
        [0.52, 0.45],  # 11 middle dip
        [0.52, 0.48],  # 12 middle tip
        [0.56, 0.36],  # 13 ring mcp
        [0.56, 0.41],  # 14 ring pip
        [0.56, 0.44],  # 15 ring dip
        [0.56, 0.47],  # 16 ring tip
        [0.60, 0.34],  # 17 pinky mcp
        [0.61, 0.38],  # 18 pinky pip
        [0.62, 0.41],  # 19 pinky dip
        [0.63, 0.44],  # 20 pinky tip
    ]

def _peace():
    """Index + middle up, ring + pinky + thumb curled — THANKS / PEACE."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.38, 0.76],  # 1  thumb cmc
        [0.32, 0.68],  # 2  thumb mcp
        [0.30, 0.62],  # 3  thumb ip
        [0.30, 0.57],  # 4  thumb tip (slightly out)
        [0.44, 0.64],  # 5  index mcp
        [0.42, 0.48],  # 6  index pip
        [0.41, 0.35],  # 7  index dip
        [0.40, 0.22],  # 8  index tip (UP)
        [0.50, 0.62],  # 9  middle mcp
        [0.50, 0.46],  # 10 middle pip
        [0.50, 0.33],  # 11 middle dip
        [0.50, 0.20],  # 12 middle tip (UP)
        [0.56, 0.64],  # 13 ring mcp
        [0.57, 0.60],  # 14 ring pip (curled)
        [0.58, 0.57],  # 15 ring dip
        [0.58, 0.54],  # 16 ring tip
        [0.62, 0.66],  # 17 pinky mcp
        [0.63, 0.63],  # 18 pinky pip (curled)
        [0.64, 0.61],  # 19 pinky dip
        [0.65, 0.59],  # 20 pinky tip
    ]

def _stop_flat():
    """Flat open hand, palm facing forward — STOP."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.36, 0.76],  # 1  thumb cmc
        [0.28, 0.67],  # 2  thumb mcp
        [0.23, 0.59],  # 3  thumb ip
        [0.19, 0.51],  # 4  thumb tip
        [0.44, 0.62],  # 5  index mcp
        [0.42, 0.46],  # 6  index pip
        [0.41, 0.34],  # 7  index dip
        [0.40, 0.22],  # 8  index tip
        [0.50, 0.60],  # 9  middle mcp
        [0.50, 0.44],  # 10 middle pip
        [0.50, 0.32],  # 11 middle dip
        [0.50, 0.20],  # 12 middle tip
        [0.56, 0.61],  # 13 ring mcp
        [0.57, 0.46],  # 14 ring pip
        [0.58, 0.34],  # 15 ring dip
        [0.59, 0.22],  # 16 ring tip
        [0.62, 0.63],  # 17 pinky mcp
        [0.64, 0.51],  # 18 pinky pip
        [0.66, 0.41],  # 19 pinky dip
        [0.67, 0.32],  # 20 pinky tip
    ]

def _ok_sign():
    """Thumb+index circle, middle/ring/pinky up — OK."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.40, 0.74],  # 1  thumb cmc
        [0.35, 0.64],  # 2  thumb mcp
        [0.38, 0.55],  # 3  thumb ip  (bending to meet index)
        [0.43, 0.50],  # 4  thumb tip (touching index tip)
        [0.46, 0.62],  # 5  index mcp
        [0.46, 0.54],  # 6  index pip (bending down)
        [0.45, 0.50],  # 7  index dip
        [0.44, 0.49],  # 8  index tip (touching thumb)
        [0.52, 0.60],  # 9  middle mcp
        [0.52, 0.44],  # 10 middle pip
        [0.52, 0.32],  # 11 middle dip
        [0.52, 0.20],  # 12 middle tip (UP)
        [0.57, 0.62],  # 13 ring mcp
        [0.58, 0.47],  # 14 ring pip
        [0.59, 0.35],  # 15 ring dip
        [0.60, 0.24],  # 16 ring tip (UP)
        [0.62, 0.65],  # 17 pinky mcp
        [0.64, 0.53],  # 18 pinky pip
        [0.66, 0.43],  # 19 pinky dip
        [0.67, 0.34],  # 20 pinky tip (UP)
    ]

def _iloveyou():
    """Thumb + index + pinky extended — ILY."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.38, 0.74],  # 1  thumb cmc
        [0.29, 0.62],  # 2  thumb mcp
        [0.23, 0.50],  # 3  thumb ip
        [0.18, 0.39],  # 4  thumb tip (extended left)
        [0.44, 0.62],  # 5  index mcp
        [0.42, 0.47],  # 6  index pip
        [0.41, 0.35],  # 7  index dip
        [0.40, 0.23],  # 8  index tip (UP)
        [0.50, 0.63],  # 9  middle mcp
        [0.50, 0.59],  # 10 middle pip (curled)
        [0.50, 0.56],  # 11 middle dip
        [0.50, 0.54],  # 12 middle tip
        [0.55, 0.64],  # 13 ring mcp
        [0.55, 0.60],  # 14 ring pip (curled)
        [0.55, 0.57],  # 15 ring dip
        [0.55, 0.55],  # 16 ring tip
        [0.61, 0.65],  # 17 pinky mcp
        [0.64, 0.53],  # 18 pinky pip
        [0.67, 0.43],  # 19 pinky dip
        [0.69, 0.34],  # 20 pinky tip (UP)
    ]

def _call_me():
    """Thumb + pinky extended, others curled — CALL ME."""
    return [
        [0.50, 0.85],  # 0  wrist
        [0.38, 0.74],  # 1  thumb cmc
        [0.29, 0.62],  # 2  thumb mcp
        [0.23, 0.51],  # 3  thumb ip
        [0.18, 0.40],  # 4  thumb tip (extended left)
        [0.46, 0.64],  # 5  index mcp
        [0.46, 0.59],  # 6  index pip (curled)
        [0.46, 0.56],  # 7  index dip
        [0.46, 0.54],  # 8  index tip
        [0.51, 0.63],  # 9  middle mcp
        [0.51, 0.58],  # 10 middle pip (curled)
        [0.51, 0.55],  # 11 middle dip
        [0.51, 0.53],  # 12 middle tip
        [0.55, 0.64],  # 13 ring mcp
        [0.55, 0.59],  # 14 ring pip (curled)
        [0.55, 0.56],  # 15 ring dip
        [0.55, 0.54],  # 16 ring tip
        [0.61, 0.65],  # 17 pinky mcp
        [0.64, 0.53],  # 18 pinky pip
        [0.67, 0.43],  # 19 pinky dip
        [0.69, 0.34],  # 20 pinky tip (UP)
    ]

def _please_pose():
    """Flat hand on chest moving in circle — PLEASE (shown as open palm angled)."""
    return [
        [0.50, 0.80],  # 0  wrist (slightly higher, hand tilted)
        [0.37, 0.72],  # 1  thumb cmc
        [0.28, 0.62],  # 2  thumb mcp
        [0.22, 0.53],  # 3  thumb ip
        [0.17, 0.44],  # 4  thumb tip
        [0.44, 0.61],  # 5  index mcp
        [0.42, 0.46],  # 6  index pip
        [0.41, 0.35],  # 7  index dip
        [0.40, 0.24],  # 8  index tip
        [0.50, 0.59],  # 9  middle mcp
        [0.50, 0.44],  # 10 middle pip
        [0.50, 0.33],  # 11 middle dip
        [0.50, 0.22],  # 12 middle tip
        [0.56, 0.61],  # 13 ring mcp
        [0.57, 0.46],  # 14 ring pip
        [0.58, 0.35],  # 15 ring dip
        [0.59, 0.24],  # 16 ring tip
        [0.62, 0.63],  # 17 pinky mcp
        [0.64, 0.51],  # 18 pinky pip
        [0.66, 0.41],  # 19 pinky dip
        [0.67, 0.32],  # 20 pinky tip
    ]

# ─────────────────────────────────────────────────────────────────────────────
# ANIMATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _lerp(pose_a, pose_b, steps=5):
    """Smooth linear interpolation between two poses."""
    frames = []
    for s in range(steps):
        t = s / steps
        frame = [[a[0]*(1-t)+b[0]*t, a[1]*(1-t)+b[1]*t]
                 for a, b in zip(pose_a, pose_b)]
        frames.append(frame)
    return frames

def _shift(pose, dx=0.0, dy=0.0):
    """Shift entire pose by (dx, dy)."""
    return [[x+dx, y+dy] for x, y in pose]

def _wave(pose, n=8, amp_x=0.07, amp_y=0.0):
    """Oscillate pose side to side (or up/down) — for hello wave."""
    frames = []
    for i in range(n):
        angle  = 2 * math.pi * i / n
        ox = amp_x * math.sin(angle)
        oy = amp_y * math.sin(angle)
        frames.append(_shift(pose, ox, oy))
    return frames

def _bob(pose, n=6, amp=0.04):
    """Bob up and down — for yes nod."""
    frames = []
    for i in range(n):
        dy = amp * math.sin(2 * math.pi * i / n)
        frames.append(_shift(pose, 0, dy))
    return frames

def _shake(pose, n=8, amp=0.08):
    """Shake left-right — for no."""
    frames = []
    for i in range(n):
        dx = amp * math.sin(2 * math.pi * i / n)
        frames.append(_shift(pose, dx, 0))
    return frames

def _circle(pose, n=8, r=0.05):
    """Move in a small circle — for please."""
    frames = []
    for i in range(n):
        angle = 2 * math.pi * i / n
        dx = r * math.cos(angle)
        dy = r * math.sin(angle)
        frames.append(_shift(pose, dx, dy))
    return frames

def _rise(pose, n=6, total_dy=0.12):
    """Move upward gradually — for help."""
    return [_shift(pose, 0, -total_dy * i / n) for i in range(n)]

def _push_forward(pose, n=4):
    """Simulate push-forward by slight shrink effect (move slightly up)."""
    frames  = [_shift(pose, 0, -0.02 * i) for i in range(n)]
    frames += [_shift(pose, 0, 0)] * 2
    return frames


# ─────────────────────────────────────────────────────────────────────────────
# KEYPOINT SEQUENCES  —  one entry per supported word
# ─────────────────────────────────────────────────────────────────────────────

KEYPOINT_SEQUENCES = {}

# HELLO — open palm waving side to side
KEYPOINT_SEQUENCES["hello"] = (
    _lerp(_fist(), _open_palm(), 5) +
    _wave(_open_palm(), n=8, amp_x=0.07)
)

# YES — thumbs up bobbing
KEYPOINT_SEQUENCES["yes"] = (
    _lerp(_fist(), _thumbs_up(), 5) +
    _bob(_thumbs_up(), n=6, amp=0.05)
)

# NO — fist shaking left-right
KEYPOINT_SEQUENCES["no"] = (
    [_fist()] * 2 +
    _shake(_fist(), n=8, amp=0.09)
)

# THANKS — peace sign, slight forward arc (chin → outward)
KEYPOINT_SEQUENCES["thanks"] = (
    _lerp(_fist(), _peace(), 5) +
    [_peace()] * 2 +
    [_shift(_peace(), 0.0, 0.06)] * 2 +
    [_shift(_peace(), 0.0, 0.10)] * 2
)

# HELP — thumbs up rising upward
KEYPOINT_SEQUENCES["help"] = (
    _lerp(_fist(), _thumbs_up(), 5) +
    _rise(_thumbs_up(), n=6, total_dy=0.15)
)

# STOP — flat hand push forward
KEYPOINT_SEQUENCES["stop"] = (
    _lerp(_fist(), _stop_flat(), 5) +
    _push_forward(_stop_flat(), n=4) +
    [_stop_flat()] * 3
)

# PLEASE — open hand circling
KEYPOINT_SEQUENCES["please"] = (
    _lerp(_fist(), _please_pose(), 5) +
    _circle(_please_pose(), n=8, r=0.05)
)

# GOOD — open palm moving outward from chin
KEYPOINT_SEQUENCES["good"] = (
    _lerp(_fist(), _open_palm(), 5) +
    [_shift(_open_palm(), 0.04*i, 0.0) for i in range(5)]
)

# BAD — thumbs down
KEYPOINT_SEQUENCES["bad"] = (
    _lerp(_fist(), _thumbs_down(), 6) +
    [_thumbs_down()] * 4
)

# OK — ok sign held steady
KEYPOINT_SEQUENCES["ok"] = (
    _lerp(_fist(), _ok_sign(), 5) +
    [_ok_sign()] * 5
)

# ILOVEYOU — ILY hand with small wave
KEYPOINT_SEQUENCES["iloveyou"] = (
    _lerp(_fist(), _iloveyou(), 5) +
    _wave(_iloveyou(), n=6, amp_x=0.04)
)

# CALL ME — call-me sign held steady
KEYPOINT_SEQUENCES["call_me"] = (
    _lerp(_fist(), _call_me(), 5) +
    [_call_me()] * 4 +
    _bob(_call_me(), n=4, amp=0.03)
)

REST_POSE = _fist()


def get_sequence(word: str):
    """Return animation sequence for a word, or open-palm fallback."""
    word = word.lower().strip().replace(" ", "_")
    seq  = KEYPOINT_SEQUENCES.get(word)
    if seq is None:
        print(f"[KeypointData] No sequence for '{word}' — using open-palm fallback")
        seq = _lerp(_fist(), _open_palm(), 5) + [_open_palm()] * 4
    return seq
