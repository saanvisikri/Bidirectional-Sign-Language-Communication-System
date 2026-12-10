#!/usr/bin/env python3
# generate_assets.py
# Run this ONCE to create placeholder GIF animations for every word.
# Later you can replace them with real ASL GIFs downloaded from the internet.
#
# Usage:  python generate_assets.py

import os
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = os.path.join("text_to_sign", "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

# Word → (emoji character, background colour RGB)
WORD_STYLES = {
    "hello":    ("👋", (34,  139, 34)),    # green
    "yes":      ("✅", (0,   128, 0)),
    "no":       ("❌", (180, 0,   0)),
    "thanks":   ("🙏", (128, 0,  128)),
    "help":     ("🆘", (200, 80,  0)),
    "stop":     ("🛑", (200, 0,   0)),
    "please":   ("🤲", (0,  100, 160)),
    "good":     ("👍", (0,  160,  80)),
    "bad":      ("👎", (160, 60,  0)),
    "ok":       ("👌", (0,   80, 160)),
    "iloveyou": ("🤟", (180,  0, 120)),
    "call_me":  ("🤙", (80,  40, 160)),
}

W, H      = 280, 280
N_FRAMES  = 20   # frames per GIF
DURATION  = 80   # ms per frame


def make_gif(word, emoji, bg_color):
    frames = []
    for i in range(N_FRAMES):
        # Pulse effect: scale emoji slightly each frame
        scale  = 0.85 + 0.15 * abs((i / N_FRAMES * 2) - 1)
        img    = Image.new("RGBA", (W, H), (*bg_color, 255))
        draw   = ImageDraw.Draw(img)

        # Draw word label at bottom
        try:
            font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        except Exception:
            font_label = ImageFont.load_default()

        # Background circle pulse
        cx, cy = W // 2, H // 2 - 20
        r = int(90 * scale)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                     fill=(255, 255, 255, 80), outline=(255, 255, 255, 150), width=3)

        # Word text
        draw.text((W // 2, H - 40), word.upper(),
                  font=font_label, fill=(255, 255, 255), anchor="mm")

        # Emoji rendered as text (fallback when PIL lacks emoji support)
        try:
            emoji_font = ImageFont.truetype(
                "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf", int(80 * scale)
            )
            draw.text((cx, cy), emoji, font=emoji_font, anchor="mm")
        except Exception:
            # Fallback: first letter of word in large white text
            try:
                big_font = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(100 * scale)
                )
            except Exception:
                big_font = ImageFont.load_default()
            draw.text((cx, cy), word[0].upper(), font=big_font,
                      fill=(255, 255, 255), anchor="mm")

        frames.append(img)

    out_path = os.path.join(ASSETS_DIR, f"{word}.gif")
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=DURATION,
        loop=0,
        optimize=False,
    )
    print(f"  Created: {out_path}")


if __name__ == "__main__":
    print("Generating placeholder GIF assets …")
    for word, (emoji, bg) in WORD_STYLES.items():
        make_gif(word, emoji, bg)
    print(f"\nDone! {len(WORD_STYLES)} GIFs saved to '{ASSETS_DIR}/'")
    print("\nTip: Replace these with real ASL GIFs from https://www.signingsavvy.com/")
