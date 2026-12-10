#!/usr/bin/env python3
# test_gif.py
# Run standalone to test GIF playback for every word.
# Usage:  python test_gif.py

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import tkinter as tk
from text_to_sign.player import GifPlayer, WORD_TO_GIF

ASSETS_DIR = os.path.join("text_to_sign", "assets")
if not os.path.exists(ASSETS_DIR) or not any(
    f.endswith(".gif") for f in os.listdir(ASSETS_DIR)
):
    print("Assets not found – generating …")
    exec(open("generate_assets.py").read())

words = list(WORD_TO_GIF.keys())
idx   = [0]

root  = tk.Tk()
root.title("GIF Playback Test")
root.configure(bg="#0d0f1a")

lbl = tk.Label(root, bg="#151929")
lbl.pack(padx=20, pady=10)

word_lbl = tk.Label(root, text="", font=("Helvetica", 18, "bold"),
                    bg="#0d0f1a", fg="#00e5ff")
word_lbl.pack()

player = GifPlayer(lbl, gif_size=(300, 300))

def next_word():
    word = words[idx[0] % len(words)]
    idx[0] += 1
    player.play_word(word)
    word_lbl.config(text=word.replace("_", " ").upper())

btn = tk.Button(root, text="Next word →", font=("Helvetica", 12),
                bg="#7c4dff", fg="white", relief="flat", padx=12, pady=6,
                command=next_word)
btn.pack(pady=10)

next_word()   # show first word immediately
root.mainloop()
