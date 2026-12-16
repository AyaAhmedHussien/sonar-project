"""Record real sonar shots with the laptop speaker + microphone (or external pair).

Usage:  python record.py --distance 1.50 --shots 5
Put a hard flat reflector (book / wall / cardboard) at the measured distance
(tape measure, from the speaker/mic to the surface). Files go to data/d_<dist>_<n>.wav
"""
import argparse, os
import numpy as np, sounddevice as sd
from scipy.io import wavfile
from sonar import config as C
from sonar.chirp_tools import make_chirp

def shot(chirp, fs=C.FS, dur=C.REC_DURATION):
    tx = np.zeros(int(dur * fs)); tx[:len(chirp)] = 0.8 * chirp
    rx = sd.playrec(tx, samplerate=fs, channels=1, dtype="float32"); sd.wait()
    return rx[:, 0]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=float, required=True, help="metres (tape measure)")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ch = make_chirp()
    for i in range(1, a.shots + 1):
        rx = shot(ch)
        wavfile.write(f"{a.out}/d_{a.distance:.2f}_{i:02d}.wav", C.FS, rx)
        print("saved shot", i)
