"""DEVELOPMENT ONLY: synthetic recordings to test the pipeline before you record.
Synthetic data is NOT accepted as the project's real signal - use record.py for the report."""
import argparse, os
import numpy as np
from scipy.io import wavfile
from sonar import config as C
from sonar.chirp_tools import make_chirp

def simulate(d, rng, fs=C.FS, noise=0.02):
    c = C.speed_of_sound(); ch = make_chirp()
    n = int(C.REC_DURATION * fs); rx = np.zeros(n)
    lat = int(rng.uniform(0.010, 0.025) * fs)             # sound-card latency
    rx[lat:lat + len(ch)] += 1.0 * ch                      # direct path
    e = lat + int(round(2 * d / c * fs))
    rx[e:e + len(ch)] += (0.15 / max(d, .3)) * ch[:max(0, n - e)] if e < n else 0
    t = np.arange(n) / fs
    rx += noise * rng.standard_normal(n)                   # broadband noise
    rx += 0.05 * np.sin(2 * np.pi * 120 * t + rng.uniform(0, 6))  # mains hum / fan
    return rx

if __name__ == "__main__":
    rng = np.random.default_rng(1); os.makedirs("data_sim", exist_ok=True)
    for d in (0.5, 1.0, 1.5, 2.0, 3.0):
        for i in range(1, 6):
            wavfile.write(f"data_sim/d_{d:.2f}_{i:02d}.wav", C.FS,
                          simulate(d, rng).astype(np.float32))
    print("wrote data_sim/")
