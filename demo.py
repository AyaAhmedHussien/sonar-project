"""Live demo on a NEW input.  Press Enter to ping; prints distance from both methods.
python demo.py            (uses speaker + mic)
python demo.py --file x.wav   (analyse a recording made on the spot)"""
import argparse, numpy as np
from scipy import signal
from scipy.io import wavfile
from sonar import config as C
from sonar.chirp_tools import make_chirp, design_filter
from sonar.detect import matched_filter_range, energy_range

def process(rx, ch, sos):
    rxf = signal.sosfilt(sos, rx)
    a, b = matched_filter_range(rxf, ch), energy_range(rxf)
    f = lambda r: "no echo" if r is None else f"{r:.3f} m"
    print(f"  A matched filter: {f(a['range'])} (SNR {a['snr_db']:.1f} dB) | B energy: {f(b['range'])}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--file"); a = ap.parse_args()
    ch = make_chirp(); sos, _ = design_filter()
    if a.file:
        fs, x = wavfile.read(a.file); process(x.astype(float), ch, sos)
    else:
        from record import shot
        while input("Enter = ping, q = quit: ").strip().lower() != "q":
            process(shot(ch).astype(float), ch, sos)
