"""Quick exploratory plot of a raw WAV file: Time Domain, FFT Spectrum, and Spectrogram.

Usage:
    python explore.py
    python explore.py --file data/d_2.00_01.wav
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal


def explore_wav(path):
    fs, x = wavfile.read(path)
    x = x.astype(float)
    t = np.arange(len(x)) / fs * 1e3  # ms

    print(f"{path} | fs={fs} Hz | duration={len(x)/fs:.3f} s | max={np.max(np.abs(x)):.4f}")

    fig, ax = plt.subplots(3, 1, figsize=(10, 9))

    # 1. Time domain
    ax[0].plot(t, x, lw=0.7)
    ax[0].set(title=f"1) Raw Signal in Time Domain ({path})", xlabel="Time (ms)", ylabel="Amplitude")
    ax[0].grid(alpha=0.3)

    # 2. Frequency domain (FFT)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) / len(x)
    freqs = np.fft.rfftfreq(len(x), 1 / fs) / 1e3  # kHz
    ax[1].plot(freqs, 20 * np.log10(X + 1e-12))
    ax[1].axvspan(2, 10, color="g", alpha=0.1, label="Chirp band (2-10 kHz)")
    ax[1].set(title="2) Frequency Spectrum (FFT)", xlabel="Frequency (kHz)", ylabel="Magnitude (dB)", xlim=(0, 24))
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    # 3. Time-frequency (Spectrogram)
    f, ts, S = signal.spectrogram(x, fs, nperseg=512, noverlap=448)
    im = ax[2].pcolormesh(ts * 1e3, f / 1e3, 10 * np.log10(S + 1e-14), shading="auto", vmin=-110)
    ax[2].set(title="3) Spectrogram (STFT)", xlabel="Time (ms)", ylabel="Frequency (kHz)", ylim=(0, 16))
    fig.colorbar(im, ax=ax[2], label="dB")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/d_1.00_01.wav", help="path to WAV file")
    args = ap.parse_args()
    explore_wav(args.file)
