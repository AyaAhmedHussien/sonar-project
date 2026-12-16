"""Chirp generation + band-pass filter design (with written specs) + verification."""
import numpy as np
from scipy import signal
from . import config as C

def make_chirp(fs=C.FS, f0=C.F0, f1=C.F1, T=C.T_CHIRP):
    """Linear chirp, Tukey-windowed (reduces spectral splatter / range sidelobes)."""
    t = np.arange(int(round(T * fs))) / fs
    s = signal.chirp(t, f0=f0, f1=f1, t1=T, method="linear")
    return s * signal.windows.tukey(len(s), alpha=0.2)

# ---------------- Filter specification (written) ----------------
SPEC = dict(
    kind="IIR elliptic band-pass",
    fs=C.FS,
    passband=(2_000, 10_000),   # Hz
    stopband=(1_000, 12_000),   # Hz  (stop below 1 kHz and above 12 kHz)
    max_passband_ripple_db=1.0,
    min_stopband_atten_db=40.0,
)

def design_filter(spec=SPEC):
    n, wn = signal.ellipord(spec["passband"], spec["stopband"],
                            spec["max_passband_ripple_db"],
                            spec["min_stopband_atten_db"], fs=spec["fs"])
    sos = signal.ellip(n, spec["max_passband_ripple_db"], spec["min_stopband_atten_db"],
                       wn, btype="bandpass", output="sos", fs=spec["fs"])
    return sos, n

def verify_filter(sos, spec=SPEC):
    """Check the measured response against the written spec. Returns dict."""
    w, h = signal.sosfreqz(sos, worN=16384, fs=spec["fs"])
    mag = 20 * np.log10(np.abs(h) + 1e-12)
    pb = (w >= spec["passband"][0]) & (w <= spec["passband"][1])
    sb = (w <= spec["stopband"][0]) | (w >= spec["stopband"][1])
    ripple = mag[pb].max() - mag[pb].min()
    atten = -mag[sb].max()
    res = dict(passband_ripple_db=ripple, stopband_atten_db=atten,
               ripple_ok=ripple <= spec["max_passband_ripple_db"] + 1e-6,
               atten_ok=atten >= spec["min_stopband_atten_db"] - 1e-6,
               stable=bool(np.all(np.abs(signal.sos2zpk(sos)[1]) < 1)))
    return res
