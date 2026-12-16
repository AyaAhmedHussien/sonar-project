"""Two range-estimation methods.

A) Matched filter (pulse compression) + envelope peak picking   <- proposed
B) Plain energy / envelope threshold detector (no pulse compression)  <- baseline
"""
import time
import numpy as np
from scipy import signal
from . import config as C
from .dsp_scratch import xcorr_fft

def _parabolic(env, i):
    if 0 < i < len(env) - 1:
        a, b, c = env[i - 1], env[i], env[i + 1]
        den = a - 2 * b + c
        if den != 0:
            return i + 0.5 * (a - c) / den
    return float(i)

def matched_filter_range(rx, template, fs=C.FS, c=None, guard=C.GUARD_RANGE,
                         max_range=C.MAX_RANGE, xcorr=xcorr_fft):
    """Return dict(range, snr_db, env, lag) or range=None if no echo is found."""
    c = c or C.speed_of_sound()
    mf = xcorr(rx, template)                       # matched filter output
    env = np.abs(signal.hilbert(mf))
    d = int(np.argmax(env))                        # strongest = direct path
    lo = d + int(round(2 * guard / c * fs))
    hi = min(len(env), d + int(round(2 * max_range / c * fs)))
    out = dict(range=None, snr_db=np.nan, env=env, direct=d, mf=mf)
    if hi - lo < 10:
        return out
    win = env[lo:hi]
    k = int(np.argmax(win)) + lo
    noise = np.median(win) / 0.8326                 # Rayleigh median -> sigma
    if env[k] < 6 * noise:                          # detection threshold
        return out
    kk = _parabolic(env, k)
    dd = _parabolic(env, d)
    out["range"] = c * (kk - dd) / fs / 2
    # detection SNR: peak vs RMS of matched-filter output away from peaks
    mask = np.ones(len(mf), bool)
    for p in (d, k):
        mask[max(0, p - 200):p + 200] = False
    out["snr_db"] = 20 * np.log10(env[k] / (np.std(mf[mask]) + 1e-12))
    return out

def energy_range(rx, fs=C.FS, c=None, smooth_ms=0.5, thr_factor=4.0):
    """Baseline: envelope -> threshold -> time between direct onset and echo onset."""
    c = c or C.speed_of_sound()
    env = np.abs(signal.hilbert(rx))
    n = max(1, int(smooth_ms * 1e-3 * fs))
    env = np.convolve(env, np.ones(n) / n, mode="same")
    thr = thr_factor * np.median(env)
    above = env > thr
    edges = np.flatnonzero(above[1:] & ~above[:-1]) + 1     # rising edges
    out = dict(range=None, snr_db=np.nan, env=env, thr=thr)
    if len(edges) < 2:
        return out
    out["range"] = c * (edges[1] - edges[0]) / fs / 2
    peak = env[edges[1]:edges[1] + int(C.T_CHIRP * fs)].max()
    out["snr_db"] = 20 * np.log10(peak / (np.median(env) + 1e-12))
    return out

def timeit(fn, *a, repeats=5, **k):
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter(); fn(*a, **k); best = min(best, time.perf_counter() - t)
    return best
