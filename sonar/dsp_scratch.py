"""From-scratch DSP building blocks (no np.fft / np.correlate / scipy.signal.sosfilt).

Each function is verified against the library version in analyze.py (verify_scratch).
"""
import numpy as np

def next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p

def my_fft(x):
    """Iterative radix-2 decimation-in-time FFT. len(x) must be a power of two."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    assert N & (N - 1) == 0, "length must be a power of 2"
    # bit-reversal permutation
    bits = N.bit_length() - 1
    idx = np.arange(N)
    rev = np.zeros(N, dtype=int)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    X = x[rev]
    size = 2
    while size <= N:
        half = size // 2
        w = np.exp(-2j * np.pi * np.arange(half) / size)   # twiddle factors
        X = X.reshape(-1, size)
        even, odd = X[:, :half], X[:, half:] * w
        X = np.concatenate([even + odd, even - odd], axis=1).reshape(-1)
        size *= 2
    return X

def my_ifft(X):
    return np.conj(my_fft(np.conj(X))) / len(X)

def xcorr_direct(x, h):
    """r[k] = sum_n x[n+k] * h[n],  k = 0..len(x)-1  (direct O(N*M) form)."""
    x = np.asarray(x, float); h = np.asarray(h, float)
    L, m = len(x), len(h)
    r = np.zeros(L)
    for k in range(L):
        seg = x[k:k + m]
        r[k] = np.dot(seg, h[:len(seg)])
    return r

def xcorr_fft(x, h):
    """Same quantity as xcorr_direct, via our own FFT (O(N log N))."""
    x = np.asarray(x, float); h = np.asarray(h, float)
    N = next_pow2(len(x) + len(h) - 1)
    X = my_fft(np.pad(x, (0, N - len(x))))
    H = my_fft(np.pad(h, (0, N - len(h))))
    return my_ifft(X * np.conj(H)).real[:len(x)]

def sosfilt_scratch(sos, x):
    """Cascade of biquads, each implemented as a difference equation
       y[n] = (b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]) / a0
    (direct form I, plain Python loop)."""
    y = np.asarray(x, float).tolist()
    for b0, b1, b2, a0, a1, a2 in np.asarray(sos, float):
        x1 = x2 = y1 = y2 = 0.0
        out = [0.0] * len(y)
        for n, xn in enumerate(y):
            yn = (b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0
            x2, x1 = x1, xn
            y2, y1 = y1, yn
            out[n] = yn
        y = out
    return np.array(y)
