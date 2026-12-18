"""Global parameters for the chirp sonar project.

Sampling-rate justification
---------------------------
Chirp sweeps F0..F1 = 2..10 kHz  ->  highest frequency 10 kHz.
Nyquist: fs > 2*10 kHz = 20 kHz.  We use fs = 48 kHz (native rate of most
sound cards, so no hardware resampling) = 4.8x the highest frequency, which leaves
room for the transition band of the band-pass filter (up to 12 kHz) and avoids aliasing.
Range resolution (pulse compression):  dR = c / (2*B) = 343 / (2*8000) = 2.1 cm,
sample spacing in range = c / (2*fs) = 3.6 mm  (finer than the resolution).
"""
FS = 48_000            # Hz
F0, F1 = 2_000, 10_000 # Hz chirp sweep
T_CHIRP = 0.010        # s
REC_DURATION = 0.350   # s total record per shot (covers sound-card latency + 10 m)
MAX_RANGE = 5.0        # m
GUARD_RANGE = 0.46     # m blanked after the direct path (speaker->mic leakage)
TEMP_C = 25.0          # air temperature in deg C

def speed_of_sound(temp_c=TEMP_C):
    """c = 331.3 + 0.606*T  (m/s), valid near room temperature."""
    return 331.3 + 0.606 * temp_c
