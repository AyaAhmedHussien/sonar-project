# Simple Sonar Ranging with a Linear Chirp (Project 13, Advanced)

Measure the distance to a flat reflector using a speaker + microphone: transmit a 2–10 kHz chirp,
band-pass filter the recording, pulse-compress with a matched filter, and convert echo delay to range
`R = c·Δt / 2`, `c = 331.3 + 0.606·T(°C)`.

## Run
```bash
pip install -r requirements.txt
python record.py --distance 0.50 --shots 5     # repeat for 0.5, 1.0, 1.5, 2.0, 3.0 m  -> data/
python analyze.py --data data                  # figures/, results.csv, console metrics
python demo.py                                 # live demo (Enter = ping)
python simulate.py && python analyze.py --data data_sim   # pipeline test ONLY (synthetic)
```

## Requirement coverage
| Requirement | Where |
|---|---|
| Real signal + sampling-rate justification | `record.py` (your recordings), justification in `sonar/config.py` (fs = 48 kHz, F_max = 10 kHz) |
| Spectrum/spectrogram before & after | `figures/spectra.png` (STFT + FFT, labelled axes) |
| Filter with written specs, response, pole-zero | `sonar/chirp_tools.py` (SPEC, `verify_filter`), `figures/filter.png` |
| From-scratch algorithm checked vs library | `sonar/dsp_scratch.py`: radix-2 FFT, direct & FFT cross-correlation, biquad difference equations; errors printed by `analyze.py` (~1e-14) |
| Quantitative comparison of 2 methods | A matched filter vs B energy threshold: detection rate, MAE, RMSE, SNR, run time |
| Live demo on new input | `demo.py` |
| Git | `git init && git add . && git commit` and push to GitHub/GitLab |

## Filter specification
IIR elliptic band-pass @ 48 kHz: passband 2–10 kHz with ripple ≤ 1 dB; stopband < 1 kHz and > 12 kHz with attenuation ≥ 40 dB.
Result: order 5 (10 poles), stable, ripple 1.00 dB, attenuation 40.0 dB (meets spec exactly).
Purpose: remove hum/fan noise below 1 kHz and out-of-band noise above 12 kHz.

## Methods compared
- **A – Matched filter:** correlate with the transmitted chirp, Hilbert envelope, strongest peak after the guard zone, parabolic interpolation. Range resolution c/(2B) ≈ 2.1 cm; processing gain ≈ 10·log10(B·T) ≈ 19 dB.
- **B – Energy threshold:** envelope > 4×median, time between rising edges. Resolution ≈ c·T/2 ≈ 1.7 m, so echoes closer than that merge with the direct pulse.

Direct path (speaker→mic) is used as the time reference, which also cancels the sound-card latency.

### Results on the SYNTHETIC test set (pipeline check only, replace with your real numbers)
| Method | Detection | MAE | RMSE | SNR | Time |
|---|---|---|---|---|---|
| A matched filter | 100 % | 0.10 cm | 0.12 cm | 38.1 dB | 2.4 ms |
| B energy threshold | 40 % | 34.8 cm | 45.8 cm | 14.0 dB | 0.25 ms |

Also compare run time: direct correlation vs own FFT vs `scipy.signal.correlate` (printed by `analyze.py`).

## Recording protocol (important for real data)
1. Place a hard flat surface (wall, board) perpendicular to the speaker/mic axis. Measure distance with a tape measure from the speaker/mic to the surface (state the reference point in the report).
2. Record ≥ 5 shots at each of 0.5, 1.0, 1.5, 2.0, 3.0 m; note room temperature for `TEMP_C`.
3. Disable OS audio effects / AGC; use medium volume to avoid clipping. Laptop speaker and mic are only a few cm apart, so a short blanking zone (GUARD_RANGE) is used. For short distances use external speaker/mic (or ESP32 + INMP441 for the embedded bonus).
4. Possible extra analyses for bonus marks: effect of chirp bandwidth/duration on resolution, two reflectors, SNR vs distance, ESP32 implementation with CMSIS-DSP/ESP-DSP.

## Report outline
1. Introduction & sonar principle  2. Sampling-rate and chirp design (B, T, resolution, max range, Nyquist)
3. Hardware & recording setup  4. Spectral analysis (STFT before/after)  5. Filter design & verification
6. From-scratch implementations & validation  7. Method comparison (table + plots)  8. Discussion (error sources: temperature, multipath, speaker–mic delay, sidelobes)  9. Conclusion
Appendix A: AI tool disclosure.  Appendix B: References.

## Appendix A – AI disclosure (edit)
"Claude (Anthropic) was used to help structure the code and draft the README. The team reviewed, ran, and validated all code and results."

## References (cite also in code comments)
- Richards, M. A., *Fundamentals of Radar Signal Processing*, McGraw-Hill (pulse compression, matched filter).
- Oppenheim & Schafer, *Discrete-Time Signal Processing* (FFT, filter design).
- SciPy documentation: `scipy.signal.chirp`, `ellipord`, `ellip`, `sosfreqz`, `hilbert`.
