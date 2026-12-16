"""Full analysis pipeline.  python analyze.py --data data   (real recordings)
Produces figures/ and results.csv.  Filenames: d_<true distance m>_<n>.wav"""
import argparse, glob, os, re
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from sonar import config as C
from sonar.chirp_tools import make_chirp, design_filter, verify_filter, SPEC
from sonar.dsp_scratch import (xcorr_direct, xcorr_fft, sosfilt_scratch, my_fft)
from sonar.detect import matched_filter_range, energy_range, timeit

def load(folder):
    items = []
    for f in sorted(glob.glob(f"{folder}/d_*.wav")):
        d = float(re.search(r"d_([\d.]+)_", os.path.basename(f)).group(1))
        fs, x = wavfile.read(f); assert fs == C.FS, f"{f}: fs={fs}"
        items.append((d, x.astype(float)))
    return items

def verify_scratch(rx, ch, sos):
    print("\n== From-scratch vs library ==")
    r_lib = signal.correlate(rx, ch, mode="full")[len(ch) - 1:len(ch) - 1 + len(rx)]
    e1 = np.max(np.abs(xcorr_direct(rx, ch) - r_lib))
    e2 = np.max(np.abs(xcorr_fft(rx, ch) - r_lib))
    N = 4096; z = rx[:N]
    e3 = np.max(np.abs(my_fft(z) - np.fft.fft(z)))
    y_s = sosfilt_scratch(sos, rx); y_l = signal.sosfilt(sos, rx)
    e4 = np.max(np.abs(y_s - y_l))
    print(f"direct xcorr  max|err| = {e1:.2e}\nFFT xcorr     max|err| = {e2:.2e}")
    print(f"my_fft vs np.fft.fft  = {e3:.2e}\ndifference-eq sosfilt = {e4:.2e}")
    t = [timeit(f, rx, ch, repeats=3) for f in (xcorr_direct, xcorr_fft)]
    t += [timeit(signal.correlate, rx, ch, repeats=3)]
    print(f"run time: direct {t[0]*1e3:.1f} ms | my FFT {t[1]*1e3:.1f} ms | scipy {t[2]*1e3:.1f} ms")
    return dict(direct=e1, fft=e2, myfft=e3, sos=e4), t

def fig_filter(sos, n, os_dir):
    w, h = signal.sosfreqz(sos, worN=8192, fs=C.FS)
    z, p, k = signal.sos2zpk(sos)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(w / 1e3, 20 * np.log10(np.abs(h) + 1e-12))
    ax[0].axvspan(*(np.array(SPEC["passband"]) / 1e3), color="g", alpha=.1, label="passband")
    ax[0].axhline(-SPEC["min_stopband_atten_db"], color="r", ls="--", label="-40 dB spec")
    ax[0].set(ylim=(-90, 5), xlabel="Frequency (kHz)", ylabel="Magnitude (dB)",
              title=f"Elliptic band-pass, order {n}"); ax[0].legend(); ax[0].grid(alpha=.3)
    th = np.linspace(0, 2 * np.pi, 400)
    ax[1].plot(np.cos(th), np.sin(th), "k:", lw=.8)
    ax[1].plot(z.real, z.imag, "o", mfc="none", label="zeros")
    ax[1].plot(p.real, p.imag, "x", label="poles")
    ax[1].set(aspect="equal", xlabel="Real", ylabel="Imag", title="Pole-zero plot")
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{os_dir}/filter.png", dpi=150); plt.close(fig)

def fig_spectro(rx, rxf, os_dir):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for j, (x, name) in enumerate(((rx, "before filtering"), (rxf, "after band-pass"))):
        f, t, S = signal.spectrogram(x, C.FS, nperseg=512, noverlap=448)
        im = ax[0, j].pcolormesh(t * 1e3, f / 1e3, 10 * np.log10(S + 1e-14), shading="auto", vmin=-110)
        ax[0, j].set(title=f"Spectrogram {name}", xlabel="Time (ms)", ylabel="Frequency (kHz)", ylim=(0, 16))
        fig.colorbar(im, ax=ax[0, j], label="dB")
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) / len(x)
        ax[1, j].plot(np.fft.rfftfreq(len(x), 1 / C.FS) / 1e3, 20 * np.log10(X + 1e-12))
        ax[1, j].set(title=f"Spectrum {name}", xlabel="Frequency (kHz)", ylabel="Magnitude (dBFS)", ylim=(-130, -20))
        ax[1, j].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{os_dir}/spectra.png", dpi=150); plt.close(fig)

def fig_example(rxf, ch, d_true, os_dir):
    a = matched_filter_range(rxf, ch); b = energy_range(rxf)
    t = np.arange(len(rxf)) / C.FS * 1e3
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t, rxf, lw=.6); ax[0].set(ylabel="Amplitude", title="Filtered received signal")
    ax[1].plot(t, b["env"]); ax[1].axhline(b["thr"], color="r", ls="--", label="threshold")
    ax[1].set(ylabel="Envelope", title=f"Method B: energy detector -> range = {b['range']}"); ax[1].legend()
    ax[2].plot(t, a["env"]); 
    ax[2].axvline(a["direct"] / C.FS * 1e3, color="k", ls=":", label="direct path")
    if a["range"] is not None:
        ax[2].axvline((a["direct"] + 2 * a["range"] / C.speed_of_sound() * C.FS) / C.FS * 1e3, color="r", ls="--", label="echo")
    ax[2].set(xlabel="Time (ms)", ylabel="MF envelope",
              title=f"Method A: matched filter -> range = {a['range'] if a['range'] is None else round(a['range'],3)} m (true {d_true} m)")
    ax[2].legend(); fig.tight_layout(); fig.savefig(f"{os_dir}/example.png", dpi=150); plt.close(fig)

def main(folder):
    os.makedirs("figures", exist_ok=True)
    data = load(folder); assert data, f"no files in {folder}"
    ch = make_chirp(); sos, n = design_filter()
    print("== Filter spec check =="); v = verify_filter(sos); print(SPEC, "\norder", n, "\n", v)
    rx0 = data[len(data) // 2][1]
    verify_scratch(rx0, ch, sos)
    fig_filter(sos, n, "figures")
    rows = []
    for d, rx in data:
        rxf = signal.sosfilt(sos, rx)
        a = matched_filter_range(rxf, ch); b = energy_range(rxf)
        rows.append((d, a["range"], a["snr_db"], b["range"], b["snr_db"]))
    # timing of the two methods on one record
    rxf0 = signal.sosfilt(sos, rx0)
    tA = timeit(matched_filter_range, rxf0, ch); tB = timeit(energy_range, rxf0)
    fig_spectro(rx0, rxf0, "figures"); fig_example(rxf0, ch, data[len(data)//2][0], "figures")
    # ---- table + metrics ----
    import csv
    with open("results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["true_m", "A_range", "A_snr_db", "B_range", "B_snr_db"]); w.writerows(rows)
    R = np.array([[np.nan if v is None else v for v in r] for r in rows], float)
    print("\n== Quantitative comparison ==")
    print(f"{'method':22s}{'detect%':>9s}{'MAE(cm)':>10s}{'RMSE(cm)':>10s}{'SNR(dB)':>9s}{'time(ms)':>10s}")
    for name, col, snr, tt in (("A matched filter", 1, 2, tA), ("B energy threshold", 3, 4, tB)):
        ok = ~np.isnan(R[:, col]); err = R[ok, col] - R[ok, 0]
        mae = np.mean(np.abs(err)) * 100 if ok.any() else np.nan
        rmse = np.sqrt(np.mean(err ** 2)) * 100 if ok.any() else np.nan
        print(f"{name:22s}{ok.mean()*100:9.1f}{mae:10.2f}{rmse:10.2f}{np.nanmean(R[:,snr]):9.1f}{tt*1e3:10.2f}")
    # error-vs-distance plot
    ds = sorted(set(R[:, 0])); fig, ax = plt.subplots(figsize=(8, 4.5))
    for col, lab, m in ((1, "A matched filter", "o"), (3, "B energy threshold", "s")):
        mu = [np.nanmean(R[R[:, 0] == d, col]) if np.any(~np.isnan(R[R[:, 0] == d, col])) else np.nan for d in ds]
        sd = [np.nanstd(R[R[:, 0] == d, col]) if np.any(~np.isnan(R[R[:, 0] == d, col])) else np.nan for d in ds]
        ax.errorbar(ds, mu, sd, fmt=m + "-", capsize=3, label=lab)
    ax.plot(ds, ds, "k--", label="ideal"); ax.set(xlabel="True distance (m)", ylabel="Measured distance (m)", title="Range accuracy")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("figures/accuracy.png", dpi=150)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); main(ap.parse_args().data)
