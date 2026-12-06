"""Acoustic comparison of my "siri" vs "seri" (Tamil சரி) recordings.

Run:  .venv/bin/python analysis/seri_vs_siri.py
Writes figures + features.csv into analysis/out/.

Word structure:  s  +  V1  +  r  +  V2
                 ^hiss  ^vowel ^r-sound ^"i"
English "Siri":  /s ɪ ɹ i/   - ɪ as in "sit", ɹ = smooth English r (big F3 dip)
Tamil  "seri" :  /s e ɾ i/   - e/a-ish vowel, ɾ = quick tongue tap (short dip in loudness)
"""
import glob, os, csv
import numpy as np
import librosa
import parselmouth
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
os.makedirs(OUT, exist_ok=True)
SR = 16000
CLASSES = ["siri", "seri"]
COLORS = {"siri": "#1f77b4", "seri": "#d62728"}
N_PTS = 50  # time-normalised points across the voiced part


def find_word(y):
    """Trim leading/trailing silence (the ENTER-key gap)."""
    yt, (a, b) = librosa.effects.trim(y, top_db=30, frame_length=512, hop_length=128)
    return y[a:b]


def analyse(path):
    y, _ = librosa.load(path, sr=SR)
    w = find_word(y)
    snd = parselmouth.Sound(w, sampling_frequency=SR)

    pitch = snd.to_pitch(time_step=0.005, pitch_floor=75, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    t_p = pitch.xs()
    voiced = np.where(f0 > 0)[0]
    if len(voiced) < 10:
        return None
    # longest contiguous voiced run = V1 r V2
    runs = np.split(voiced, np.where(np.diff(voiced) > 3)[0] + 1)
    run = max(runs, key=len)
    v0, v1 = t_p[run[0]], t_p[run[-1]]

    median_f0 = np.median(f0[run])
    max_formant = 5000 if median_f0 < 165 else 5500  # Praat convention: male / female
    fm = snd.to_formant_burg(time_step=0.005, max_number_of_formants=5,
                             maximum_formant=max_formant)
    intensity = snd.to_intensity(minimum_pitch=75, time_step=0.005)

    ts = np.linspace(v0, v1, N_PTS)
    F = {k: np.array([fm.get_value_at_time(k, t) for t in ts]) for k in (1, 2, 3)}
    F0 = np.array([pitch.get_value_at_time(t) for t in ts])
    I = np.array([intensity.get_value(t) for t in ts])

    def at(arr, lo, hi):  # median over a fraction of the voiced span
        seg = arr[int(lo * N_PTS):int(hi * N_PTS)]
        return float(np.nanmedian(seg))

    # "s" = everything before voicing; its spectral centroid ~ how sharp the hiss is
    s_part = w[: int(v0 * SR)]
    s_cent = float(np.mean(librosa.feature.spectral_centroid(y=s_part, sr=SR))) if len(s_part) > 512 else np.nan

    mid = slice(int(0.25 * N_PTS), int(0.75 * N_PTS))
    feats = dict(
        file=os.path.basename(path),
        word_dur_ms=1000 * len(w) / SR,
        s_dur_ms=1000 * v0,
        voiced_dur_ms=1000 * (v1 - v0),
        s_centroid_hz=s_cent,
        V1_F1=at(F[1], 0.10, 0.30), V1_F2=at(F[2], 0.10, 0.30),
        V2_F1=at(F[1], 0.75, 0.95), V2_F2=at(F[2], 0.75, 0.95),
        r_F3_min=float(np.nanmin(F[3][mid])),
        F3_dip=at(F[3], 0.75, 0.95) - float(np.nanmin(F[3][mid])),
        r_intensity_dip_db=max(at(I, 0.10, 0.30), at(I, 0.75, 0.95)) - float(np.nanmin(I[mid])),
        V1_f0=at(F0, 0.10, 0.30), V2_f0=at(F0, 0.75, 0.95),
        V1_minus_V2_db=at(I, 0.10, 0.30) - at(I, 0.75, 0.95),
    )
    tracks = dict(F1=F[1], F2=F[2], F3=F[3], F0=F0, I=I)
    return feats, tracks, w


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s


def main():
    data = {c: [] for c in CLASSES}
    for c in CLASSES:
        for f in sorted(glob.glob(os.path.join(ROOT, "dataset", c, "*.wav"))):
            r = analyse(f)
            if r:
                data[c].append(r)
        print(f"{c}: analysed {len(data[c])} clips")

    # ---- features table + effect sizes
    keys = [k for k in data["siri"][0][0] if k != "file"]
    with open(os.path.join(OUT, "features.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["label", "file"] + keys)
        wr.writeheader()
        for c in CLASSES:
            for feats, _, _ in data[c]:
                wr.writerow({"label": c, **feats})

    print(f"\n{'feature':22s} {'siri (median)':>14s} {'seri (median)':>14s} {'|d|':>6s}")
    rows = []
    for k in keys:
        a = [d[0][k] for d in data["siri"]]
        b = [d[0][k] for d in data["seri"]]
        rows.append((k, np.nanmedian(a), np.nanmedian(b), abs(cohens_d(a, b))))
    for k, a, b, d in sorted(rows, key=lambda r: -r[3]):
        print(f"{k:22s} {a:14.1f} {b:14.1f} {d:6.2f}")

    # ---- Fig 1: average formant / pitch / loudness tracks across the voiced part
    x = np.linspace(0, 100, N_PTS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for c in CLASSES:
        tr = data[c]
        for k, ls in (("F1", ":"), ("F2", "--"), ("F3", "-")):
            m = np.nanmedian(np.stack([t[1][k] for t in tr]), axis=0)
            axes[0].plot(x, m, ls, color=COLORS[c], label=f"{c} {k}")
        axes[1].plot(x, np.nanmedian(np.stack([t[1]["F0"] for t in tr]), 0), color=COLORS[c], label=c)
        axes[2].plot(x, np.nanmedian(np.stack([t[1]["I"] for t in tr]), 0), color=COLORS[c], label=c)
    axes[0].set(title="Formants over the voiced part (V1 → r → V2)", xlabel="% of voiced part", ylabel="Hz")
    axes[1].set(title="Pitch (F0)", xlabel="% of voiced part", ylabel="Hz")
    axes[2].set(title="Loudness", xlabel="% of voiced part", ylabel="dB")
    for a in axes:
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "1_tracks.png"), dpi=130)

    # ---- Fig 2: vowel space (F2 vs F1, phonetics convention: axes flipped)
    fig, ax = plt.subplots(figsize=(6, 5))
    for c in CLASSES:
        f = [d[0] for d in data[c]]
        ax.scatter([d["V1_F2"] for d in f], [d["V1_F1"] for d in f], color=COLORS[c], marker="o", alpha=.6, label=f"{c}: 1st vowel")
        ax.scatter([d["V2_F2"] for d in f], [d["V2_F1"] for d in f], color=COLORS[c], marker="x", alpha=.6, label=f"{c}: final 'i'")
    ax.invert_xaxis(); ax.invert_yaxis()
    ax.set(xlabel="F2 (Hz)  ← front … back →", ylabel="F1 (Hz)  ← high … low →", title="Vowel space")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2_vowel_space.png"), dpi=130)

    # ---- Fig 3: average spectrogram of each word (time-normalised) + difference
    def mean_spec(c):
        specs = []
        for _, _, w in data[c]:
            S = librosa.power_to_db(librosa.feature.melspectrogram(y=w, sr=SR, n_mels=64, hop_length=80), ref=np.max)
            specs.append(librosa.util.fix_length(
                np.stack([np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, S.shape[1]), row) for row in S]), size=100))
        return np.mean(specs, 0)
    Ss, Se = mean_spec("siri"), mean_spec("seri")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for a, S, t in ((axes[0], Ss, "siri (average)"), (axes[1], Se, "seri (average)")):
        a.imshow(S, origin="lower", aspect="auto", cmap="magma"); a.set_title(t)
    im = axes[2].imshow(Ss - Se, origin="lower", aspect="auto", cmap="coolwarm", vmin=-10, vmax=10)
    axes[2].set_title("siri − seri (blue = louder in seri)")
    fig.colorbar(im, ax=axes[2], label="dB")
    for a in axes:
        a.set(xlabel="% of word", ylabel="mel band (low → high freq)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "3_spectrograms.png"), dpi=130)
    print(f"\nFigures written to {OUT}")


if __name__ == "__main__":
    main()
