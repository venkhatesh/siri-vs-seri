"""Guided recorder for the siri / seri dataset (v2).

Usage (from the project folder):
    .venv/bin/python record.py --speaker venk --env quiet --distance near
    .venv/bin/python record.py --speaker venk --env fan --distance 1m --n 20

Each session interleaves siri / seri / other prompts in random order, records a
fixed 2-second window per take, checks the clip, and lets you keep / redo / play.
Clips go to data/raw/<label>/ and one row per clip is appended to data/metadata.csv.
"""
import argparse, csv, os, random, time
import numpy as np
import sounddevice as sd
import soundfile as sf

SR = 16000
WINDOW_S = 2.0
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
META = os.path.join(DATA, "metadata.csv")
FIELDS = ["file", "label", "prompt", "style", "speaker", "session", "env", "distance", "timestamp"]

STYLES = ["normal", "normal", "fast / casual", "slow", "as a question?", "softly", "loudly"]

# Hard negatives: words that share sounds with siri/seri. These matter more than random speech.
OTHER_PROMPTS = [
    # English look-alikes
    "serious", "series", "sorry", "cherry", "city", "silly", "theory", "Sherry",
    "Syria", "very", "story", "sir", "seriously", "hurry", "Siri-ous (say 'cereal')",
    # Tamil look-alikes / common words
    "siru (சிறு)", "seru (சேறு)", "sari / saree (சேலை)", "kari (கறி)", "veri (வெறி)",
    "neri", "illa", "enna", "sollu", "theriyum", "puriyuthu", "vaa", "podhum", "aamaa",
    # non-speech
    "[stay silent]", "[cough / clear throat]", "[tap the desk]", "[say any random sentence]",
]


def beep(freq=880, dur=0.08):
    t = np.linspace(0, dur, int(SR * dur), False)
    sd.play(0.2 * np.sin(2 * np.pi * freq * t), SR)
    sd.wait()


def record_window():
    beep()
    audio = sd.rec(int(WINDOW_S * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def check(audio, label):
    """Return a list of warnings about the clip."""
    warn = []
    peak = np.abs(audio).max()
    if peak > 0.98:
        warn.append("CLIPPED (too loud / too close)")
    frame = int(0.02 * SR)
    rms = np.sqrt(np.mean(audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2, axis=1))
    noise = np.percentile(rms, 10) + 1e-6
    speech = rms > noise * 4
    if label != "other" and speech.sum() < 5:
        warn.append("NO SPEECH DETECTED")
    if speech[:3].any() or speech[-3:].any():
        warn.append("word touches the start/end of the window (speak after the beep, finish before 2s)")
    return warn, 20 * np.log10(peak + 1e-9)


def build_prompts(n):
    prompts = [("siri", "Siri")] * n + [("seri", "seri (சரி)")] * n
    prompts += [("other", random.choice(OTHER_PROMPTS)) for _ in range(int(n * 1.3))]
    random.shuffle(prompts)  # interleave so recording order can't leak into the labels
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True, help="short id, e.g. venk")
    ap.add_argument("--env", required=True, help="quiet / fan / tv / outdoor / kitchen ...")
    ap.add_argument("--distance", required=True, help="near (~30cm) / 1m / 3m")
    ap.add_argument("--n", type=int, default=30, help="takes per keyword this session")
    args = ap.parse_args()

    session = time.strftime("%Y%m%d-%H%M%S")
    for lbl in ("siri", "seri", "other"):
        os.makedirs(os.path.join(DATA, "raw", lbl), exist_ok=True)
    new_meta = not os.path.exists(META)
    meta_f = open(META, "a", newline="")
    meta = csv.DictWriter(meta_f, fieldnames=FIELDS)
    if new_meta:
        meta.writeheader()

    prompts = build_prompts(args.n)
    print(f"\nMic: {sd.query_devices(kind='input')['name']}   session={session}")
    print(f"{len(prompts)} takes. After the beep you have {WINDOW_S:.0f}s; say the word in the middle.")
    print("Keys after each take:  ENTER=keep  r=redo  p=play  s=skip  q=quit\n")

    saved = {"siri": 0, "seri": 0, "other": 0}
    i = 0
    while i < len(prompts):
        label, prompt = prompts[i]
        style = random.choice(STYLES) if label != "other" else "-"
        hint = f"   [{style}]" if label != "other" else ""
        input(f"[{i+1}/{len(prompts)}]  Say:  >>> {prompt} <<<{hint}    (ENTER when ready)")
        while True:
            audio = record_window()
            warns, peak_db = check(audio, label)
            status = "  ".join(f"⚠ {w}" for w in warns) or "ok"
            cmd = input(f"     peak {peak_db:5.1f} dBFS  {status}   > ").strip().lower()
            if cmd == "p":
                sd.play(audio, SR); sd.wait()
                cmd = input("     ENTER=keep  r=redo  s=skip  q=quit > ").strip().lower()
            if cmd == "r":
                continue
            break
        if cmd == "q":
            break
        if cmd != "s":
            name = f"{args.speaker}_{session}_{i:03d}_{label}.wav"
            sf.write(os.path.join(DATA, "raw", label, name), audio, SR, subtype="PCM_16")
            meta.writerow(dict(file=f"raw/{label}/{name}", label=label, prompt=prompt, style=style,
                               speaker=args.speaker, session=session, env=args.env,
                               distance=args.distance, timestamp=time.strftime("%Y-%m-%d %H:%M:%S")))
            meta_f.flush()
            saved[label] += 1
        i += 1

    meta_f.close()
    print(f"\nSaved this session: {saved}")


if __name__ == "__main__":
    main()
