# Siri vs Seri (சரி) — why my Mac wakes up when I speak Tamil

In Tamil, **சரி ("seri")** means *"okay / alright"*. It's one of the most common words in everyday conversation.
It also sounds a lot like **"Siri"**. Every time I said *seri* near my MacBook, Siri woke up.

This project started as a small frustration and became a learning project:
**what actually makes "seri" and "Siri" sound different, and can a small model learn to tell them apart?**

---

## Scope

The scope of this project is to **understand the acoustic difference between "Siri" and "seri"** by:

1. Recording my own voice saying *Siri*, *seri*, and other words.
2. Analysing the recordings phonetically: vowels, formants, pitch, loudness, and timing.
3. Training a small keyword-spotting model (`siri` / `seri` / `other`) as a first baseline.

This project does not modify or replace Apple's Siri detector. It is an investigation into the two words and a hands-on way to learn about speech signal processing and wake-word models.

---

## What I found

Both words have the same shape: **s + vowel + r + i**, two syllables, with the same pitch pattern.
The analysis shows that the difference between them comes down mostly to **one sound: the first vowel**.

| Feature | Siri | Seri | How strongly it separates them |
|---|---|---|---|
| First vowel: F2 (tongue frontness) | ~2270 Hz | ~1810 Hz | **Very strong** |
| First vowel: F1 (mouth openness) | ~375 Hz | ~470 Hz | **Very strong** |
| Length of the voiced part | ~375 ms | ~215 ms | Strong |
| Loudness dip at the "r" (tongue tap) | ~3 dB | ~7 dB | Moderate |
| "r" signature (F3 dip) | similar | similar | None |
| Pitch, "s" sound | similar | similar | None |

**Key takeaways**

- **The first vowel is the key.** In *Siri* it is a high, front "ee"-like vowel. In *seri* it is lower and more central, closer to the "e" in *set*. In the vowel-space plot below, the two form clearly separate clusters.
- **The "r" is nearly identical.** I pronounce the "r" in *Siri* as a Tamil-style tap, the same way I do in *seri*. So the "r" gives the detector almost nothing to work with.
- **Pitch and the "s" sound are the same in both words.**
- **Why Siri wakes up:** apart from the vowel, the two words match in sound pattern, syllable count, and rhythm. A wake-word detector is designed to accept *Siri* across many accents and speaking speeds, so a casual *seri* falls very close to what it is listening for.

### Vowel space: the clearest difference
![Vowel space](analysis/out/2_vowel_space.png)

### Formants, pitch, and loudness across the word
![Formant, pitch and loudness tracks](analysis/out/1_tracks.png)

### Average spectrogram of each word
![Average spectrograms](analysis/out/3_spectrograms.png)

> **How to read these plots:** F1 and F2 are *formants*, resonances of the vocal tract that identify a vowel.
> Higher F1 means the mouth is more open. Higher F2 means the tongue is further forward.
> F3 drops sharply for an English-style "r".

---

## Project structure

```
.
├── record.py                  # Guided recorder: randomised prompts, fixed 2 s window, quality checks
├── record_audio.ipynb         # First version of the recorder
├── preprocess.ipynb           # Audio → log-mel spectrograms
├── train.ipynb                # DS-CNN keyword-spotting model (PyTorch)
├── evaluate.ipynb             # Classification report and confusion matrix
├── test.ipynb                 # Live microphone test
├── analysis/
│   ├── seri_vs_siri.py        # Phonetic analysis (formants, pitch, loudness, timing)
│   └── out/                   # Generated figures
└── requirements.txt
```

## Model

A small **depthwise-separable CNN (DS-CNN)**, the architecture family commonly used for on-device keyword spotting.
Input: a 40-band log-mel spectrogram. Output: one of three classes, `siri`, `seri`, or `other`.
The current model is a first baseline. The next version will be trained on a larger, more varied dataset (see the roadmap).

## Data and privacy

The recordings are of my own voice, so **the audio, the derived features, and the trained weights are not included in this repo**
(see `.gitignore`). You can record your own dataset with:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python record.py --speaker me --env quiet --distance near
```

Then run the analysis on your own voice:

```bash
.venv/bin/python analysis/seri_vs_siri.py
```

It would be fun to see whether other Tamil speakers show the same vowel difference.

---

## Roadmap

- [x] Record an initial dataset (Siri / seri / other)
- [x] Phonetic analysis of the two words
- [x] Baseline DS-CNN keyword-spotting model
- [ ] Larger dataset: more sessions, environments, distances, and speaking styles, plus look-alike words (*serious, sorry, siru, seru, saree…*)
- [ ] Recordings from more Tamil speakers
- [ ] Improved training pipeline: word-centred windows, augmentation, held-out test set
- [ ] Explainability: check that the model focuses on the vowel, as the analysis suggests
- [ ] Real-time streaming detector
- [ ] Experiment: which of my "seri" takes actually wake up Siri, and do they have the most "ee"-like vowel?
