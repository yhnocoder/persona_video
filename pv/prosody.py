"""Step 1b: measure how animated the lecturer is in each paragraph.

usage: python -m pv.prosody <lecture_dir>

Adds to every entry of work/paragraphs.json:
  energy   how far this paragraph's delivery is from the lecturer's own average,
           in standard deviations: mean of the z-scores of pitch height, pitch
           range and loudness. Around 0 is their normal voice; +1 and above is
           where they get excited or emphatic; -1 and below is an aside.
The translator uses it to decide which paragraphs get a livelier delivery.
"""
import argparse
import json
import subprocess
from pathlib import Path

import librosa
import numpy as np

SR = 16000
HOP = 320


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lecture_dir", type=Path)
    args = ap.parse_args()
    lec = args.lecture_dir
    src = next((lec / "src").glob("*.m4a"), None) or next((lec / "src").glob("*.mp4"))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    audio = np.frombuffer(raw, dtype="<f4")
    path = lec / "work" / "paragraphs.json"
    paras = json.loads(path.read_text())

    feats = []
    for p in paras:
        x = audio[int(p["start"] * SR) : int(p["end"] * SR)]
        if len(x) < SR // 2:
            feats.append([np.nan] * 3)
            continue
        f0 = librosa.yin(x, fmin=70, fmax=350, sr=SR, frame_length=1024, hop_length=HOP)
        rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=HOP)[0][: len(f0)]
        f0 = f0[: len(rms)]
        voiced = (rms > np.percentile(rms, 40)) & (f0 > 75) & (f0 < 340)
        if voiced.sum() < 20:
            feats.append([np.nan] * 3)
            continue
        st = 12 * np.log2(f0[voiced])
        feats.append([np.median(st), np.percentile(st, 90) - np.percentile(st, 10),
                      20 * np.log10(np.sqrt((rms[voiced] ** 2).mean()))])
    feats = np.array(feats)
    z = (feats - np.nanmean(feats, axis=0)) / np.nanstd(feats, axis=0)
    for p, row in zip(paras, z):
        p["energy"] = 0.0 if np.isnan(row).any() else round(float(row.mean()), 1)
    path.write_text(json.dumps(paras, ensure_ascii=False, indent=1))
    e = np.array([p["energy"] for p in paras])
    print(f"energy: {np.sum(e >= 1)} paragraphs >= +1, {np.sum(e <= -1)} <= -1, of {len(e)}")


if __name__ == "__main__":
    main()
