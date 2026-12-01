"""Step 5: lay the synthesized paragraphs on the original timeline and mux the video.

usage: python -m pv.assemble <lecture_dir> [--clip 0-240]

Reads  work/paragraphs.json, work/zh.json, work/tts/
Writes work/zh.wav       the dubbed track
       work/zh.srt       Chinese subtitles, timed to the dubbed track
       work/fit.json     per-paragraph placement, and which ones need a rewrite
       out/<name>.zh.mp4 video + Chinese track (default) + original track + subtitles

Placement keeps the lecturer's rhythm: the silence between two paragraphs is
the silence the original had there, not whatever is left over. The Chinese is
never exactly as long as the English, so the difference is absorbed in four
places, in this order:
  1. pauses: silence is added inside the take's own pauses. The TTS leaves
     true silence there, so this is inaudible, unlike changing speed. A pause
     the lecturer held for LONG_PAUSE or more gets its real length. Nothing
     is ever cut out of a take: a take that is too long is only sped up;
  2. tempo: every take is played at about BASE_TEMPO, because the TTS speaks
     slower than wanted; what is left is taken up by varying that between
     MIN_TEMPO and MAX_TEMPO, to end where the original ended;
  3. the gap flexes a little around its original length, within MIN_GAP..MAX_GAP;
  4. drift: a paragraph may start somewhat before or after its original time.
A long original silence (>= ANCHOR_GAP, e.g. writing on the board) re-anchors
the timeline exactly. Paragraphs that still drift more than MAX_DRIFT are
flagged "long"/"short" for a retake or a rewrite.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from pv.check import estimate, strip_tags
from pv.synth import BASE_TEMPO

SR = 24000
MIN_TEMPO, MAX_TEMPO = 1.02, 1.08   # around synth.BASE_TEMPO (1.05), the speed chosen by ear
MIN_GAP, MAX_GAP = 1.0, 1.5   # heard silence between passages, unless the lecturer's own was longer
ANCHOR_GAP = MAX_GAP  # original silences this long keep their length and soak up all drift
MAX_DRIFT = 3.0       # seconds a paragraph may start off its original time
TARGET_RMS_DB = -22.0
LONG_PAUSE = 2.0      # original in-paragraph pauses this long are reproduced exactly


# normalize, silences, edges and fit_pauses take the sample rate as an argument:
# pv.qa.judge runs them on single takes, outside main(), which sets SR.
def normalize(x, sr):
    """Bring every paragraph to the same speech loudness (RMS over voiced frames)."""
    win = sr // 50
    n = len(x) // win
    rms = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1))
    voiced = rms[rms > 10 ** (-45 / 20)]
    if len(voiced) == 0:
        return x
    gain = 10 ** (TARGET_RMS_DB / 20) / np.sqrt((voiced**2).mean())
    return x * min(gain, 0.95 / (np.abs(x).max() + 1e-9))


def silences(x, sr, min_len=0.2):
    """[(start, end)] in samples of the quiet stretches inside a take."""
    win = sr // 100
    n = len(x) // win
    quiet = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1)) < 10 ** (-42 / 20)
    out, a = [], None
    for k, q in enumerate(list(quiet) + [False]):
        if q and a is None:
            a = k
        elif not q and a is not None:
            if (k - a) * win >= min_len * sr and a > 0 and k < n:
                out.append((a * win, k * win))
            a = None
    return out


def edges(x, sr):
    """Seconds of silence at the start and at the end of a take."""
    win = sr // 200
    n = len(x) // win
    loud = np.nonzero(np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1)) > 10 ** (-45 / 20))[0]
    if len(loud) == 0:
        return 0.0, 0.0
    return loud[0] * win / sr, (len(x) - (loud[-1] + 1) * win) / sr


def fit_pauses(x, sr, target, en):
    """Add silence inside the pauses of take `x` to bring it up toward `target` seconds.

    `en` is the paragraph's English with <N.Ns> pause markers; it says how long the
    lecturer's own pauses were and roughly where. Only ever lengthens. Returns the
    longer take and the seconds of padding: silence spread over the take's pauses
    (step 2), apart from what reproduces the lecturer's long pauses (step 1).
    """
    sil = silences(x, sr)
    if not sil:
        return x, 0.0
    length = np.array([(b - a) / sr for a, b in sil])
    want = length.copy()
    fixed = np.zeros(len(sil), dtype=bool)
    marks = [(m.start() / len(en), float(m.group(1))) for m in re.finditer(r"<([\d.]+)s>", en)]
    # 1. a long pause of the lecturer's: give its real length to the take's pause nearest that spot
    for pos, secs in marks:
        if secs >= LONG_PAUSE:
            mid = np.array([(a + b) / 2 / len(x) for a, b in sil])
            near = np.where((np.abs(mid - pos) < 0.2) & ~fixed)[0]
            if len(near):
                k = near[np.argmax(length[near])]
                want[k], fixed[k] = max(secs, length[k]), True
    # 2. spread what is still missing over the other pauses, each growing by a limited share
    missing = target - (len(x) / sr + (want - length).sum())
    room = (0.6 * want + 0.15) * ~fixed
    padding = 0.0
    if missing > 0 and room.sum() > 0:
        want += room * min(1.0, missing / room.sum())
        padding = float(room.sum() * min(1.0, missing / room.sum()))

    parts, pos = [], 0
    for (a, b), w in zip(sil, want):
        half = (a + b) // 2
        parts += [x[pos:half], np.zeros(max(0, round(w * sr) - (b - a)))]
        pos = half
    parts.append(x[pos:])
    return np.concatenate(parts), padding


def place(p, prev, prev_end):
    """Where paragraph `p`'s speech starts when the one before it, `prev` (None for the
    first), ended at `prev_end`: the original gap, flexed toward the original start."""
    if prev is None:
        return p["start"]
    g = p["start"] - prev["end"]
    lo = max(MIN_GAP, 0.7 * g)
    hi = 1e9 if g >= ANCHOR_GAP else max(lo, min(1.4 * g + 0.2, MAX_GAP))
    return prev_end + min(max(p["start"] - prev_end, lo), hi)


def fit_take(x, sr, span, en):
    """Fit a synthesized take into `span` seconds of the original timeline: first silence
    into its pauses, then a tempo within MIN_TEMPO..MAX_TEMPO. main() places every take
    with this, and pv.qa.judge scores a single take with it, so the score always sees
    what assembly will do.

    Returns the padded take (not yet sped up) and, in seconds of the original timeline:
      natural    the take as synthesized
      paused     after fit_pauses
      padding    silence spread over the take's own pauses (see fit_pauses)
      tempo      the playback speed main() will use
      overflow   speech still running past the span at MAX_TEMPO
      shortfall  span still empty at MIN_TEMPO
    """
    natural = len(x) / sr
    x, padding = fit_pauses(normalize(x, sr), sr, span * BASE_TEMPO, en)
    paused = len(x) / sr
    lead, trail = edges(x, sr)
    speech = paused - lead - trail
    tempo = min(max(speech / max(span, 0.1), MIN_TEMPO), MAX_TEMPO)
    return x, {
        "natural": natural, "paused": paused, "padding": padding, "tempo": tempo,
        "overflow": max(0.0, speech / MAX_TEMPO - span), "shortfall": max(0.0, span - speech / MIN_TEMPO),
    }


def atempo(x, factor):
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
         "-af", f"atempo={factor:.4f}", "-f", "f32le", "-"],
        input=x.astype("<f4").tobytes(), capture_output=True, check=True,
    )
    return np.frombuffer(p.stdout, dtype="<f4").astype(np.float64)


def fade(x, secs=0.008):
    n = min(int(secs * SR), len(x) // 2)
    x = x.copy()
    ramp = np.linspace(0, 1, n)
    x[:n] *= ramp
    x[len(x) - n :] *= ramp[::-1]
    return x


def cues(text, t0, t1):
    """Split a paragraph into subtitle cues, timed by each piece's estimated share."""
    pieces, buf = [], ""
    for part in re.split(r"(?<=[。？！，：])", text):
        buf += part
        plain = strip_tags(buf).strip()
        if plain and (plain[-1] in "。？！" or len(plain) >= 16):
            pieces.append(buf)
            buf = ""
    if strip_tags(buf).strip():
        pieces.append(buf)
    elif pieces:
        pieces[-1] += buf
    weights = [estimate(p) for p in pieces]
    out, t = [], t0
    for p, w in zip(pieces, weights):
        d = (t1 - t0) * w / sum(weights)
        out.append((t, t + d, re.sub(r"\s+", " ", strip_tags(p)).strip(" ，。：")))
        t += d
    return out


def original(lec, a, b):
    """The original sound from a to b seconds, mono at SR: a passage someone else speaks."""
    src = next((lec / "src").glob("*.m4a"), None) or next((lec / "src").glob("*.mp4"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(src),
                          "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def srt_time(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lecture_dir", type=Path)
    ap.add_argument("--clip", help="START-END seconds: mux only this part of the video")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every paragraph's placement")
    ap.add_argument("--tts", default="tts", help="directory under work/ holding the takes")
    args = ap.parse_args()
    lec, work = args.lecture_dir, args.lecture_dir / "work"
    paras = json.loads((work / "paragraphs.json").read_text())
    zh = json.loads((work / "zh.json").read_text())
    index = json.loads((work / args.tts / "index.json").read_text())
    todo = [p for p in paras if (str(p["id"]) in index or p.get("orig")) and str(p["id"]) in zh]
    tag = "" if args.tts == "tts" else "." + args.tts.removeprefix("tts.")  # keeps builds' outputs apart
    global SR  # takes from other engines come at 44.1 or 48 kHz; work at the takes' own rate
    SR = sf.info(work / args.tts / f"{next(p for p in todo if not p.get('orig'))['id']}.wav").samplerate

    track = np.zeros(int((todo[-1]["end"] + 60) * SR))
    fit, subs, prev_end, units, secs = [], [], 0.0, 0.0, 0.0
    for k, p in enumerate(todo):
        pid = str(p["id"])
        kept = bool(p.get("orig"))   # someone else speaking: the original sound, at its own speed
        if kept:
            x = original(lec, p["start"] - 0.1, p["end"] + 0.1)
        else:
            x, sr = sf.read(work / args.tts / f"{pid}.wav")
            assert sr == SR
        natural = len(x) / SR
        # gap before this paragraph: the original one, flexed toward the original start
        start = place(p, todo[k - 1] if k else None, prev_end)
        # aim to end where the original ended: first by editing pauses, then by tempo
        if kept:
            x, tempo = normalize(x, SR), 1.0
        else:
            x, f = fit_take(x, SR, p["end"] - start, p["en"])
            tempo = f["tempo"]
        paused = len(x) / SR
        if abs(tempo - 1) > 0.01:
            x = atempo(x, tempo)
        else:
            tempo = 1.0
        x = fade(x)
        # `start` and `end` are where the speech begins and ends; the take's own
        # leading and trailing silence is kept and simply overlaps the gaps
        lead, trail = edges(x, SR)
        a = max(int((start - lead) * SR), 0)
        track[a : a + len(x)] += x
        end = a / SR + len(x) / SR - trail

        drift = start - p["start"]
        flags = []
        if drift > MAX_DRIFT or end - p["end"] > MAX_DRIFT:
            flags.append("long")
        if end - p["end"] < -MAX_DRIFT:
            flags.append("short")
        fit.append({
            "id": p["id"], "orig_start": p["start"], "orig_dur": p["dur"], "start": round(start, 2),
            "natural": round(natural, 2), "pause_edit": round(paused - natural, 2), "tempo": round(tempo, 3), "ratio": round(natural / p["dur"], 2),
            "drift": round(drift, 2), "end_drift": round(end - p["end"], 2),
            "gap": round(start - prev_end, 2) if k else 0.0, "flags": flags,
        })
        subs += cues(zh[pid]["zh"], start, end)
        prev_end = end
        if not kept:
            units += estimate(zh[pid]["zh"])
            secs += natural / BASE_TEMPO

    track = track[: int((prev_end + 1) * SR)]
    sf.write(work / f"zh{tag}.wav", np.clip(track, -1, 1), SR, subtype="PCM_16")
    (work / f"zh{tag}.srt").write_text(
        "".join(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n\n" for i, (a, b, t) in enumerate(subs, 1))
    )
    (work / f"fit{tag}.json").write_text(json.dumps(fit, ensure_ascii=False, indent=1))

    flagged = [f for f in fit if f["flags"]]
    tempos = [f["tempo"] for f in fit]
    print(f"{len(fit)} paragraphs placed; tempo x{min(tempos):.2f}..x{max(tempos):.2f}; "
          f"max |drift| {max(abs(f['drift']) for f in fit):.2f}s; {len(flagged)} flagged")
    print(f"estimate/measured = {units / secs:.3f}  (multiply UNITS_PER_SEC in pv/check.py by this to re-fit)")
    for f in fit:
        if f["flags"] or args.verbose:
            print(f"  {f['id']:>4} orig {f['orig_dur']:5.1f}s synth {f['natural']:5.1f}s pauses {f['pause_edit']:+.1f}s tempo x{f['tempo']:.2f} "
                  f"gap {f['gap']:.2f}s drift {f['drift']:+.2f}s end {f['end_drift']:+.2f}s {','.join(f['flags'])}")

    video = next((lec / "src").glob("*.video.mp4"), None) or next((lec / "src").glob("*.mp4"))
    orig = next((lec / "src").glob("*.m4a"), None)
    out = lec / "out"
    out.mkdir(exist_ok=True)
    name = video.name.replace(".video.mp4", "").replace(".mp4", "")
    cut = []
    if args.clip:
        a, b = args.clip.split("-")
        cut = ["-ss", a, "-to", b]
        name += f".clip{a}-{b}"
    name += tag
    cmd = ["ffmpeg", "-v", "error", "-y", *cut, "-i", str(video), *cut, "-i", str(work / f"zh{tag}.wav")]
    maps = ["-map", "0:v:0", "-map", "1:a:0"]
    meta = ["-metadata:s:a:0", "language=zho", "-metadata:s:a:0", "title=中文配音", "-disposition:a:0", "default"]
    n_in = 2
    if orig:
        cmd += [*cut, "-i", str(orig)]
        maps += ["-map", f"{n_in}:a:0"]
        meta += ["-metadata:s:a:1", "language=eng", "-metadata:s:a:1", "title=English", "-disposition:a:1", "0"]
        n_in += 1
    cmd += [*cut, "-i", str(work / f"zh{tag}.srt")]
    maps += ["-map", f"{n_in}:s:0"]
    meta += ["-metadata:s:s:0", "language=zho", "-metadata:s:s:0", "title=中文"]
    dst = out / f"{name}.zh.mp4"
    subprocess.run(
        [*cmd, *maps, "-c:v", "copy", "-c:a:0", "aac", "-b:a:0", "128k", "-ar:a:0", "48000",
         *(["-c:a:1", "copy"] if orig else []), "-c:s", "mov_text", *meta, "-shortest" if args.clip else "-y", str(dst)],
        check=True,
    )
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
