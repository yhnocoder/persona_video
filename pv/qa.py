"""Step 4: machine-listen to every synthesized paragraph and flag suspect takes.

usage: python -m pv.qa <lecture_dir> [--ids 0-14] [--tts tts.x] [--rescore]

Reads  work/paragraphs.json, work/zh.json, work/tts/
Writes work/tts/qa.json   {"<id>": {key, seed, heard, cer, extra, max_pause, rate, fit numbers, score, flags}}
       work/tts/index.json  only with --rescore: each take's score, recomputed

judge() is the one place a take is judged: pv.synth chooses takes by its score,
pv.qa prints and stores its result. A new check goes there.

The transcript is cached in qa.json per take (key + seed); everything else is
recomputed from the wav on every run, so a change to the scoring needs no new
ASR call. --rescore also writes the new scores into index.json, which pv.synth
reads to decide whether a passage still needs another seed.

Checks, per paragraph:
  cer        Qwen3-ASR (served by oMLX) transcribes the take; the character error
             rate against the script catches skipped, repeated or garbled words.
             It writes down repeats and fillers as spoken, where Whisper tidied
             them away, so a doubled or dropped restart shows up.
  extra      English words heard that the script does not have: a tag read
             aloud ("very fluent", "breathe") or a word made up. Few characters,
             so the error rate barely moves; flagged on its own.
  max_pause  longest silence inside the take. Flagged only past STALL: shorter
             silences are mostly asked for ([long pause]) and pv.assemble
             lengthens pauses anyway. A flag means: listen there.
  rate       script units per second; far from the median means the model
             rushed, dragged, or cut off.
  fit        the take run through pv.assemble.fit_take as if it were placed
             alone, the paragraph before it having ended on time: the tempo it
             gets, the padding added to its pauses, and how far it would still
             overrun (overflow) or leave empty (shortfall) its slot.
A flagged take is a candidate for `pv.synth --retake`. This finds broken takes;
it cannot tell whether a clean take sounds natural. That part needs ears.
"""
import argparse
import io
import json
import re
import statistics
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from pv.assemble import fit_take, place
from pv.check import estimate, strip_tags
from pv.synth import BASE_TEMPO, GOOD_ENOUGH, parse_ids

CER_FLAG = 0.15
STALL = 3.0   # seconds of silence inside a take that is likely the model hanging
RATE_BAND = (0.75, 1.3)   # allowed measured/estimated duration

# The score: 0 when nothing could be gained from another seed. Duration is scored
# in seconds of the original timeline, after pv.assemble has done what it can.
# Scale: the old score's duration term was |dur / target - 1|, so 0.05 (synth's
# GOOD_ENOUGH) was 3 s on a 60 s passage.
EXTRA_WORD = 0.1   # per English word heard that the script does not have (a tag read aloud)
CER_FREE = 0.06   # ASR noise on a clean take; set for Whisper, likely too generous for Qwen3-ASR
OVERFLOW_FREE = 1.0   # seconds a take may run past its passage end: a start a little late is fine (README: two or three seconds)
OVERFLOW_COST = 0.1   # per second past OVERFLOW_FREE at MAX_TEMPO: pushes the next one late, 1.5 s in all fails
SHORTFALL_COST = 0.01   # per second still missing at MIN_TEMPO: only a longer silence after it, 5 s fails
PAD_FREE = 3.0   # seconds of silence fit_pauses may spread over a take's pauses before it sounds dragged
PAD_COST = 0.02   # per second of padding beyond PAD_FREE, 2.5 s more fails


ASR_SERVER = "http://127.0.0.1:11000"   # oMLX
ASR_MODEL = "Qwen3-ASR-1.7B-8bit"

# Script and transcript are compared by sound: both become toneless pinyin, so
# characters that sound alike (他/它, 作/做, 计数/技术) are equal without a list. A
# character counts as every reading it has, so a polyphone matches on any of them
# (地 is di or de, and equals 的). What is left to even out is what pinyin cannot see:
FILLERS = re.compile(r"[嗯呃额啊哎唉诶欸]")   # [emmm] and other sound tags come out as these
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9]*")    # an English term; its spelling comes from the script (see terms)
DIGIT = "零一二三四五六七八九"


def say_number(m):
    """Arabic numerals as the script writes them: 10.3 -> 十点三, 01 -> 零一, 2013 -> 二零一三, 70% -> 百分之七十."""
    whole, _, frac = m.group(1).partition(".")
    if whole.startswith("0") and len(whole) > 1 or re.fullmatch(r"(19|20)\d\d", whole):
        said = "".join(DIGIT[int(d)] for d in whole)   # a code or a year: digit by digit
    else:
        said = _positional(int(whole))
    if frac:
        said += "点" + "".join(DIGIT[int(d)] for d in frac)
    return ("百分之" + said) if m.group(2) else said


def _positional(n):
    if n >= 10 ** 8:
        return "".join(DIGIT[int(d)] for d in str(n))
    if n >= 10 ** 4:
        hi, lo = divmod(n, 10 ** 4)
        return _positional(hi) + "万" + ("零" if 0 < lo < 1000 else "") + (_positional(lo) if lo else "")
    out, zero = "", False
    for unit, v in (("千", 1000), ("百", 100), ("十", 10), ("", 1)):
        d, n = divmod(n, v)
        if d:
            out += ("零" if zero and out else "") + DIGIT[d] + unit
            zero = False
        else:
            zero = bool(out)
    out = out or "零"
    return out[1:] if out.startswith("一十") else out


def norm(s):
    """What was said, as a list of sounds: per Chinese character the set of its toneless
    pinyin readings, per English word the word. Fillers and punctuation are dropped,
    numerals are read out the way the script writes them."""
    from pypinyin import Style, pinyin

    # digits ending a code (B01, GPT4) are read one by one; word2vec keeps its 2
    s = re.sub(r"(?<=[A-Za-z])(\d+)(?![A-Za-z\d])", lambda m: " " + "".join(DIGIT[int(d)] for d in m.group(1)), s)
    s = re.sub(r"(?<![A-Za-z])(\d+(?:\.\d+)?)(?![A-Za-z\d])\s*(%)?", say_number, s)
    s = FILLERS.sub("", s).replace("两", "二")   # 两万 and 二万 are the same number
    out = []
    for piece in re.findall(r"[一-鿿]+|[A-Za-z][A-Za-z0-9]*", s):
        if LATIN.fullmatch(piece):
            out.append(frozenset([piece.lower()]))
        else:
            out += [frozenset(r) for r in pinyin(piece, style=Style.NORMAL, heteronym=True)]
    return out


def terms(text):
    """The English terms of a script, handed to the ASR so it spells them the same way
    (word2vec, not "word to vec"). Only the terms: the sentences themselves are not
    given, so the ASR cannot fill in what the take left out."""
    return ", ".join(dict.fromkeys(LATIN.findall(strip_tags(text))))


def extra_english(text, heard):
    """English words in the transcript that are nowhere in the script's English. Words
    are compared by their letters alone, so "SkipGram" passes for "skip-gram" and "B01"
    for "B 零一"."""
    letters = lambda w: re.sub(r"[^a-z]", "", w.lower())
    said = letters("".join(LATIN.findall(strip_tags(text))))
    return [w for w in LATIN.findall(heard) if letters(w) not in said]


def cer(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (not r & h)))   # same if any reading is shared
        prev = cur
    return prev[-1] / max(len(ref), 1)


def max_pause(x, sr):
    win = sr // 50
    n = len(x) // win
    quiet = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1)) < 10 ** (-42 / 20)
    best = run = 0
    for q in quiet:
        run = run + 1 if q else 0
        best = max(best, run)
    return best / 50


def _api_key():
    return json.loads((Path.home() / ".omlx/settings.json").read_text())["auth"]["api_key"]


def transcribe(x, sr, text):
    """Qwen3-ASR's transcript of a take."""
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    r = httpx.post(f"{ASR_SERVER}/v1/audio/transcriptions", timeout=600,
                   headers={"Authorization": f"Bearer {_api_key()}"},
                   files={"file": ("take.wav", buf.getvalue(), "audio/wav")},
                   data={"model": ASR_MODEL, "language": "zh", **({"prompt": t} if (t := terms(text)) else {})})
    if r.status_code != 200:
        raise RuntimeError(f"oMLX ASR {r.status_code}: {r.text[:300]}")
    return r.json()["text"]


def judge(x, sr, text, para, prev=None, heard=None, rate_med=None):
    """Everything known about one take, and its score (0 = nothing to gain from another seed).

    `para` is the paragraph from paragraphs.json, `prev` the one before it (None for
    the first); the take is placed as if `prev` ended on time. `heard` is a cached
    transcript of this very take; without it the ASR is asked, the only slow step.
    `rate_med` is the median rate over the lecture's takes; the rate flag needs it.
    Writes nothing, so it can run on any take, kept or not.

    Long silences are not scored: many are asked for ([long pause], the lecturer's
    own pauses), and a stall is flagged for listening. A tag read aloud is too short
    to move the error rate, so each extra English word costs EXTRA_WORD on its own.
    """
    if heard is None:
        heard = transcribe(x, sr, text)
    err = round(cer(norm(strip_tags(text)), norm(heard)), 3)
    extra = extra_english(text, heard)
    start = place(para, prev, prev["end"] if prev else None)
    _, fit = fit_take(x, sr, para["end"] - start, para["en"])
    cost = {"long": OVERFLOW_COST * max(0.0, fit["overflow"] - OVERFLOW_FREE), "short": SHORTFALL_COST * fit["shortfall"],
            "padded": PAD_COST * max(0.0, fit["padding"] - PAD_FREE)}
    score = sum(cost.values()) + max(0.0, err - CER_FREE) + EXTRA_WORD * len(extra)
    rate = len(x) / sr / estimate(text)
    flags = []
    if err > CER_FLAG:
        flags.append("cer")
    if extra:
        flags.append("tag")
    if (mp := max_pause(x, sr)) > STALL:
        flags.append("pause")
    if rate_med and not RATE_BAND[0] <= rate / rate_med <= RATE_BAND[1]:
        flags.append("rate")
    flags += [k for k, c in cost.items() if c > GOOD_ENOUGH]   # alone enough to want another seed
    return {
        "heard": heard, "cer": err, "extra": extra, "max_pause": round(mp, 2), "rate": round(rate, 2),
        "dur": round(fit["natural"], 2), "target": round((para["end"] - start) * BASE_TEMPO, 2),
        "tempo": round(fit["tempo"], 3), "padding": round(fit["padding"], 2),
        "overflow": round(fit["overflow"], 2), "shortfall": round(fit["shortfall"], 2),
        "score": round(score, 3), "flags": flags,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lecture_dir", type=Path)
    ap.add_argument("--ids", type=parse_ids)
    ap.add_argument("--tts", default="tts", help="directory under work/ holding the takes")
    ap.add_argument("--rescore", action="store_true", help="write the recomputed scores into index.json")
    args = ap.parse_args()
    work = args.lecture_dir / "work"
    zh = json.loads((work / "zh.json").read_text())
    paras = json.loads((work / "paragraphs.json").read_text())
    prev = {str(b["id"]): a for a, b in zip([None] + paras, paras)}
    para = {str(p["id"]): p for p in paras}
    index_path = work / args.tts / "index.json"
    index = json.loads(index_path.read_text())
    qa_path = work / args.tts / "qa.json"
    qa = json.loads(qa_path.read_text()) if qa_path.exists() else {}

    ids = [p for p in sorted(index, key=int) if p in zh and (args.ids is None or int(p) in args.ids)]
    rates = [sf.info(work / args.tts / f"{p}.wav").duration / estimate(zh[p]["zh"]) for p in ids]
    med = statistics.median(rates)
    n_flag = 0
    for pid in ids:
        x, sr = sf.read(work / args.tts / f"{pid}.wav")
        take = {"key": index[pid]["key"], "seed": index[pid]["seed"]}
        old = qa.get(pid, {})
        cached = old.get("heard") if old.get("key") == take["key"] and old.get("seed") == take["seed"] else None
        q = qa[pid] = {**take, **judge(x, sr, zh[pid]["zh"], para[pid], prev[pid], cached, med)}
        qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=1))
        if args.rescore:
            index[pid].update(cer=q["cer"], score=q["score"])
            index_path.write_text(json.dumps(index, indent=1))
        n_flag += bool(q["flags"])
        print(f"{pid:>4} cer {q['cer']:.2f}  pause {q['max_pause']:.2f}s  rate x{q['rate']/med:.2f}  "
              f"tempo x{q['tempo']:.3f} pad {q['padding']:.1f}s over {q['overflow']:.1f}s short {q['shortfall']:.1f}s  "
              f"score {q['score']:.3f}  {' '.join(q['flags'])} {' '.join(q['extra'])}")
    print(f"{n_flag} of {len(ids)} flagged")


if __name__ == "__main__":
    main()
