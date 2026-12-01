"""Check translated paragraphs before synthesis: tags, and estimated spoken length.

usage: python -m pv.check <lecture_dir> [--ids 0-14]

Prints one line per paragraph: target seconds (the original speech), estimated
seconds for the Chinese, and the ratio. After synthesis the measured duration
replaces the estimate. Exit status 1 if a tag is malformed or is not written with a space on both sides.
"""
import argparse
import json
import re
import sys
from pathlib import Path

# Fish Audio Drama 3 takes two kinds of bracketed cue. Sounds take time; delivery cues
# ("[apologetic]", "[calm, explaining]") are free-form English and colour what follows.
SOUND_SEC = {"pause": 0.6, "long pause": 1.0, "emmm": 0.5, "clear throat": 0.5, "laughing": 0.6, "breathy": 0.3,
             "breathe": 0.4}
TAG = re.compile(r"\[([^\]]*)\]")
SPAN = re.compile(r"</?very fluent>")   # wraps a phrase with an English term in it; says nothing itself
DELIVERY = re.compile(r"[a-z]+(,? [a-z]+){0,5}")   # lower-case English words, at most six

# Seconds are as heard in the final video, i.e. after pv.assemble has sped the take
# up by synth.BASE_TEMPO. `python -m pv.assemble` prints the measured rate to re-fit.
UNITS_PER_SEC = 4.65
COMMA_SEC = 0.11
STOP_SEC = 0.23


def strip_tags(text):
    return TAG.sub("", SPAN.sub("", text))


def estimate(text):
    """Rough spoken seconds of a tagged Chinese paragraph."""
    tags = TAG.findall(text)
    plain = strip_tags(text)
    han = len(re.findall(r"[一-鿿]", plain))
    latin = len(re.findall(r"[A-Za-z]+", plain))
    digits = len(re.findall(r"\d", plain))
    units = han + 2.0 * latin + 1.5 * digits
    return (
        units / UNITS_PER_SEC
        + sum(SOUND_SEC.get(t, 0.0) for t in tags)
        + COMMA_SEC * len(re.findall(r"[，、,：:；;]", plain))
        + STOP_SEC * len(re.findall(r"[。？！?!…]", plain))
    )


def main():
    from pv.synth import parse_ids

    ap = argparse.ArgumentParser()
    ap.add_argument("lecture_dir", type=Path)
    ap.add_argument("--ids", type=parse_ids)
    ap.add_argument("--zh", default="zh.json", help="script file under work/ to check")
    args = ap.parse_args()
    work = args.lecture_dir / "work"
    paras = {str(p["id"]): p for p in json.loads((work / "paragraphs.json").read_text())}
    zh = json.loads((work / args.zh).read_text())
    idx_path = work / "tts" / "index.json"
    index = json.loads(idx_path.read_text()) if idx_path.exists() else {}

    bad = False
    for pid in sorted(zh, key=int):
        if args.ids is not None and int(pid) not in args.ids:
            continue
        text, p = zh[pid]["zh"], paras[pid]
        if p.get("orig"):   # someone else speaking: the text is only a subtitle
            if TAG.search(text) or SPAN.search(text):
                bad = True
                print(f"{pid:>4} ORIGINAL SOUND: the subtitle must not carry tags")
            else:
                print(f"{pid:>4} original sound, subtitle only")
            continue
        unknown = [t for t in TAG.findall(text) if t not in SOUND_SEC and not DELIVERY.fullmatch(t)]
        # a tag needs a space on both sides, must not open or close the paragraph, and must not repeat
        unspaced = len(TAG.findall(text)) - len(re.findall(r"(?:(?<= )|^)\[[^\]]*\](?= )", text))
        doubled = len(re.findall(r"\]\s*\[", text))
        # a fluent span reads Chinese, English, Chinese: no English at either edge, no tags inside
        spans = re.findall(r"<very fluent>(.*?)</very fluent>", text)
        badspan = [x for x in spans if not re.fullmatch(r"[一-鿿][^\[\]]*[A-Za-z][^\[\]]*[一-鿿]", x)]
        badspan += ["unpaired"] * (len(SPAN.findall(text)) != 2 * len(spans))
        bad |= bool(unknown or unspaced or doubled or badspan)
        est = estimate(text)
        ratio = est / p["dur"]
        mark = "" if 0.9 <= ratio <= 1.08 else ("  << too long" if ratio > 1.08 else "  << too short")
        line = f"{pid:>4} target {p['dur']:5.1f}s  est {est:5.1f}s  x{ratio:.2f}{mark}"
        if pid in index:
            line += f"   (last synth {index[pid]['dur']:.1f}s)"
        if badspan:
            line += f"   BAD FLUENT SPAN {badspan}"
        if unknown:
            line += f"   UNKNOWN TAGS {unknown}"
        if unspaced:
            line += f"   {unspaced} TAG(S) WITHOUT A SPACE ON BOTH SIDES"
        if doubled:
            line += "   TAGS IN A ROW"
        print(line)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
