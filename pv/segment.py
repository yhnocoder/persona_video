"""Step 1: cut the lecture into passages of about a minute, at changes of topic.

usage: python -m pv.segment <lecture_dir> --sentences
       python -m pv.segment <lecture_dir> [--srt official.srt] [--out paragraphs.json]

Reads  work/asr/en.json     (parakeet-mlx --output-format json)
       work/cuts.json       where each passage begins, chosen by reading the transcript
Writes work/sentences.json  the transcript as timed sentences, for choosing the cuts
       work/paragraphs.json

A passage is what the TTS speaks in one request. Where to cut is a question of
meaning: a passage should be one stretch of the lecturer's thought (a topic, an
example, an aside), because the TTS carries one delivery through a passage and
starts afresh at the next. So the cuts are chosen by a reader, following
prompts/segment.md, from work/sentences.json, and written to work/cuts.json.

Without work/cuts.json the lecture is cut by pause length alone (the longest
pause among the sentence ends that give a passage of MIN_DUR..MAX_DUR). That is
a stand-in for trying things out, not a substitute: a long pause is often
mid-topic and a change of topic often has no pause.

Pauses inside a passage are kept in the English text as <0.8s> markers so the
translator can turn them into a pause tag or a filler word at the matching place.
"""
import argparse
import json
import re
from pathlib import Path

# Long passages: judged by ear, one take of about a minute hangs together far better
# than three takes of twenty seconds, because the TTS carries its delivery across.
HARD_GAP = 3.0      # silence after a sentence that always ends the paragraph
SOFT_GAP = 1.2      # silence after a sentence that ends a paragraph of MIN_DUR or more
MIN_DUR = 30.0
TARGET_DUR = 45.0   # past this, end at the next sentence end
MAX_DUR = 80.0      # past this, go back to the last sentence end, or cut at a pause
MARK_GAP = 0.45     # pauses at least this long are shown to the translator


def load_words(path):
    """Merge parakeet subword tokens into words: [{text, start, end}]."""
    words = []
    for sent in json.loads(Path(path).read_text())["sentences"]:
        for tok in sent["tokens"]:
            t = tok["text"]
            if t.startswith(" ") or not words:
                words.append({"text": t.strip(), "start": tok["start"], "end": tok["end"]})
            else:
                words[-1]["text"] += t
                if re.search(r"\w", t):  # punctuation tokens carry padded times
                    words[-1]["end"] = tok["end"]
    return [w for w in words if w["text"]]


def split_paragraphs(words):
    """Cut where the lecturer paused longest: among the sentence ends that would make a
    paragraph of MIN_DUR..MAX_DUR, take the one followed by the longest silence, leaning
    toward TARGET_DUR. A silence of HARD_GAP after a sentence always cuts."""
    ends = lambda w: w["text"][-1] in ".?!"
    gap = lambda i: words[i + 1]["start"] - words[i]["end"] if i + 1 < len(words) else 99.0
    paras, first = [], 0
    while first < len(words):
        t0 = words[first]["start"]
        cut, best = None, None
        for i in range(first, len(words)):
            dur = words[i]["end"] - t0
            if dur > MAX_DUR:
                break
            if ends(words[i]) and gap(i) >= HARD_GAP:
                cut = i
                break
            if ends(words[i]) and dur >= MIN_DUR:
                score = gap(i) - abs(dur - TARGET_DUR) / 40    # 40 s off target costs as much as 1 s of pause
                if best is None or score > best[0]:
                    best = (score, i)
        else:
            cut = len(words) - 1
        if cut is None and best is not None:
            cut = best[1]
        if cut is None:
            # no sentence end in range: the longest pause after a comma, or any pause
            body = [i for i in range(first, len(words) - 1) if MIN_DUR <= words[i]["end"] - t0 <= MAX_DUR]
            commas = [i for i in body if words[i]["text"][-1] in ",;:"]
            cut = max(commas or body or [len(words) - 1], key=gap)
        paras.append(words[first : cut + 1])
        first = cut + 1
    return paras


def render(para):
    out = []
    for i, w in enumerate(para):
        out.append(w["text"])
        if i + 1 < len(para):
            gap = para[i + 1]["start"] - w["end"]
            if gap >= MARK_GAP:
                out.append(f"<{gap:.1f}s>")
    return " ".join(out)


def parse_srt(path):
    cues = []
    ts = lambda s: sum(float(x) * m for x, m in zip(s.replace(",", ".").split(":"), (3600, 60, 1)))
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8-sig").strip()):
        lines = block.strip().splitlines()
        if len(lines) >= 3 and "-->" in lines[1]:
            a, b = lines[1].split("-->")
            cues.append((ts(a.strip()), ts(b.strip()), " ".join(lines[2:])))
    return cues


def sentences(words):
    """Group words into sentences: [[word, ...], ...]."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w["text"][-1] in ".?!":
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lecture_dir", type=Path)
    ap.add_argument("--sentences", action="store_true", help="only write work/sentences.json")
    ap.add_argument("--srt", type=Path, help="human-made English subtitles, used as a spelling reference")
    ap.add_argument("--out", default="paragraphs.json", help="file under work/ to write")
    args = ap.parse_args()
    work = args.lecture_dir / "work"

    words = load_words(work / "asr" / "en.json")
    sents = sentences(words)
    if args.sentences:
        rows = [{"i": i, "start": round(s[0]["start"], 2), "end": round(s[-1]["end"], 2),
                 "gap_after": round(sents[i + 1][0]["start"] - s[-1]["end"], 2) if i + 1 < len(sents) else 0.0,
                 "text": " ".join(w["text"] for w in s)} for i, s in enumerate(sents)]
        (work / "sentences.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"{len(rows)} sentences -> work/sentences.json")
        return

    cuts_path = work / "cuts.json"
    if cuts_path.exists():
        cuts = json.loads(cuts_path.read_text())
        firsts = sorted({c["first"] for c in cuts} | {0})
        if firsts[-1] >= len(sents):
            raise SystemExit(f"cuts.json names sentence {firsts[-1]} but there are only {len(sents)}")
        topics = {c["first"]: c.get("topic", "") for c in cuts}
        kept = {c["first"] for c in cuts if c.get("orig")}   # someone else speaking: keep the original sound
        paras = [[w for s in sents[a:b] for w in s] for a, b in zip(firsts, firsts[1:] + [len(sents)])]
        topic_of = [topics.get(a, "") for a in firsts]
        orig_of = [a in kept for a in firsts]
        print("cut by meaning, from work/cuts.json")
    else:
        paras, topic_of, orig_of = split_paragraphs(words), None, None
        print("no work/cuts.json: cut by pause length only (see prompts/segment.md)")

    cues = parse_srt(args.srt) if args.srt else []
    out = []
    for n, para in enumerate(paras):
        start, end = para[0]["start"], para[-1]["end"]
        item = {
            "id": n,
            "start": round(start, 2),
            "end": round(end, 2),
            "dur": round(end - start, 2),
            "en": render(para),
        }
        if topic_of:
            item["topic"] = topic_of[n]
            if orig_of[n]:
                item["orig"] = True
        if cues:  # cues whose midpoint falls in this paragraph
            item["en_ref"] = " ".join(c[2] for c in cues if start - 0.5 <= (c[0] + c[1]) / 2 <= end + 0.5)
        out.append(item)
    for a, b in zip(out, out[1:]):
        a["gap_after"] = round(b["start"] - a["end"], 2)
    out[-1]["gap_after"] = 0.0

    (work / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    durs = sorted(p["dur"] for p in out)
    print(f"{len(out)} passages, dur median {durs[len(durs)//2]:.1f}s, min {durs[0]:.1f}s, max {durs[-1]:.1f}s")
    for p in out:
        if p["dur"] > 90:
            print(f"  passage {p['id']} is {p['dur']:.0f}s: longer than 90s, split it")


if __name__ == "__main__":
    main()
