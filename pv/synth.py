"""Step 3: synthesize each translated paragraph with Fish Audio Drama 3.

usage: python -m pv.synth <lecture_dir> [--ids 0-12,40] [--tries 3] [--retake 7,9] [--tts tts.x]

Talks to the mlx-audio server (start it with scripts/start_fish.sh).

Reads  work/zh.json            {"<id>": {"zh": "..."}}
Writes work/tts/<id>.wav       44.1 kHz mono, exactly as the server returned it
       work/tts/index.json     {"<id>": {key, seed, tried, dur, score}}

A paragraph is regenerated only when its text or the settings change (the cache
key).

The same text comes out longer or shorter depending on the seed, and now and
then a take misreads a word or speaks a tag aloud. So each take is scored by
pv.qa.judge: how well pv.assemble can fit it to the original timeline (overrunning
is costly, ending a little early is cheap) and Qwen3-ASR's transcript against the
script; while the score is above GOOD_ENOUGH, up to --tries more seeds are tried
and the best take is kept. --retake forces more tries. After a change to the
scoring, `pv.qa --rescore` updates the stored scores without synthesizing.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import httpx
import soundfile as sf

SERVER = "http://127.0.0.1:8100"
MODEL = str(Path.home() / ".cache/persona_video/models/fish-audio-drama-3-4bit")
# The voice to clone: ref_audio/<REF>.wav and its transcript ref_audio/<REF>.txt.
# Sampling is left at the model's defaults.
REF = "jialan_both"

# Fish speaks slower than wanted, so pv.assemble plays every take at about
# BASE_TEMPO. A take should therefore last BASE_TEMPO x the original speech.
BASE_TEMPO = 1.05

GOOD_ENOUGH = 0.05   # pv.qa.judge's score at which a take is kept without trying more seeds


def parse_ids(spec):
    ids = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        ids.update(range(int(a), int(b or a) + 1))
    return ids


def speak(client, text, seed, ref_audio, ref_text, server=SERVER):
    """One take: (float samples, sample rate)."""
    r = client.post(f"{server}/v1/audio/speech", json={
        "model": MODEL, "input": text, "ref_audio": str(ref_audio), "ref_text": ref_text,
        "seed": seed, "response_format": "wav",
    })
    if r.status_code != 200:
        raise RuntimeError(f"fish server {r.status_code}: {r.text[:300]}")
    x, sr = sf.read(io.BytesIO(r.content))
    return (x if x.ndim == 1 else x.mean(axis=1)), sr


def main():
    from pv.qa import judge   # pv.qa imports this module

    ap = argparse.ArgumentParser()
    ap.add_argument("lecture_dir", type=Path)
    ap.add_argument("--ids", type=parse_ids)
    ap.add_argument("--retake", type=parse_ids, default=set(), help="ids to try more seeds on even if already good")
    ap.add_argument("--tries", type=int, default=3, help="extra seeds to try per paragraph while the take is off")
    ap.add_argument("--server", default=SERVER)
    ap.add_argument("--ref", default=REF, help="reference voice: ref_audio/<name>.wav with <name>.txt")
    ap.add_argument("--tts", default="tts", help="directory under work/ for the takes")
    args = ap.parse_args()
    lec, work = args.lecture_dir, args.lecture_dir / "work"
    out = work / args.tts
    out.mkdir(exist_ok=True)
    zh = json.loads((work / "zh.json").read_text())
    paras = json.loads((work / "paragraphs.json").read_text())
    para = {str(p["id"]): p for p in paras}
    prev = {str(b["id"]): a for a, b in zip([None] + paras, paras)}
    kept = {str(p["id"]) for p in paras if p.get("orig")}   # original sound: nothing to synthesize
    ap_ref = lec / "ref_audio" / f"{args.ref}.wav"
    ref_audio, ref_text = ap_ref, ap_ref.with_suffix(".txt").read_text().strip()
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    with httpx.Client(timeout=900) as client:
        for pid in sorted(zh, key=int):
            if args.ids is not None and int(pid) not in args.ids and int(pid) not in args.retake:
                continue
            if pid in kept:
                continue
            text = zh[pid]["zh"]
            key = hashlib.sha256(json.dumps([text, MODEL, ref_text], ensure_ascii=False).encode()).hexdigest()[:16]
            old = index.get(pid, {})
            best = old if old.get("key") == key and (out / f"{pid}.wav").exists() else None
            retake = int(pid) in args.retake and best is not None
            if best and not retake and (best["score"] <= GOOD_ENOUGH or best["tried"] >= 42 + args.tries):
                continue
            seed = best["tried"] + 1 if best else 42
            last = seed + args.tries - 1 if retake else 42 + args.tries
            while seed <= last:
                x, sr = speak(client, text, seed, ref_audio, ref_text, args.server)
                j = judge(x, sr, text, para[pid], prev[pid])
                sc = j["score"]
                keep = best is None or sc < best["score"]
                print(f"{pid:>4} seed {seed} {j['dur']:6.2f}s / {j['target']:5.1f}s  tempo x{j['tempo']:.3f}  pad {j['padding']:.1f}s"
                      f"  over {j['overflow']:.1f}s  short {j['shortfall']:.1f}s  cer {j['cer']:.2f}"
                      f"{'  extra ' + ' '.join(j['extra']) if j['extra'] else ''}  score {sc:.3f} {'*' if keep else ' '} {text[:30]}", flush=True)
                if keep:
                    sf.write(out / f"{pid}.wav", x, sr, subtype="PCM_16")
                    best = {"key": key, "seed": seed, "dur": j["dur"], "cer": j["cer"], "score": sc}
                index[pid] = {**best, "tried": seed}
                index_path.write_text(json.dumps(index, indent=1))
                if best["score"] <= GOOD_ENOUGH and not retake:
                    break
                seed += 1


if __name__ == "__main__":
    main()
