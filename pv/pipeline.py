"""Steps 3 and 4 as a pipeline: synthesis and checking run as two queues.

usage: python -m pv.pipeline run    <lecture_dir> [<lecture_dir> ...] [--tts tts.v3] [--ids 0-20]
       python -m pv.pipeline watch  <lecture_dir> [...]     progress of a run going on elsewhere
       python -m pv.pipeline report <lecture_dir> [...]     the passages whose script needs work

Queue 1 asks the Fish server for a take of a passage with one seed. Queue 2 has the
take transcribed and judged (pv.qa.judge). A passage whose best take scores at most
synth.GOOD_ENOUGH is done; otherwise its next seed goes back into queue 1, up to
SEEDS seeds. The two run side by side, so the Fish server can later move to another
machine (--server) without the checking waiting on it, or it on the checking.

State lives in work/<tts>/jobs.sqlite, one row per take: (passage, script key, seed).
A changed script has a new key, so editing a passage in zh.json and running again
redoes just that passage, from seed 42. The best take of each passage is copied to
work/<tts>/<id>.wav and recorded in index.json and qa.json, as pv.synth and pv.qa do,
so pv.assemble reads the result unchanged. Candidates wait in work/<tts>/takes/.

When nothing is left to do, `report` lists the passages that used every seed and
says why: if every seed failed the same way (too long, too short, a tag read aloud,
a word misread) the script is the problem and the report says what to change; if
they failed in different ways, someone should listen.
"""
import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import soundfile as sf

from pv.synth import GOOD_ENOUGH, MODEL, REF, SERVER, parse_ids, speak

SEEDS = 4            # seeds tried per passage before it goes to the report (42..45)
FIRST_SEED = 42
RETRY_WAIT = 10.0    # seconds before trying again after the Fish or ASR server failed
SEED_SPREAD = 0.05    # how much a take's length varies between seeds: past this the script, not the seed, is off
CHARS_PER_SEC = 4.65  # pv.check's speaking rate, to turn seconds into characters to cut or add

SCHEMA = """
CREATE TABLE IF NOT EXISTS takes (
    pid TEXT, key TEXT, seed INTEGER, text TEXT,
    state TEXT,                -- queued, speaking, spoken, judging, judged
    wav TEXT, score REAL, result TEXT, error TEXT,
    queued_at REAL, spoken_at REAL, judged_at REAL, speak_sec REAL, judge_sec REAL,
    PRIMARY KEY (pid, key, seed)
);
CREATE TABLE IF NOT EXISTS passages (
    pid TEXT PRIMARY KEY, key TEXT,
    state TEXT                 -- working, passed, exhausted
);
"""


class Lecture:
    """One lecture's script, paragraphs and job database."""

    def __init__(self, lecture_dir, tts, ref=REF):
        self.dir = Path(lecture_dir)
        self.name = self.dir.name
        self.work = self.dir / "work"
        self.out = self.work / tts
        self.tts = tts
        (self.out / "takes").mkdir(parents=True, exist_ok=True)
        self.db_path = self.out / "jobs.sqlite"
        self.ref_audio = self.dir / "ref_audio" / f"{ref}.wav"
        self.ref_text = self.ref_audio.with_suffix(".txt").read_text().strip()
        self.lock = threading.Lock()   # index.json and qa.json are rewritten whole
        self.load()
        with self.db() as db:
            db.executescript(SCHEMA)

    def load(self):
        self.zh = json.loads((self.work / "zh.json").read_text())
        paras = json.loads((self.work / "paragraphs.json").read_text())
        self.para = {str(p["id"]): p for p in paras}
        self.prev = {str(b["id"]): a for a, b in zip([None] + paras, paras)}

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)   # autocommit: one statement at a time
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        try:
            yield db
        finally:
            db.close()

    def key(self, text):
        return hashlib.sha256(json.dumps([text, MODEL, self.ref_text], ensure_ascii=False).encode()).hexdigest()[:16]

    def wanted(self, ids=None):
        """Passages to dub: in zh.json, not someone else speaking, and within --ids."""
        return [p for p in sorted(self.zh, key=int)
                if p in self.para and not self.para[p].get("orig") and (ids is None or int(p) in ids)]

    def read_json(self, name):
        path = self.out / name
        return json.loads(path.read_text()) if path.exists() else {}

    def write_json(self, name, data):
        tmp = self.out / f".{name}.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        tmp.replace(self.out / name)


# ---------------------------------------------------------------- queueing

def plan(lec, ids=None):
    """Put every passage that needs a take into queue 1; pick up where a run stopped."""
    index = lec.read_json("index.json")
    qa = lec.read_json("qa.json")
    with lec.db() as db:
        # a run that was stopped: whatever was in hand goes back to its queue
        db.execute("UPDATE takes SET state='queued' WHERE state='speaking'")
        db.execute("UPDATE takes SET state='spoken' WHERE state='judging'")
        for pid in lec.wanted(ids):
            text = lec.zh[pid]["zh"]
            key = lec.key(text)
            row = db.execute("SELECT key, state FROM passages WHERE pid=?", (pid,)).fetchone()
            if row and row["key"] == key and row["state"] in ("passed", "exhausted"):
                continue
            best = db.execute("SELECT result FROM takes WHERE pid=? AND key=? AND state='judged' ORDER BY score LIMIT 1",
                              (pid, key)).fetchone()
            if best and hopeless(json.loads(best[0])):   # judged before this rule: no more seeds
                db.execute("DELETE FROM takes WHERE pid=? AND key=? AND state='queued'", (pid, key))
                db.execute("INSERT OR REPLACE INTO passages VALUES (?, ?, 'exhausted')", (pid, key))
                continue
            if db.execute("SELECT 1 FROM takes WHERE pid=? AND key=? AND state!='judged'", (pid, key)).fetchone():
                db.execute("INSERT OR REPLACE INTO passages VALUES (?, ?, 'working')", (pid, key))
                continue   # already queued or in hand
            old = index.get(pid, {})
            if old.get("key") == key and (lec.out / f"{pid}.wav").exists() and not db.execute(
                    "SELECT 1 FROM takes WHERE pid=? AND key=?", (pid, key)).fetchone():
                # a take made before the pipeline: judge it like any other, as seed old["seed"]
                q = qa.get(pid, {})
                cached = q.get("heard") if q.get("key") == key and q.get("seed") == old["seed"] else None
                db.execute("INSERT INTO takes (pid, key, seed, text, state, wav, result, queued_at, spoken_at) "
                           "VALUES (?, ?, ?, ?, 'spoken', ?, ?, ?, ?)",
                           (pid, key, old["seed"], text, f"{pid}.wav",
                            json.dumps({"heard": cached, "tried": old.get("tried", old["seed"])}, ensure_ascii=False),
                            time.time(), time.time()))
                db.execute("INSERT OR REPLACE INTO passages VALUES (?, ?, 'working')", (pid, key))
                continue
            seeds = [r[0] for r in db.execute("SELECT seed FROM takes WHERE pid=? AND key=?", (pid, key))]
            tried = max(seeds + ([old.get("tried", 0)] if old.get("key") == key else []), default=FIRST_SEED - 1)
            db.execute("INSERT OR REPLACE INTO passages VALUES (?, ?, 'working')", (pid, key))
            if tried < FIRST_SEED + SEEDS - 1:
                enqueue(db, pid, key, tried + 1, text)
            else:
                db.execute("UPDATE passages SET state='exhausted' WHERE pid=?", (pid,))


def enqueue(db, pid, key, seed, text):
    db.execute("INSERT OR IGNORE INTO takes (pid, key, seed, text, state, queued_at) VALUES (?, ?, ?, ?, 'queued', ?)",
               (pid, key, seed, text, time.time()))


def claim(lec, src, dst):
    """Take the oldest row in state `src` and mark it `dst`; None if the queue is empty."""
    with lec.db() as db:
        return db.execute(
            f"UPDATE takes SET state=? WHERE rowid = (SELECT rowid FROM takes WHERE state=? "
            f"ORDER BY queued_at, CAST(pid AS INTEGER) LIMIT 1) RETURNING *", (dst, src)).fetchone()


# ---------------------------------------------------------------- the two workers

class Worker(threading.Thread):
    """Takes jobs from the lectures one lecture at a time, in the order given: the next
    lecture starts only when the one before has nothing left in either queue, so each
    lecture finishes (and has its report) before the next begins."""

    def __init__(self, lectures, status):
        super().__init__(daemon=True)
        self.lectures, self.status = lectures, status
        self.current, self.error, self.done = None, None, False

    def run(self):
        while True:
            lec = next((l for l in self.lectures if not idle(l)), None)
            if lec is None:
                self.done = True
                return
            job = claim(lec, *self.states)
            if not job:
                time.sleep(0.5)   # the other queue still has work that may come back here
                continue
            self.current = (lec.name, job["pid"], job["seed"], time.time())
            try:
                self.work(lec, job)
                self.error = None
            except Exception as e:   # a server down or a bad response: put it back, wait, go on
                self.error = f"{lec.name} #{job['pid']}: {type(e).__name__}: {str(e)[:160]}"
                with lec.db() as db:
                    db.execute("UPDATE takes SET state=?, error=? WHERE pid=? AND key=? AND seed=?",
                               (self.states[0], self.error, job["pid"], job["key"], job["seed"]))
                time.sleep(RETRY_WAIT)
            finally:
                self.current = None


class Speaker(Worker):
    """Queue 1: one take per job from the Fish server."""
    states = ("queued", "speaking")

    def __init__(self, lectures, status, server):
        super().__init__(lectures, status)
        self.server = server
        self.client = httpx.Client(timeout=900)

    def work(self, lec, job):
        t = time.time()
        x, sr = speak(self.client, job["text"], job["seed"], lec.ref_audio, lec.ref_text, self.server)
        name = f"takes/{job['pid']}-{job['key']}-{job['seed']}.wav"
        sf.write(lec.out / name, x, sr, subtype="PCM_16")
        with lec.db() as db:
            db.execute("UPDATE takes SET state='spoken', wav=?, spoken_at=?, speak_sec=?, error=NULL "
                       "WHERE pid=? AND key=? AND seed=?",
                       (name, time.time(), time.time() - t, job["pid"], job["key"], job["seed"]))


class Judge(Worker):
    """Queue 2: transcribe and judge a take, keep the best, and send the passage back
    to queue 1 with its next seed while no take is good enough."""
    states = ("spoken", "judging")

    def work(self, lec, job):
        from pv.qa import judge

        pid, key, seed = job["pid"], job["key"], job["seed"]
        t = time.time()
        x, sr = sf.read(lec.out / job["wav"])
        cached = json.loads(job["result"] or "{}")
        j = judge(x, sr, job["text"], lec.para[pid], lec.prev[pid], heard=cached.get("heard"))
        if "tried" in cached:   # a take from before the pipeline: seeds up to this one were used then
            j["tried"] = cached["tried"]
        with lec.db() as db:
            db.execute("UPDATE takes SET state='judged', score=?, result=?, judged_at=?, judge_sec=?, error=NULL "
                       "WHERE pid=? AND key=? AND seed=?",
                       (j["score"], json.dumps(j, ensure_ascii=False), time.time(), time.time() - t, pid, key, seed))
            rows = db.execute("SELECT * FROM takes WHERE pid=? AND key=? AND state='judged' ORDER BY score, seed",
                              (pid, key)).fetchall()
            best = rows[0]
            tried = max(max(r["seed"], json.loads(r["result"]).get("tried", 0)) for r in rows)
            if best["seed"] == seed:
                self.keep(lec, pid, key, best, j, tried)
            elif job["wav"] != f"{pid}.wav":
                (lec.out / job["wav"]).unlink(missing_ok=True)   # worse than what is kept
            if lec.key(lec.zh.get(pid, {}).get("zh", "")) != key:
                return   # the script changed while this take was out; plan() will start over
            if best["score"] <= GOOD_ENOUGH:
                db.execute("UPDATE passages SET state='passed' WHERE pid=?", (pid,))
            elif hopeless(json.loads(best["result"])):
                db.execute("UPDATE passages SET state='exhausted' WHERE pid=?", (pid,))
            elif tried < FIRST_SEED + SEEDS - 1:
                enqueue(db, pid, key, tried + 1, job["text"])
            else:
                db.execute("UPDATE passages SET state='exhausted' WHERE pid=?", (pid,))
        self.status.append((lec.name, pid, seed, j, best["seed"] == seed))

    def keep(self, lec, pid, key, row, j, tried):
        """The best take so far: where pv.assemble and pv.qa look for it."""
        if row["wav"] != f"{pid}.wav":
            shutil.move(lec.out / row["wav"], lec.out / f"{pid}.wav")
            with lec.db() as db:   # the earlier best is gone: its file was this name
                db.execute("UPDATE takes SET wav=NULL WHERE pid=? AND wav=?", (pid, f"{pid}.wav"))
                db.execute("UPDATE takes SET wav=? WHERE pid=? AND key=? AND seed=?", (f"{pid}.wav", pid, key, row["seed"]))
        with lec.lock:
            index = lec.read_json("index.json")
            index[pid] = {"key": key, "seed": row["seed"], "dur": j["dur"], "cer": j["cer"], "score": j["score"], "tried": tried}
            lec.write_json("index.json", index)
            qa = lec.read_json("qa.json")
            qa[pid] = {"key": key, "seed": row["seed"], **j}
            lec.write_json("qa.json", qa)


def hopeless(j):
    """A take so far too long or too short that another seed will not bring it in:
    the script needs to change, so the passage goes straight to the report."""
    from pv.qa import OVERFLOW_FREE, PAD_FREE

    spread = SEED_SPREAD * j["target"]
    return j["overflow"] - OVERFLOW_FREE > spread or j["padding"] - PAD_FREE > spread


def idle(lec):
    with lec.db() as db:
        return not db.execute("SELECT 1 FROM takes WHERE state!='judged' LIMIT 1").fetchone()


# ---------------------------------------------------------------- progress

def counts(lec, ids=None):
    with lec.db() as db:
        t = {r[0]: r[1] for r in db.execute("SELECT state, COUNT(*) FROM takes GROUP BY state")}
        p = {r[0]: r[1] for r in db.execute("SELECT state, COUNT(*) FROM passages GROUP BY state")}
    total = sum(t.values())
    return {
        "takes": total,
        "spoken": total - t.get("queued", 0) - t.get("speaking", 0),
        "judged": t.get("judged", 0),
        "waiting_speak": t.get("queued", 0), "waiting_judge": t.get("spoken", 0),
        "passages": len(lec.wanted(ids)),
        "passed": p.get("passed", 0), "working": p.get("working", 0), "exhausted": p.get("exhausted", 0),
    }


def recent(lectures, n=14):
    rows = []
    for lec in lectures:
        with lec.db() as db:
            for r in db.execute("SELECT * FROM takes WHERE state='judged' AND result IS NOT NULL "
                                "ORDER BY judged_at DESC LIMIT ?", (n,)):
                rows.append((r["judged_at"] or 0, lec.name, r))
    return sorted(rows, key=lambda r: r[0], reverse=True)[:n]


def why(j):
    """A take's trouble in a few words."""
    out = []
    if j["overflow"] > 0:
        out.append(f"超出 {j['overflow']:.1f}s")
    if j["padding"] > 3.0:
        out.append(f"补静音 {j['padding']:.1f}s")
    if j["shortfall"] > 0:
        out.append(f"缺 {j['shortfall']:.1f}s")
    if j["extra"]:
        out.append("念出 " + " ".join(j["extra"]))
    if "cer" in j["flags"] or j["cer"] > 0.06:
        out.append(f"字错 {j['cer']:.0%}")
    if "pause" in j["flags"]:
        out.append(f"卡顿 {j['max_pause']:.1f}s")
    return "，".join(out)


def render(lectures, speaker, judge_w, started, ids=None):
    from rich.console import Group
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text

    def clock(sec):
        sec = int(sec)
        return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"

    def avg(col):
        vals = []
        for lec in lectures:
            with lec.db() as db:
                vals += [r[0] for r in db.execute(f"SELECT {col} FROM takes WHERE {col} IS NOT NULL "
                                                  f"ORDER BY rowid DESC LIMIT 10")]
        return sum(vals) / len(vals) if vals else None

    grid = Table.grid(padding=(0, 2))
    grid.add_column(); grid.add_column(); grid.add_column(justify="right"); grid.add_column()
    for lec in lectures:
        c = counts(lec, ids)
        grid.add_row(Text(lec.name, style="bold"), "", "", "")
        grid.add_row("  合成", ProgressBar(total=max(c["takes"], 1), completed=c["spoken"], width=36),
                     f"{c['spoken']}/{c['takes']}", f"排队 {c['waiting_speak']}")
        grid.add_row("  验证", ProgressBar(total=max(c["takes"], 1), completed=c["judged"], width=36),
                     f"{c['judged']}/{c['takes']}", f"排队 {c['waiting_judge']}")
        grid.add_row("  段落", ProgressBar(total=max(c["passages"], 1), completed=c["passed"] + c["exhausted"],
                                         width=36, complete_style="green"),
                     f"{c['passed'] + c['exhausted']}/{c['passages']}",
                     Text.assemble(("通过 ", ""), (str(c["passed"]), "green"), ("  进行中 ", ""), (str(c["working"]), "yellow"),
                                   ("  用完种子 ", ""), (str(c["exhausted"]), "red")))

    def doing(w, label, col):
        if w is None:   # watching a run in another process: what it holds is in the database
            state = {"speak_sec": "speaking", "judge_sec": "judging"}[col]
            held, err = [], None
            for lec in lectures:
                with lec.db() as db:
                    held += [f"{lec.name} #{r['pid']} 种子 {r['seed']}" for r in
                             db.execute("SELECT pid, seed FROM takes WHERE state=?", (state,))]
                    e = db.execute("SELECT error FROM takes WHERE error IS NOT NULL AND state!='judged' LIMIT 1").fetchone()
                    err = err or (e and e[0])
            a = avg(col)
            line = Text(f"{label}：{'、'.join(held) if held else '等待'}{f'  约 {a:.0f} 秒/条' if a else ''}",
                        style=None if held else "dim")
            if err and col == "speak_sec":
                line.append(f"\n  ⚠ {err}", style="red")
            return line
        if w.done:
            return Text(f"{label}：完成", style="green")
        a = avg(col)
        rate = f"  约 {a:.0f} 秒/条" if a else ""
        if w.current:
            name, pid, seed, t0 = w.current
            line = Text(f"{label}：{name} #{pid} 种子 {seed}  {time.time() - t0:4.0f}s{rate}")
        else:
            line = Text(f"{label}：等待{rate}", style="dim")
        if w.error:
            line.append(f"\n  ⚠ {w.error}", style="red")
        return line

    table = Table(expand=True, header_style="bold", show_edge=False)
    for col, kw in [("课", {}), ("段", {"justify": "right"}), ("种子", {"justify": "right"}),
                    ("时长/目标", {"justify": "right"}), ("速度", {"justify": "right"}),
                    ("字错", {"justify": "right"}), ("得分", {"justify": "right"}), ("结果", {"ratio": 1})]:
        table.add_column(col, **kw)
    for _, name, r in recent(lectures):
        j = json.loads(r["result"])
        ok = j["score"] <= GOOD_ENOUGH
        mark = Text("✓ 通过", style="green") if ok else Text("✗ " + (why(j) or f"得分 {j['score']:.3f}"), style="red")
        table.add_row(name, r["pid"], str(r["seed"]), f"{j['dur']:.1f}/{j['target']:.1f}", f"{j['tempo']:.2f}",
                      f"{j['cer']:.2f}", f"{j['score']:.3f}", mark)

    if speaker is None:   # watching: count from the first take of this run, not from when watching began
        firsts = []
        for lec in lectures:
            with lec.db() as db:
                firsts += [r[0] for r in db.execute("SELECT MIN(queued_at) FROM takes WHERE state!='judged' "
                                                    "OR judged_at > (SELECT MAX(queued_at) FROM takes) - 86400") if r[0]]
        started = min(firsts, default=started)
    head = Text(f"已用 {clock(time.time() - started)}", style="dim")
    return Panel(Group(head, grid, Text(""), doing(speaker, "合成", "speak_sec"),
                       doing(judge_w, "验证", "judge_sec"), Text(""), table),
                 title="persona_video 流水线", border_style="cyan")


# ---------------------------------------------------------------- report

def report(lec, ids=None, write=True):
    """Passages that used every seed, grouped by what the script needs; and passages
    that passed but should be listened to."""
    rows = []
    with lec.db() as db:
        for pid in lec.wanted(ids):
            key = lec.key(lec.zh[pid]["zh"])
            st = db.execute("SELECT state FROM passages WHERE pid=? AND key=?", (pid, key)).fetchone()
            takes = [dict(r) | {"j": json.loads(r["result"])} for r in db.execute(
                "SELECT * FROM takes WHERE pid=? AND key=? AND state='judged' ORDER BY seed", (pid, key))]
            if st and takes:
                rows.append((pid, st["state"], takes))

    edit, listen = [], []
    for pid, state, takes in rows:
        js = [t["j"] for t in takes]
        best = min(js, key=lambda j: j["score"])
        seeds = "、".join(f"{t['seed']}（{why(t['j']) or '合格'}）" for t in takes)
        if state == "exhausted":
            common_extra = set.intersection(*[{w.lower() for w in j["extra"]} for j in js])
            if all(j["overflow"] > 1.0 for j in js):
                cut = (min(j["overflow"] for j in js) - 1.0 + 0.5) * CHARS_PER_SEC   # OVERFLOW_FREE, plus a margin
                edit.append((pid, "太长", f"每个种子都超出结尾，删约 {cut:.0f} 字（先删口头禅和重复）", seeds))
            elif all(j["padding"] > 3.0 for j in js):   # PAD_FREE
                add = (min(j["padding"] for j in js) - 3.0) * CHARS_PER_SEC
                edit.append((pid, "太短", f"每个种子都要补 3 秒以上静音，加约 {add:.0f} 字（补回口头禅、更口语的说法）", seeds))
            elif common_extra:
                edit.append((pid, "念出词", f"每个种子都多出 {'、'.join(sorted(common_extra))}：念出了标签，"
                             f"或把某个英文词读错了，改那一处的写法", seeds))
            elif all(j["cer"] > 0.06 for j in js):
                edit.append((pid, "读错", f"每个种子字错率都高（最好 {best['cer']:.0%}），对照识别结果找读错的词", seeds))
            else:
                listen.append((pid, "原因不一", f"各个种子问题不同，保留了得分最好的种子 {min(takes, key=lambda t: t['j']['score'])['seed']}", seeds))
        elif best["flags"]:
            listen.append((pid, "通过但有标记", why(best) or "、".join(best["flags"]), seeds))

    lines = [f"# {lec.name} · {lec.tts} 报告", "",
             f"{len(lec.wanted(ids))} 段，其中 {sum(s == 'passed' for _, s, _ in rows)} 段通过，"
             f"{sum(s == 'exhausted' for _, s, _ in rows)} 段用完 {SEEDS} 个种子。", ""]
    for title, items in [("需要改稿子", edit), ("需要人听", listen)]:
        lines += [f"## {title}（{len(items)}）", ""]
        if items:
            lines += ["| 段 | 问题 | 怎么改 / 为什么听 | 各个种子 |", "|---|---|---|---|"]
            lines += [f"| {pid} | {kind} | {what} | {seeds} |" for pid, kind, what, seeds in items]
        else:
            lines.append("无。")
        lines.append("")
    lines.append("改完 zh.json 后再运行 `python -m pv.pipeline run` 即可：只有改过的段落会重新合成。")
    text = "\n".join(lines) + "\n"
    if write:
        (lec.out / "report.md").write_text(text)
    return text, edit, listen


def print_report(console, lec, ids=None):
    from rich.table import Table

    _, edit, listen = report(lec, ids)
    c = counts(lec, ids)
    console.rule(f"{lec.name} 报告 · 通过 {c['passed']} / 用完种子 {c['exhausted']} / 共 {c['passages']} 段")
    for title, items, style in [("需要改稿子", edit, "red"), ("需要人听", listen, "yellow")]:
        t = Table(title=f"{title}（{len(items)}）", title_style=style, show_lines=True, expand=True)
        for col in ("段", "问题", "怎么改 / 为什么听", "各个种子"):
            t.add_column(col)
        for item in items:
            t.add_row(*item)
        console.print(t)
    console.print(f"[dim]写入 {lec.out / 'report.md'}[/dim]")


# ---------------------------------------------------------------- main

def main():
    from rich.console import Console
    from rich.live import Live

    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "watch", "report"])
    ap.add_argument("lecture_dirs", type=Path, nargs="+")
    ap.add_argument("--tts", default="tts.v3", help="directory under work/ for the takes")
    ap.add_argument("--ids", type=parse_ids, help="only these passages")
    ap.add_argument("--server", default=SERVER, help="the Fish server")
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--dry", action="store_true", help="run: only queue the work and show the plan")
    args = ap.parse_args()
    console = Console()
    lectures = [Lecture(d, args.tts, args.ref) for d in args.lecture_dirs]

    if args.command == "report":
        for lec in lectures:
            print_report(console, lec, args.ids)
        return

    speaker = judge_w = None
    if args.command == "run":
        for lec in lectures:
            plan(lec, args.ids)
        if args.dry:
            for lec in lectures:
                with lec.db() as db:
                    q = db.execute("SELECT state, COUNT(*), GROUP_CONCAT(pid || ':' || seed, ' ') FROM takes "
                                   "WHERE state!='judged' GROUP BY state").fetchall()
                console.print(lec.name, counts(lec, args.ids), *[(r[0], r[1], r[2]) for r in q])
            return
        status = []
        speaker, judge_w = Speaker(lectures, status, args.server), Judge(lectures, status)
        speaker.start(); judge_w.start()
    started = time.time()

    def finished():
        if args.command == "run":
            return speaker.done and judge_w.done
        return all(idle(lec) for lec in lectures)

    reported = set()
    if console.is_terminal:
        with Live(render(lectures, speaker, judge_w, started, args.ids), console=console, refresh_per_second=2) as live:
            while not finished():
                time.sleep(0.5)
                live.update(render(lectures, speaker, judge_w, started, args.ids))
    else:   # a log, not a screen: one line per judged take, and each lecture's report when it is done
        seen, reported = 0, set()
        while not finished():
            time.sleep(1)
            for lec in lectures:
                if lec.name not in reported and idle(lec) and args.command == "run":
                    print_report(console, lec, args.ids)
                    reported.add(lec.name)
            if args.command == "run":
                for name, pid, seed, j, kept in status[seen:]:
                    print(f"{name} #{pid:>3} seed {seed}  {j['dur']:6.1f}/{j['target']:5.1f}s  tempo {j['tempo']:.3f}  "
                          f"cer {j['cer']:.2f}  score {j['score']:.3f} {'*' if kept else ' '} "
                          f"{'ok' if j['score'] <= GOOD_ENOUGH else why(j)}", flush=True)
                seen = len(status)
                for w, label in ((speaker, "synth"), (judge_w, "judge")):
                    if w.error:
                        print(f"[{label}] {w.error}", file=sys.stderr, flush=True)
    for lec in lectures:
        if not (not console.is_terminal and lec.name in reported):
            print_report(console, lec, args.ids)


if __name__ == "__main__":
    main()
