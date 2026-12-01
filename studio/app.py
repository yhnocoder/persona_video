"""Fish TTS studio: a local page for trying texts on Fish Audio Drama 3.

Start it with scripts/studio.sh, then open http://127.0.0.1:8200.

It owns three things:
  - the Fish server (mlx-audio on port 8100): started on demand or from the page,
    warmed up once so the first real take is not slowed by the model load;
  - a job queue: a submission returns at once, one worker generates takes in order;
  - the history: every take's text, settings and audio, kept in studio/data/.
"""
import ctypes
import json
import logging
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from queue import Queue

import psutil
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AUDIO = DATA / "audio"
AUDIO.mkdir(parents=True, exist_ok=True)
HISTORY = DATA / "history.json"
VOICES = DATA / "voices.json"

FISH_PORT = 8100
FISH = f"http://127.0.0.1:{FISH_PORT}"
MODEL = str(Path.home() / ".cache/persona_video/models/fish-audio-drama-3-4bit")
DEFAULT_VOICES = {
    "jialan": {
        "ref_audio": str(Path.home() / "Courses/cs224n/lectures/lec02/ref_audio/jialan.wav"),
        "ref_text": "我跟你们说啊，我之前玩那个手机游戏，就是特别吓人的那种。我特别害怕，但是又特别想玩，你们懂吗？然后我就一直纠结要不要继续。",
    }
}

lock = threading.RLock()
todo: Queue = Queue()
jobs: list[dict] = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
voices: dict = json.loads(VOICES.read_text()) if VOICES.exists() else DEFAULT_VOICES
fish = {"proc": None, "warm": False, "warming": False, "error": ""}

# Takes that were waiting or running when the studio last stopped never finished.
for j in jobs:
    if j["status"] in ("queued", "running"):
        j.update(status="error", error="工作室重启前未完成")


def save():
    tmp = HISTORY.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, ensure_ascii=False, indent=1))
    tmp.replace(HISTORY)


def touch(job, **changes):
    with lock:
        job.update(changes, rev=job.get("rev", 0) + 1)
        save()


def fish_up():
    try:
        urllib.request.urlopen(f"{FISH}/v1/models", timeout=1.5)
        return True
    except (urllib.error.URLError, OSError):
        return False


def fish_status():
    """stopped | starting | loading (model warming up) | ready"""
    proc = fish["proc"]
    if fish_up():   # one that was already running when the studio started counts as ready
        return "loading" if fish["warming"] else "ready"
    if proc is not None and proc.poll() is None:
        return "starting"
    return "stopped"


def speak(payload, timeout=1200):
    req = urllib.request.Request(
        f"{FISH}/v1/audio/speech", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout).read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Fish 服务返回 {e.code}: {e.read().decode(errors='replace')[:300]}") from None


def fish_start():
    """Start the server if needed and load the model with one throwaway take."""
    with lock:
        if fish["warming"] or (fish_up() and fish["warm"]):
            return
        fish.update(warming=True, error="")
        if not fish_up() and (fish["proc"] is None or fish["proc"].poll() is not None):
            log = open(DATA / "fish-server.log", "ab")
            fish["proc"] = subprocess.Popen(
                [sys.executable, str(ROOT.parent / "pv" / "fish_server.py"), "--host", "127.0.0.1", "--port", str(FISH_PORT)],
                stdout=log, stderr=log, cwd=DATA,
            )

    def warm():
        try:
            for _ in range(120):
                if fish_up():
                    break
                if fish["proc"] is not None and fish["proc"].poll() is not None:
                    raise RuntimeError("Fish 服务启动失败，见 studio/data/fish-server.log")
                time.sleep(0.5)
            else:
                raise RuntimeError("Fish 服务 60 秒内没有响应")
            v = next(iter(voices.values()))
            speak({"model": MODEL, "input": "好。", "ref_audio": v["ref_audio"], "ref_text": v["ref_text"],
                   "seed": 1, "response_format": "wav"})
            fish["warm"] = True
        except Exception as e:  # shown on the page
            fish["error"] = str(e)
        finally:
            fish["warming"] = False

    threading.Thread(target=warm, daemon=True).start()


def fish_stop():
    with lock:
        proc, fish["proc"] = fish["proc"], None
        fish.update(warm=False, error="")
    if proc is not None and proc.poll() is None:
        proc.terminate()
    else:  # one started outside the studio, e.g. by scripts/start_fish.sh
        subprocess.run(["pkill", "-f", f"(mlx_audio.server|fish_server.py).*--port {FISH_PORT}"])


def worker():
    while True:
        job = todo.get()
        with lock:
            if job not in jobs:  # deleted while waiting
                continue
        try:
            fish_start()
            while fish["warming"]:
                time.sleep(0.3)
            if fish["error"]:
                raise RuntimeError(fish["error"])
            touch(job, status="running", started=time.time())
            payload = {"model": MODEL, "input": job["text"], "ref_audio": job["ref_audio"], "ref_text": job["ref_text"],
                       "seed": job["seed"], "response_format": "wav"}
            payload |= {k: job[k] for k in ("temperature", "top_p") if job.get(k) is not None}
            if job.get("opening"):  # see pv/fish_server.py
                payload["voice"] = json.dumps({"audio": str(AUDIO / f"{job['opening']}.wav"), "text": job["opening_text"]},
                                              ensure_ascii=False)
            wav = speak(payload)
            path = AUDIO / f"{job['id']}.wav"
            path.write_bytes(wav)
            touch(job, status="done", duration=round(sf.info(path).duration, 2),
                  took=round(time.time() - job["started"], 1))
        except Exception as e:
            touch(job, status="error", error=str(e))


threading.Thread(target=worker, daemon=True).start()
app = FastAPI()


class NoPolling(logging.Filter):
    """The page asks for /api/state and /api/stats all the time; keep them out of the access log."""

    def filter(self, record):
        msg = record.getMessage()
        return "/api/state" not in msg and "/api/stats" not in msg


logging.getLogger("uvicorn.access").addFilter(NoPolling())


class Submit(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    voice: str
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    takes: int = Field(default=1, ge=1, le=8)
    temperature: float | None = Field(default=None, gt=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    opening: str | None = None   # id of a finished take that every chunk sees as speech already said


class Voice(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    ref_audio: str
    ref_text: str = Field(min_length=1)


class Patch(BaseModel):
    star: bool | None = None
    note: str | None = None


@app.get("/")
def page():
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def state():
    with lock:
        return {"fish": fish_status(), "fish_error": fish["error"], "voices": voices,
                "jobs": [{"id": j["id"], "rev": j.get("rev", 0)} for j in reversed(jobs)]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return find(job_id)


def find(job_id):
    with lock:
        for j in jobs:
            if j["id"] == job_id:
                return j
    raise HTTPException(404, "没有这条记录")


@app.post("/api/jobs")
def submit(body: Submit):
    if body.voice not in voices:
        raise HTTPException(400, "没有这个音色")
    v = voices[body.voice]
    if not Path(v["ref_audio"]).is_file():
        raise HTTPException(400, f"参考音频不存在：{v['ref_audio']}")
    opening = find(body.opening) if body.opening else None
    if opening and not (AUDIO / f"{opening['id']}.wav").is_file():
        raise HTTPException(400, "作为开头的那条还没有音频")
    made = []
    with lock:
        for k in range(body.takes):
            job = {"id": uuid.uuid4().hex[:12], "created": time.time(), "status": "queued", "rev": 0,
                   "text": body.text.strip(), "voice": body.voice, "ref_audio": v["ref_audio"], "ref_text": v["ref_text"],
                   "seed": body.seed + k, "temperature": body.temperature, "top_p": body.top_p,
                   "star": False, "note": ""}
            if opening:
                job |= {"opening": opening["id"], "opening_text": opening["text"]}
            jobs.append(job)
            made.append(job["id"])
            todo.put(job)
        save()
    return {"ids": made}


@app.patch("/api/jobs/{job_id}")
def patch(job_id: str, body: Patch):
    touch(find(job_id), **body.model_dump(exclude_none=True))
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete(job_id: str):
    job = find(job_id)
    if job["status"] == "running":
        raise HTTPException(409, "正在生成，等它结束再删")
    with lock:
        jobs.remove(job)
        save()
    (AUDIO / f"{job_id}.wav").unlink(missing_ok=True)
    return {"ok": True}


@app.get("/audio/{job_id}.wav")
def audio(job_id: str):
    path = AUDIO / f"{find(job_id)['id']}.wav"
    if not path.is_file():
        raise HTTPException(404, "音频还没有生成")
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/voices")
def add_voice(body: Voice):
    if not Path(body.ref_audio).expanduser().is_file():
        raise HTTPException(400, f"文件不存在：{body.ref_audio}")
    with lock:
        voices[body.name] = {"ref_audio": str(Path(body.ref_audio).expanduser()), "ref_text": body.ref_text.strip()}
        VOICES.write_text(json.dumps(voices, ensure_ascii=False, indent=1))
    return {"ok": True}


libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
usage = {"cpu": 0.0, "gpu": None, "gpu_by": [], "mem_used": 0, "mem_total": psutil.virtual_memory().total,
         "swap_used": 0, "fish_mem": None}


def footprint(pid):
    """What Activity Monitor calls a process's memory. Unlike RSS it counts the model
    weights, which live in GPU-shared memory: 23 GB against an RSS of 3 GB."""
    buf = (ctypes.c_uint64 * 64)()
    if libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:   # RUSAGE_INFO_V2
        return None
    return buf[9]   # ri_phys_footprint: after a 16-byte uuid and seven 8-byte counters


def gpu_times():
    """Accumulated GPU nanoseconds per process, from the GPU driver's per-client counters."""
    out = subprocess.run(["ioreg", "-r", "-c", "AGXDeviceUserClient", "-w", "0"], capture_output=True).stdout.decode("utf-8", "replace")
    acc = {}
    for node in out.split("+-o AGXDeviceUserClient")[1:]:   # AppUsage and its owner sit in the same node
        who = re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"', node)
        if who:
            key = (int(who.group(1)), who.group(2))
            acc[key] = acc.get(key, 0) + sum(int(t) for t in re.findall(r'"accumulatedGPUTime"=(\d+)', node))
    return acc


def sample_usage():
    psutil.cpu_percent()
    before, at = gpu_times(), time.time()
    while True:
        time.sleep(2)
        vm = psutil.virtual_memory()
        usage.update(cpu=psutil.cpu_percent(), mem_used=vm.total - vm.available, swap_used=psutil.swap_memory().used)
        pids = subprocess.run(["pgrep", "-f", f"(mlx_audio.server|fish_server.py).*--port {FISH_PORT}"], capture_output=True, text=True).stdout.split()
        marks = [footprint(int(p)) for p in pids]
        usage["fish_mem"] = sum(m for m in marks if m) if pids else None
        gpu = re.search(r'"Device Utilization %"=(\d+)', subprocess.run(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True).stdout)
        usage["gpu"] = int(gpu.group(1)) if gpu else None
        now, t = gpu_times(), time.time()
        share = [((ns - before.get(k, ns)) / 1e9 / (t - at) * 100, k) for k, ns in now.items()]
        usage["gpu_by"] = [{"name": "Fish" if str(pid) in pids else name, "pct": round(pct, 1)}
                           for pct, (pid, name) in sorted(share, reverse=True)[:4] if pct >= 1]
        before, at = now, t


threading.Thread(target=sample_usage, daemon=True).start()


@app.get("/api/stats")
def stats():
    return usage


@app.post("/api/fish/{action}")
def fish_control(action: str):
    if action == "start":
        fish_start()
    elif action == "stop":
        fish_stop()
    else:
        raise HTTPException(404)
    return {"fish": fish_status()}


@app.on_event("shutdown")
def shutdown():
    proc = fish["proc"]
    if proc is not None and proc.poll() is None:
        proc.terminate()
