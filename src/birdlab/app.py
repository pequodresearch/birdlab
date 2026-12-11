"""The birdlab app: a page in the browser, served from this computer, over the real model.

`birdlab app` starts it. One model, one GPU: runs go one at a time from a short queue. Every picture is saved in the
output folder; the page's own list of runs lasts only until it is reloaded.

Optional settings, from the environment:
  BIRDLAB_WEB_MAX_BIRDS   most birds per run (default 12)
  BIRDLAB_WEB_MAX_QUEUE   most runs waiting or running (default 4)
  BIRDLAB_WEB_ENLARGE     1 to offer 2048 px copies (default 1)
  BIRDLAB_WEB_HOST        address to listen on (default 127.0.0.1, this computer only)
  BIRDLAB_WEB_ADAPTER     real (default) or dev: dev draws labelled placeholders without loading the model,
                          for work on the page itself
"""
import asyncio
import atexit
import json
import os
import queue
import random
import secrets
import shutil
import socket
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .cli import save
from .model import STEPS

STATIC = Path(__file__).resolve().parent / "static"
ADAPTER = os.environ.get("BIRDLAB_WEB_ADAPTER", "real")
MAX_BIRDS = int(os.environ.get("BIRDLAB_WEB_MAX_BIRDS", "12"))
MAX_QUEUE = int(os.environ.get("BIRDLAB_WEB_MAX_QUEUE", "4"))
ENLARGE = os.environ.get("BIRDLAB_WEB_ENLARGE", "1") == "1"
HOST = os.environ.get("BIRDLAB_WEB_HOST", "127.0.0.1")
LOCAL = HOST in ("127.0.0.1", "localhost", "::1")
SAMPLER, IMAGE_SIZE = "DDIM, eta 1", 512
GUIDANCE, NOISE, SWITCH = (1.0, 12.0), (-2.0, 2.0), (10, 90)
MAX_HISTORY = 50
DEV_GENERA = ["Ardea", "Athene", "Merops", "Pavo", "Pitta", "other"]
DEV_NAMES = {"Ardea": "Great Herons", "Athene": "Little Owls", "Merops": "Bee eaters", "Pavo": "Peafowls", "Pitta": "Pittas"}


class Cancelled(Exception):
    pass


class RunRequest(BaseModel):
    genus: Optional[str] = Field(default=None, max_length=40)   # None: no label, the model's own choice of bird
    second: Optional[str] = Field(default=None, max_length=40)
    switch_at: int = Field(default=60, ge=SWITCH[0], le=SWITCH[1])
    guidance: float = Field(default=1.5, ge=GUIDANCE[0], le=GUIDANCE[1])
    start_noise: float = Field(default=0.0, ge=NOISE[0], le=NOISE[1])
    seed: Optional[int] = Field(default=None, ge=0, le=2 ** 31 - 1)
    count: int = Field(default=1, ge=1)
    enlarge: bool = False


class Engine:
    """The model behind the page. `real` wraps birdlab.model.Birdlab; `dev` draws placeholders for interface work."""

    def __init__(self):
        self.ready, self.error, self.lab, self.model, self.out = False, None, None, None, None
        self.genera, self.names, self.credits, self.previews = [], {}, {}, None

    def load(self):
        from .model import Birdlab, complete, find_model, model_cache, read_names
        if ADAPTER != "real":
            cand = Path(self.model or os.environ.get("BIRDLAB_MODEL") or model_cache())
            if complete(cand):
                self.genera = json.loads((cand / "genera.json").read_text())["genera"]
                self.names = read_names(cand)
                self.previews = cand / "previews"
                credits = self.previews / "credits.json"
                self.credits = json.loads(credits.read_text())["credits"] if credits.exists() else {}
            else:
                self.genera, self.names, self.credits, self.previews = list(DEV_GENERA), dict(DEV_NAMES), {}, None
            self.ready = True
            return
        folder = find_model(self.model)
        self.genera = json.loads((folder / "genera.json").read_text())["genera"]
        self.names = read_names(folder)
        self.previews = folder / "previews"
        credits = self.previews / "credits.json"
        self.credits = json.loads(credits.read_text())["credits"] if credits.exists() else {}
        self.lab = Birdlab(folder)
        self.ready = True

    def label(self, genus):
        if genus is None:
            return "Novel (no genus)"
        if genus == "other":
            return "Other (rare genera, grouped under one label)"
        return f"{self.names[genus]} (g. {genus})" if genus in self.names else genus

    def run(self, job):
        from PIL import Image
        r = job.request
        name = file_label(r)

        def step(done, total):
            if job.cancel:
                raise Cancelled()
            job.progress = done / total

        def batch(start, part):
            for i, x in enumerate(part, start):
                Image.fromarray(x).save(job.folder / f"{i}.png")
            if self.out and ADAPTER == "real":
                save(self.out, part, job.seed, name, start)
            job.images = start + len(part)

        if ADAPTER != "real":
            return self.placeholders(job, step, batch)
        images = self.lab.generate(r.genus, r.second, r.switch_at / 100, r.count, job.seed, r.guidance, r.start_noise,
                                   STEPS, on_step=step, on_batch=batch)
        if r.enlarge:
            job.status = "enlarging"
            for i in range(len(images)):
                if job.cancel:
                    raise Cancelled()
                big = self.lab.enlarge(images[i:i + 1], say=lambda *_: None)[0]
                self.keep_large(job, i, big)

    def keep_large(self, job, i, x):
        from PIL import Image
        Image.fromarray(x).save(job.folder / f"{i}_2048.png")
        if self.out:
            save(self.out, x[None], job.seed, file_label(job.request), i, "_2048")
        job.large.add(i)

    def enlarge_one(self, job, i):
        """A 2048 px copy of one finished picture, made afterwards."""
        import numpy as np
        from PIL import Image
        if i not in job.large:
            small = np.asarray(Image.open(job.folder / f"{i}.png").convert("RGB"))[None]
            self.keep_large(job, i, self.lab.enlarge(small, say=lambda *_: None)[0])

    def placeholders(self, job, step, batch):
        """Development adapter: flat tiles that say what they are. Never a model result, and never saved."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        r, total = job.request, job.request.count * 40
        for k in range(r.count):
            for s in range(40):
                time.sleep(0.05)
                step(k * 40 + s + 1, total)
            tile = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), "#8a8a8a")
            d = ImageDraw.Draw(tile)
            for y in range(0, IMAGE_SIZE, 32):
                d.line([(0, y), (IMAGE_SIZE, y)], fill="#7c7c7c")
                d.line([(y, 0), (y, IMAGE_SIZE)], fill="#7c7c7c")
            d.text((24, 200), "DEVELOPMENT ADAPTER", fill="white", font=ImageFont.load_default(size=34))
            d.text((24, 250), "placeholder, not a model result", fill="white", font=ImageFont.load_default(size=24))
            d.text((24, 300), f"{r.genus or 'no label'}  seed {job.seed}  #{k + 1}", fill="white", font=ImageFont.load_default(size=20))
            batch(k, np.asarray(tile)[None])


def file_label(r):
    return "nobird" if r.genus is None else r.genus + (f"-{r.second}_at{r.switch_at}" if r.second else "")


class Job:
    def __init__(self, request, seed, client):
        self.id, self.request, self.seed, self.client = secrets.token_urlsafe(12), request, seed, client
        self.status, self.progress, self.images, self.large = "queued", 0.0, 0, set()
        self.cancel, self.error, self.created, self.started, self.finished = False, None, time.time(), None, None
        self.folder = Path(tempfile.mkdtemp(prefix="birdlab-", dir=scratch))   # the copies the page shows

    @property
    def active(self):
        return self.status in ("queued", "running", "enlarging")


engine, jobs, waiting, lock = Engine(), {}, queue.Queue(), threading.Lock()
enlarging, enlarge_errors = {}, {}
scratch = None
app = FastAPI(title="birdlab", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def check_origin(request: Request, call_next):
    host_hdr = request.headers.get("host", "")
    parsed_host = urllib.parse.urlsplit(f"//{host_hdr}")
    if LOCAL and parsed_host.hostname not in ("127.0.0.1", "localhost", "::1"):
        return JSONResponse({"detail": "Forbidden host."}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        sec_site = request.headers.get("sec-fetch-site")
        if sec_site and sec_site not in ("same-origin", "none"):
            return JSONResponse({"detail": "Cross-origin requests are not allowed."}, status_code=403)
        origin = request.headers.get("origin")
        if origin:
            o = urllib.parse.urlsplit(origin)
            o_port = o.port or (443 if o.scheme == "https" else 80)
            h_port = parsed_host.port or (443 if o.scheme == "https" else 80)
            if o.scheme not in ("http", "https") or o.hostname != parsed_host.hostname or o_port != h_port:
                return JSONResponse({"detail": "Cross-origin requests are not allowed."}, status_code=403)
    return await call_next(request)


def _prune_old_jobs():
    finished = sorted((j for j in jobs.values() if not j.active), key=lambda j: j.created)
    while len(finished) > MAX_HISTORY:
        old = finished.pop(0)
        jobs.pop(old.id, None)
        shutil.rmtree(old.folder, ignore_errors=True)


def worker():
    try:
        engine.load()
    except BaseException as e:  # SystemExit from a missing model included
        engine.error = "The model could not be loaded. The terminal that started birdlab says why."
        print("The model could not be loaded:", e, flush=True)
        return
    print("The model is ready.", flush=True)
    while True:
        job = waiting.get()
        if isinstance(job, tuple):                 # (job, picture index): enlarge one finished picture
            job, index = job
            key = (job.id, index)
            failed = False
            try:
                engine.enlarge_one(job, index)
            except Exception as e:
                print(f"Enlarging failed: {e!r}", flush=True)
                failed = True
            with lock:
                if failed:
                    enlarge_errors[key] = True
                waiters = enlarging.pop(key, [])
            for lp, ev in waiters:
                lp.call_soon_threadsafe(ev.set)
            continue
        if job.cancel:
            job.status, job.finished = "cancelled", job.finished or time.time()
            continue
        job.status, job.started = "running", time.time()
        try:
            engine.run(job)
            status = "done"
        except Cancelled:
            status = "cancelled"
        except Exception as e:
            print(f"A run failed: {e!r}", flush=True)
            status, job.error = "failed", "The model failed while drawing. Your settings are unchanged; try again."
        job.finished = time.time()
        job.status = status


def describe(job):
    r, ahead = job.request, 0
    if job.status == "queued":
        ahead = sum(1 for j in list(jobs.values()) if j.active and j.created < job.created)  # a copy: other requests add runs
    images = [{"url": f"/api/jobs/{job.id}/images/{i}", "large": f"/api/jobs/{job.id}/images/{i}?size=2048" if i in job.large else None}
              for i in range(job.images)]
    secs = 0.0 if job.started is None else round((job.finished or time.time()) - job.started, 1)
    return {"id": job.id, "status": job.status, "ahead": ahead, "progress": round(job.progress, 4), "images": images,
            "error": job.error, "seconds": secs,
            "settings": {"genus": r.genus, "label": engine.label(r.genus), "second": r.second,
                         "second_label": engine.label(r.second) if r.second else None, "switch_at": r.switch_at if r.second else None,
                         "guidance": r.guidance if r.genus else None, "start_noise": r.start_noise, "seed": job.seed, "count": r.count,
                         "enlarge": r.enlarge, "steps": STEPS, "sampler": SAMPLER, "size": IMAGE_SIZE}}


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    print("Unexpected error:", repr(exc), flush=True)
    return JSONResponse({"detail": "Something went wrong in the birdlab app."}, status_code=500)


@app.get("/api/config")
def config():
    if engine.error:
        raise HTTPException(503, engine.error)
    if not engine.ready:
        return {"ready": False}
    named = sorted((g for g in engine.genera if g in engine.names), key=lambda g: (engine.names[g].lower(), g))
    genera = [{"id": g, "label": engine.label(g), "credit": {k: engine.credits[g][k] for k in ("species", "observer", "licence", "url")}
               if g in engine.credits else None} for g in named + [g for g in engine.genera if g not in engine.names]]
    saved = engine.out is not None and ADAPTER == "real"
    return {"ready": True, "adapter": ADAPTER, "genera": genera, "enlarge": ENLARGE and ADAPTER == "real",
            "limits": {"count": [1, MAX_BIRDS], "guidance": list(GUIDANCE), "start_noise": list(NOISE), "switch_at": list(SWITCH)},
            "model": {"name": "birdlab 512 px genus model", "size": IMAGE_SIZE, "steps": STEPS, "sampler": SAMPLER},
            # The folder is named only to the person at this computer, never to visitors from elsewhere.
            "saved": saved, "folder": str(Path(engine.out).resolve()) if saved and LOCAL else None}


@app.get("/api/genera/{genus}/preview")
def preview(genus: str):
    if not engine.ready or genus not in engine.credits:
        raise HTTPException(404, "No preview for that genus.")
    return FileResponse(engine.previews / f"{genus}.jpg", media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/jobs", status_code=202)
def start(body: RunRequest, request: Request):
    if engine.error:
        raise HTTPException(503, engine.error)
    if not engine.ready:
        raise HTTPException(503, "The model is still loading. Try again in a moment.")
    if any(g is not None and g not in engine.genera for g in (body.genus, body.second)):
        raise HTTPException(422, "That bird is not one the model knows.")
    if body.genus is None and body.second is not None:
        raise HTTPException(422, "A switch needs a first bird.")
    if body.count > MAX_BIRDS:
        raise HTTPException(422, f"At most {MAX_BIRDS} birds per run.")
    if body.enlarge and not (ENLARGE and ADAPTER == "real"):
        raise HTTPException(422, "Enlarging is not available here.")
    client = request.client.host if request.client else "unknown"
    with lock:
        active = [j for j in jobs.values() if j.active]
        if any(j.client == client and not j.cancel for j in active):
            raise HTTPException(429, "A run is already in progress. Wait for it to finish, or cancel it.")
        if len(active) >= MAX_QUEUE + 1:
            raise HTTPException(429, "The queue is full right now. Try again in a minute.")
        job = Job(body, body.seed if body.seed is not None else random.randrange(100000), client)
        jobs[job.id] = job
        _prune_old_jobs()
    waiting.put(job)
    return describe(job)


def find(job_id):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "That run is from an earlier start of the app.")
    return job


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    return describe(find(job_id))


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    job = find(job_id)
    with lock:
        if job.status == "queued":
            job.cancel = True
            job.status = "cancelled"
            job.finished = time.time()
        elif job.active:
            job.cancel = True
    return describe(job)


@app.get("/api/jobs/{job_id}/images/{index}")
def image(job_id: str, index: int, size: int = IMAGE_SIZE, download: int = 0):
    job = find(job_id)
    if not 0 <= index < job.images or size not in (IMAGE_SIZE, 2048) or (size == 2048 and index not in job.large):
        raise HTTPException(404, "No such picture.")
    r = job.request
    name = f"birdlab_{file_label(r)}_seed{job.seed}_{index + 1}of{r.count}" \
           f"{'_2048' if size == 2048 else ''}.png"
    headers = {"Cache-Control": "private, max-age=3600"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{name}"'
    return FileResponse(job.folder / (f"{index}_2048.png" if size == 2048 else f"{index}.png"), media_type="image/png", headers=headers)


@app.post("/api/jobs/{job_id}/images/{index}/enlarge")
async def enlarge(job_id: str, index: int):
    """Make the 2048 px copy of one finished picture. Waits its turn behind any run in progress."""
    job = find(job_id)
    if not (ENLARGE and ADAPTER == "real"):
        raise HTTPException(422, "Enlarging is not available here.")
    if not 0 <= index < job.images:
        raise HTTPException(404, "No such picture.")
    key = (job.id, index)
    ev = None
    with lock:
        if index not in job.large:
            loop = asyncio.get_running_loop()
            ev = asyncio.Event()
            if key in enlarging:
                enlarging[key].append((loop, ev))
            else:
                if waiting.qsize() >= MAX_QUEUE + MAX_BIRDS:
                    raise HTTPException(429, "Too many pictures are waiting to be enlarged. Try again in a minute.")
                enlarge_errors.pop(key, None)
                enlarging[key] = [(loop, ev)]
                waiting.put((job, index))
    if ev is not None:
        try:
            await asyncio.wait_for(ev.wait(), timeout=600)
        except asyncio.TimeoutError:
            raise HTTPException(504, "Timed out waiting to enlarge the picture. Try again.")
        if index not in job.large or enlarge_errors.get(key):
            raise HTTPException(500, "The picture could not be enlarged. Try again.")
    return {"large": f"/api/jobs/{job.id}/images/{index}?size=2048"}


class Page(StaticFiles):
    """The page's own files, always checked for a newer copy, so an updated birdlab never shows a stale page."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", Page(directory=STATIC, html=True), name="static")


def free_port(first=8000):
    for port in range(first, first + 20):
        with socket.socket() as s:
            try:
                s.bind((HOST, port))
                return port
            except OSError:
                pass
    raise SystemExit(f"No free port from {first} to {first + 19}; choose one with --port.")


def launch(model=None, out=Path("birds"), port=None, browser=True):
    import uvicorn
    global scratch
    engine.model, engine.out = model, Path(out)
    scratch = tempfile.mkdtemp(prefix="birdlab-app-")
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    port = port or free_port()
    url = f"http://{'localhost' if LOCAL else HOST}:{port}"
    print(f"birdlab is at {url}  (Ctrl-C to stop). Pictures are saved in {Path(out).resolve()}", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    if browser:
        import webbrowser
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host=HOST, port=port, log_level="warning")
