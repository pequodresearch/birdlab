"""Load the birdlab 512 px genus model and draw birds with it.

The model folder holds unet/, model_config.json, genera.json, genus_names.json and previews/ (one small real photo per genus, with credits).
It is looked for in this order: the path given, the BIRDLAB_MODEL environment variable, the cache folder
(~/.cache/birdlab), and last a download of the tagged version MODEL_REVISION from Hugging Face into the cache.
"""
import json
import os
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import torch

from . import upscale as up

NAME = "birdlab-512-genus"
MODEL_REPO = "pequodresearch/birdlab-512-genus"  # the model's Hugging Face repository, "owner/name"; BIRDLAB_MODEL_REPO overrides it
# The tagged version of the model this release of the package was built for. A newer upload to the repository does
# not reach an installed package: it keeps asking for this tag, and keeps its copy in a folder named after it.
MODEL_REVISION = "v1"
# What the app and the command line need from that repository; examples and the training-photo list stay behind.
MODEL_FILES = ["unet/*", "model_config.json", "genera.json", "genus_names.json", "previews/*"]
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
STEPS, ETA, BATCH = 250, 1.0, 4


def cache_dir():
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "birdlab"


def download(url, dest, say=print):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    say(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and done * 20 // total != shown:
                shown = done * 20 // total
                say(f"  {done / 1e6:.0f} of {total / 1e6:.0f} MB")
    part.replace(dest)


def model_cache():
    return cache_dir() / f"{NAME}-{MODEL_REVISION}"


def complete(folder):
    """True if the folder holds everything needed to draw. A download that was cut short leaves unet/ without its weights."""
    folder = Path(folder)
    return ((folder / "unet" / "config.json").is_file() and any((folder / "unet").glob("*.safetensors"))
            and (folder / "model_config.json").is_file() and (folder / "genera.json").is_file())


def find_model(path=None, say=print):
    """Return the model folder, fetching it from Hugging Face into the cache if it is not on this computer.
    An unfinished download in the cache is carried on, not used as it is."""
    for folder in (path, os.environ.get("BIRDLAB_MODEL"), model_cache()):
        if folder and complete(folder):
            return Path(folder)
    if path:
        raise SystemExit(f"no model in {path}: expected a folder holding unet/, model_config.json and genera.json")
    repo = os.environ.get("BIRDLAB_MODEL_REPO") or MODEL_REPO
    if not repo:
        raise SystemExit("The model weights are not on this computer and no download address is set yet.\n"
                         "Point at a model folder with --model FOLDER or the BIRDLAB_MODEL environment variable.")
    from huggingface_hub import snapshot_download

    dest = model_cache()
    say(f"The model is not on this computer yet: fetching {MODEL_REVISION} from huggingface.co/{repo} (about 1 GB, once) into {dest}")
    snapshot_download(repo_id=repo, revision=MODEL_REVISION, local_dir=dest, allow_patterns=MODEL_FILES)
    if not complete(dest):
        raise SystemExit(f"the download from huggingface.co/{repo} finished without the whole model in {dest}")
    return dest


def read_names(folder):
    """English name per genus, from genus_names.json in the model folder; empty if the folder has none."""
    f = Path(folder) / "genus_names.json"
    return json.loads(f.read_text())["names"] if f.exists() else {}


def pick_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def norm_text(s):
    """Ascii-folded, punctuation-light form for matching English bird names with apostrophes, hyphens or accents."""
    text = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    text = text.replace("'", "").replace("\u2019", "").replace("-", " ")
    return " ".join(text.split())


def shape_noise(x, slope):
    """Tilt the spectrum of white starting noise: power goes as 1/f^slope, same random phases, same strength.
    0 leaves it alone; negative moves energy to fine grain, positive to large blobs."""
    slope = float(slope)
    if not -4.0 <= slope <= 4.0:
        raise ValueError("start_noise must be between -4 and +4")
    if not slope:
        return x
    fy, fx = torch.fft.fftfreq(x.shape[-2]), torch.fft.fftfreq(x.shape[-1])
    f = (fy[:, None] ** 2 + fx[None, :] ** 2).sqrt()
    f[0, 0] = 1.0
    scale = f ** (-slope / 2)
    scale[0, 0] = 0.0
    y = torch.fft.ifft2(torch.fft.fft2(x) * scale).real
    return y / y.flatten(1).std(1)[:, None, None, None].clamp_min(1e-12)


class Birdlab:
    def __init__(self, folder=None, device=None, say=print):
        from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DModel

        self.folder = find_model(folder, say)
        self.device = device or pick_device()
        self.cfg = json.loads((self.folder / "model_config.json").read_text())
        self.genera = json.loads((self.folder / "genera.json").read_text())["genera"]
        self.names = read_names(self.folder)
        self.unet = UNet2DModel.from_pretrained(self.folder / "unet", use_safetensors=True).to(self.device).eval().requires_grad_(False)
        self.vae = AutoencoderKL.from_pretrained(self.cfg["vae"], use_safetensors=True).to(self.device).eval().requires_grad_(False)
        # Stable Diffusion's noise schedule with every step made noisier by the model's shift, as in training.
        sched = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False)
        shift = self.cfg["noise_shift"]
        if shift != 1.0:
            base = DDPMScheduler(**sched).alphas_cumprod.double()
            ab = base / (base + shift ** 2 * (1 - base))
            sched["trained_betas"] = (1 - ab / torch.cat([torch.ones(1, dtype=ab.dtype), ab[:-1]])).float().numpy()
        self.sched = DDIMScheduler(**sched, set_alpha_to_one=shift != 1.0)
        self.upscaler = None
        self._credits = None

    def index(self, genus):
        """Position of a genus in the label list, from its scientific name or its English name if only one genus has it."""
        want = genus.strip().lower()
        if not want:
            raise ValueError("empty genus name")
        match = [i for i, g in enumerate(self.genera) if g.lower() == want]
        if not match:
            match = [i for i, g in enumerate(self.genera) if self.names.get(g, "").lower() == want.replace("-", " ")]
            if not match:
                want_norm = norm_text(want)
                match = [i for i, g in enumerate(self.genera) if norm_text(self.names.get(g, "")) == want_norm]
            if len(match) > 1:
                raise ValueError(f"{genus!r} is the name of {len(match)} genera ({', '.join(self.genera[i] for i in match)}); use one of those")
        if not match:
            raise ValueError(f"unknown genus {genus!r}")
        return match[0]

    def label(self, genus, italic=("", "")):
        """'Bee eaters (g. Merops)': English name first, then the genus. `italic` wraps the bracket, e.g. ("*", "*")."""
        g = self.genera[self.index(genus)]
        return f"{self.names[g]} {italic[0]}(g. {g}){italic[1]}" if g in self.names else g

    def preview(self, genus):
        """Path of the small real photo of a genus, or None if the model folder has none."""
        f = self.folder / "previews" / f"{self.genera[self.index(genus)]}.jpg"
        return f if f.exists() else None

    def credit(self, genus):
        """Who took the preview photo and its licence, as a dict, or None. CC BY and CC BY-NC photos must show it."""
        if self._credits is None:
            f = self.folder / "previews" / "credits.json"
            self._credits = json.loads(f.read_text())["credits"] if f.exists() else {}
        return self._credits.get(self.genera[self.index(genus)])

    @torch.no_grad()
    def generate(self, genus, second=None, at=0.6, n=4, seed=0, guidance=1.5, start_noise=0.0, steps=STEPS,
                 on_step=None, on_batch=None):
        """Draw n birds of `genus`. With `second`, the label changes to it after the share `at` of the steps.
        With genus None the model gets no label and draws whatever bird it likes; guidance then has no effect.
        Returns uint8 images, shape (n, 512, 512, 3). on_step(done, total) and on_batch(first_index, images) report progress."""
        if not 1 <= steps <= self.sched.config.num_train_timesteps:
            raise ValueError(f"steps must be between 1 and {self.sched.config.num_train_timesteps}")
        null_label = self.unet.config.num_class_embeds - 1
        first = null_label if genus is None else self.index(genus)
        later = self.index(second) if second else first
        free = first == later == null_label          # no label at all: one pass per step instead of two
        self.sched.set_timesteps(steps)
        change = round(at * steps) if second else steps
        gen = torch.Generator(device="cpu").manual_seed(seed)
        side, images, done = self.cfg["latent_side"], [], 0
        cuda = torch.device(self.device).type == "cuda"
        bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
        for start in range(0, n, BATCH):
            size = min(BATCH, n - start)
            x = shape_noise(torch.randn(size, self.unet.config.in_channels, side, side, generator=gen), start_noise).to(self.device)
            null = torch.full((size,), null_label, device=self.device)
            for i, t in enumerate(self.sched.timesteps):
                y = torch.full((size,), first if i < change else later, device=self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    if free:
                        cond = uncond = self.unet(x, t.to(self.device), class_labels=null).sample
                    else:
                        cond, uncond = self.unet(x.repeat(2, 1, 1, 1), t.to(self.device), class_labels=torch.cat([y, null])).sample.chunk(2)
                noise = uncond.float() + guidance * (cond.float() - uncond.float())
                x = self.sched.step(noise, t, x, eta=ETA, generator=gen).prev_sample
                done += size
                if on_step:
                    on_step(done, n * steps)
            part = np.concatenate([((self.vae.decode(z / self.cfg["latent_scale"]).sample.clamp(-1, 1) + 1) * 127.5)
                                   .byte().permute(0, 2, 3, 1).cpu().numpy() for z in x.split(2)])
            images.append(part)
            if on_batch:
                on_batch(start, part)
        return np.concatenate(images)

    def enlarge(self, images, say=print):
        """4x copies (2048 px) with Real-ESRGAN. Its weights (64 MB) are fetched into the cache the first time."""
        if self.upscaler is None:
            weights = Path(os.environ.get("BIRDLAB_UPSCALER") or cache_dir() / "RealESRGAN_x4plus.pth")
            if not weights.exists():
                download(UPSCALER_URL, weights, say)
            self.upscaler = up.load(weights, self.device)
        return up.upscale(self.upscaler, images, self.device)
