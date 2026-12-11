"""birdlab: draw birds that do not exist.

  birdlab app                                        open the app in the browser
  birdlab generate Athene -n 4                       four little owls
  birdlab generate Merops --then Athene --at 0.6     bee-eater for 60% of the steps, then owl
  birdlab generate Pavo --seed 31 --enlarge          a fixed seed, with 2048 px copies
  birdlab generate none -n 4                         no label: the model draws whatever birds it likes
  birdlab genera owl                                 list the genera (718), or those whose scientific or English name contains some text
"""
import argparse
import random
import re
import time
from pathlib import Path

from . import __version__

NOISE_HELP = ("colour of the starting noise as a spectral slope, -2 (violet) to +2 (brown): 0 is normal (white), "
              "-1 (blue) gives softer birds; above 0 the light turns hard, and at the default guidance the bird "
              "is lost by about +0.5, while guidance of 8 or more holds it to about +1.5 (default 0)")


def add_model(ap):
    ap.add_argument("--model", type=Path, default=None, help="model folder (default: BIRDLAB_MODEL, then the cache)")


def save(out, images, seed, label, start=0, suffix=""):
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, x in enumerate(images, start):
        paths.append(out / f"{label}_seed{seed}_{i:02d}{suffix}.png")
        Image.fromarray(x).save(paths[-1])
    return paths


def generate(a):
    from .model import Birdlab
    a.genus = a.genus.strip()
    if a.then is not None:
        a.then = a.then.strip()
    if not a.genus:
        raise SystemExit("genus cannot be empty; see: birdlab genera")
    if a.then is not None and not a.then:
        raise SystemExit("--then cannot be empty; see: birdlab genera")
    if not 1 <= a.n <= 100:
        raise SystemExit("-n takes 1 to 100")
    if not 1 <= a.steps <= 1000:
        raise SystemExit("--steps takes 1 to 1000")
    if not -4.0 <= a.start_noise <= 4.0:
        raise SystemExit("--start-noise takes a slope from -4 to +4")
    if a.seed is not None and not 0 <= a.seed < 2 ** 63:
        raise SystemExit("--seed takes a non-negative integer below 2^63")
    if a.then and not 0 < a.at < 1:
        raise SystemExit("--at takes a share of the steps between 0 and 1")
    lab = Birdlab(a.model)
    free = a.genus.lower() == "none"
    if free and a.then:
        raise SystemExit("--then needs a genus to start from, not none")
    try:
        names = [] if free else [lab.genera[lab.index(g)] for g in ([a.genus, a.then] if a.then else [a.genus])]
    except ValueError as e:
        raise SystemExit(f"{e.args[0]}; see: birdlab genera")
    seed = a.seed if a.seed is not None else random.randrange(100000)
    label = "nobird" if free else "-".join(names) + (f"_at{a.at * 100:g}" if a.then else "")
    began = time.time()
    print(f"{a.n} x {'no label' if free else ', then '.join(map(lab.label, names))}; seed {seed}, on {lab.device}", flush=True)

    def wrote(start, part):
        save(a.out, part, seed, label, start)
        print(f"{start + len(part)}/{a.n} birds after {time.time() - began:.0f} s", flush=True)

    images = lab.generate(None if free else a.genus, a.then, a.at, a.n, seed, a.guidance, a.start_noise, a.steps, on_batch=wrote)
    if a.enlarge:
        save(a.out, lab.enlarge(images), seed, label, suffix="_2048")
        print(f"enlarged after {time.time() - began:.0f} s", flush=True)
    print("saved in", a.out.resolve())


def genera(a):
    import json
    import sys
    from .model import find_model, norm_text, read_names
    folder = find_model(a.model)
    english, raw, text = read_names(folder), a.text.strip().lower(), norm_text(a.text)
    found = [g for g in json.loads((folder / "genera.json").read_text())["genera"]
             if not raw or raw in g.lower()
             or any(w.startswith(text) for w in norm_text(english.get(g, "")).split())
             or (" " in text and text in norm_text(english.get(g, "")))]
    if not found:
        raise SystemExit(f"no genus matches {a.text!r}")
    on, off = ("\x1b[3m", "\x1b[0m") if sys.stdout.isatty() else ("", "")
    for g in sorted(found, key=lambda g: (english.get(g, "~"), g)):
        print(f"{english[g]} {on}(g. {g}){off}" if g in english else g)


def app(a):
    if a.port is not None and not 1 <= a.port <= 65535:
        raise SystemExit("--port takes a port number from 1 to 65535")
    from .app import launch
    launch(a.model, a.out, a.port, not a.no_browser)


def download(a):
    from .model import find_model
    print(f"The model is in {find_model(a.model)}")


def main():
    ap = argparse.ArgumentParser(prog="birdlab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="draw birds and save them as PNG files")
    g.add_argument("genus", help="genus name (Merops), or its English name if only one genus has it; find them with: birdlab genera TEXT. Or none, for no label: the model then draws whatever bird it likes, and --guidance has no effect")
    g.add_argument("--then", metavar="GENUS", help="switch to a second genus part-way: the first sets pose and outline, the second face and feathers")
    g.add_argument("--at", type=float, default=0.6, help="with --then: share of the steps given to the first genus (default 0.6)")
    g.add_argument("-n", type=int, default=4, help="number of birds (default 4)")
    g.add_argument("--seed", type=int, default=None, help="default: random, and printed")
    g.add_argument("--guidance", type=float, default=1.5, help="how hard the genus is pushed; higher is clearer with less variety (default 1.5)")
    g.add_argument("--start-noise", type=float, default=0.0, metavar="SLOPE", help=NOISE_HELP)
    g.add_argument("--steps", type=int, default=250, help="sampling steps (default 250; fewer is faster and flatter)")
    g.add_argument("--enlarge", action="store_true", help="also save 2048 px copies")
    g.add_argument("--out", type=Path, default=Path("birds"), help="folder for the pictures (default ./birds)")
    add_model(g)
    g.set_defaults(run=generate)

    w = sub.add_parser("app", help="open the app in the browser")
    w.add_argument("--port", type=int, default=None)
    w.add_argument("--no-browser", action="store_true", help="start the server without opening a browser window")
    w.add_argument("--out", type=Path, default=Path("birds"), help="folder for the pictures (default ./birds)")
    add_model(w)
    w.set_defaults(run=app)

    l = sub.add_parser("genera", help="list the genera the model knows")
    l.add_argument("text", nargs="?", default="")
    add_model(l)
    l.set_defaults(run=genera)

    d = sub.add_parser("download", help="fetch the model now, instead of on the first run")
    add_model(d)
    d.set_defaults(run=download)

    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
