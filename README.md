![Pequod Research: BIRDLAB](docs/banner.png)

Pequod Research is proud to announce BIRDLAB: our first image model. It's a class-conditional latent diffusion model that allows you to create entirely novel birds. Trained on over 100k images from the iNaturalist database, BIRDLAB isn't some mere fine-tuning of another model… it's made from scratch, all right here, in South Brooklyn, like the rest of the products you've come to trust from Pequod Research. And like the rest of our models, they are open weight and open to the public.

Run it straight from the GitHub repo with one command and get cracking: we've made a simple web-interface inference engine. Or dive deep and play around with the CLI.

BIRDLAB: Pioneering Avian Impossibilities.

# birdlab

Draw birds that do not exist. A small diffusion model, trained from scratch on bird photos, that draws a 512 px bird of
any of 717 genera, or a bird that starts as one genus and finishes as another. It comes with an app that runs in your browser and a command line.

It is a hobby research model, for non-commercial use only. The birds are invented: do not present them as photographs of
real birds.

## Run it

You need [uv](https://docs.astral.sh/uv/) (`brew install uv`). Nothing is installed permanently: uv keeps the code and
its libraries in its own cache, and `uv cache clean` removes them.

```bash
uvx --from git+https://github.com/pequodresearch/birdlab birdlab app
```

```bash
uvx --from git+https://github.com/pequodresearch/birdlab birdlab generate Athene -n 4
```

To keep the `birdlab` command around, `uv tool install git+https://github.com/pequodresearch/birdlab`; `uv tool uninstall birdlab`
removes it again.

The first run fetches the model weights (about 1 GB) from Hugging Face, and the image autoencoder
[`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse) (MIT, 335 MB). Enlarging fetches
Real-ESRGAN's weights (BSD-3-Clause, 64 MB) the first time. The model lives in `~/.cache/birdlab`; delete that folder to
remove it. `birdlab download` fetches the model ahead of time. To use a model folder you already have, pass
`--model FOLDER` or set `BIRDLAB_MODEL`.

It runs on Apple GPUs, CUDA or CPU.

## The app

`birdlab app` opens the birdlab page in your browser. It is served from your own computer and reachable only from it;
nothing is sent anywhere. Stop it with Ctrl-C in the terminal.

| Control | What it does |
|---|---|
| Kind of bird | **Single Genus**: one genus. **Hybrid**: starts as one genus and switches to a second. **Novel**: no genus is given, so the model draws whatever bird it likes, and guidance does not apply. **Monstrosity**: two random genera with a random switch point, guidance, starting noise and seed; each press of Generate rolls again. |
| Bird | Type to search by English name or genus ("Bee eaters (g. Merops)"), or open the whole list with the arrow. Under it is a real photo of a bird of that genus, with its credit. |
| Hybrid mix | In Hybrid: which bird the mix leans towards, from the first bird on the left to the second on the right, starting in the middle. It sets the share of steps each bird gets; the first always sets pose and outline, the second face and feathers. Swap exchanges the birds; Mirror also flips the lean. |
| Guidance | How hard the kind of bird is pushed, from 1 to 12. Higher is clearer, with less variety; far up, birds look more like illustrations. Default 1.5. |
| Starting noise (under Advanced Options) | A slider from −2 to +2 for the colour of the starting noise: power goes as 1/f^n, so −2 is violet, −1 blue, 0 white (normal), +1 pink, +2 brown. Blue gives softer birds. Above 0 the light turns hard: at the default guidance the bird is lost by about +0.5, while guidance of 8 or more holds it to about +1.5. |
| Seed (under Advanced Options) | Random, or a number you choose. The same settings, seed and number of birds give the same birds. |
| Number of birds | 1 to 12: the number joined to the right of Generate, changed with its up and down arrows or by typing. |
| 2048 px copies | Any finished picture can be enlarged, with "Make 2048 px copy" under it. |

While it draws, the page shows progress and a Cancel button. Each result shows its seed and settings, with a download
button and "Use these settings" to load them back; "Keep to compare" holds one result beside another. If a run fails,
the page says so and leaves your settings as they were.

Every picture is saved in `./birds` (change with `--out`). The list of runs at the bottom of the page is only for the
current visit: reloading the page clears the list, not the files.

Runs go one at a time. `--port` picks the port (default: the first free one from 8000), and `--no-browser` starts it
without opening a window. The page's look follows the Pequod Research style guide; its illustration and paper textures
are in `src/birdlab/static/assets/`.

## The command line

```bash
birdlab generate Merops --then Athene --at 0.6 -n 4
```

```bash
birdlab generate Pavo --seed 31 --guidance 2 --start-noise=-1 --enlarge
```

```bash
birdlab generate none -n 4
```

```bash
birdlab genera owl
```

`none` in place of a genus gives the model no label, so it draws whatever birds it likes, in about half the time
per bird; `--guidance` then has no effect.

A genus can be given by its genus name, or by its English name when only one genus has it
(`birdlab generate "bee eaters"`); `birdlab genera TEXT` finds both. `birdlab generate --help` lists every option.

The English genus names are from iNaturalist's taxonomy export, shortened: no hyphens, no "Typical" or "and Allies",
and no repeat of the genus name. The preview photos are training photos from iNaturalist
observers, each shown with the observer's name and licence; `previews/credits.json` in the model folder lists them all.

## Licence

Code, weights and example images: CC BY-NC-SA 4.0 (the full text is in `LICENSE`), because half of the training photos
are licensed for non-commercial use only. See the model card in the model folder for the training data, attribution and limits.
