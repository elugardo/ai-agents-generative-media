# ai-agents-generative-media

My work for [Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) (DataTalks.Club x Nebius, 2026 cohort).

| Folder | What |
|---|---|
| `homework-1/` | Homework 1: 10 images in one run on a Sana Endpoint, with cost per asset |
| `homework-2/` | Homework 2: an agent that draws comic panels on two GPU Endpoints, with a judge and a retry limit |
| `capstone-proposal.md` | Capstone proposal (draft) |
| `course/` | The course repo, cloned locally. Git-ignored, not part of this repo |

## Setup (Windows)

```powershell
winget install --id astral-sh.uv -e --source winget
git clone https://github.com/DataTalksClub/production-ai-agents-for-media-generation.git course
uv sync --project course --extra notebooks
```

Course notebooks: `cd course`, then `uv run jupyter lab`.

## Homework 1: GPU Media Worker

**Idea:** one sofa, ten room styles. Furniture retailers shoot a product once on a white background;
the lifestyle "room scene" is what sells it and is the expensive part of the shoot.

1. Create a Sana Endpoint from the [template](https://console.nebius.com/serverless/endpoint/create?template=sana)
   (preemptible L40S). Copy the token before clicking **Create**, then copy the HTTPS URL.
2. Straight away, from this folder:

   ```powershell
   uv run --project course python homework-1/run_hw1.py --price-per-hour 0.81 --head-start-s 180
   ```

   `--price-per-hour` is the rate the console shows for the Endpoint. `--head-start-s` is the time
   from clicking **Create** to starting the script, so the startup I paid for is counted.

   It asks for the URL and token once (saved to `homework-1/.env`, git-ignored), waits until the model
   answers, generates the 10 images in `homework-1/prompts.csv`, and prints the homework numbers.
3. **Stop or delete the Endpoint.** It bills while `RUNNING`, idle or not.

Output goes to `homework-1/runs/<timestamp>/`: the ten PNGs, `contact-sheet.jpg` and `metrics.json`.

### Results

Run of 2026-12-05, in [`homework-1/runs/20261205T184116Z/`](homework-1/runs/20261205T184116Z/)
(ten PNGs, [`metrics.json`](homework-1/runs/20261205T184116Z/metrics.json)).

![Ten room scenes from one run](homework-1/runs/20261205T184116Z/contact-sheet.jpg)

| | |
|---|---|
| Model | Sana 1600M (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`), 1024x1024, 20 steps |
| How / GPU | Nebius Serverless AI Endpoint, L40S preemptible, $0.81 per hour |
| Assets in one run | 10 |
| Startup + model load | 180.4 s (the Endpoint's logs show 183 s: 134 s to start the container, 49 s to load the model) |
| Generation time per asset | median 2.92 s; first 6.76 s (warm-up), the other nine 2.84-2.98 s |
| Fixed cost per run, F | $0.0406 |
| Cost per asset, c | $0.000657 |
| Cost per asset at N = 1 / 10 / 100 / 1000 | $0.0413 / $0.0047 / $0.0011 / **$0.0007** |
| Per-call API price, breakeven | $0.00105 per image ([fal.ai Sana](https://fal.ai/models/fal-ai/sana), $0.001 per megapixel, read 2026-12-05); my Endpoint is cheaper from 104 assets per run |

Cost per asset = F / N + c, where F = rate x (startup + load) and c = rate x median generation time.
Times are measured from my laptop, so they include the network round trip.

What I learned:

- Startup dominates small runs. One image costs 4 cents; a thousand cost 0.07 cents each.
- Below about 100 images per run, a per-call API is cheaper than starting my own GPU.
- Text-to-image does not keep the product. Each scene shows a different green sofa (arms, legs and
  cushions change), so a real catalog needs an image-editing model that starts from the product photo.

## Homework 2: Media Agent

**Idea:** a short comic about one hero. The agent gets a story in one or two sentences, draws the
hero's reference portrait, then draws each panel from that portrait so the hero stays the same person.

The homework says to keep the Homework 1 idea and model. I kept the model and changed the idea:
Sana (Homework 1) draws the portrait, and I added `Qwen/Qwen-Image-Edit-2511` for the panels,
because Homework 1 showed that text-to-image alone does not keep a subject from one image to the
next. Comic panels are also my capstone topic.

Code: [`homework-2/comic_agent.py`](homework-2/comic_agent.py), one file.

| Homework asks for | Where |
|---|---|
| A GPU tool on an Endpoint the agent starts and stops | `start_endpoint`, `stop_endpoint`, `draw_hero` (Sana, L40S spot), `draw_panel` (Qwen-Image-Edit, H100 spot). The image, GPU, pricing and token are set in `GPU` and `GpuStudio`; the agent sends a model name and prompts |
| The agent turns the idea into prompts | It writes the hero description and one scene per panel. The code adds the fixed text around them: the style, the suit, "no text" |
| A separate judge: PASS, or RETRY with a fix | `image_judge`, its own instructions, one pinned model, a typed `Review`. For a panel it sees two images: the reference portrait and the panel |
| A retry limit set in code | `Story`: 3 tries for the hero, 3 per panel. `hero_gate` and `panel_gate` refuse anything beyond that |
| A trace of every tool call | `NamedCallback`, as in lesson 2.2 |
| Nothing left running | `finally`: stop, delete, then wait until no `hw2-...` Endpoint is listed |

Rules the code enforces, whatever the agent decides:

- No panel before a hero portrait has a PASS.
- One review per image: asking the judge again returns the saved review.
- No new try while the last one is unreviewed, and none after a PASS.
- A panel is kept only with a PASS. `kept.jpg` shows the kept images.
- A scene has at most 45 words, so retries can't pile up new demands.
- A GPU request times out after 3 minutes. An endpoint that stops answering ends the drawing with
  a "Stop" (`gpu_failure`), so the agent reports what is missing instead of the run crashing.

What the judge checks:

- **Hero portrait:** exactly one adult; whole face visible, facing the camera; the hair, facial hair,
  glasses and rough age the description asked for; no second person, no text or logos, no distorted
  face. It ignores clothes, accessories, freckles and skin texture: the panels redraw all of that.
- **Panel:** the action from the scene description; one hero who matches the reference portrait
  (hair, facial hair, glasses, age, skin tone); the navy suit with a silver star; inked comic art;
  no text, balloons or logos; no cape or mask; no second copy of the hero; no malformed hands, limbs
  or faces; no photographic or 3D look. It ignores the exact framing, hand poses and small background
  details.

### Run it

The GPU tools use [`nebius-serverless`](https://mnrozhkov.github.io/nebius-serverless/) with a Nebius
CLI profile. The CLI installs on Ubuntu and macOS, so on Windows I run this part in WSL.
In WSL I point uv at its own environment first, so the Windows one in `course/.venv` stays intact:
`export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/course`.

1. Put a [Token Factory](https://docs.tokenfactory.nebius.com/quickstart) API key in `homework-2/.env`
   (copy `homework-2/.env.example`).
2. Check the rules with no LLM, no GPU and no key:

   ```bash
   uv run --project course python homework-2/test_rules.py
   ```

3. Try the loop with placeholder images (the key, no GPU):

   ```bash
   uv run --project course python homework-2/comic_agent.py --replay
   ```

4. The real run. It creates two Endpoints, one after the other, and deletes both at the end:

   ```bash
   uv run --project course python homework-2/comic_agent.py
   nebius ai endpoint list
   nebius ai job list
   ```

   If a run breaks before its cleanup: `uv run --project course python homework-2/comic_agent.py --cleanup`.

Output goes to `homework-2/runs/<timestamp>/`: every image, `kept.jpg`, `attempts.jpg` (every try
with its verdict) and `run.json` with each prompt, review and timing.

### Results

Four real runs on 2026-12-14, all with the default story (a night-shift nurse who can fly stops a
runaway delivery robot, then has breakfast). Each run changed something in the code; the earlier
runs stay in `homework-2/runs/` as they were.

| Run | Hero | Panels kept | GPU time | What I changed after it |
|---|---|---|---|---|
| [1](homework-2/runs/20261214T105407/) | 2 tries, no PASS | not drawn | Sana 357 s | The judge rejected two good portraits over freckles and an ID badge. The hero check now ignores clothes and skin details, the agent leaves them out of the description, and the hero gets 3 tries |
| [2](homework-2/runs/20261214T113034/) | PASS on try 1 | 0 of 3 (9 tries) | Sana 250 s, Qwen 813 s | After each RETRY the agent made its scene stricter ("waist-up only", "grips with both hands") and the judge then failed panels on those demands. The judge now ignores framing and hand poses, and a scene is capped at 45 words |
| [3](homework-2/runs/20261214T115744/) | PASS on try 1 | 1 (panel 1, try 3), then a crash | Sana 258 s, Qwen 1626 s | The H100 endpoint stopped answering during panel 2; the request hung for 15 minutes and the timeout crashed the run. Requests now time out after 3 minutes and become a "Stop" for the agent |
| [4](homework-2/runs/20261214T123756/) | PASS on try 1 | 1 of 3 (panel 1, try 2) | Sana 265 s, Qwen 753 s | Nothing yet: panels 2 and 3 used their 3 tries and the run ended cleanly |

Run 4, the images that passed (the hero's reference portrait and panel 1):

![Run 4 kept images](homework-2/runs/20261214T123756/kept.jpg)

Every try of run 4 with the judge's verdict:

![Run 4 attempts](homework-2/runs/20261214T123756/attempts.jpg)

**What the judge caught.** Most RETRYs were real flaws I would also reject: glasses the hero doesn't
wear, a cape (Qwen adds one often, even with "no cape" in the prompt), a "U" on the chest instead of
the star, a large mech instead of a small delivery robot, a ghostly second copy of the hero at the
breakfast table, lighter hair than the portrait, signature-like scribbles in a corner, and in run 4
another superhero's chest logo in place of the star. Run 2's
[attempts sheet](homework-2/runs/20261214T113034/attempts.jpg) shows all nine panel tries.

**What it got wrong.** In run 1 it was too strict on details that don't matter. In run 2 it held
panels to demands the agent had added itself. Both were fixed in the checklist and the agent's
instructions, and checked by re-judging the saved images before the next run: the two run 1
portraits and two run 2 breakfast panels then passed, and the run 2 robot panel with the wrong
emblem still failed.

**What is still open.** Even with the fixes, two of three panels in run 4 found no PASS in three
tries. Most failures come from the image model, not the judge: it adds capes, glasses, logos and
extra people that the prompt rules out. Prompt changes alone did not remove them; a stronger
consistency method (for example a model trained on the hero) is a capstone question.

**Cleanup.** Every run, the crashed one included, ended with both `hw2-...` Endpoints deleted;
`nebius ai endpoint list` and `nebius ai job list` showed none of them afterwards.

**Cost.** GPU time from the code's own timers, priced at the hourly rates set in `GPU` ($0.81 L40S,
$2.07 H100), which are my assumptions, not the bill: run 1 $0.08, run 2 $0.52, run 3 $0.99
(two thirds of it the 15-minute hang), run 4 $0.49; about $2.10 in all. The judge and agent calls on Token Factory are
not included.
