# ai-agents-generative-media

My work for [Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) (DataTalks.Club x Nebius, 2026 cohort).

| Folder | What |
|---|---|
| `homework-1/` | Homework 1: 10 images in one run on a Sana Endpoint, with cost per asset |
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
