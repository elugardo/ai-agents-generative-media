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
   uv run --project course python homework-1/run_hw1.py --price-per-hour 0.75
   ```

   It asks for the URL and token once (saved to `homework-1/.env`, git-ignored), waits until the model
   answers, generates the 10 images in `homework-1/prompts.csv`, and prints the homework numbers.
3. **Stop or delete the Endpoint.** It bills while `RUNNING`, idle or not.

Output goes to `homework-1/runs/<timestamp>/`: the ten PNGs, `contact-sheet.jpg` and `metrics.json`.

### Results

_Filled in after my run._

| | |
|---|---|
| Model | Sana 1600M (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`), 1024x1024, 20 steps |
| How / GPU | Endpoint, L40S preemptible |
| Median generation time | _ s |
| Fixed cost per run, F | $_ |
| Cost per asset, c | $_ |
| Cost per asset at N = 1000 | $_ |
| Per-call API price, breakeven | $_ per image, _ assets |
