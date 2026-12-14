# Capstone Proposal (draft): Consistent-Character Comic Panels

Draft from the course [proposal template](course/projects/proposal-template.md). Lines marked **TODO** need a number from my own runs.

## 1. Problem and User

- **User:** someone who wants a short comic starring one specific character and has a single reference portrait of that character.
- **Asset set per record:** (1) a comic-style character sheet, (2) a cover, (3) two story panels with the same character, and (4) for a sample, a 5-second animated cover.
- **Why it matters:** a comic only reads as one story if the character looks the same in every panel. Image models drift, so the pipeline has to detect and reject panels where the character has changed.

## 2. Input Records (CSV)

- **Dataset:** `data/heroes_100.csv`, fully synthetic. 100 invented adult characters; each reference portrait is generated once with Sana and stored with the dataset. No real people.
- **Schema:** `id`, `hero_name`, `reference_image`, `genre`, `story_facts`, `art_style`.
- **Batch size:** 100 records for images (4 images each); a fixed 10-record sample (`seed=42`) goes on to video.

## 3. GPU Media Models

| Role | Model ID | Modality | Target GPU | Licence |
|---|---|---|---|---|
| Character sheet, cover, panels | `Qwen/Qwen-Image-Edit-2511` | Image editing with reference images (`QwenImageEditPlusPipeline`, 40 steps) | H100 | [Apache-2.0](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) |
| Animated cover | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Image-to-video, 832x480, 81 frames | H100 | [Apache-2.0](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) |
| Data prep only | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` | Text-to-image, synthetic reference portraits | L40S | [Apache-2.0](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px_diffusers/blob/main/LICENSE) |

Revisions and GPU presets get pinned once the first runs work. **TODO**

## 4. Pipeline and Quality Checks

- **Flow:** record -> planner (LLM on Token Factory) writes a three-beat script: cover line, two panel descriptions, captions, balloon text and a motion prompt -> character sheet from the reference portrait (Qwen-Image-Edit) -> judge -> cover and panels, each edited from the character sheet (Qwen-Image-Edit) -> judge -> lettering -> animated cover (Wan2.2) -> object storage.
- **Lettering is code, not a model.** Panels are generated with no text; captions and speech balloons are drawn on top with Pillow.
- **Async step:** the animated cover. It runs as a GPU Job with a job ID and per-record state. The panel batch also runs as a Job with per-image state, so a killed run resumes without redoing finished images.
- **Acceptance criteria the judge enforces** (a vision LLM compares each image with the character sheet):
  1. The character is the same as on the character sheet: same face shape, skin tone, hair and distinguishing features, and appears exactly once.
  2. The image has no readable text, watermark or logo, and no extra or malformed limbs on the character.
- Failed images retry up to 2 times, then are flagged for a human.

## 5. Initial Budget Estimate

Lesson 05 model: cost per asset = F/N + c. Regular H100 price $4.50/h ($0.00125/s), [Compute pricing](https://docs.nebius.com/compute/resources/pricing), as read by the course on 2026-11-15.

- **Reference portraits (measured in my Homework 1, L40S preemptible at $0.81/h, 2026-12-05):** F = $0.0406 per run, c = $0.000657 per image.
  - 100 portraits + 20% retries, one run: $0.0406 + 120 x $0.000657 = **$0.12**
- **Animated cover (measured by the course, H100, 2026-11-14):** load 1,046 s, 76.7 s per clip.
  - c = $0.00125 x 76.7 = **$0.096 per clip**
  - F = $0.00125 x (157.7 + 1,046) = **$1.50 per run**
  - 10 clips + 20% retries, one run: $1.50 + 12 x $0.096 = **$2.65**
- **Character sheet, cover and panels (measured in my own run, H100 preemptible, 2026-12-05, 20 images at 1024x1024):** 14.0 s per image at 20 steps with two reference images (9 to 10 s with one); about 510 s from create to first answer. 40 steps took 25.3 s per image with no visible gain, so the estimate uses 20.
  - c = $0.00125 x 14.0 = **$0.0175 per image**
  - F = $0.00125 x 510 = **$0.64 per run**
  - 400 images + 20% retries, one run: $0.64 + 480 x $0.0175 = **$9.04**
- **Total:** **about $12** at the regular H100 price. H100 spot in eu-north1 was $0.90/h on 2026-12-05, which would bring the total to roughly $2.50.
