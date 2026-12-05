# Capstone Proposal (draft): Room-Scene Factory for Furniture Catalogs

Draft from the course [proposal template](course/projects/proposal-template.md). Lines marked **TODO** need a number from my own runs.

## 1. Problem and User

- **User:** e-commerce and merchandising teams at furniture and home-goods retailers with hundreds to thousands of SKUs.
- **Asset set per record:** from one white-background product photo plus catalog attributes, (1) a lifestyle room-scene image with the real product in it and (2) a 5-second motion clip of that scene for the product page. Room scenes are what sell furniture, and photographing every SKU in a styled room does not scale.

## 2. Input Records (CSV)

- **Dataset:** `data/skus_100.csv`, built from the open Amazon Berkeley Objects dataset (furniture and home categories). No private or client data.
- **Schema:** `id`, `title`, `category`, `material`, `color`, `image_url`, `room_style`.
- **Batch size:** 100 records for images; a fixed 10-record sample (`seed=42`) goes on to video.

## 3. GPU Media Models

| Role | Model ID | Modality | Target GPU | Licence |
|---|---|---|---|---|
| Scene | `Qwen/Qwen-Image-Edit-2511` | Image editing: product photo in, room scene out | H100 | [Apache-2.0](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) |
| Clip | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Image-to-video, 832x480, 81 frames | H100 | [Apache-2.0](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) |
| Optional | `hexgrad/Kokoro-82M` | Text-to-speech feature callout | L40S | [Apache-2.0](https://huggingface.co/hexgrad/Kokoro-82M) |

Revisions get pinned once the first runs work. **TODO**

## 4. Pipeline and Quality Checks

- **Flow:** SKU record -> planner (LLM on Token Factory) writes the scene prompt and motion prompt -> scene image (Qwen-Image-Edit) -> judge -> clip (Wan2.2) -> object storage.
- **Async step:** the clip. It runs as a GPU Job with a job ID and per-record state, so a killed run resumes without redoing finished records.
- **Acceptance criteria the judge enforces:**
  1. The product in the scene matches the source photo: same shape, colour and proportions, nothing added or removed.
  2. The scene has no readable text, watermarks or people, and the product is fully in frame.
- Failed scenes retry up to 2 times, then are flagged for a human.

## 5. Initial Budget Estimate

Lesson 05 model: cost per asset = F/N + c. Regular H100 price $4.50/h ($0.00125/s), [Compute pricing](https://docs.nebius.com/compute/resources/pricing), as read by the course on 2026-11-15.

- **Clip (measured by the course, H100, 2026-11-14):** load 1,046 s, 76.7 s per clip.
  - c = $0.00125 x 76.7 = **$0.096 per clip**
  - F = $0.00125 x (157.7 + 1,046) = **$1.50 per run**
  - 10 clips + 20% retries, one run: $1.50 + 12 x $0.096 = **$2.65**
- **Scene image:** Qwen-Image-Edit time per image and load time on H100. **TODO: measure**
- **Total:** **TODO** once the scene step is measured. Spot pricing should cut this substantially (H100 spot in eu-north1 was $0.90/h on 2026-12-05).
