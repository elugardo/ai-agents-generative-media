"""Homework 2: a media agent that draws comic panels of one character on serverless GPUs.

The agent turns a one-line story idea into prompts. It starts and stops two GPU Endpoints:
Sana (the Homework 1 model) draws the hero's reference portrait, and Qwen-Image-Edit draws each
panel from that portrait. A separate judge reviews every image. An image is kept only with a PASS;
on RETRY the agent draws it again, up to a limit set in code. Every tool call is printed.

Run from the repo root, on Linux, macOS or WSL (it needs a Nebius CLI profile):

    uv run --project course python homework-2/comic_agent.py

Try the loop with no GPU (placeholder images; needs only NEBIUS_API_KEY):

    uv run --project course python homework-2/comic_agent.py --replay

Delete Endpoints a broken run left behind:

    uv run --project course python homework-2/comic_agent.py --cleanup

Who decides what, as in lesson 2.3: the agent decides when it needs a GPU and what to draw. This
file decides everything that costs money or carries credentials: the container image, the GPU,
spot pricing, the token, how many images at most, and the cleanup when the run ends.
"""

import argparse
import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable, Literal

import dotenv
import requests
from PIL import Image, ImageDraw
from pydantic import BaseModel, model_validator
from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext
from pydantic_ai.messages import FunctionToolCallEvent

HERE = Path(__file__).resolve().parent
NAME_PREFIX = "hw2-"  # every Endpoint this file creates is named hw2-<model>-<time>

DEFAULT_IDEA = (
    "A night-shift nurse finds out she can fly. On her way home she stops a runaway delivery "
    "robot in the street, then has breakfast as if nothing happened."
)

# --- What runs on which GPU: set here, never by the agent ------------------------------------
# usd_per_hour is only for the estimate printed at the end. Sana's is the spot price from my
# Homework 1 run; the H100's is the spot price the course saw on 2026-11-30. Check today's.
GPU = {
    "sana": {
        "image": "cr.eu-north1.nebius.cloud/e00gw2b7v3pxetvpy7/sana-serve:d315ae1",  # lesson 2.3
        "command": None,
        "gpu": "l40s",
        "model_id": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "usd_per_hour": 0.81,
    },
    "qwen": {
        "image": "vllm/vllm-omni:v0.24.0",  # the Nebius Qwen-Image-Edit-2511 template
        "command": ["vllm", "serve", "Qwen/Qwen-Image-Edit-2511", "--omni",
                    "--host", "0.0.0.0", "--port", "8000"],
        "gpu": "h100",
        "model_id": "Qwen/Qwen-Image-Edit-2511",
        "usd_per_hour": 2.07,
    },
}
SIZES = {"square": "1024x1024", "wide": "1344x768", "tall": "832x1248"}
MAX_SCENE_WORDS = 45  # a retried scene stays a scene, not a growing list of demands

# --- The text this file adds around the agent's words ----------------------------------------
PORTRAIT = (
    "Head-and-shoulders portrait photo of one adult: {description}. Facing the camera, calm "
    "expression, plain light grey background, soft even light, a plain dark t-shirt with no print. "
    "No text, no logo, no watermark."
)
HERO = (
    "The hero is the person in the reference image. Keep their face shape, skin tone, hairstyle, hair "
    "colour, facial hair, glasses if they wear them and apparent age, so they are clearly the same person."
)
SUIT = (
    "They wear a dark navy blue superhero suit with a plain five-pointed silver star on the chest, a "
    "silver belt, navy gloves and boots. No cape, no cloak, no scarf, nothing flowing from the "
    "shoulders, no mask."
)
IGNORE = "Use the reference only for who the person is: do not keep its pose, clothes or background."
INK = (
    "Art style: a hand-drawn panel from a printed American superhero comic book. Confident black "
    "brush-ink outlines with varied line weight, solid black shadow shapes, flat colours with one "
    "hard-edged shadow tone. The background is drawn in the same ink line as the figure. No gradients, "
    "no airbrush, no soft glow, no 3D render, no photographic texture."
)
NO_TEXT = (
    "One single image with no panel borders. No text, no letters, no speech balloons, no sound-effect "
    "words, no signature, no watermark."
)

# --- What the judge checks --------------------------------------------------------------------
HERO_CHECKS = """
Must show: exactly one adult; head and shoulders with the whole face visible and facing the camera;
the hair colour and style, facial hair or none, glasses or none, and rough age the description asks for
Must not show: a second person; readable text, letters, logos or watermarks; a distorted face
Ignore: clothing, accessories, badges, jewellery, freckles and skin texture. The panels redraw the
hero in a suit and in ink, so only the face, hair and age carry over.
""".strip()

PANEL_CHECKS = """
Must show: the action from the scene description; one hero who matches the reference portrait
(same hair colour and style, same facial hair, same glasses or none, similar age and skin tone);
the hero's dark navy suit with a plain silver star on the chest; hand-drawn inked comic art
Must not show: readable text, letters, speech balloons, sound-effect words, logos or watermarks;
a cape or a mask on the hero; a second copy of the hero; malformed hands, limbs or faces;
a photographic or 3D-rendered look
Ignore: the exact camera angle, framing or crop; the exact pose of hands and arms; small background
details. A panel that shows the main action of the scene clearly is good enough on those.
""".strip()

JUDGE_INSTRUCTIONS = """
You review images for a short comic about one hero. Each request gives you a checklist and the
image to review. For a panel you also get the hero's reference portrait first: use it only to
compare the hero, and judge the second image.

PASS only if everything in "Must show" is clearly visible and nothing from "Must not show" is in
the image. Otherwise RETRY: list the problems, and say how to change the prompt to fix them.
Anything under "Ignore" is never a problem, and neither is a detail the checklist doesn't name.
""".strip()

AGENT_INSTRUCTIONS = """
You make a short comic about one hero from the story idea the user gives you.

You run two image models on GPU endpoints. They cost money while they run: start a model only
when you need it, and stop it as soon as you are done with it.

1. Start the sana endpoint. Describe the hero, an adult: age, build, hair, facial hair or none,
   glasses or none. Leave out clothes, accessories and skin details: the portrait uses a plain
   t-shirt and the panels add the suit. Call draw_hero with the description, then check the portrait with
   review_image. On RETRY, call draw_hero again with the description changed by the review's fix.
   Stop the sana endpoint as soon as a portrait got PASS or draw_hero answers "Stop".
2. If a portrait got PASS, start the qwen endpoint and split the story into {panels} panels.
   For each panel write the scene: what the hero does, where, and the camera angle. Don't
   describe the hero's face or suit: the tool adds them. Call draw_panel, then check the image
   with review_image. On RETRY, call draw_panel for the same panel number with the scene
   changed by the review's fix. Keep the scene short: the action, the place and the camera
   angle. Leave out the hero's looks, suit and art style even if the fix mentions them (the
   tool adds that text), and don't add new demands of your own.
3. Stop the qwen endpoint when every panel has a PASS or draw_panel answers "Stop".
4. Tell the user which file passed for each panel, and which panels have no PASS and why.
   Don't call an image good unless review_image returned PASS for it.
""".strip()


# --- The judge's answer: a decision the code can act on (lesson 2.4) --------------------------


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


@dataclass
class Asset:
    kind: Literal["hero", "panel"]
    number: int  # the panel number; 0 for the hero
    attempt: int
    text: str  # what the agent sent: the hero description or the scene
    path: Path
    seconds: float = 0.0


@dataclass
class Story:
    """One run's state and limits. The tools share it through deps; the agent can't change it."""

    studio: "Studio"
    judge: Callable[["Story", Asset, object], Awaitable[Review]]
    max_panels: int = 3
    max_hero_attempts: int = 3  # the first try and two retries
    max_panel_attempts: int = 3  # the first try and two retries
    assets: dict[str, Asset] = field(default_factory=dict)  # file name -> asset
    reviews: dict[str, Review] = field(default_factory=dict)  # file name -> its one saved Review
    gpu_failed: str = ""  # set when an endpoint stops answering: no more drawing in this run

    def attempts(self, kind: str, number: int = 0) -> list[Asset]:
        return [a for a in self.assets.values() if a.kind == kind and a.number == number]

    def passed(self, kind: str, number: int = 0) -> Asset | None:
        """The asset that got PASS for the hero or for a panel, if any."""
        for asset in self.attempts(kind, number):
            review = self.reviews.get(asset.path.name)
            if review and review.verdict == "PASS":
                return asset
        return None

    def unreviewed(self, kind: str, number: int = 0) -> Asset | None:
        return next((a for a in self.attempts(kind, number) if a.path.name not in self.reviews), None)


# --- Rules in code, not in the prompt (lesson 2.4): plain functions, tested without an LLM ----


def hero_gate(story: Story) -> str | None:
    """Why draw_hero can't draw now, or None if it can. "Stop: ..." means don't try again."""
    if story.gpu_failed:
        return f"Stop: {story.gpu_failed}"
    if story.passed("hero"):
        return f"Stop: {story.passed('hero').path.name} already got PASS. Use it; don't draw another hero."
    waiting = story.unreviewed("hero")
    if waiting:
        return f"{waiting.path.name} hasn't been reviewed. Check it with review_image first."
    if len(story.attempts("hero")) >= story.max_hero_attempts:
        return "Stop: no hero attempts left. Stop the endpoints and tell the user no portrait passed."
    return None


def panel_gate(story: Story, number: int) -> str | None:
    """Why draw_panel can't draw this panel now, or None if it can."""
    if story.gpu_failed:
        return f"Stop: {story.gpu_failed}"
    if not 1 <= number <= story.max_panels:
        return f"Panel numbers go from 1 to {story.max_panels}."
    if not story.passed("hero"):
        return "No hero portrait has a PASS yet. Draw the hero and get a PASS from review_image first."
    if story.passed("panel", number):
        return f"Stop: panel {number} already has a PASS ({story.passed('panel', number).path.name})."
    waiting = story.unreviewed("panel", number)
    if waiting:
        return f"{waiting.path.name} hasn't been reviewed. Check it with review_image first."
    if len(story.attempts("panel", number)) >= story.max_panel_attempts:
        return f"Stop: no attempts left for panel {number}. Go on, and tell the user it has no PASS."
    return None


def gpu_failure(story: Story, model: str, error: Exception) -> str:
    """An endpoint that stops answering (a spot GPU can be taken back) ends the drawing, not the run."""
    story.gpu_failed = (
        f"the {model} endpoint stopped answering ({type(error).__name__}), so nothing more can be drawn "
        f"in this run. Stop the {model} endpoint and tell the user which images are missing."
    )
    return f"Stop: {story.gpu_failed}"


def refuse(reason: str) -> str:
    """A "Stop" goes back as the tool's answer; anything else asks the agent to fix its call."""
    if reason.startswith("Stop"):
        return reason
    raise ModelRetry(reason)


# --- The tools --------------------------------------------------------------------------------


def start_endpoint(ctx: RunContext[Story], model: Literal["sana", "qwen"]) -> str:
    """
    Start the GPU endpoint for a model and wait until it's ready. It takes several minutes.
    sana draws the hero portrait. qwen draws the panels. A running endpoint is reused.
    """
    return ctx.deps.studio.start(model)


def stop_endpoint(ctx: RunContext[Story], model: Literal["sana", "qwen"]) -> str:
    """
    Stop the GPU endpoint for a model. Call it as soon as you don't need that model.
    """
    return ctx.deps.studio.stop(model)


def draw_hero(ctx: RunContext[Story], description: str) -> str:
    """
    Draw the hero's reference portrait with the sana endpoint and return its file name.
    description: the hero as an adult, e.g. age, build, hair, facial hair or none, glasses or none.
    Check the result with review_image before anything else.
    """
    story = ctx.deps
    reason = hero_gate(story)
    if reason:
        return refuse(reason)
    attempt = len(story.attempts("hero")) + 1
    prompt = PORTRAIT.format(description=description.strip().rstrip("."))
    start = time.monotonic()
    try:
        path = story.studio.portrait(prompt, seed=7 * attempt, name=f"hero_try{attempt}.png")
    except requests.RequestException as error:
        return refuse(gpu_failure(story, "sana", error))
    story.assets[path.name] = Asset("hero", 0, attempt, description, path, time.monotonic() - start)
    return path.name


def draw_panel(
    ctx: RunContext[Story],
    number: int,
    scene: str,
    shape: Literal["square", "wide", "tall"] = "square",
) -> str:
    """
    Draw one comic panel with the qwen endpoint, from the hero portrait that passed, and return
    its file name. number: the panel's place in the story, starting at 1.
    scene: what the hero does, where, and the camera angle. Check the result with review_image.
    """
    story = ctx.deps
    reason = panel_gate(story, number)
    if reason:
        return refuse(reason)
    if len(scene.split()) > MAX_SCENE_WORDS:
        raise ModelRetry(
            f"The scene has {len(scene.split())} words; keep it under {MAX_SCENE_WORDS}: the action, "
            "the place and the camera angle. The tool adds the hero's looks, suit and art style."
        )
    attempt = len(story.attempts("panel", number)) + 1
    prompt = f"Draw a new comic book panel. {scene.strip()} {HERO} {SUIT} {IGNORE} {INK} {NO_TEXT}"
    start = time.monotonic()
    try:
        path = story.studio.panel(
            prompt,
            reference=story.passed("hero").path,
            size=SIZES[shape],
            seed=7 * attempt,  # a retry never repeats the first try's seed
            name=f"panel{number}_try{attempt}.png",
        )
    except requests.RequestException as error:
        return refuse(gpu_failure(story, "qwen", error))
    story.assets[path.name] = Asset("panel", number, attempt, scene, path, time.monotonic() - start)
    return path.name


async def review_image(ctx: RunContext[Story], image: str) -> Review:
    """
    Have the judge check an image. Pass a file name that draw_hero or draw_panel returned.
    Returns PASS, or RETRY with the problems and a fix for the prompt.
    """
    story = ctx.deps
    asset = story.assets.get(image)
    if asset is None:
        raise ModelRetry("Pass a file name that draw_hero or draw_panel returned.")
    if image not in story.reviews:  # one review per image: asking again is no second vote
        story.reviews[image] = await story.judge(story, asset, ctx.usage)
    return story.reviews[image]


TOOLS = [start_endpoint, stop_endpoint, draw_hero, draw_panel, review_image]


# --- The judge: a separate agent, one pinned model, no fallback (lesson 2.4) ------------------

AGENT_MODEL = "zai-org/GLM-5.3-Flash"  # the model from lesson 2.2
AGENT_FALLBACKS = ("MiniMaxAI/MiniMax-M3", "nvidia/Nemotron-3.5-Super-VL")
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"


def token_factory_model(model_name: str):
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(
        model_name=model_name,
        provider=OpenAIProvider(
            base_url="https://api.tokenfactory.nebius.com/v1/",
            api_key=os.environ["NEBIUS_API_KEY"],
        ),
    )


def agent_model():
    """The lesson 2.2 model with two fallbacks, so one busy model doesn't break the run."""
    from pydantic_ai.models.fallback import FallbackModel

    return FallbackModel(*(token_factory_model(n) for n in (AGENT_MODEL, *AGENT_FALLBACKS)))


def for_judge(path: Path, side: int = 1024) -> BinaryContent:
    """The image as a JPEG no larger than `side`: what the judge model reads."""
    image = Image.open(path).convert("RGB")
    image.thumbnail((side, side))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return BinaryContent(data=buffer.getvalue(), media_type="image/jpeg")


def judge_request(story: Story, asset: Asset) -> list:
    """What the judge gets for one asset: the checklist, what was asked for, and the image(s)."""
    if asset.kind == "hero":
        return [
            f"Checklist for the hero's reference portrait:\n{HERO_CHECKS}\n\n"
            f"Description asked for: {asset.text}\n\nReview this image.",
            for_judge(asset.path),
        ]
    return [
        f"Checklist for a comic panel:\n{PANEL_CHECKS}\n\nScene description: {asset.text}\n\n"
        "The first image is the hero's reference portrait. Review the second image, the panel.",
        for_judge(story.passed("hero").path),
        for_judge(asset.path),
    ]


def make_judge(model) -> Callable[[Story, Asset, object], Awaitable[Review]]:
    image_judge = Agent(
        model=model, name="image_judge", output_type=Review, instructions=JUDGE_INSTRUCTIONS
    )

    async def judge(story: Story, asset: Asset, usage) -> Review:
        result = await image_judge.run(judge_request(story, asset), usage=usage)
        return result.output

    return judge


# --- The trace: print every tool call (lesson 2.2) --------------------------------------------


class NamedCallback:
    def __init__(self, agent):
        self.agent_name = agent.name

    async def print_function_calls(self, ctx, event):
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return

        if isinstance(event, FunctionToolCallEvent):
            tool_name = event.part.tool_name
            args = event.part.args
            print(f"TOOL CALL ({self.agent_name}): {tool_name}({args})", flush=True)

    async def __call__(self, ctx, event):
        return await self.print_function_calls(ctx, event)


# --- The GPU side: Endpoints this run creates, and their cleanup (lesson 2.3) -----------------


class Studio:
    """Where images come from. The tools call it; subclasses decide how."""

    def __init__(self, out: Path):
        self.out = out
        self.seconds: dict[str, float] = {}  # model -> seconds its Endpoint ran in this run

    def start(self, model: str) -> str: ...
    def stop(self, model: str) -> str: ...
    def portrait(self, prompt: str, seed: int, name: str) -> Path: ...
    def panel(self, prompt: str, reference: Path, size: str, seed: int, name: str) -> Path: ...
    def stop_all(self) -> None: ...
    def delete_all(self) -> None: ...

    def save(self, png: bytes, name: str) -> Path:
        path = self.out / name
        Image.open(io.BytesIO(png)).save(path, format="PNG", optimize=True)
        return path


class GpuStudio(Studio):
    """Sana and Qwen-Image-Edit on Serverless Endpoints, created with nebius-serverless."""

    def __init__(self, out: Path):
        super().__init__(out)
        self.endpoints = {}  # model -> ns.Endpoint, every Endpoint this run created
        self.running_since = {}  # model -> when it last started

    def start(self, model: str) -> str:
        import nebius_serverless as ns

        spec = GPU[model]
        endpoint = self.endpoints.get(model)
        if endpoint is None:
            name = f"{NAME_PREFIX}{model}-{datetime.now():%Y%m%d-%H%M%S}"
            fields = dict(name=name, image=spec["image"], port=8000, gpu=spec["gpu"],
                          pricing="spot", disk="500Gi", shm="16Gi")
            if spec["command"]:
                fields["command"] = spec["command"]
            # Token auth: the library makes the token. The agent never sees it, and it isn't printed
            endpoint = ns.Endpoint(**fields).create()
            self.endpoints[model] = endpoint
            self.running_since[model] = time.monotonic()
            print(f"Created {name}: {endpoint.id}", flush=True)
        elif model not in self.running_since:
            endpoint.start()  # this run stopped it: start it again
            self.running_since[model] = time.monotonic()
        # RUNNING means the container started. The model is ready when it answers on /v1/models
        endpoint.wait("30m", probe="/v1/models")
        if endpoint.status != "RUNNING":
            raise RuntimeError(f"The {model} endpoint is {endpoint.status}: check its logs")
        return f"The {model} endpoint is ready"

    def stop(self, model: str) -> str:
        if model not in self.running_since:
            return f"The {model} endpoint isn't running"
        self.endpoints[model].stop()
        self.endpoints[model].wait("10m", until="stopped")
        started = self.running_since.pop(model)
        self.seconds[model] = self.seconds.get(model, 0.0) + time.monotonic() - started
        return f"The {model} endpoint is stopped"

    def running(self, model: str):
        if model not in self.running_since:
            raise ModelRetry(f"The {model} endpoint isn't running. Call start_endpoint('{model}') first.")
        return self.endpoints[model]

    def portrait(self, prompt: str, seed: int, name: str) -> Path:
        endpoint = self.running("sana")
        response = requests.post(
            f"{endpoint.url}/v1/images/generations",
            headers={"Authorization": f"Bearer {endpoint.token}"},
            json={"model": GPU["sana"]["model_id"], "prompt": prompt, "size": "1024x1024",
                  "seed": seed, "response_format": "b64_json", "num_inference_steps": 20},
            timeout=180,  # one image takes about 10 s
        )
        response.raise_for_status()
        return self.save(base64.b64decode(response.json()["data"][0]["b64_json"]), name)

    def panel(self, prompt: str, reference: Path, size: str, seed: int, name: str) -> Path:
        endpoint = self.running("qwen")
        response = requests.post(
            f"{endpoint.url}/v1/images/edits",
            headers={"Authorization": f"Bearer {endpoint.token}"},
            data={"model": GPU["qwen"]["model_id"], "prompt": prompt, "size": size,
                  "output_format": "png", "num_inference_steps": "20", "seed": str(seed)},
            files=[("image", (reference.name, reference.read_bytes(), "image/png"))],
            timeout=180,  # one image takes 10 to 30 s
        )
        response.raise_for_status()
        return self.save(base64.b64decode(response.json()["data"][0]["b64_json"]), name)

    def stop_all(self) -> None:
        """Stop every Endpoint this run started that is still running. Never raises."""
        for model in list(self.running_since):
            try:
                print(self.stop(model), flush=True)
            except Exception as error:  # still try the others, and delete_all comes next
                print(f"Couldn't stop the {model} endpoint: {error}", flush=True)

    def delete_all(self) -> None:
        """Delete every Endpoint this run created, stopped or not. Never raises."""
        for model in list(self.endpoints):
            try:
                self.endpoints.pop(model).delete()
                print(f"Deleting the {model} endpoint", flush=True)
            except Exception as error:
                print(f"Couldn't delete the {model} endpoint: {error}. Run with --cleanup.", flush=True)


class ReplayStudio(Studio):
    """No GPU: placeholder images, to try the tools, the rules and the judge loop for free."""

    def start(self, model: str) -> str:
        return f"The {model} endpoint is ready (replay: nothing started)"

    def stop(self, model: str) -> str:
        return f"The {model} endpoint is stopped (replay)"

    def card(self, label: str, prompt: str, size: str, name: str) -> Path:
        width, height = (int(n) for n in size.split("x"))
        image = Image.new("RGB", (width, height), "#D8D8D8")
        draw = ImageDraw.Draw(image)
        draw.text((40, 40), f"REPLAY PLACEHOLDER\n{label}\n\n{prompt[:300]}", fill="black")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return self.save(buffer.getvalue(), name)

    def portrait(self, prompt: str, seed: int, name: str) -> Path:
        return self.card("hero portrait", prompt, "1024x1024", name)

    def panel(self, prompt: str, reference: Path, size: str, seed: int, name: str) -> Path:
        return self.card(f"panel from {reference.name}", prompt, size, name)


# --- Leftovers: find and delete hw2-... Endpoints with the nebius CLI (lesson 2.3) ------------


def nebius(*args: str) -> dict:
    result = subprocess.run(["nebius", *args, "--format", "json"], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"nebius {' '.join(args[:3])}: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout) if result.stdout.strip() else {}
    except json.JSONDecodeError:  # with --async, some commands print an operation ID, not JSON
        return {"output": result.stdout.strip()}


def my_endpoints() -> list[tuple[str, str, str]]:
    """(ID, name, state) of every hw2-... Endpoint in the project."""
    found = nebius("ai", "endpoint", "list").get("items", [])
    return [
        (e["metadata"]["id"], e["metadata"]["name"], e.get("status", {}).get("state", "?"))
        for e in found
        if e["metadata"]["name"].startswith(NAME_PREFIX)
    ]


def cleanup(timeout_s: int = 600, every_s: int = 15) -> bool:
    """Delete every hw2-... Endpoint and wait until none is left. True when none is left."""
    if not shutil.which("nebius"):
        print("The nebius CLI isn't on PATH: check for hw2-... Endpoints in the web console.")
        return False
    deadline = time.monotonic() + timeout_s
    asked = set()
    while True:
        try:
            left = my_endpoints()
        except RuntimeError as error:
            print(f"Couldn't list the Endpoints: {error}")
            return False
        if not left:
            print(f"No {NAME_PREFIX}... Endpoint left. Check: nebius ai endpoint list")
            return True
        for endpoint_id, name, state in left:
            if state != "DELETING" and endpoint_id not in asked:
                try:
                    nebius("ai", "endpoint", "delete", "--id", endpoint_id, "--async")
                    asked.add(endpoint_id)
                    print(f"Deleting {name}", flush=True)
                except RuntimeError as error:  # one operation at a time: ask again on the next check
                    print(f"{name}: delete refused, asking again: {error}")
        if time.monotonic() > deadline:
            states = ", ".join(f"{name} {state}" for _, name, state in left)
            print(f"Still there after {timeout_s} s: {states}. Run --cleanup again in a few minutes.")
            return False
        time.sleep(every_s)


# --- After the run: what was kept, what the judge said, what it cost --------------------------


def contact_strip(paths: list[Path], out: Path, height: int = 512) -> None:
    tiles = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        tiles.append(image.resize((round(image.width * height / image.height), height)))
    gap = 12
    strip = Image.new("RGB", (sum(t.width for t in tiles) + gap * (len(tiles) + 1), height + 2 * gap), "white")
    x = gap
    for tile in tiles:
        strip.paste(tile, (x, gap))
        x += tile.width + gap
    strip.save(out, format="JPEG", quality=88)


def attempts_sheet(run: Path, tile: int = 300) -> None:
    """attempts.jpg: one row for the hero and one per panel, every try with the judge's verdict."""
    assets = json.loads((run / "run.json").read_text(encoding="utf-8"))["assets"]
    rows: dict[str, list[dict]] = {}
    for a in assets:
        rows.setdefault("hero" if a["kind"] == "hero" else f"panel {a['panel']}", []).append(a)
    if not rows:
        return
    label_w, gap, head = 90, 8, 22
    width = label_w + max(len(r) for r in rows.values()) * (tile + gap) + gap
    sheet = Image.new("RGB", (width, len(rows) * (tile + head + gap) + gap), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, row) in enumerate(sorted(rows.items(), key=lambda kv: (kv[0] != "hero", kv[0]))):
        y = gap + i * (tile + head + gap)
        draw.text((gap, y + head + tile // 2), label, fill="black")
        for j, a in enumerate(sorted(row, key=lambda a: a["attempt"])):
            x = label_w + j * (tile + gap)
            image = Image.open(run / a["file"]).convert("RGB")
            image.thumbnail((tile, tile))
            sheet.paste(image, (x, y + head))
            verdict = (a["review"] or {}).get("verdict", "not reviewed")
            draw.text((x, y + 4), f"try {a['attempt']}: {verdict}",
                      fill=(0, 120, 0) if verdict == "PASS" else (170, 0, 0))
    sheet.save(run / "attempts.jpg", format="JPEG", quality=85)


def report(story: Story, out: Path, idea: str, answer: str) -> None:
    print("\n===== Reviews =====")
    for name, asset in story.assets.items():
        review = story.reviews.get(name)
        verdict = review.verdict if review else "not reviewed"
        print(f"{name:<20} {verdict:<13} {'; '.join(review.problems) if review else ''}")

    hero = story.passed("hero")
    kept = [story.passed("panel", n) for n in range(1, story.max_panels + 1)]
    kept_paths = [a.path for a in ([hero] + kept) if a]
    if kept_paths:
        contact_strip(kept_paths, out / "kept.jpg")
    print(f"\nKept: hero {'yes' if hero else 'no'}, panels {sum(1 for k in kept if k)} of {story.max_panels}")

    print("\n===== GPU time (estimate: seconds x the price set in this file, GPU only) =====")
    total = 0.0
    for model, seconds in story.studio.seconds.items():
        usd = seconds * GPU[model]["usd_per_hour"] / 3600
        total += usd
        print(f"{model:<6} {seconds:>6.0f} s  ${usd:.3f}")
    print(f"{'total':<6} {'':>8}  ${total:.3f}")

    record = {
        "idea": idea,
        "answer": answer,
        "limits": {"panels": story.max_panels, "hero_attempts": story.max_hero_attempts,
                   "panel_attempts": story.max_panel_attempts},
        "assets": [
            {"file": name, "kind": a.kind, "panel": a.number, "attempt": a.attempt, "text": a.text,
             "seconds": round(a.seconds, 1),
             "review": story.reviews[name].model_dump() if name in story.reviews else None}
            for name, a in story.assets.items()
        ],
        "kept": [p.name for p in kept_paths],
        "endpoint_seconds": {m: round(s) for m, s in story.studio.seconds.items()},
    }
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    attempts_sheet(out)
    print(f"\nSaved to {out}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idea", default=DEFAULT_IDEA, help="the story in one or two sentences")
    parser.add_argument("--panels", type=int, default=3, help="panels in the story (1 to 4)")
    parser.add_argument("--replay", action="store_true", help="no GPU: placeholder images")
    parser.add_argument("--cleanup", action="store_true", help="delete leftover hw2-... Endpoints and exit")
    args = parser.parse_args()

    if args.cleanup:
        cleanup()
        return
    if not 1 <= args.panels <= 4:
        raise SystemExit("--panels takes 1 to 4.")

    dotenv.load_dotenv(HERE / ".env", override=True)
    if not os.environ.get("NEBIUS_API_KEY"):
        raise SystemExit(f"Put NEBIUS_API_KEY=... (a Token Factory key) in {HERE / '.env'} first.")

    out = HERE / "runs" / f"{datetime.now():%Y%m%dT%H%M%S}{'-replay' if args.replay else ''}"
    out.mkdir(parents=True)
    studio = ReplayStudio(out) if args.replay else GpuStudio(out)
    story = Story(studio=studio, judge=make_judge(token_factory_model(JUDGE_MODEL)), max_panels=args.panels)

    media_agent = Agent(
        name="media_agent",
        model=agent_model(),
        deps_type=Story,
        tools=TOOLS,
        instructions=AGENT_INSTRUCTIONS.format(panels=args.panels),
        retries=3,  # how often one tool may send a refusal back before the run gives up
    )

    answer = ""
    try:
        result = await media_agent.run(args.idea, deps=story, event_stream_handler=NamedCallback(media_agent))
        answer = result.output
        print(f"\n{answer}")
    finally:
        # Whatever happened to the agent, this code stops and deletes what it created
        studio.stop_all()
        studio.delete_all()
        if not args.replay:
            cleanup()
        report(story, out, args.idea, answer)


if __name__ == "__main__":
    asyncio.run(main())
