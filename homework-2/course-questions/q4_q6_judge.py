"""Homework 2 (course version), Q4 to Q6: the judge from the 2.4 notebook, no GPU.

Runs the notebook's cells as they are, with the changes each question asks for. Needs
NEBIUS_API_KEY in homework-2/.env; the notebook code and judge-fixtures come from the course repo.
"""

import asyncio
import sys
from pathlib import Path

import dotenv

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "course" / "02-multi-agent-media-workflows" / "code"
sys.path.insert(0, str(CODE))
dotenv.load_dotenv(ROOT / "homework-2" / ".env", override=True)
FIXTURES = CODE.parent / "assets" / "judge-fixtures"  # where the notebook finds it in the course repo

from typing import Literal  # noqa: E402

from pydantic import BaseModel, model_validator  # noqa: E402
from pydantic_ai import Agent, BinaryContent  # noqa: E402

from agent_utils import MODEL_NAME, token_factory_model  # noqa: E402

FULL_MUST_NOT = "Must not show: people or faces, readable text or letters, logos or brand names"
SHORT_MUST_NOT = "Must not show: people or faces"  # Q4


def brief_with(must_not: str) -> str:
    return f"""
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
{must_not}

""".strip()


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


def image_judge_for(model, brief: str) -> Agent:
    instructions = f"""
You review keyframes for an animated Christmas card. Compare the image with the brief:

{brief}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip()
    return Agent(model=model, name="image_judge", output_type=Review, instructions=instructions)


def image_content(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Agent, image: Path, **kwargs):
    return await agent.run(["Review this image.", image_content(image)], **kwargs)


CASES = {
    "02-first-image.png": "PASS",
    "2b_gift_under_stars.webp": "RETRY",
    "h100_k01_illustration.png": "RETRY",
}


async def q4() -> None:
    image_judge = image_judge_for(token_factory_model(MODEL_NAME), brief_with(SHORT_MUST_NOT))
    passes = 0
    for name in CASES:
        review = (await judge(image_judge, FIXTURES / name)).output
        passes += review.verdict == "PASS"
        print(f"  {name:<28} {review.verdict:<6} {'; '.join(review.problems)[:150]}")
    print(f"Q4: {passes} of {len(CASES)} got PASS\n")


async def q5() -> None:
    image_judge = image_judge_for(token_factory_model(MODEL_NAME), brief_with(FULL_MUST_NOT))
    matches = 0
    for name, expected in CASES.items():
        verdicts = []
        for _ in range(5):
            result = await judge(image_judge, FIXTURES / name)
            verdicts.append(result.output.verdict)
            matches += result.output.verdict == expected
        print(f"  {name:<28} reference {expected:<6} got {verdicts}")
    print(f"Q5: {matches} of 15 match the reference\n")


# --- Q6: the review-and-retry loop of section 4, with one keyframe batch ---------------------
from dataclasses import dataclass, field  # noqa: E402

from pydantic_ai import ModelRetry, RunContext  # noqa: E402

from agent_utils import NamedCallback, lesson_model  # noqa: E402

KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],  # a person; a signature
    ["02-first-image.png"],  # meets the brief
]
CLIP = "h100_k01_clip.mp4"


@dataclass
class Card:
    max_options: int = 4
    max_batches: int = 2
    batches: dict[tuple, list[str]] = field(default_factory=dict)
    reviews: dict[str, Review] = field(default_factory=dict)
    clips: list[str] | None = None

    def options(self) -> list[str]:
        return [name for batch in self.batches.values() for name in batch]


def generate_keyframe_options(ctx: RunContext[Card], prompts: list[str]) -> list[str] | str:
    """
    Generate one image per prompt as keyframe options for the card, and return their file names.
    Send different prompts for the same brief, then check each image with review_image.
    """
    card = ctx.deps
    if not 1 <= len(prompts) <= card.max_options:
        raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
    key = tuple(prompts)
    if key in card.batches:
        return card.batches[key]
    if len(card.batches) >= card.max_batches:
        return "Stop: no keyframe batches left. Make the video from a keyframe that got PASS, or tell the user none did."
    card.batches[key] = KEYFRAME_BATCHES[len(card.batches) % len(KEYFRAME_BATCHES)]
    return card.batches[key]


IMAGE_JUDGE = None  # set in q6(): the judge with the full brief, pinned to MODEL_NAME


async def review_image(ctx: RunContext[Card], image: str) -> Review:
    """
    Check a keyframe option against the brief before making a video from it.
    Pass one of the file names generate_keyframe_options returned.
    Returns PASS, or RETRY with the problems and a fix for the prompt.
    """
    card = ctx.deps
    if image not in card.options():
        raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
    if image not in card.reviews:
        card.reviews[image] = (await judge(IMAGE_JUDGE, FIXTURES / image, usage=ctx.usage)).output
    return card.reviews[image]


def gate(card: Card, keyframe: str) -> str | None:
    if card.clips is not None:
        return "This card already has its video. Tell the user its name and stop."
    if keyframe not in card.options():
        return f"{keyframe} isn't one of this card's keyframe options."
    review = card.reviews.get(keyframe)
    if review is None:
        return f"{keyframe} hasn't been reviewed. Check it with review_image first."
    if review.verdict != "PASS":
        return f"{keyframe} got RETRY: {'; '.join(review.problems)}. Fix for the prompt: {review.fix}"
    return None


def generate_video(ctx: RunContext[Card], prompt: str, keyframe: str) -> str:
    """
    Make a 5-second clip from a keyframe that got PASS from review_image, and return the clip's name.
    The prompt says what moves in the clip.
    """
    card = ctx.deps
    refusal = gate(card, keyframe)
    if refusal:
        raise ModelRetry(refusal)
    card.clips = [CLIP]
    return CLIP


MEDIA_INSTRUCTIONS = """
You make an animated Christmas card from the brief the user gives you.

1. Write 4 different prompts for the keyframe and generate them with one call
   to generate_keyframe_options.
2. Check every option with review_image.
3. If no option got PASS, call generate_keyframe_options once more, with prompts
   changed by the reviews' fix, and check the new options with review_image.
4. If an option got PASS, call generate_video once, with that keyframe and a prompt
   that says what moves: a slow camera drift, softly falling snow, twinkling lights.
   No people, no faces, no text.
5. Tell the user the clip's name and which keyframe passed. Nobody reviewed the clip
   itself, so don't say the clip is good.
6. If no option got PASS, tell the user why there is no video.
""".strip()


async def q6() -> None:
    global IMAGE_JUDGE
    brief = brief_with(FULL_MUST_NOT)
    IMAGE_JUDGE = image_judge_for(token_factory_model(MODEL_NAME), brief)
    media_agent = Agent(
        name="media_agent",
        model=lesson_model(),
        deps_type=Card,
        tools=[generate_keyframe_options, review_image, generate_video],
        instructions=MEDIA_INSTRUCTIONS,
    )
    card = Card(max_batches=1)
    result = await media_agent.run(brief, deps=card, event_stream_handler=NamedCallback(media_agent))
    print(result.output)
    print()
    for name, review in card.reviews.items():
        print(f"  {name:<28} {review.verdict}")
    print(f"Q6: {len(card.reviews)} reviews in card.reviews; card.clips = {card.clips}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["q4", "q5", "q6"]
    for q in which:
        asyncio.run({"q4": q4, "q5": q5, "q6": q6}[q]())
