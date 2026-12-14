"""Checks for the rules in comic_agent.py, with no LLM, no GPU and no API key.

    uv run --project course python homework-2/test_rules.py

Part 1 tests the gates as plain functions. Part 2 runs the real agent loop with a scripted model
in place of the LLM, placeholder images in place of the GPUs, and a judge with fixed verdicts.
"""

import asyncio
import json
import tempfile
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from comic_agent import (
    AGENT_INSTRUCTIONS,
    TOOLS,
    Asset,
    NamedCallback,
    ReplayStudio,
    Review,
    Story,
    hero_gate,
    panel_gate,
)

PASS = Review(verdict="PASS", problems=[], fix="")
RETRY = Review(verdict="RETRY", problems=["a cape"], fix="say 'no cape' first")


def fixed_judge(verdicts: dict[str, Review], calls: list[str]):
    async def judge(story, asset, usage):
        calls.append(asset.path.name)
        return verdicts.get(asset.path.name, RETRY)

    return judge


def add(story: Story, kind: str, number: int, review: Review | None) -> str:
    attempt = len(story.attempts(kind, number)) + 1
    name = f"{kind}{number}_try{attempt}.png"
    story.assets[name] = Asset(kind, number, attempt, "text", Path(name))
    if review:
        story.reviews[name] = review
    return name


def test_gates() -> None:
    story = Story(studio=None, judge=None)

    assert hero_gate(story) is None, "the first hero"
    assert "No hero portrait" in panel_gate(story, 1), "no panel before a hero PASS"

    add(story, "hero", 0, None)
    assert "hasn't been reviewed" in hero_gate(story), "no second hero before the review"
    story.reviews["hero0_try1.png"] = RETRY
    assert hero_gate(story) is None, "a RETRY allows one more hero"
    assert "No hero portrait" in panel_gate(story, 1), "a RETRY hero is no reference"

    add(story, "hero", 0, PASS)
    assert hero_gate(story).startswith("Stop"), "no new hero after a PASS"
    assert panel_gate(story, 1) is None
    assert "1 to 3" in panel_gate(story, 0) and "1 to 3" in panel_gate(story, 4)

    add(story, "panel", 1, None)
    assert "hasn't been reviewed" in panel_gate(story, 1), "no retry before the review"
    assert panel_gate(story, 2) is None, "another panel isn't blocked by it"
    story.reviews["panel1_try1.png"] = RETRY
    add(story, "panel", 1, RETRY)
    assert panel_gate(story, 1) is None, "two tries used, one left"
    add(story, "panel", 1, RETRY)
    assert panel_gate(story, 1).startswith("Stop: no attempts left"), "the limit is three tries"

    add(story, "panel", 2, PASS)
    assert panel_gate(story, 2).startswith("Stop: panel 2 already has a PASS")

    out_of_tries = Story(studio=None, judge=None)
    add(out_of_tries, "hero", 0, RETRY)
    add(out_of_tries, "hero", 0, RETRY)
    assert hero_gate(out_of_tries) is None  # a third try is still allowed
    add(out_of_tries, "hero", 0, RETRY)
    assert hero_gate(out_of_tries).startswith("Stop: no hero attempts left")

    broken = Story(studio=None, judge=None)
    broken.gpu_failed = "the qwen endpoint stopped answering"
    assert hero_gate(broken).startswith("Stop: the qwen endpoint")
    assert panel_gate(broken, 1).startswith("Stop: the qwen endpoint")
    print("gates: ok")


# The scripted "LLM": each step is (tool name, arguments). "<last>" is the previous tool's answer.
SCRIPT = [
    ("draw_panel", {"number": 1, "scene": "too early"}),  # refused: no hero yet
    ("start_endpoint", {"model": "sana"}),
    ("draw_hero", {"description": "a woman in her forties with short dark hair"}),
    ("review_image", {"image": "<last>"}),  # RETRY
    ("draw_hero", {"description": "a woman in her forties with short dark hair, no glasses"}),
    ("review_image", {"image": "<last>"}),  # PASS
    ("review_image", {"image": "hero_try2.png"}),  # asked again: the saved review, no second vote
    ("stop_endpoint", {"model": "sana"}),
    ("start_endpoint", {"model": "qwen"}),
    ("draw_panel", {"number": 1, "scene": "she flies over the city", "shape": "wide"}),
    ("review_image", {"image": "<last>"}),  # RETRY
    ("draw_panel", {"number": 1, "scene": "she flies over the city, no cape"}),
    ("review_image", {"image": "<last>"}),  # PASS
    ("draw_panel", {"number": 1, "scene": "once more"}),  # Stop: already has a PASS
    ("draw_panel", {"number": 2, "scene": "she stops the robot"}),
    ("review_image", {"image": "<last>"}),  # RETRY
    ("draw_panel", {"number": 2, "scene": "she stops the robot, try 2"}),
    ("review_image", {"image": "<last>"}),  # RETRY
    ("draw_panel", {"number": 2, "scene": "she stops the robot, try 3"}),
    ("review_image", {"image": "<last>"}),  # RETRY
    ("draw_panel", {"number": 2, "scene": "she stops the robot, try 4"}),  # Stop: no attempts left
    ("stop_endpoint", {"model": "qwen"}),
]


def last_tool_answer(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            for part in reversed(message.parts):
                if isinstance(part, ToolReturnPart):
                    return str(part.content)
    return ""


async def scripted(messages, info: AgentInfo):
    """One tool call per turn, in SCRIPT order; a refused call (a retry prompt) doesn't repeat."""
    step = sum(1 for m in messages if not isinstance(m, ModelRequest))  # the model's turns so far
    if step >= len(SCRIPT):
        yield "done"
        return
    tool, arguments = SCRIPT[step]
    arguments = {k: last_tool_answer(messages) if v == "<last>" else v for k, v in arguments.items()}
    yield {0: DeltaToolCall(name=tool, json_args=json.dumps(arguments))}


async def test_loop() -> None:
    calls: list[str] = []
    verdicts = {"hero_try2.png": PASS, "panel1_try2.png": PASS}  # everything else gets RETRY
    with tempfile.TemporaryDirectory() as folder:
        story = Story(studio=ReplayStudio(Path(folder)), judge=fixed_judge(verdicts, calls), max_panels=2)
        agent = Agent(
            name="media_agent",
            model=FunctionModel(stream_function=scripted),
            deps_type=Story,
            tools=TOOLS,
            instructions=AGENT_INSTRUCTIONS.format(panels=2),
            retries=3,
        )
        result = await agent.run("a test story", deps=story, event_stream_handler=NamedCallback(agent))

        assert result.output == "done"
        assert [a.path.name for a in story.attempts("hero")] == ["hero_try1.png", "hero_try2.png"]
        assert story.passed("hero").path.name == "hero_try2.png"
        assert story.passed("panel", 1).path.name == "panel1_try2.png"
        assert story.passed("panel", 2) is None
        assert len(story.attempts("panel", 1)) == 2, "nothing drawn after the PASS"
        assert len(story.attempts("panel", 2)) == 3, "the limit: one try and two retries"
        assert len(calls) == len(set(calls)) == 7, f"one judge call per image, got {calls}"
        assert all((Path(folder) / name).is_file() for name in story.assets)
    print("loop: ok")


if __name__ == "__main__":
    test_gates()
    asyncio.run(test_loop())
