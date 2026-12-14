"""Homework 2 (course version), Q1 to Q3: the 2.3 notebook's GPU agents with Leo's idea.

q1: section 1, the agent starts a Sana Endpoint (spot H100), makes one image and stops it.
q2: section 2, the Job agent asked for 6 prompts (the tool takes at most 4). Needs BUCKET in
    homework-2/.env and the AWS CLI set up for it, as in lesson 1.4. Prints the Job's seconds for Q3.

Runs in WSL, where the nebius CLI is. Every run ends with the notebook's Clean up.
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import dotenv

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "course" / "02-multi-agent-media-workflows" / "code"
sys.path.insert(0, str(CODE))
dotenv.load_dotenv(ROOT / "homework-2" / ".env", override=True)  # before gpu_utils, as in the notebook

import nebius_serverless as ns  # noqa: E402
from pydantic_ai import Agent, ModelRetry  # noqa: E402

from agent_utils import NamedCallback, lesson_model  # noqa: E402
from gen import ImageGenerator  # noqa: E402
from gpu_utils import agent_endpoints, delete_agent_endpoints, delete_unfinished_jobs, s3  # noqa: E402

IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
KEYFRAME_SIZE = (832, 480)
SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
OUT = ROOT / "homework-2" / "course-questions" / "out"

# --- Section 1: an Endpoint the agent starts and stops (notebook cells 8 to 16) ---------------
endpoints = {}
running_since = {}
images = []


def start_endpoint(model: Literal["sana"]) -> str:
    """
    Start a GPU endpoint for the model and wait until it's ready.
    sana generates images. It takes several minutes. A running endpoint is reused.
    """
    endpoint = endpoints.get(model)
    if endpoint is None:
        name = f"agent-sana-{datetime.now():%Y%m%d-%H%M%S}"
        endpoint = ns.Endpoint(
            name=name,
            image="cr.eu-north1.nebius.cloud/e00gw2b7v3pxetvpy7/sana-serve:d315ae1",
            port=8000,
            gpu="h100",
            pricing="spot",
            disk="500Gi",
            shm="16Gi",
        ).create()
        endpoints[model] = endpoint
        running_since[model] = time.monotonic()
        print(f"Created {name}: {endpoint.id}")
    elif model not in running_since:
        endpoint.start()
        running_since[model] = time.monotonic()
    endpoint.wait("30m", probe="/v1/models")
    if endpoint.status != "RUNNING":
        raise RuntimeError(f"The {model} endpoint is {endpoint.status}: check its logs")
    return f"The {model} endpoint is ready"


def stop_endpoint(model: Literal["sana"]) -> str:
    """
    Stop the GPU endpoint for the model. Call it as soon as you don't need that model.
    start_endpoint starts it again.
    """
    if model not in running_since:
        return f"The {model} endpoint isn't running"
    endpoints[model].stop()
    endpoints[model].wait("10m", until="stopped")
    running_since.pop(model)
    return f"The {model} endpoint is stopped"


def stop_endpoints() -> None:
    for model in list(running_since):
        stop_endpoint(model)


def running_endpoint(model: str) -> ns.Endpoint:
    if model not in running_since:
        raise ModelRetry(f"The {model} endpoint isn't running. Call start_endpoint('{model}') first.")
    return endpoints[model]


def generate_image(prompt: str) -> str:
    """
    Generate an image with the sana endpoint, save it and return the path.
    """
    endpoint = running_endpoint("sana")
    generator = ImageGenerator(endpoint.url, SANA_MODEL, token=endpoint.token, size="832x480")
    path = generator.generate_image_tool(prompt)
    images.append((path, prompt))
    return path


media_instructions = """
You make the keyframe for an animated Christmas card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()


async def q1() -> None:
    media_agent = Agent(
        name="media_agent",
        model=lesson_model(),
        tools=[start_endpoint, stop_endpoint, generate_image],
        instructions=media_instructions,
    )
    calls = []

    callback = NamedCallback(media_agent)
    original = callback.__call__

    async def counting(ctx, events):
        async def tee():
            async for event in events:
                if type(event).__name__ == "FunctionToolCallEvent":
                    calls.append(event.part.tool_name)
                yield event
        await original(ctx, tee())

    started = time.monotonic()
    try:
        result = await media_agent.run(IDEA, event_stream_handler=counting)
    finally:
        stop_endpoints()
    print(result.output)
    print(f"\nQ1: {len(calls)} tool calls: {calls} ({time.monotonic() - started:.0f} s)")
    print("Endpoints left (stopped):", agent_endpoints())


# --- Section 2: keyframe options in one Job, asked for 6 prompts (cells 22 to 30) ------------
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"
FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}
MAX_OPTIONS = 4
jobs = []
options = []
job_seconds = []  # Q3: what generate_keyframe_options measured, per call


def preempted(job) -> bool:
    details = job.record["status"].get("state_details") or {}
    return job.status == "ERROR" and details.get("code") == "Preempted"


def generate_keyframe_options(prompts: list[str]) -> list[str]:
    """
    Generate one image per prompt with sana, all in one GPU Job, and return their paths.
    Send 2 to 4 different prompts for the same idea.
    The Job starts a GPU, loads the model once, makes the images and stops by itself.
    It takes several minutes.
    """
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")
    bucket = os.environ["BUCKET"]
    name = f"images-{datetime.now():%Y%m%d-%H%M%S}"
    local = OUT / "jobs" / name
    local.mkdir(parents=True, exist_ok=True)
    request = local / "request.json"
    width, height = KEYFRAME_SIZE
    request.write_text(json.dumps({"kind": "images", "prompts": prompts, "width": width,
                                   "height": height, "out": f"/data/jobs/{name}"}))
    started = time.monotonic()
    for attempt in (1, 2):
        job = ns.Job(
            name=f"{name}-{attempt}",
            image=WORKER_IMAGE,
            command=["python", "/job/job_gen.py", "/job/request.json"],
            gpu="h100",
            pricing="spot",
            timeout="1h",
            disk="500Gi",
            volumes=[f"s3://{bucket}:/data"],
            inject_files=[f"{CODE / 'job_gen.py'}:/job/job_gen.py", f"{request.resolve()}:/job/request.json"],
        ).create()
        jobs.append(job)
        job.wait()
        if not preempted(job):
            break
        print(f"Job {job.id} was preempted: creating it once more")
    seconds = time.monotonic() - started
    job_seconds.append(seconds)
    if job.status != "COMPLETED":
        raise RuntimeError(f"Job {job.id} ended {job.status}: see nebius ai job logs {job.id}")
    files = [f"image-{i}.png" for i in range(len(prompts))]
    for f in [*files, "metrics.json"]:
        s3("cp", f"s3://{bucket}/jobs/{name}/{f}", str(local / f))
    paths = [str(local / f) for f in files]
    options.extend(zip(paths, prompts, strict=True))
    return paths


job_instructions = """
You make keyframe options for an animated Christmas card, based on the idea the user gives you.

Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()


def cancel_job(job) -> bool:
    job.get(quiet=True)
    if job.status in FINAL:
        return False
    job.cancel()
    return True


async def q2() -> None:
    assert os.environ.get("BUCKET"), "Set BUCKET in homework-2/.env to your bucket's name"
    job_agent = Agent(
        name="job_agent",
        model=lesson_model(),
        tools=[generate_keyframe_options],
        output_type=list[str],
        instructions=job_instructions,
    )
    start = time.monotonic()
    try:
        result = await job_agent.run(IDEA, event_stream_handler=NamedCallback(job_agent))
    finally:
        for job in jobs:
            cancel_job(job)
    print(f"{time.monotonic() - start:.0f} s")
    print(result.output)
    print(f"\nQ2: {len(options)} images from {len(job_seconds)} Job call(s)")
    for seconds in job_seconds:
        job_cost = seconds / 3600 * 2.07
        print(f"Q3: the Job ran {seconds:.0f} s, ${job_cost:.3f}; per image ${job_cost / max(len(options), 1):.4f}")


async def main() -> None:
    which = sys.argv[1:] or ["q1"]
    try:
        for q in which:
            await {"q1": q1, "q2": q2}[q]()
    finally:
        print("\nClean up:")
        delete_agent_endpoints()
        delete_unfinished_jobs([job.id for job in jobs])


if __name__ == "__main__":
    asyncio.run(main())
