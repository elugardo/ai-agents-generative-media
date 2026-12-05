"""Homework 1: generate 10 images in one run on a Sana Endpoint, then cost them (lesson 05).

Run from the repo root (C:\\Projects\\ai-gen-media), right after you click Create on the Endpoint:

    uv run --project course python homework-1/run_hw1.py --price-per-hour 0.81 --head-start-s 180

The first time, it asks for the Endpoint URL and token and saves them to homework-1/.env
(git-ignored). The token is typed hidden and never printed.

What it measures, using the course's own helpers (course/01-.../code/common.py):
  fixed time   = seconds until the model first answers (startup + model load), paid once per run
  per asset    = seconds per image, measured from this laptop, network included
  F            = price per second x fixed time
  c            = price per second x median seconds per image
  cost per asset at N = F / N + c
"""
from __future__ import annotations

import argparse
import csv
import ssl
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import certifi

HERE = Path(__file__).resolve().parent
COURSE_CODE = HERE.parent / "course" / "01-consistent-media-generation-on-serverless-gpus" / "code"
sys.path.insert(0, str(COURSE_CODE))

from common import (  # noqa: E402  (course helpers, imported after the path is set)
    asset_record,
    calculate_cost,
    metrics,
    request,
    setup_endpoint,
    write_json,
)
from image import ImageGenerator, image_comparison  # noqa: E402
from models import SANA  # noqa: E402


# Python's default certificate store on this Windows machine holds an expired certificate, which
# makes every HTTPS call fail verification. Use the certifi bundle (shipped with requests) instead.
urllib.request.install_opener(
    urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=certifi.where()))
    )
)


def wait_until_ready(base: str, token: str, deadline_s: float = 900) -> float:
    """Poll /v1/models until the model list comes back; say why whenever it isn't ready yet."""
    t0 = time.perf_counter()
    last = None
    while True:
        try:
            data = request(base, token, "/v1/models", timeout=30)
            if isinstance(data, dict) and data.get("data"):
                return time.perf_counter() - t0
            status = "empty model list"
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise SystemExit(
                    f"The Endpoint rejected the token (HTTP {exc.code}). Delete the TOKEN line in "
                    f"{HERE / '.env'} and run again with the Endpoint's bearer token."
                ) from exc
            # 404 unknown_tunnel: URL not routed until the container starts. 502: model still loading.
            if exc.code not in (404, 429, 502, 503, 504):
                raise
            status = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError) as exc:
            status = str(getattr(exc, "reason", exc))
        if time.perf_counter() - t0 > deadline_s:
            raise TimeoutError(f"Not ready after {deadline_s:.0f} s (last: {status}). Check the Endpoint's logs.")
        if status != last:
            print(f"  not ready yet: {status}")
            last = status
        time.sleep(3)


def read_prompts(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("prompt", "").strip()]
    if not rows:
        raise SystemExit(f"No prompts found in {path}")
    return rows


def run(base: str, token: str, args: argparse.Namespace) -> Path:
    prompts = read_prompts(args.prompts)[: args.n]
    folder = HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True)

    # Fixed part: wait until the model answers. RUNNING in the console is not "ready":
    # the server still downloads and loads ~10 GB of weights first.
    print("Waiting for the model to answer /v1/models (up to 15 min)...")
    ready_wait_s = wait_until_ready(base, token)
    print(f"Ready after {ready_wait_s:.1f} s")

    # Per-asset part: one request per prompt, same seed and settings for all ten.
    generator = ImageGenerator(base, token)
    paths, latencies = [], []
    for row in prompts:
        out = folder / f"{row['id']}.png"
        generator.generate_image(row["prompt"], out=out, seed=args.seed, size=args.size)
        paths.append(out)
        latencies.append(round(generator.last_s, 4))

    cost = calculate_cost(
        startup_s=args.head_start_s,
        ready_s=ready_wait_s,
        latency_s=latencies,
        price_per_hour=args.price_per_hour,
        counts=(1, 10, 100, 1000),
        api_price=args.api_price,
    )

    # Record the size that was requested, not the course default (512x512) held in SANA.
    width, height = (int(side) for side in args.size.lower().split("x", 1))
    m = metrics(
        {
            "model": generator.model,
            "seed": args.seed,
            "size": args.size,
            "params": SANA.with_overrides(width=width, height=height).params,
            "prompts": {r["id"]: r["prompt"] for r in prompts},
        },
        mode="endpoint",
    )
    m["startup_s"] = args.head_start_s
    m["ready_wait_s"] = round(ready_wait_s, 2)
    m["latency_s"] = latencies
    m["median_latency_s"] = round(statistics.median(latencies), 4)
    m["env"]["gpu"] = args.gpu
    m["price_per_hour_usd"] = args.price_per_hour
    m["api_price_usd_per_asset"] = args.api_price
    m["cost"] = cost
    m["assets"] = [asset_record(p) for p in paths]
    m["status"] = "completed"
    write_json(folder / "metrics.json", m)
    (folder / "contact-sheet.jpg").write_bytes(image_comparison(paths, height=256))

    per_asset = cost["projected_compute_usd_per_asset"]
    print("\n===== Homework 1 numbers (from this run) =====")
    print(f"Assets generated:          {len(paths)}")
    print(f"First / median / max s:    {latencies[0]:.2f} / {m['median_latency_s']:.2f} / {max(latencies):.2f}")
    print(f"Fixed time (start + load): {args.head_start_s + ready_wait_s:.1f} s")
    print(f"Fixed cost per run F:      ${cost['fixed_run_usd']:.4f}")
    print(f"Cost per asset c:          ${cost['marginal_compute_usd']:.6f}")
    for n in ("1", "10", "100", "1000"):
        print(f"Cost per asset at N={n:<5} ${per_asset[n]:.6f}")
    if args.api_price is not None:
        be = cost["breakeven_assets"]
        print(f"Breakeven vs ${args.api_price}/asset API: " + (f"{be} assets per run" if be else "never (0)"))
    print(f"\nQ6 median generation time: {m['median_latency_s']:.2f} s")
    print(f"Q7 cost per asset, N=1000: ${per_asset['1000']:.6f}")
    print(f"\nSaved to {folder}")
    print(">>> Now STOP or DELETE the Endpoint in the Nebius console. It bills while RUNNING. <<<")
    return folder


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--price-per-hour", type=float, required=True,
                   help="USD per hour your Endpoint pays (preemptible L40S was 0.75 on 2026-11-16; check the console)")
    p.add_argument("--api-price", type=float, default=None,
                   help="USD per image on a per-call API for the same or closest model, for the breakeven")
    p.add_argument("--head-start-s", type=float, default=0.0,
                   help="seconds between clicking Create and starting this script (added to the fixed time)")
    p.add_argument("--gpu", default="L40S", help="GPU in your Endpoint form; the script can't see it")
    p.add_argument("--size", default="1024x1024", help="WIDTHxHEIGHT, each a multiple of 32")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--prompts", type=Path, default=HERE / "prompts.csv")
    args = p.parse_args()

    base, token = setup_endpoint(env_file=HERE / ".env")
    run(base, token, args)


if __name__ == "__main__":
    main()
