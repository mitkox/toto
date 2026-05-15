#!/usr/bin/env python3
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache-2.0 License.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/)
# Copyright 2025 Datadog, Inc.

"""TOTO2 Industrial Forecaster — Terminal UI Demo

A Textual-based dashboard showcasing Toto 2.0 probabilistic forecasting
on industrial sensor data.

Usage:
    python demo/run.py
    python demo/run.py --model Datadog/Toto-2.0-22m
    python demo/run.py --device cuda:0
    python demo/run.py --horizon 48 --block-decode 0

Keys:
    1-6   Select sensor to view
    s     Cycle industrial scenario
    space Pause/resume live telemetry
    q     Quit
"""

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Toto2 industrial terminal demo.")
    parser.add_argument(
        "--model",
        default=os.getenv("TOTO2_DEMO_MODEL", "Datadog/Toto-2.0-2.5B"),
        help="Hugging Face checkpoint to load, e.g. Datadog/Toto-2.0-22m.",
    )
    parser.add_argument(
        "--device",
        default=os.getenv("TOTO2_DEMO_DEVICE"),
        help="Optional torch device override, e.g. cuda:0 or cpu.",
    )
    parser.add_argument(
        "--dtype",
        default=os.getenv("TOTO2_DEMO_DTYPE"),
        choices=["float32", "bfloat16", "float16"],
        help="Model dtype. Defaults to bfloat16 on CUDA and float32 on CPU.",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=int(os.getenv("TOTO2_DEMO_CONTEXT", "512")),
        help="Context length in timesteps.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=int(os.getenv("TOTO2_DEMO_HORIZON", "96")),
        help="Forecast horizon in timesteps.",
    )
    parser.add_argument(
        "--block-decode",
        type=int,
        default=int(os.getenv("TOTO2_DEMO_BLOCK_DECODE", "0")),
        help="Decode block size. Use 0 for single-pass decoding, fastest for short horizons.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip startup CUDA warmup.",
    )
    args = parser.parse_args()
    os.environ["TOTO2_DEMO_MODEL"] = args.model
    if args.device:
        os.environ["TOTO2_DEMO_DEVICE"] = args.device
    if args.dtype:
        os.environ["TOTO2_DEMO_DTYPE"] = args.dtype
    os.environ["TOTO2_DEMO_CONTEXT"] = str(args.context)
    os.environ["TOTO2_DEMO_HORIZON"] = str(args.horizon)
    os.environ["TOTO2_DEMO_BLOCK_DECODE"] = str(args.block_decode)
    if args.no_warmup:
        os.environ["TOTO2_DEMO_WARMUP"] = "0"

    from demo.demo_tui import main as run_app

    run_app()


if __name__ == "__main__":
    main()
