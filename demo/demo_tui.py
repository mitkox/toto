#!/usr/bin/env python3
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache-2.0 License.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/)
# Copyright 2025 Datadog, Inc.

"""TOTO2 Industrial Forecaster — TUI Demo

A Textual-based terminal dashboard showcasing Toto 2.0 probabilistic
forecasting on industrial sensor data.

Usage:
    python demo/demo_tui.py
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import cast

os.environ.setdefault("TORCH_NATIVE_SKIP_VERSION_CHECK", "1")

import numpy as np
import torch
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import Screen
from textual.widgets import Footer, Static

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _source_dir in (_REPO_ROOT / "dd_unit_scaling", _REPO_ROOT / "toto2"):
    if _source_dir.exists():
        sys.path.insert(0, str(_source_dir))

from toto2 import Toto2Model

# ── Bright, terminal-safe colour palette ────────────────────────────────
C_BRIGHT = "#ffb454"
C_RED = "#f07178"
C_GREEN = "#7fd4b2"
C_CYAN = "#6bb8d5"
C_YELLOW = "#ffd166"
C_BLUE = "#82aaff"
C_FG = "#e6e6e6"
C_DIM = "#888888"

SENSORS: list[dict] = [
    {
        "name": "Vibration",
        "unit": "mm/s",
        "color": C_BRIGHT,
        "warn": 3.2,
        "alarm": 4.2,
        "fmt": ">5.2f",
        "failure": "bearing wear",
    },
    {
        "name": "Bearing Temp",
        "unit": "°C",
        "color": C_RED,
        "warn": 78,
        "alarm": 86,
        "fmt": ">5.1f",
        "failure": "lubrication / cooling",
    },
    {
        "name": "Disch Pressure",
        "unit": "bar",
        "color": C_CYAN,
        "warn": 214,
        "alarm": 230,
        "fmt": ">5.1f",
        "failure": "restriction / valve position",
    },
    {
        "name": "Motor Current",
        "unit": "A",
        "color": C_YELLOW,
        "warn": 118,
        "alarm": 132,
        "fmt": ">5.1f",
        "failure": "overload",
    },
    {
        "name": "Flow Rate",
        "unit": "m3/h",
        "color": C_BLUE,
        "warn": 590,
        "alarm": 640,
        "fmt": ">5.0f",
        "failure": "runaway demand",
    },
    {
        "name": "RPM",
        "unit": "rpm",
        "color": C_GREEN,
        "warn": 3580,
        "alarm": 3660,
        "fmt": ">5.0f",
        "failure": "speed control",
    },
]

MODEL_NAME = os.getenv("TOTO2_DEMO_MODEL", "Datadog/Toto-2.0-2.5B")
CONTEXT_LEN = int(os.getenv("TOTO2_DEMO_CONTEXT", "512"))
HORIZON = int(os.getenv("TOTO2_DEMO_HORIZON", "96"))
N_SERIES = len(SENSORS)
BLOCK_DECODE = int(os.getenv("TOTO2_DEMO_BLOCK_DECODE", "0"))
WARMUP_ON_LOAD = os.getenv("TOTO2_DEMO_WARMUP", "1") != "0"
SEED = 42
STEP_MINUTES = 5

SCENARIOS: list[dict[str, str]] = [
    {
        "id": "bearing_wear",
        "name": "Bearing wear",
        "description": "slow vibration, heat, and current escalation",
    },
    {
        "id": "filter_plugging",
        "name": "Filter plugging",
        "description": "rising pressure with current and temperature penalty",
    },
    {
        "id": "cavitation",
        "name": "Cavitation onset",
        "description": "pressure oscillation, vibration spikes, and unstable flow",
    },
    {
        "id": "load_surge",
        "name": "Load surge",
        "description": "production-rate change that stresses the whole skid",
    },
]


def _detect_nvidia_gpu() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    name = result.stdout.strip().splitlines()
    return name[0].strip() if name else None


def get_runtime_info() -> dict[str, str | bool]:
    forced = os.getenv("TOTO2_DEMO_DEVICE")
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else _detect_nvidia_gpu()
    torch_build = torch.__version__

    if forced:
        device = forced
        note = "forced by TOTO2_DEMO_DEVICE"
    elif cuda_available:
        device = "cuda:0"
        note = "CUDA active"
    else:
        device = "cpu"
        if gpu_name and "+cpu" in torch_build:
            note = "NVIDIA GPU detected, but this Python has CPU-only PyTorch"
        elif gpu_name:
            note = "NVIDIA GPU detected, but torch.cuda is unavailable"
        else:
            note = "no CUDA device visible to PyTorch"

    dtype = os.getenv("TOTO2_DEMO_DTYPE")
    if dtype is None:
        dtype = "bfloat16" if str(device).startswith("cuda") else "float32"

    return {
        "device": device,
        "dtype": dtype,
        "torch": torch_build,
        "cuda_runtime": str(torch.version.cuda or "none"),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name or "not detected",
        "note": note,
    }


def _torch_dtype(dtype_name: str) -> torch.dtype:
    normalized = dtype_name.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    return torch.float32


def warmup_model(model: Toto2Model, device: str, dtype: torch.dtype) -> None:
    if not device.startswith("cuda"):
        return

    warmup_horizon = max(1, min(HORIZON, getattr(model.config, "patch_size", 16)))
    target = torch.zeros(1, N_SERIES, CONTEXT_LEN, dtype=torch.float32, device=device)
    mask = torch.ones_like(target, dtype=torch.bool)
    series_ids = torch.zeros(1, N_SERIES, dtype=torch.long, device=device)
    autocast_context = (
        torch.autocast(device_type="cuda", dtype=dtype)
        if dtype != torch.float32
        else nullcontext()
    )
    with torch.inference_mode(), autocast_context:
        model.forecast(
            {"target": target, "target_mask": mask, "series_ids": series_ids},
            horizon=warmup_horizon,
            decode_block_size=0,
            has_missing_values=False,
        )
    torch.cuda.synchronize()


def _loading_message(runtime: dict[str, str | bool]) -> str:
    msg = f"[{C_DIM}]Loading {MODEL_NAME} on {runtime['device']}…[/]"
    if runtime["device"] == "cpu" and runtime["gpu_name"] != "not detected":
        msg += (
            f"\n[{C_YELLOW}]NVIDIA GPU visible to driver: {runtime['gpu_name']}[/]"
            f"\n[{C_YELLOW}]PyTorch build: {runtime['torch']} "
            f"(CUDA runtime: {runtime['cuda_runtime']})[/]"
        )
    return msg


def validate_runtime(runtime: dict[str, str | bool]) -> None:
    device = str(runtime["device"])
    if device.startswith("cuda") and not bool(runtime["cuda_available"]):
        raise RuntimeError(
            "CUDA device requested, but this Python imported a non-CUDA PyTorch build. "
            f"python={sys.executable}; torch={runtime['torch']}; "
            f"torch_cuda={runtime['cuda_runtime']}; torch_file={torch.__file__}"
        )

# ── Industrial time-series generator ────────────────────────────────────
def _scenario_seed(scenario_id: str) -> int:
    for idx, scenario in enumerate(SCENARIOS):
        if scenario["id"] == scenario_id:
            return SEED + idx * 997
    return SEED


def generate_industrial_series(length: int = 4096, scenario_id: str = "bearing_wear") -> np.ndarray:
    """Generate correlated sensor telemetry for a centrifugal pump train.

    The signals are synthetic, but the coupling is intentionally industrial:
    production load drives flow, RPM, current, pressure, heat, and vibration;
    fault scenarios then add slow degradation or unstable transients.
    """
    local_rng = np.random.default_rng(_scenario_seed(scenario_id))
    t = np.arange(length, dtype=np.float32)
    day = 24 * 60 / STEP_MINUTES
    shift = 8 * 60 / STEP_MINUTES

    production = (
        0.72
        + 0.08 * np.sin(2 * np.pi * t / day)
        + 0.04 * np.sin(2 * np.pi * t / shift + 0.7)
        + 0.015 * local_rng.normal(0, 1, length)
    )
    production += np.where((t % day) > day * 0.68, 0.05, -0.015)
    production = np.clip(production, 0.55, 0.95)

    ramp = np.clip((t - length * 0.58) / (length * 0.24), 0, 1)
    late_ramp = np.clip((t - length * 0.72) / (length * 0.18), 0, 1)
    roughness = 0.5 + 0.5 * np.sin(2 * np.pi * t / 43)

    rpm = 3440 + 180 * (production - 0.72) + 16 * np.sin(2 * np.pi * t / 87) + local_rng.normal(0, 4, length)
    flow = 515 + 145 * production + 10 * np.sin(2 * np.pi * t / 31) + local_rng.normal(0, 4.5, length)
    pressure = 168 + 54 * production + 7 * np.sin(2 * np.pi * t / 93 + 0.2) + local_rng.normal(0, 1.2, length)
    current = 86 + 34 * production + 0.05 * (pressure - 190) + local_rng.normal(0, 1.0, length)
    temp = (
        59
        + 19 * production
        + 0.08 * current
        + 2.4 * np.sin(2 * np.pi * t / day - 0.9)
        + local_rng.normal(0, 0.45, length)
    )
    vibration = 1.35 + 1.05 * production + 0.11 * np.sin(2 * np.pi * t / 37) + local_rng.normal(0, 0.055, length)

    if scenario_id == "bearing_wear":
        vibration += 1.65 * ramp**1.7 + 0.28 * roughness * late_ramp
        temp += 9.5 * ramp**1.35
        current += 6.5 * ramp
        for pos in local_rng.integers(int(length * 0.68), length - 20, 5):
            vibration[pos : pos + 18] += local_rng.uniform(0.45, 0.95) * np.exp(-np.arange(18) / 5)
    elif scenario_id == "filter_plugging":
        pressure += 34 * ramp**1.45
        current += 11.5 * ramp
        temp += 7 * ramp
        flow += 17 * late_ramp
    elif scenario_id == "cavitation":
        cav = np.clip((t - length * 0.64) / (length * 0.16), 0, 1)
        pressure += 17 * cav * np.sin(2 * np.pi * t / 13)
        vibration += 0.9 * cav * np.abs(np.sin(2 * np.pi * t / 17))
        flow += 34 * cav * np.sin(2 * np.pi * t / 29 + 1.1)
        current += 5 * cav * roughness
    elif scenario_id == "load_surge":
        surge = 1 / (1 + np.exp(-(t - length * 0.68) / 28))
        rpm += 84 * surge
        flow += 82 * surge
        pressure += 21 * surge
        current += 18 * surge
        temp += 5.5 * surge
        vibration += 0.45 * surge

    return np.stack([vibration, temp, pressure, current, flow, rpm], axis=0).astype(np.float32)


def _first_crossing(values: np.ndarray, threshold: float) -> int | None:
    crossed = np.flatnonzero(values >= threshold)
    return int(crossed[0]) if crossed.size else None


def _format_lead_time(step: int | None) -> str:
    if step is None:
        return "no breach"
    minutes = (step + 1) * STEP_MINUTES
    hours, mins = divmod(minutes, 60)
    if hours:
        return f"{hours}h {mins:02d}m"
    return f"{mins}m"


def _breach_probability(quantiles: np.ndarray, threshold: float) -> float:
    """Approximate breach probability from fixed Toto quantiles.

    Toto2 returns P10...P90. This is not a calibrated survival model, but
    it gives the operator a practical, monotonic risk signal from the
    probabilistic forecast distribution.
    """
    q10, q50, q90 = quantiles[0], quantiles[4], quantiles[-1]
    p = np.zeros_like(q50, dtype=np.float32)
    p = np.where(q90 >= threshold, 0.10, p)
    p = np.where(q50 >= threshold, 0.50, p)
    p = np.where(q10 >= threshold, 0.90, p)
    return float(np.max(p))


def _forecast_risk(meta: dict, ctx: np.ndarray, quantiles: np.ndarray) -> dict:
    warn = float(meta["warn"])
    alarm = float(meta["alarm"])
    q10, q50, q90 = quantiles[0], quantiles[4], quantiles[-1]
    current = float(ctx[-1])
    p_warn = _breach_probability(quantiles, warn)
    p_alarm = _breach_probability(quantiles, alarm)
    lead_warn = _first_crossing(q90, warn)
    lead_alarm = _first_crossing(q90, alarm)
    future_delta = float(q50[-1] - q50[0])
    noise = float(np.std(ctx[-96:]) or 1.0)
    trend_sigma = abs(future_delta) / noise
    current_penalty = 35 if current >= alarm else 18 if current >= warn else 0
    risk = min(100.0, 100 * p_alarm + 48 * p_warn + 8 * trend_sigma + current_penalty)
    interval_width = float(np.mean(q90 - q10))
    return {
        "name": meta["name"],
        "unit": meta["unit"],
        "failure": meta["failure"],
        "current": current,
        "warn": warn,
        "alarm": alarm,
        "p_warn": p_warn,
        "p_alarm": p_alarm,
        "lead_warn": lead_warn,
        "lead_alarm": lead_alarm,
        "future_delta": future_delta,
        "risk": risk,
        "interval_width": interval_width,
    }


def build_decision_report(ctx: np.ndarray, forecast_cache: dict[int, np.ndarray], scenario: dict) -> dict:
    if len(forecast_cache) != N_SERIES:
        return {
            "scenario": scenario,
            "health": 100,
            "level": "waiting",
            "drivers": [],
            "recommendation": "Waiting for the first Toto2 forecast.",
            "impact": "No production decision yet.",
        }

    drivers = [
        _forecast_risk(meta, ctx[i], forecast_cache[i])
        for i, meta in enumerate(SENSORS)
    ]
    drivers.sort(key=lambda d: d["risk"], reverse=True)
    top = drivers[0]
    health = max(0, int(round(100 - top["risk"] * 0.72 - sum(d["p_alarm"] for d in drivers[:3]) * 8)))

    if top["risk"] >= 82:
        level = "critical"
        recommendation = f"Plan a controlled stop; inspect {top['failure']} before the forecast window closes."
        impact = "High chance of unplanned downtime without intervention."
        priority = "P1"
        operating_action = "Derate to 80% load and prepare shutdown window."
    elif top["risk"] >= 55:
        level = "action"
        recommendation = f"Open a maintenance work order for {top['failure']} and reduce load if possible."
        impact = "Maintenance can be scheduled inside the current shift instead of reacting to a trip."
        priority = "P2"
        operating_action = "Derate to 90% load and dispatch maintenance."
    elif top["risk"] >= 32:
        level = "watch"
        recommendation = f"Keep the asset online; verify {top['name']} against the next forecast refresh."
        impact = "Early warning state; no production interruption recommended."
        priority = "P3"
        operating_action = "Keep online; increase inspection frequency."
    else:
        level = "nominal"
        recommendation = "Continue normal operation."
        impact = "No forecast-driven intervention."
        priority = "P4"
        operating_action = "No operating change."

    lead = top["lead_alarm"] if top["lead_alarm"] is not None else top["lead_warn"]
    unplanned_risk = min(0.95, top["risk"] / 100 * 0.82)
    avoided_hours = unplanned_risk * 5.5
    avoided_cost = int(round(avoided_hours * 42000, -3))

    return {
        "scenario": scenario,
        "health": health,
        "level": level,
        "drivers": drivers,
        "recommendation": recommendation,
        "impact": impact,
        "priority": priority,
        "operating_action": operating_action,
        "lead": lead,
        "avoided_hours": avoided_hours,
        "avoided_cost": avoided_cost,
    }


# ── ASCII chart renderer ────────────────────────────────────────────────
def _render_chart(ctx: np.ndarray, quantiles: np.ndarray, meta: dict, width: int) -> list[Text]:
    """Build a list of Text rows representing the forecast chart."""
    if len(ctx) == 0 or quantiles.size == 0:
        return [Text("  Waiting for forecast…", style=C_DIM)]

    series_name = meta["name"]
    color = meta["color"]
    warn = float(meta["warn"])
    alarm = float(meta["alarm"])
    q10, q50, q90 = quantiles[0], quantiles[4], quantiles[-1]
    n_ctx = len(ctx)
    n_fc = len(q50)
    h = 16
    plot_w = max(width - 8, 24)
    ctx_slots = max(plot_w * n_ctx // (n_ctx + n_fc), 8)
    fc_slots = plot_w - ctx_slots

    combined = np.concatenate([ctx, q50, q10, q90])
    vmin, vmax = np.percentile(combined[~np.isnan(combined)], [0.5, 99.5])
    vrng = max(vmax - vmin, 1e-6)
    vmin -= vrng * 0.1
    vmax += vrng * 0.1
    vrng = vmax - vmin

    def yrow(v: float) -> int:
        return max(0, min(h - 1, int((vmax - v) / vrng * (h - 1))))

    def bin_vals(vals, n_bins):
        x = np.clip(np.round(np.linspace(0, n_bins - 1, len(vals))).astype(int), 0, n_bins - 1)
        b = np.full(n_bins, np.nan)
        for i, xi in enumerate(x):
            if not np.isnan(vals[i]):
                b[xi] = vals[i]
        return b

    ctx_b = bin_vals(ctx, ctx_slots)
    fc_b = bin_vals(q50, fc_slots)
    lo_b = bin_vals(q10, fc_slots)
    hi_b = bin_vals(q90, fc_slots)

    rows: list[list[str]] = []
    for r in range(h):
        line_chars = []
        for x in range(plot_w):
            is_fc = x >= ctx_slots
            i = x if not is_fc else x - ctx_slots
            cval = ctx_b[i] if not is_fc else fc_b[i]
            is_data = not np.isnan(cval)

            if is_fc and not np.isnan(lo_b[i]) and not np.isnan(hi_b[i]):
                rlo = yrow(max(lo_b[i], hi_b[i]))
                rhi = yrow(min(lo_b[i], hi_b[i]))
                crow = yrow(cval) if is_data else -1
                if rlo <= r <= rhi:
                    if is_data and r == crow:
                        line_chars.append("▓")
                    else:
                        line_chars.append("░")
                elif is_data and r == crow:
                    line_chars.append("▓")
                else:
                    line_chars.append(" ")
            elif is_data:
                line_chars.append("▓" if r == yrow(cval) else " ")
            else:
                line_chars.append(" ")
        rows.append(line_chars)

    out: list[Text] = []

    lead = _first_crossing(q90, warn)
    p_alarm = _breach_probability(quantiles, alarm)
    lead_s = _format_lead_time(lead) if lead is not None else "no q90 warning breach"

    t = Text()
    t.append(f" {series_name}  ", style=color + " bold")
    t.append(f"Toto2 · {HORIZON}-step probabilistic forecast · alarm p≈{p_alarm:.0%} · {lead_s}", style=C_DIM)
    out.append(t)

    warn_row = yrow(warn) if vmin <= warn <= vmax else None
    alarm_row = yrow(alarm) if vmin <= alarm <= vmax else None
    for r in range(h):
        v = vmax - r * vrng / (h - 1)
        line = Text(f"{v:>7.1f} ", style=C_DIM)
        for x, ch in enumerate(rows[r]):
            is_fc = x >= ctx_slots
            if ch == "▓":
                line.append(ch, style=color + " bold")
            elif ch == "░":
                line.append(ch, style=color)
            elif r == alarm_row:
                line.append("=", style=C_RED)
            elif r == warn_row:
                line.append("-", style=C_YELLOW)
            else:
                line.append(" ")
        if r == alarm_row:
            line.append(" alarm", style=C_RED)
        elif r == warn_row:
            line.append(" warn", style=C_YELLOW)
        out.append(line)

    # X axis
    sep = Text(" " * 8, style=C_DIM)
    for x in range(plot_w):
        if x == ctx_slots - 1 and x < plot_w - 1:
            sep.append("┴", style=C_DIM)
        elif x == 0:
            sep.append("├", style=C_DIM)
        elif x == plot_w - 1:
            sep.append("┤", style=C_DIM)
        else:
            sep.append("─", style=C_DIM)
    out.append(sep)

    # Labels
    lbl = Text(" " * 8, style=C_DIM)
    lbl.append("-ctx", style=C_DIM)
    lbl.append(" " * (ctx_slots - 4), style=C_DIM)
    lbl.append("now→", style=color)
    lbl.append(" " * (fc_slots - 4), style=C_DIM)
    lbl.append("fcst", style=color)
    out.append(lbl)

    return out


# ── Sensor gauge widget ─────────────────────────────────────────────────
class SensorGauge(Static):
    def __init__(self, meta: dict):
        super().__init__()
        self._meta = meta
        self._value = 0.0
        self._spark = np.zeros(20)

    def update_val(self, value: float, spark: np.ndarray):
        self._value = value
        self._spark = spark
        self.refresh()

    def render(self) -> Text:
        m = self._meta
        c = m["color"]
        is_alarm = self._value >= m["alarm"]
        is_warn = self._value >= m["warn"]

        bar_len = 14
        frac = min(self._value / (m["alarm"] * 1.4), 1.0)
        filled = max(0, min(bar_len, int(frac * bar_len)))
        bar = "█" * filled + "░" * (bar_len - filled)

        cur_c = C_RED if is_alarm else C_YELLOW if is_warn else c
        state = "ALM" if is_alarm else "WRN" if is_warn else "OK "
        val_s = f"[bold {cur_c}]{self._value:{m['fmt']}}[/]"
        txt = f"[bold {c}]{m['name']:<14}[/] {val_s} [dim]{m['unit']}[/] [{cur_c}]{bar}[/] [{cur_c}]{state}[/]"
        return Text.from_markup(txt)


# ── Sparkline widget ────────────────────────────────────────────────────
class Sparkline(Static):
    def __init__(self, color: str):
        super().__init__()
        self._data = np.zeros(64)
        self._color = color

    def render(self) -> Text:
        d = self._data
        w = max((self.size.width - 2) if self.size else 16, 4)
        if len(d) < 2:
            return Text("─" * w, style=C_DIM)
        bins = np.clip(np.linspace(0, len(d) - 1, w).astype(int), 0, len(d) - 1)
        vals = d[bins]
        vmin, vmax = float(vals.min()), float(vals.max())
        span = vmax - vmin if vmax > vmin else 1
        bar_chars = "▁▂▃▄▅▆▇█"
        chars = "".join(bar_chars[min(7, max(0, int(7 * (v - vmin) / span)))] for v in vals)
        return Text(chars, style=self._color)


# ── Forecast chart widget ───────────────────────────────────────────────
class ForecastChartWidget(Static):
    def __init__(self):
        super().__init__()
        self._data: tuple | None = None

    def update_chart(self, ctx: np.ndarray, quantiles: np.ndarray, meta: dict):
        self._data = (ctx, quantiles, meta)
        self.refresh()

    def render(self) -> Text:
        w = self.size.width if self.size else 80
        if self._data is None:
            return Text("\n  ⏳ Awaiting first forecast…", style=C_DIM)

        ctx, q, meta = self._data
        try:
            lines = _render_chart(ctx, q, meta, w)
            result = Text()
            for line in lines:
                result.append(line)
                result.append("\n")
            return result
        except Exception:
            return Text("\n  ⚠ Chart error", style=C_RED)


# ── Model info panel ────────────────────────────────────────────────────
class ModelInfoPanel(Static):
    def __init__(self):
        super().__init__()
        self._params = ""
        self._status = "loading…"
        self._latency = "—"
        self._runtime: dict[str, str | bool] = {
            "device": "—",
            "dtype": "—",
            "torch": "—",
            "cuda_runtime": "—",
            "cuda_available": False,
            "gpu_name": "—",
            "note": "—",
        }
        self._anomalies: list[tuple[str, str]] = []

    def update_params(self, p: str): self._params = p
    def update_runtime(self, runtime: dict[str, str | bool]):
        self._runtime = runtime
        self.refresh()
    def update_status(self, s: str):
        self._status = s
        self.refresh()
    def update_latency(self, ms: float):
        self._latency = f"{ms:.1f}ms"
        self.refresh()
    def update_anomalies(self, a: list[tuple[str, str]]):
        self._anomalies = a
        self.refresh()

    def render(self) -> Text:
        t = Text()
        t.append("\n ⚙ MODEL\n", style=C_BRIGHT + " bold")
        t.append(f"   Checkpt  {MODEL_NAME.split('/')[-1]}\n", style=C_FG)
        t.append(f"   Size    {self._params}\n", style=C_FG)
        t.append(f"   Device  {self._runtime['device']}\n", style=C_FG)
        t.append(f"   DType   {self._runtime['dtype']}\n", style=C_FG)
        t.append(f"   GPU     {self._runtime['gpu_name']}\n", style=C_FG)
        t.append(f"   Torch   {self._runtime['torch']}\n", style=C_DIM)
        if self._runtime["device"] == "cpu" and self._runtime["gpu_name"] != "not detected":
            t.append(f"   Runtime {self._runtime['note']}\n", style=C_YELLOW)
        t.append(f"   Status  ● {self._status}\n", style=C_GREEN)
        t.append(f"   Latency {self._latency}\n", style=C_FG)

        t.append("\n FORECAST\n", style=C_BRIGHT + " bold")
        t.append(f"   Horizon  {HORIZON} steps ({_format_lead_time(HORIZON - 1)})\n", style=C_FG)
        t.append(f"   Context  {CONTEXT_LEN} steps ({_format_lead_time(CONTEXT_LEN - 1)})\n", style=C_FG)
        t.append(f"   Decode   block={BLOCK_DECODE}\n", style=C_FG)
        t.append(f"   Quantiles  P10·P50·P90\n", style=C_FG)

        if self._anomalies:
            t.append("\n ⚠ ANOMALIES\n", style=C_RED + " bold")
            for name, msg in self._anomalies:
                t.append(f"   ! {name}: {msg}\n", style=C_RED)
        else:
            t.append("\n ✓ STATUS  All nominal\n", style=C_GREEN)

        return t


class DecisionPanel(Static):
    def __init__(self):
        super().__init__()
        self._report = build_decision_report(
            np.zeros((N_SERIES, CONTEXT_LEN), dtype=np.float32),
            {},
            SCENARIOS[0],
        )

    def update_report(self, report: dict):
        self._report = report
        self.refresh()

    def render(self) -> Text:
        report = self._report
        level = report["level"]
        level_color = {
            "critical": C_RED,
            "action": C_BRIGHT,
            "watch": C_YELLOW,
            "nominal": C_GREEN,
            "waiting": C_DIM,
        }.get(level, C_DIM)

        t = Text()
        t.append("\n ASSET\n", style=C_BRIGHT + " bold")
        t.append("   Pump train P-204A\n", style=C_FG)
        t.append("   Product transfer skid\n", style=C_DIM)
        t.append(f"   Scenario {report['scenario']['name']}\n", style=C_FG)
        t.append(f"   Mode     {report['scenario']['description']}\n", style=C_DIM)

        t.append("\n DECISION\n", style=C_BRIGHT + " bold")
        t.append(f"   Health   {report['health']:>3}/100\n", style=level_color + " bold")
        t.append(f"   State    {level.upper()}\n", style=level_color + " bold")
        t.append(f"   Action   {report['recommendation']}\n", style=C_FG)
        t.append(f"   Impact   {report['impact']}\n", style=C_DIM)

        if report.get("drivers"):
            t.append("\n WORK ORDER BRIEF\n", style=C_BRIGHT + " bold")
            t.append(f"   Priority {report['priority']}\n", style=level_color + " bold")
            t.append(f"   Lead     {_format_lead_time(report['lead'])}\n", style=C_FG)
            t.append(f"   Operate  {report['operating_action']}\n", style=C_FG)
            t.append(
                f"   Avoided  {report['avoided_hours']:.1f}h downtime / "
                f"${report['avoided_cost']:,}\n",
                style=C_DIM,
            )

        t.append("\n TOP FORECAST RISKS\n", style=C_BRIGHT + " bold")
        drivers = report.get("drivers", [])
        if not drivers:
            t.append("   Waiting for forecast refresh.\n", style=C_DIM)
            return t

        for driver in drivers[:4]:
            if driver["risk"] >= 82:
                risk_color = C_RED
            elif driver["risk"] >= 55:
                risk_color = C_BRIGHT
            elif driver["risk"] >= 32:
                risk_color = C_YELLOW
            else:
                risk_color = C_GREEN
            lead = driver["lead_alarm"] if driver["lead_alarm"] is not None else driver["lead_warn"]
            lead_s = _format_lead_time(lead) if lead is not None else "clear"
            t.append(f"   {driver['name']:<14}", style=C_FG)
            t.append(f"{driver['risk']:>5.0f}% ", style=risk_color + " bold")
            t.append(f"pA {driver['p_alarm']:.0%} ", style=C_DIM)
            t.append(f"lead {lead_s}\n", style=C_DIM)

        top = drivers[0]
        t.append("\n IMPORTANT\n", style=C_BRIGHT + " bold")
        t.append(
            f"   {top['name']} forecast points to {top['failure']} "
            f"with P90 lead time {_format_lead_time(top['lead_warn'])}.\n",
            style=C_FG,
        )
        t.append(f"   Forecast spread avg {top['interval_width']:.2f} {top['unit']}.\n", style=C_DIM)

        return t


# ── Splash / Loading screen ─────────────────────────────────────────────
LOGO = Text.from_markup(f"""
[bold {C_BRIGHT}]
    ________  _   ___________      ________  ___
   /_  __/ _ \\/ | / /_  __/ _ |    /  _/ _ \\/ _ \\  o
    / / / // /  |/ / / / / __ |   / // // / , _/  | |
   /_/  \\___/_/|___/ /_/ /_/ |_| /___/____/_/|_|  /_/
     Time Series Optimized Transformer for Observability
[/]

[{C_DIM}]━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━[/]

[bold {C_BRIGHT}]    ⚙  TOTO2 INDUSTRIAL FORECASTING ENGINE  ⚙[/]

[{C_CYAN}]    Factory IQ · Probabilistic Forecasts · Maintenance Decisions[/]
""")


class SplashScreen(Screen):
    def compose(self) -> ComposeResult:
        yield Container(Static(LOGO), Static("", id="status"), id="splash")

    def on_mount(self) -> None:
        self._load()

    @work(exclusive=True)
    async def _load(self) -> None:
        runtime = get_runtime_info()
        self._flash(_loading_message(runtime))
        device = str(runtime["device"])
        dtype = _torch_dtype(str(runtime["dtype"]))
        try:
            validate_runtime(runtime)
            loop = asyncio.get_running_loop()
            model = await loop.run_in_executor(
                None,
                lambda: Toto2Model.from_pretrained(MODEL_NAME, map_location=device)
                .to(device=device, dtype=dtype)
                .eval(),
            )
            if WARMUP_ON_LOAD:
                self._flash(f"[{C_DIM}]Warming CUDA kernels…[/]")
                await loop.run_in_executor(None, lambda: warmup_model(model, device, dtype))
            n = sum(p.numel() for p in model.parameters())
            self._done(model, n, runtime)
        except Exception as e:
            self._flash(f"[bold {C_RED}]Error: {e}[/]")

    def _flash(self, msg: str):
        try:
            self.query_one("#status", Static).update(Text.from_markup(msg))
        except NoMatches:
            pass

    def _done(self, model: Toto2Model, n_params: int, runtime: dict[str, str | bool]):
        app = cast("Toto2IndustrialApp", self.app)
        app.model = model
        app.device = str(runtime["device"])
        app.push_screen(DashboardScreen(model, n_params, runtime))


# ── Dashboard screen ────────────────────────────────────────────────────
class DashboardScreen(Screen):
    def __init__(self, model: Toto2Model, n_params: int, runtime: dict[str, str | bool]):
        super().__init__()
        self.model = model
        self.n_params = n_params
        self.runtime = runtime
        self.device = str(runtime["device"])
        self.model_dtype = _torch_dtype(str(runtime["dtype"]))
        self._scenario_idx = 0
        self._data = generate_industrial_series(4096, SCENARIOS[self._scenario_idx]["id"])
        self._ctx_start = 0
        self._inf_time = 0.0
        self._busy = False
        self._paused = False
        self._sensor_idx = 0
        self._forecast_cache: dict[int, np.ndarray] = {}
        self._last_ctx: np.ndarray = np.zeros((N_SERIES, CONTEXT_LEN))

    def compose(self) -> ComposeResult:
        yield Container(
            Horizontal(
                Vertical(
                    Static(Text.from_markup("[bold] SENSOR DASHBOARD[/]")),
                    *[SensorGauge(m) for m in SENSORS],
                    Static(""),
                    Static(Text.from_markup("[bold] TRENDS[/]")),
                    *[Sparkline(m["color"]) for m in SENSORS],
                    Static(""),
                    ModelInfoPanel(),
                    id="left",
                ),
                Vertical(ForecastChartWidget(), id="center"),
                Vertical(DecisionPanel(), id="right"),
                id="dash",
            ),
            Footer(),
        )

    def select_sensor(self, idx: int):
        if 0 <= idx < N_SERIES:
            self._sensor_idx = idx
            self._push_chart()

    def _push_chart(self):
        i = self._sensor_idx
        if i in self._forecast_cache:
            cs = self._ctx_start
            ctx = self._data[i, cs:cs + CONTEXT_LEN]
            q = self._forecast_cache[i]
            self.query_one(ForecastChartWidget).update_chart(ctx, q, SENSORS[i])

    def on_mount(self) -> None:
        p = f"{self.n_params/1e9:.2f}B"
        self.query_one(ModelInfoPanel).update_params(p)
        self.query_one(ModelInfoPanel).update_runtime(self.runtime)
        self.query_one(ModelInfoPanel).update_status("running")
        self._ctx_start = len(self._data[0]) - CONTEXT_LEN - HORIZON - 64
        self._infer()
        self.set_interval(4.0, self._infer)
        self.set_interval(0.2, self._tick)

    def _tick(self):
        if self._paused:
            return
        self._ctx_start += 1
        cs = self._ctx_start
        ce = cs + CONTEXT_LEN
        if ce > self._data.shape[1]:
            self._ctx_start = 0
            cs = 0
            ce = CONTEXT_LEN

        for i, sg in enumerate(self.query(SensorGauge)):
            s = self._data[i, cs:ce]
            sg.update_val(float(s[-1]), s[-30:])

        for i, sp in enumerate(self.query(Sparkline)):
            scs = max(0, cs - 64)
            sp._data = self._data[i, scs:ce]
            sp.refresh()

    def toggle_pause(self):
        self._paused = not self._paused
        self.query_one(ModelInfoPanel).update_status("paused" if self._paused else "running")

    def cycle_scenario(self):
        self._scenario_idx = (self._scenario_idx + 1) % len(SCENARIOS)
        scenario = SCENARIOS[self._scenario_idx]
        self._data = generate_industrial_series(4096, scenario["id"])
        self._ctx_start = len(self._data[0]) - CONTEXT_LEN - HORIZON - 64
        self._forecast_cache.clear()
        self.query_one(DecisionPanel).update_report(build_decision_report(self._last_ctx, {}, scenario))
        self._infer()

    def _infer(self):
        if not self._busy and not self._paused:
            self._busy = True
            self._do_infer()

    @work(exclusive=True)
    async def _do_infer(self):
        if not self._busy:
            return
        try:
            cs = self._ctx_start
            ce = cs + CONTEXT_LEN
            if ce > self._data.shape[1]:
                cs = self._data.shape[1] - CONTEXT_LEN - HORIZON
                self._ctx_start = cs
                ce = cs + CONTEXT_LEN

            ctx = self._data[:, cs:ce].copy()
            target = torch.tensor(ctx, dtype=torch.float32, device=self.device).unsqueeze(0)
            mask = torch.ones_like(target, dtype=torch.bool)
            sids = torch.zeros(1, N_SERIES, dtype=torch.long, device=self.device)

            loop = asyncio.get_running_loop()

            def run():
                use_cuda_autocast = self.device.startswith("cuda") and self.model_dtype != torch.float32
                autocast_context = (
                    torch.autocast(device_type="cuda", dtype=self.model_dtype)
                    if use_cuda_autocast
                    else nullcontext()
                )
                with torch.inference_mode(), autocast_context:
                    return self.model.forecast(
                        {"target": target, "target_mask": mask, "series_ids": sids},
                        horizon=HORIZON,
                        decode_block_size=BLOCK_DECODE,
                        has_missing_values=False,
                    )

            t0 = time.perf_counter()
            q = await loop.run_in_executor(None, run)
            self._inf_time = (time.perf_counter() - t0) * 1000

            self._forecast_cache = {i: q[:, 0, i].cpu().numpy() for i in range(N_SERIES)}
            self._last_ctx = ctx.copy()

            anomalies = []
            for i, m in enumerate(SENSORS):
                pmed = self._forecast_cache[i][4]
                last_obs = ctx[i, -1]
                dev = abs(float(pmed.mean()) - float(last_obs))
                thr = float(np.std(ctx[i, -50:]) * 2.5)
                if dev > thr:
                    anomalies.append((m["name"], f"dev {dev:.2f}{m['unit']}"))

            scenario = SCENARIOS[self._scenario_idx]
            report = build_decision_report(ctx, self._forecast_cache, scenario)
            self.query_one(ModelInfoPanel).update_latency(self._inf_time)
            self.query_one(ModelInfoPanel).update_status("running")
            self.query_one(ModelInfoPanel).update_anomalies(anomalies)
            self.query_one(DecisionPanel).update_report(report)
            self._push_chart()
        except Exception:
            traceback.print_exc()
        finally:
            self._busy = False


# ── Main App ────────────────────────────────────────────────────────────
class Toto2IndustrialApp(App):
    BINDINGS = [
        ("1", "select_sensor(0)", "Vibration"),
        ("2", "select_sensor(1)", "Temp"),
        ("3", "select_sensor(2)", "Pressure"),
        ("4", "select_sensor(3)", "Current"),
        ("5", "select_sensor(4)", "Flow"),
        ("6", "select_sensor(5)", "RPM"),
        ("s", "cycle_scenario", "Scenario"),
        ("space", "toggle_pause", "Pause"),
        ("q", "quit", "Quit"),
    ]

    TITLE = "TOTO2 Industrial Forecaster"
    CSS = """
    Screen { background: $surface; }
    $surface: #0a0e14;
    $panel: #13171f;
    $accent: #ffb454;

    #splash { align: center middle; width: 80; height: auto; }

    #dash { layout: horizontal; height: 100%; }
    #left { width: 52; height: 100%; border: solid $accent; padding: 0 1; background: $panel; overflow-y: auto; }
    #center { width: 1fr; height: 100%; border: solid $accent; padding: 1; background: $panel; }
    #right { width: 44; height: 100%; border: solid $accent; padding: 0 1; background: $panel; overflow-y: auto; }
    SensorGauge { height: 1; }
    Sparkline { height: 1; margin: 0 0 0 1; }
    ForecastChartWidget { height: 100%; width: 100%; }
    Footer { background: $surface; color: #b3b1ad; }
    """

    model: Toto2Model | None = None
    device: str = "cpu"

    def action_select_sensor(self, idx: int):
        if isinstance(self.screen, DashboardScreen):
            self.screen.select_sensor(idx)

    def action_cycle_scenario(self):
        if isinstance(self.screen, DashboardScreen):
            self.screen.cycle_scenario()

    def action_toggle_pause(self):
        if isinstance(self.screen, DashboardScreen):
            self.screen.toggle_pause()

    def on_mount(self) -> None:
        self.push_screen(SplashScreen())


def main():
    Toto2IndustrialApp().run()


if __name__ == "__main__":
    main()
