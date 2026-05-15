# TOTO2 Industrial Forecaster — TUI Demo

A terminal dashboard that turns **Toto 2.0** probabilistic forecasts into an
industrial maintenance decision. It is designed to run cleanly inside the VS Code
terminal for a live demo to both operations and AI audiences.

## Quick Start

```bash
python demo/run.py
```

The default checkpoint is `Datadog/Toto-2.0-2.5B`. First run downloads the model
weights from Hugging Face. For a faster rehearsal on smaller hardware:

```bash
python demo/run.py --model Datadog/Toto-2.0-22m
```

You can force a device after installing a CUDA-enabled PyTorch build:

```bash
python demo/run.py --device cuda:0
```

Latency-oriented run:

```bash
python demo/run.py --device cuda:0 --dtype bfloat16 --block-decode 0
```

For a snappier live rehearsal:

```bash
python demo/run.py --model Datadog/Toto-2.0-22m --device cuda:0 --horizon 48
```

If VS Code is using the repo virtualenv, run the same command with the venv
interpreter explicitly:

```bash
.venv/bin/python demo/run.py --device cuda:0 --dtype bfloat16
```

## What the Demo Shows

- **Industrial asset context**: a synthetic but coupled centrifugal pump train
  with vibration, bearing temperature, discharge pressure, motor current, flow,
  and RPM.
- **Real failure modes**: bearing wear, filter plugging, cavitation onset, and
  load surge scenarios. Press `s` to cycle between them.
- **Toto2 multivariate forecasting**: one forecast call covers all six sensor
  streams, returning P10...P90 quantiles over an 8-hour horizon.
- **Operator decision layer**: forecasts are translated into health score,
  ranked failure drivers, warning/alarm lead time, breach probability, and a
  concrete maintenance recommendation.
- **Work-order briefing**: the panel estimates priority, lead time, derating
  action, avoided downtime, and avoided production loss.
- **AI-facing transparency**: the UI shows checkpoint, device, context length,
  horizon, decode block size, dtype, latency, prediction intervals, and
  uncertainty spread.

## Controls

| Key | Action |
|-----|--------|
| `1`-`6` | Switch the forecast chart between sensors |
| `s` | Cycle failure scenario |
| `space` | Pause/resume live telemetry |
| `q` | Quit |

## Files

| File | Purpose |
|------|---------|
| `demo_tui.py` | Main Textual + Rich TUI application |
| `run.py` | Entry point and checkpoint selector |
| `__init__.py` | Package marker |

## Narrative for a Live Demo

1. Start on the default **bearing wear** scenario and point out that the sensor
   streams are correlated, not independent toy signals.
2. Show the forecast chart: history on the left, future median and uncertainty
   band on the right, with warning and alarm thresholds drawn directly into the
   terminal plot.
3. Move to the decision panel: Toto2 quantiles become risk, lead time, and a
   maintenance action, which is the part an industrial audience cares about.
4. Press `s` to switch to a different failure mode and show that the same model
   and risk logic adapt without retraining.

## Requirements

- Python >= 3.12
- PyTorch >= 2.4
- `textual`, `rich`, and the `toto2` package
- CUDA-capable GPU recommended for the 2.5B checkpoint

## GPU Troubleshooting

If the dashboard shows `Device cpu` while `nvidia-smi` sees your GPU, the
Python environment likely has a CPU-only PyTorch wheel. Confirm with:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)
PY
```

Install a CUDA-enabled PyTorch build from the official PyTorch selector, then
rerun the demo. The dashboard will show both the GPU detected by the NVIDIA
driver and the CUDA runtime visible to PyTorch.

For NVIDIA GB10 / aarch64 systems, a CUDA 13 nightly wheel may be required:

```bash
python -m pip install --user --break-system-packages --pre --upgrade \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/nightly/cu132
```

The demo defaults to BF16 on CUDA and single-pass decoding for the 96-step
horizon. Use `--block-decode 0` for the lowest short-horizon latency; block
decoding is mainly useful for very long horizons. It also warms CUDA kernels
during startup so the first displayed forecast latency is closer to steady
state; pass `--no-warmup` to skip that.
