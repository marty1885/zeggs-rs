# zeggs-rs

Standalone Rust inference + ONNX exporter for [ZEGGS](https://github.com/ubisoft/ubisoft-laforge-ZeroEGGS).

This repo is **not a fork**. It contains only the additions needed to run a
trained ZEGGS checkpoint outside of PyTorch:

- `export_onnx/` — Python script that loads a trained ZEGGS checkpoint and
  emits four ONNX graphs (speech encoder, style encoder, cell-state encoder,
  and a single-step autoregressive decoder), plus a `meta.json` and the input
  normalization stats.
- `rust_infer/` — End-to-end Rust runner on top of [`ort`](https://github.com/pykeio/ort).
  WAV → mel features → speech encoding → style embedding → autoregressive
  decode → BVH out. See `rust_infer/README.md` for details.

## Layout

You need the upstream ZEGGS repo checked out separately to access the trained
checkpoints and the Python model definitions:

```
some-parent/
├── ubisoft-laforge-ZeroEGGS/   # upstream, with data/outputs/v1/saved_models/*.pt
└── zeggs-rs/                   # this repo
```

The exporter auto-discovers the sibling layout above. To use any other
location, set `ZEGGS_REPO`:

```
export ZEGGS_REPO=/path/to/ubisoft-laforge-ZeroEGGS
python export_onnx/export.py --version v1
```

ONNX outputs us stored in in `export_onnx/out/`.

## Quickstart

```
# 1. Export
python export_onnx/export.py --version v1

# 2. Inference
cd rust_infer
cargo build --release
export ORT_DYLIB_PATH=/usr/lib/libonnxruntime.so
./target/release/zeggs_infer \
    ../export_onnx/out \
    /path/to/audio.wav \
    /path/to/style.bvh \
    /path/to/first_pose.bvh \
    /tmp/out.bvh
```

