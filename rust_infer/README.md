# zeggs_infer — Rust ORT runner for ZEGGS

End-to-end Rust inference for a ZEGGS model exported via `export_onnx/export.py`,
running on top of [ort](https://github.com/pykeio/ort).

## What's in the pipeline

| Stage | Module | Notes |
|-------|--------|-------|
| WAV load + resample to 16 kHz | `audio::load_wav` | hound; integer-ratio decimation if possible, else linear. No BS.1770 loudness normalization (see caveat). |
| Mel spectrogram + energy | `audio::audio_to_features` | rustfft; matches `ZEGGS/audio/spectrograms.py` (n_fft=800, hop=200, n_mels=80, Slaney norm). Output: (1, T, 81) @ 60 Hz. |
| BVH load | `bvh::load` | Plain-text parser; handles the ZEGGS 6-channel root / 3-channel joint format. |
| Animation preprocessing | `anim::preprocess` | Ports `preprocess_animation`: FK, root anchor on projected Spine2, gaze via Head joint, local velocities, `ltxy` basis vectors. |
| ONNX inference | `model::Zeggs` | 4 sessions: speech/style encoders, cell-state encoder (bootstrap), single-step autoregressive decoder. Normalization stats are baked into the graphs. |
| `ltxy` → quaternion → Euler | `quat::orthogonalize_from_xy` + `quat::quat_from_xform` + `quat::quat_to_euler` | Decoder emits a 2-axis rotation rep; re-orthogonalize per joint per frame. |
| BVH write | `bvh::save` | Folds root rot/pos back into joint 0, emits absolute world pose. |

## Usage

```
cd rust_infer
cargo build --release
# ort needs to find an onnxruntime shared library
export ORT_DYLIB_PATH=/usr/lib/libonnxruntime.so
./target/release/zeggs_infer \
    ../export_onnx/out \
    ../data/original/001_Neutral_0.wav \
    ../data/original/006_Sad_0.bvh  \
    ../data/original/001_Neutral_0.bvh \
    /tmp/out.bvh
```

Arguments: `<onnx_dir> <audio.wav> <style.bvh> <first_pose.bvh> <out.bvh>`.

On a modern CPU the decoder itself runs at roughly 8–9× realtime @ 60 Hz (~200 µs
per frame); the encoders are one-shot and negligible for long clips.

## Known caveats / deltas vs. the Python reference

1. **Loudness normalization skipped.** Training used pyloudnorm BS.1770 to
   normalize the audio to −20 dB LUFS. This Rust runner does not replicate that
   — feature-domain scaling will drift with input loudness. Pre-normalize the
   WAV externally (ffmpeg `loudnorm`, sox `--norm`, etc.) for best parity.
2. **Linear vs. cubic interpolation.** Python resamples STFT frames to 60 Hz
   with `scipy.interpolate.griddata`; config default is `linear`, which we
   match. If you switch the Python config to `cubic`, redo the Rust side.
3. **Style window capped at 4096 frames.** The exported `style_encoder.onnx`
   has a baked-in positional-encoding table whose size is fixed at export. The
   runner truncates longer style clips; to use longer windows, re-export with a
   larger `PE_MAX_LEN` constant in `export.py`.
4. **48 kHz → 16 kHz resample is crude.** Integer decimation uses a boxcar
   average (effective 8 kHz cutoff). For production quality use a proper
   polyphase filter upstream.
5. **VAE determinism.** The exported style encoder returns the mean; it does
   *not* sample. `temperature` from the Python CLI is a no-op here.

## Streaming architecture sketch

The encoders are one-shot; the decoder is designed for per-frame execution.
For a live product:

```
audio thread        -> mel frames @ 60 Hz (~16 ms hop)
encoder thread      -> maintains 31-frame sliding window, runs speech_encoder
                       on the window each tick (model has kernel=31 "same" pad,
                       so ~250 ms audio-to-motion latency is the floor)
decoder thread      -> per tick: decode_step(pose, speech_enc[now-lookahead],
                       style, hidden) -> (pose, hidden); emit to rig
```

Style vector is computed once per session (or crossfaded over ~30 frames when
switching styles mid-run). Pose + hidden state are threaded across ticks — the
only mutable inference state in the system.

## Latency notes

Decoder step is tiny (Linear + GRU(hidden=1024) + Linear). The hard latency
floor is the speech encoder's kernel=31 same-padded Conv1d = 15 frames
(~250 ms) of lookahead. Making that causal requires retraining.
