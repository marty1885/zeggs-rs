"""Export ZEGGS v1 to ONNX for deployment via onnxruntime.

Produces four graphs, designed to run continuous streaming inference:
  1. speech_encoder.onnx   : (B, T, 81) mel features  -> (B, T, 64) speech encoding
  2. style_encoder.onnx    : (B, T, 1134) example     -> (B, 64)    style embedding (VAE mean)
  3. cell_state_encoder.onnx : initial pose + style   -> GRU hidden state
  4. decoder_step.onnx     : one autoregressive frame -> next pose + new hidden state

Writes meta.json and raw stats blobs (.npy) alongside.

Run from repo root:
    python export_onnx/export.py --version v1
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_default_zeggs = Path(__file__).resolve().parent.parent.parent / "ubisoft-laforge-ZeroEGGS"
ZEGGS_REPO = Path(os.environ.get("ZEGGS_REPO", _default_zeggs)).resolve()
if not (ZEGGS_REPO / "ZEGGS" / "modules.py").exists():
    raise SystemExit(
        f"Cannot find upstream ZEGGS repo at {ZEGGS_REPO}. "
        f"Clone https://github.com/ubisoft/ubisoft-laforge-ZeroEGGS and set "
        f"ZEGGS_REPO=/path/to/ubisoft-laforge-ZeroEGGS."
    )
sys.path.insert(0, str(ZEGGS_REPO / "ZEGGS"))

from anim.tquat import quat_inv_mul_vec, quat_mul, quat_mul_vec, quat_from_helical  # noqa: E402
from modules import StyleEncoderAttn  # noqa: E402

OPSET = 18


def patch_gru_linear_before_reset(onnx_path: Path):
    """Work around a PyTorch→ONNX export bug.

    PyTorch's `nn.GRU` applies the reset gate *after* the hidden-to-hidden
    linear transform:
        n_t = tanh(W_in x + b_in + r_t * (W_hn h + b_hn))
    In ONNX GRU terms that is `linear_before_reset=1`. But `torch.onnx.export`
    (both TorchScript and dynamo paths, at least through torch 2.11) emits GRU
    nodes with `linear_before_reset=0`, which means ORT computes
        n_t = tanh(W_in x + b_in + (r_t * h) * W_hn + b_hn)
    That's a different function with the same weights, and the error compounds
    every AR step — it was the root cause of the Rust runner producing
    drifting/slanted output while audio+speech-encoder features matched
    Python bit-for-bit.
    """
    import onnx
    m = onnx.load(str(onnx_path), load_external_data=True)
    touched = 0
    for node in m.graph.node:
        if node.op_type != "GRU":
            continue
        found = False
        for a in node.attribute:
            if a.name == "linear_before_reset":
                a.i = 1
                found = True
                break
        if not found:
            node.attribute.append(onnx.helper.make_attribute("linear_before_reset", 1))
        touched += 1
    if touched:
        # Re-save in external-data form so large weights don't bloat the .onnx.
        onnx.save(m, str(onnx_path),
                  save_as_external_data=True,
                  all_tensors_to_one_file=True,
                  location=onnx_path.name + ".data",
                  size_threshold=1024)
        print(f"patched {touched} GRU node(s) in {onnx_path.name}: linear_before_reset=1")


def load_checkpoints(version: str):
    models_dir = ZEGGS_REPO / "data" / "outputs" / version / "saved_models"
    data_dir = ZEGGS_REPO / "data" / f"processed_{version}"

    speech_encoder = torch.load(models_dir / "speech_encoder.pt", map_location="cpu", weights_only=False).eval()
    decoder = torch.load(models_dir / "decoder.pt", map_location="cpu", weights_only=False).eval()
    # v2 is label-based: no style_encoder network, the decoder takes a one-hot
    # label vector directly (see ZEGGS/generate.py:270 and modules.Decoder).
    style_encoder_path = models_dir / "style_encoder.pt"
    if style_encoder_path.exists():
        style_encoder = torch.load(style_encoder_path, map_location="cpu", weights_only=False).eval()
    else:
        style_encoder = None

    stats = np.load(data_dir / "stats.npz")
    with open(data_dir / "data_definition.json") as f:
        defn = json.load(f)

    return speech_encoder, decoder, style_encoder, stats, defn


class StyleEncoderONNX(nn.Module):
    """Wraps StyleEncoderAttn but replaces the buggy/Python-loop PositionalEncoding
    with a static precomputed table and returns the VAE mean (deterministic).
    """

    def __init__(self, style_encoder, anim_input_mean, anim_input_std, max_len=4096):
        super().__init__()
        self.encoder: StyleEncoderAttn = style_encoder.encoder
        self.style_embedding_size = style_encoder.style_embedding_size  # 64
        self.register_buffer("anim_mean", anim_input_mean)
        self.register_buffer("anim_std", anim_input_std)

        # Recompute the positional encoding table with the same formula as PositionalEncoding.__init__,
        # using the embed_dim that was actually used (style_embedding_size attribute on pos_enc).
        embed_dim = self.encoder.pos_enc.embed_dim  # typically 128 (= 2 * style_embedding_size)
        timestep = 10000.0
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-np.log(timestep) / embed_dim))
        pe = torch.zeros(max_len, embed_dim)
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe)

    def forward(self, example_raw):
        # example_raw: (B, T, 1134) unnormalized pose feature vector
        B = example_raw.shape[0]
        T = example_raw.shape[1]
        x = (example_raw - self.anim_mean) / self.anim_std

        outputs = self.encoder.convs(x)  # (B, T, embed_dim)
        pos = self.pe[:T].unsqueeze(0).expand(B, -1, -1)
        outputs = outputs + pos
        # All-False mask: we assume unpadded input (single continuous example).
        mask = torch.zeros(B, T, dtype=torch.bool, device=outputs.device)
        for block in self.encoder.blocks:
            outputs = block(outputs, None, mask)
        # Average pool across time (full length, since no padding).
        style = outputs.mean(dim=1)  # (B, embed_dim)
        # VAE: return mean only (first half).
        mu = style[:, : self.style_embedding_size]
        return mu


class SpeechEncoderONNX(nn.Module):
    def __init__(self, speech_encoder, audio_input_mean, audio_input_std):
        super().__init__()
        self.encoder = speech_encoder
        self.register_buffer("audio_mean", audio_input_mean)
        # audio_input_std comes in as a 0-dim array; promote to 1-d for broadcasting.
        self.register_buffer("audio_std", audio_input_std.reshape(1))

    def forward(self, audio_features):
        # audio_features: (B, T, 81) raw mel+energy
        x = (audio_features - self.audio_mean) / self.audio_std
        return self.encoder(x)


def _vectorize_pose(root_pos, root_rot, root_vel, root_vrt, lpos, ltxy, lvel, lvrt,
                    gaze_pos, anim_mean, anim_std):
    """Same math as modules.vectorize_input but without the unused `parents` arg,
    arranged to export cleanly."""
    B = lpos.shape[0]
    gaze_dir = quat_inv_mul_vec(root_rot, gaze_pos - root_pos)
    pose_encoding = torch.cat(
        [
            root_vel.reshape(B, -1),
            root_vrt.reshape(B, -1),
            lpos.reshape(B, -1),
            ltxy.reshape(B, -1),
            lvel.reshape(B, -1),
            lvrt.reshape(B, -1),
            gaze_dir.reshape(B, -1),
        ],
        dim=1,
    )
    return (pose_encoding - anim_mean) / anim_std


class CellStateEncoderONNX(nn.Module):
    def __init__(self, decoder, anim_input_mean, anim_input_std):
        super().__init__()
        self.cse = decoder.cell_state_encoder
        self.register_buffer("anim_mean", anim_input_mean)
        self.register_buffer("anim_std", anim_input_std)

    def forward(self, root_pos, root_rot, root_vel, root_vrt,
                lpos, ltxy, lvel, lvrt, gaze_pos, style):
        pose = _vectorize_pose(root_pos, root_rot, root_vel, root_vrt,
                               lpos, ltxy, lvel, lvrt, gaze_pos,
                               self.anim_mean, self.anim_std)
        return self.cse(pose, style)  # (num_layers, B, hidden)


class DecoderStepONNX(nn.Module):
    """Single autoregressive frame.

    Inputs:
      prev pose (9 tensors), speech_frame (B, 64), style (B, 64),
      hidden_in (num_layers, B, hidden), dt (scalar)
    Outputs:
      next pose (8 tensors), hidden_out
    """

    def __init__(self, decoder, anim_input_mean, anim_input_std,
                 anim_output_mean, anim_output_std, njoints):
        super().__init__()
        self.rec = decoder.recurrent_decoder
        self.njoints = njoints
        self.register_buffer("anim_in_mean", anim_input_mean)
        self.register_buffer("anim_in_std", anim_input_std)
        self.register_buffer("anim_out_mean", anim_output_mean)
        self.register_buffer("anim_out_std", anim_output_std)

    def forward(self, root_pos, root_rot, root_vel, root_vrt,
                lpos, ltxy, lvel, lvrt, gaze_pos,
                speech_frame, style_frame, hidden_in, dt):
        B = lpos.shape[0]
        nj = self.njoints

        pose_enc = _vectorize_pose(root_pos, root_rot, root_vel, root_vrt,
                                   lpos, ltxy, lvel, lvrt, gaze_pos,
                                   self.anim_in_mean, self.anim_in_std)

        predicted, hidden_out = self.rec(pose_enc, speech_frame, style_frame, hidden_in)

        # Denormalize and unpack (mirrors devectorize_output)
        predicted = predicted * self.anim_out_std + self.anim_out_mean
        P_root_vel = predicted[:, 0:3]
        P_root_vrt = predicted[:, 3:6]
        P_lpos = predicted[:, 6 + nj * 0: 6 + nj * 3].reshape(B, nj, 3)
        P_ltxy = predicted[:, 6 + nj * 3: 6 + nj * 9].reshape(B, nj, 2, 3)
        P_lvel = predicted[:, 6 + nj * 9: 6 + nj * 12].reshape(B, nj, 3)
        P_lvrt = predicted[:, 6 + nj * 12: 6 + nj * 15].reshape(B, nj, 3)

        P_root_pos = quat_mul_vec(root_rot, P_root_vel * dt) + root_pos
        P_root_rot = quat_mul(quat_from_helical(quat_mul_vec(root_rot, P_root_vrt * dt)), root_rot)

        return (P_root_pos, P_root_rot, P_root_vel, P_root_vrt,
                P_lpos, P_ltxy, P_lvel, P_lvrt, hidden_out)


def export_all(version: str):
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    speech_encoder, decoder, style_encoder, stats, defn = load_checkpoints(version)

    parents = np.asarray(defn["parents"], dtype=np.int64)
    njoints = len(defn["bone_names"])
    dt = float(defn["dt"])
    hidden = decoder.recurrent_decoder.layer0.out_features
    num_layers = decoder.recurrent_decoder.layer1.num_layers

    # Infer style kind + dim from the decoder itself rather than hard-coding.
    # layer0 accepts [pose | speech | style]; we know pose/speech dims, so the
    # remainder is the style dim.
    speech_dim = 64
    pose_input_dim = int(stats["anim_input_mean"].size)
    style_dim = decoder.recurrent_decoder.layer0.in_features - pose_input_dim - speech_dim
    if style_encoder is not None:
        style_kind = "example"
    else:
        style_kind = "label"
        nlabels = len(defn.get("label_names", []))
        if style_dim != nlabels:
            raise RuntimeError(
                f"decoder style_dim={style_dim} does not match nlabels={nlabels}; "
                f"data_definition.json and decoder.pt are mismatched"
            )

    anim_input_mean = torch.as_tensor(stats["anim_input_mean"], dtype=torch.float32)
    anim_input_std = torch.as_tensor(stats["anim_input_std"], dtype=torch.float32)
    anim_output_mean = torch.as_tensor(stats["anim_output_mean"], dtype=torch.float32)
    anim_output_std = torch.as_tensor(stats["anim_output_std"], dtype=torch.float32)
    audio_input_mean = torch.as_tensor(stats["audio_input_mean"], dtype=torch.float32)
    audio_input_std = torch.as_tensor(stats["audio_input_std"].reshape(1), dtype=torch.float32)

    # ---- Speech encoder ----
    se_wrap = SpeechEncoderONNX(speech_encoder, audio_input_mean, audio_input_std).eval()
    dummy_audio = torch.randn(1, 64, 81)
    torch.onnx.export(
        se_wrap, (dummy_audio,),
        str(out_dir / "speech_encoder.onnx"),
        input_names=["audio_features"],
        output_names=["speech_encoding"],
        dynamic_axes={"audio_features": {0: "B", 1: "T"}, "speech_encoding": {0: "B", 1: "T"}},
        opset_version=OPSET,
    )
    print("wrote speech_encoder.onnx")

    # ---- Style encoder ----
    if style_kind == "example":
        st_wrap = StyleEncoderONNX(style_encoder, anim_input_mean, anim_input_std).eval()
        dummy_example = torch.randn(1, 128, pose_input_dim)
        torch.onnx.export(
            st_wrap, (dummy_example,),
            str(out_dir / "style_encoder.onnx"),
            input_names=["example"],
            output_names=["style_embedding"],
            dynamic_axes={"example": {0: "B", 1: "T"}, "style_embedding": {0: "B"}},
            opset_version=OPSET,
        )
        print("wrote style_encoder.onnx")
    else:
        # label-based: no encoder graph — the runner constructs a one-hot vector
        # of length len(label_names) and feeds it straight to cell_state/decoder.
        # Remove any stale style_encoder.onnx left over from a prior v1 export in
        # the same dir, so Zeggs::load doesn't accidentally pick it up.
        for stale in ("style_encoder.onnx", "style_encoder.onnx.data"):
            p = out_dir / stale
            if p.exists():
                p.unlink()
                print(f"removed stale {stale}")
        print(f"skipping style_encoder.onnx (style_kind={style_kind}, dim={style_dim})")

    # ---- Cell-state encoder ----
    cse_wrap = CellStateEncoderONNX(decoder, anim_input_mean, anim_input_std).eval()
    dummy_pose = dict(
        root_pos=torch.randn(1, 3),
        root_rot=torch.tensor([[1.0, 0, 0, 0]]),
        root_vel=torch.randn(1, 3),
        root_vrt=torch.randn(1, 3),
        lpos=torch.randn(1, njoints, 3),
        ltxy=torch.randn(1, njoints, 2, 3),
        lvel=torch.randn(1, njoints, 3),
        lvrt=torch.randn(1, njoints, 3),
        gaze_pos=torch.randn(1, 3),
    )
    style = torch.randn(1, style_dim)
    torch.onnx.export(
        cse_wrap,
        (dummy_pose["root_pos"], dummy_pose["root_rot"], dummy_pose["root_vel"], dummy_pose["root_vrt"],
         dummy_pose["lpos"], dummy_pose["ltxy"], dummy_pose["lvel"], dummy_pose["lvrt"],
         dummy_pose["gaze_pos"], style),
        str(out_dir / "cell_state_encoder.onnx"),
        input_names=["root_pos", "root_rot", "root_vel", "root_vrt",
                     "lpos", "ltxy", "lvel", "lvrt", "gaze_pos", "style"],
        output_names=["hidden_state"],
        dynamic_axes={k: {0: "B"} for k in ["root_pos", "root_rot", "root_vel", "root_vrt",
                                            "lpos", "ltxy", "lvel", "lvrt", "gaze_pos", "style"]}
                     | {"hidden_state": {1: "B"}},
        opset_version=OPSET,
    )
    print("wrote cell_state_encoder.onnx")

    # ---- Decoder step ----
    ds_wrap = DecoderStepONNX(decoder, anim_input_mean, anim_input_std,
                              anim_output_mean, anim_output_std, njoints).eval()
    speech_frame = torch.randn(1, 64)
    hidden_in = torch.randn(num_layers, 1, hidden)
    dt_t = torch.tensor(dt, dtype=torch.float32)
    torch.onnx.export(
        ds_wrap,
        (dummy_pose["root_pos"], dummy_pose["root_rot"], dummy_pose["root_vel"], dummy_pose["root_vrt"],
         dummy_pose["lpos"], dummy_pose["ltxy"], dummy_pose["lvel"], dummy_pose["lvrt"],
         dummy_pose["gaze_pos"],
         speech_frame, style, hidden_in, dt_t),
        str(out_dir / "decoder_step.onnx"),
        input_names=["root_pos", "root_rot", "root_vel", "root_vrt",
                     "lpos", "ltxy", "lvel", "lvrt", "gaze_pos",
                     "speech_frame", "style_frame", "hidden_in", "dt"],
        output_names=["next_root_pos", "next_root_rot", "next_root_vel", "next_root_vrt",
                      "next_lpos", "next_ltxy", "next_lvel", "next_lvrt", "hidden_out"],
        dynamic_axes={
            **{k: {0: "B"} for k in ["root_pos", "root_rot", "root_vel", "root_vrt",
                                     "lpos", "ltxy", "lvel", "lvrt", "gaze_pos",
                                     "speech_frame", "style_frame"]},
            "hidden_in": {1: "B"}, "hidden_out": {1: "B"},
            **{k: {0: "B"} for k in ["next_root_pos", "next_root_rot", "next_root_vel", "next_root_vrt",
                                     "next_lpos", "next_ltxy", "next_lvel", "next_lvrt"]},
        },
        opset_version=OPSET,
    )
    print("wrote decoder_step.onnx")
    patch_gru_linear_before_reset(out_dir / "decoder_step.onnx")
    patch_gru_linear_before_reset(out_dir / "cell_state_encoder.onnx")  # no GRU today, but safe
    # speech_encoder has no GRU either. style_encoder (example-based) doesn't use GRU in its attn path.

    # ---- Metadata + aux ----
    meta = {
        "version": version,
        "njoints": njoints,
        "hidden_size": hidden,
        "num_rnn_layers": num_layers,
        "speech_encoding_size": 64,
        "style_encoding_size": int(style_dim),
        "style_kind": style_kind,
        "audio_input_dim": int(audio_input_mean.numel()),
        "anim_input_dim": int(anim_input_mean.numel()),
        "anim_output_dim": int(anim_output_mean.numel()),
        "dt": dt,
        "fps": int(round(1.0 / dt)),
        "bone_names": defn["bone_names"],
        "parents": defn["parents"],
        "label_names": defn.get("label_names", []),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    np.save(out_dir / "audio_input_mean.npy", stats["audio_input_mean"])
    np.save(out_dir / "audio_input_std.npy", np.asarray(stats["audio_input_std"]).reshape(1))
    print(f"wrote meta.json + stats to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    args = ap.parse_args()
    export_all(args.version)
