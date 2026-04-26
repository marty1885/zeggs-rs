use std::path::Path;

use anyhow::{Context, Result};
use ndarray::Array2;
use ort::session::{Session, SessionOutputs};
use ort::value::Value;

use crate::meta::Meta;
use crate::pose::{
    AudioFeatures, HiddenState, PoseState, SpeechFrame, SpeechSequence, StyleEmbedding,
    StyleExample,
};

/// `ort::Error<T>` is parameterized over the failing pointer type, which isn't
/// `Send + Sync`, so `?`-converting it directly into `anyhow::Error` fails.
/// Flatten via Display.
fn ort_err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow::anyhow!("ort: {e}")
}

macro_rules! ort_try {
    ($e:expr) => {
        ($e).map_err(ort_err)?
    };
}

/// Convenience macro: ndarray -> ort::Value, flattening the ort error.
macro_rules! val {
    ($a:expr) => {
        Value::from_array($a).map_err(ort_err)?
    };
}

/// Owns the four ONNX graphs that make up ZEGGS inference.
pub struct Zeggs {
    pub meta: Meta,
    speech_encoder: Session,
    /// Absent for label-based (v2) exports — the decoder takes a one-hot style
    /// vector directly, so there's no encoder graph to run.
    style_encoder: Option<Session>,
    cell_state_encoder: Session,
    decoder_step: Session,
}

impl Zeggs {
    pub fn load(out_dir: &Path) -> Result<Self> {
        let meta = Meta::load(&out_dir.join("meta.json")).context("loading meta.json")?;
        let build = |name: &str| -> Result<Session> {
            let sess = Session::builder()
                .map_err(ort_err)?
                .with_intra_threads(1)
                .map_err(ort_err)?
                .commit_from_file(out_dir.join(name))
                .map_err(ort_err)?;
            Ok(sess)
        };
        let style_encoder = if meta.style_kind == "example" {
            Some(build("style_encoder.onnx")?)
        } else {
            None
        };
        Ok(Self {
            meta,
            speech_encoder: build("speech_encoder.onnx")?,
            style_encoder,
            cell_state_encoder: build("cell_state_encoder.onnx")?,
            decoder_step: build("decoder_step.onnx")?,
        })
    }

    /// Encode raw mel+energy audio features (B, T, 81) into a speech sequence (B, T, 64).
    pub fn encode_speech(&mut self, audio: &AudioFeatures) -> Result<SpeechSequence> {
        let outputs = ort_try!(self.speech_encoder.run(ort::inputs![
            "audio_features" => val!(audio.clone()),
        ]));
        extract_f32_nd::<ndarray::Ix3>(&outputs, "speech_encoding")
    }

    /// Encode a style example (B, T, 1134) into a style embedding (B, 64).
    /// Returns the VAE mean — stochastic sampling is the caller's job if needed.
    pub fn encode_style(&mut self, example: &StyleExample) -> Result<StyleEmbedding> {
        let enc = self.style_encoder.as_mut().ok_or_else(|| {
            anyhow::anyhow!("encode_style called but meta.style_kind != \"example\" (no style_encoder graph loaded)")
        })?;
        let outputs = ort_try!(enc.run(ort::inputs![
            "example" => val!(example.clone()),
        ]));
        extract_f32_nd::<ndarray::Ix2>(&outputs, "style_embedding")
    }

    /// Build a one-hot style embedding for label-based (v2) models.
    /// `label` must be one of `meta.label_names`.
    pub fn one_hot_style(&self, label: &str) -> Result<StyleEmbedding> {
        if self.meta.style_kind != "label" {
            anyhow::bail!(
                "one_hot_style is only valid for label-based models (meta.style_kind={})",
                self.meta.style_kind
            );
        }
        let idx = self
            .meta
            .label_names
            .iter()
            .position(|n| n == label)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "style label '{}' not found; available: {:?}",
                    label, self.meta.label_names
                )
            })?;
        let n = self.meta.label_names.len();
        let mut v = Array2::<f32>::zeros((1, n));
        v[[0, idx]] = 1.0;
        Ok(v)
    }

    /// Bootstrap the GRU hidden state from a pose + style embedding.
    /// Call once at session start (or whenever you need to re-anchor).
    pub fn init_hidden(
        &mut self,
        pose: &PoseState,
        gaze: &Array2<f32>,
        style: &StyleEmbedding,
    ) -> Result<HiddenState> {
        let outputs = ort_try!(self.cell_state_encoder.run(ort::inputs![
            "root_pos" => val!(pose.root_pos.clone()),
            "root_rot" => val!(pose.root_rot.clone()),
            "root_vel" => val!(pose.root_vel.clone()),
            "root_vrt" => val!(pose.root_vrt.clone()),
            "lpos" => val!(pose.lpos.clone()),
            "ltxy" => val!(pose.ltxy.clone()),
            "lvel" => val!(pose.lvel.clone()),
            "lvrt" => val!(pose.lvrt.clone()),
            "gaze_pos" => val!(gaze.clone()),
            "style" => val!(style.clone()),
        ]));
        extract_f32_nd::<ndarray::Ix3>(&outputs, "hidden_state")
    }

    /// One autoregressive decoder step. Consumes the previous pose + hidden state,
    /// returns the next pose + new hidden state.
    pub fn decode_step(
        &mut self,
        pose: &PoseState,
        gaze: &Array2<f32>,
        speech_frame: &SpeechFrame,
        style_frame: &StyleEmbedding,
        hidden: &HiddenState,
    ) -> Result<(PoseState, HiddenState)> {
        let dt = ndarray::arr0(self.meta.dt);
        let outputs = ort_try!(self.decoder_step.run(ort::inputs![
            "root_pos" => val!(pose.root_pos.clone()),
            "root_rot" => val!(pose.root_rot.clone()),
            "root_vel" => val!(pose.root_vel.clone()),
            "root_vrt" => val!(pose.root_vrt.clone()),
            "lpos" => val!(pose.lpos.clone()),
            "ltxy" => val!(pose.ltxy.clone()),
            "lvel" => val!(pose.lvel.clone()),
            "lvrt" => val!(pose.lvrt.clone()),
            "gaze_pos" => val!(gaze.clone()),
            "speech_frame" => val!(speech_frame.clone()),
            "style_frame" => val!(style_frame.clone()),
            "hidden_in" => val!(hidden.clone()),
            "dt" => val!(dt),
        ]));

        let next = PoseState {
            root_pos: extract_f32_nd::<ndarray::Ix2>(&outputs, "next_root_pos")?,
            root_rot: extract_f32_nd::<ndarray::Ix2>(&outputs, "next_root_rot")?,
            root_vel: extract_f32_nd::<ndarray::Ix2>(&outputs, "next_root_vel")?,
            root_vrt: extract_f32_nd::<ndarray::Ix2>(&outputs, "next_root_vrt")?,
            lpos: extract_f32_nd::<ndarray::Ix3>(&outputs, "next_lpos")?,
            ltxy: extract_f32_nd::<ndarray::Ix4>(&outputs, "next_ltxy")?,
            lvel: extract_f32_nd::<ndarray::Ix3>(&outputs, "next_lvel")?,
            lvrt: extract_f32_nd::<ndarray::Ix3>(&outputs, "next_lvrt")?,
        };
        let hidden_out = extract_f32_nd::<ndarray::Ix3>(&outputs, "hidden_out")?;
        Ok((next, hidden_out))
    }

    /// Slice one frame out of a speech sequence (B, T, 64) -> (B, 64).
    pub fn speech_frame_at(seq: &SpeechSequence, t: usize) -> SpeechFrame {
        seq.slice(ndarray::s![.., t, ..]).to_owned()
    }
}

fn extract_f32_nd<D: ndarray::Dimension>(
    outputs: &SessionOutputs,
    name: &str,
) -> Result<ndarray::Array<f32, D>> {
    let view = outputs[name].try_extract_array::<f32>().map_err(ort_err)?;
    let arr = view
        .view()
        .into_dimensionality::<D>()
        .map_err(|e| anyhow::anyhow!("shape mismatch for {name}: {e}"))?
        .to_owned();
    Ok(arr)
}
