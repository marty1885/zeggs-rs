//! Streaming inference with explicit state.
//!
//! The speech encoder has exactly 31 frames of receptive field (single Conv1d
//! kernel=31, surrounded by pointwise ops — see `ZEGGS/modules.py::SpeechEncoder`).
//! That means we can produce the speech encoding for frame `t` by feeding the
//! encoder a 31-frame window centered on `t` and taking the center output.
//! Near the boundaries we replicate-pad to match training behaviour.
//!
//! The decoder is already a single-step graph, so per-tick cost is O(1) w.r.t.
//! total utterance length. Caller owns the temporal rate — push mel frames as
//! they arrive, pull pose frames whenever lookahead allows.
//!
//! Audio-to-motion latency floor: 15 frames at 60 Hz = 250 ms.
//!
//! ```no_run
//! let mut s = StreamingZeggs::new(zeggs, style_example, first_pose)?;
//! loop {
//!     let mel = compute_next_mel_frame(...);  // (81,) @ 60 Hz
//!     s.push_mel(mel);
//!     while let Some(pose) = s.poll()? { emit_to_rig(&pose); }
//! }
//! // When audio ends, flush any frames stuck in the lookahead buffer:
//! for pose in s.finish()? { emit_to_rig(&pose); }
//! ```

use anyhow::Result;
use ndarray::Array3;

use crate::model::Zeggs;
use crate::pose::{GazePos, HiddenState, PoseState, StyleEmbedding};

/// Half of the speech encoder receptive field. 15 future + 1 current + 15 past = 31.
pub const LOOKAHEAD: usize = 15;
const WINDOW: usize = 2 * LOOKAHEAD + 1;
const MEL_DIM: usize = 81;

pub struct StreamingZeggs {
    zeggs: Zeggs,
    style_emb: StyleEmbedding,
    gaze: GazePos,

    // Autoregressive state — reinspectable and replaceable at any tick.
    pub pose: PoseState,
    pub hidden: HiddenState,

    /// Mel feature history, indexed by absolute frame number. Frame `t` is at
    /// `mel[t]`. Grows unboundedly for simplicity; a real product should use a
    /// ring buffer once `decoder_cursor - LOOKAHEAD` frames go stale.
    mel: Vec<[f32; MEL_DIM]>,
    /// Next frame index the decoder will produce.
    decoder_cursor: usize,
    /// Set by `finish()` to permit tail draining with replicate-padded lookahead.
    drain_limit: Option<usize>,
}

impl StreamingZeggs {
    /// Bootstrap a session. `style_example` and `first_pose` are the one-shot
    /// preprocessed tensors from [`crate::anim`]; gaze is (1, 3) world-space.
    pub fn zeggs(&self) -> &Zeggs { &self.zeggs }

    /// Bootstrap a session with a pre-computed style embedding. Callers handle
    /// the example-vs-label distinction (run `zeggs.encode_style(bvh)` for v1
    /// or `zeggs.one_hot_style("Neutral")` for v2) and pass the result here.
    pub fn new(
        mut zeggs: Zeggs,
        style_emb: StyleEmbedding,
        first_pose: PoseState,
        gaze: GazePos,
    ) -> Result<Self> {
        let hidden = zeggs.init_hidden(&first_pose, &gaze, &style_emb)?;
        // Python's Decoder.forward emits Z (the initial pose) as output frame 0
        // and then runs the AR loop for i in 1..T using speech_encoding[:, i].
        // To match exactly, start the cursor at 1 — the caller is expected to
        // emit the initial pose themselves as frame 0.
        Ok(Self {
            zeggs, style_emb, gaze,
            pose: first_pose, hidden,
            mel: Vec::new(),
            decoder_cursor: 1,
            drain_limit: None,
        })
    }

    /// Replace the style mid-stream with a pre-computed embedding. For smooth
    /// transitions, interpolate against the old one over ~30 frames before
    /// installing it here.
    pub fn set_style(&mut self, style_emb: StyleEmbedding) {
        self.style_emb = style_emb;
    }
    pub fn style_embedding(&self) -> &StyleEmbedding { &self.style_emb }

    /// Push one mel+energy frame (81 dims, same layout as `audio::audio_to_features`).
    pub fn push_mel(&mut self, frame: [f32; MEL_DIM]) {
        self.mel.push(frame);
    }

    /// Push many frames at once.
    pub fn push_mel_batch(&mut self, frames: &[[f32; MEL_DIM]]) {
        self.mel.extend_from_slice(frames);
    }

    /// Current decoder position (next frame to be emitted).
    pub fn cursor(&self) -> usize { self.decoder_cursor }

    /// True if `poll` will produce a frame right now.
    pub fn ready(&self) -> bool { self.can_emit(self.decoder_cursor) }

    fn can_emit(&self, t: usize) -> bool {
        match self.drain_limit {
            // Tail drain: we replicate-pad right, so only need t < drain_limit.
            Some(lim) => t < lim,
            // Live: need at least LOOKAHEAD frames after t.
            None => self.mel.len() >= t + LOOKAHEAD + 1,
        }
    }

    /// If enough lookahead is buffered, run one decoder step and return the new pose.
    /// O(1) w.r.t. total stream length.
    pub fn poll(&mut self) -> Result<Option<PoseState>> {
        let t = self.decoder_cursor;
        if !self.can_emit(t) { return Ok(None); }

        // Build a 31-frame window centered on frame t, replicate-padding both ends.
        let mut window = Array3::<f32>::zeros((1, WINDOW, MEL_DIM));
        let horizon = self.drain_limit.unwrap_or(self.mel.len());
        for k in 0..WINDOW {
            let src = (t as isize + k as isize - LOOKAHEAD as isize)
                .clamp(0, horizon as isize - 1) as usize;
            for d in 0..MEL_DIM { window[[0, k, d]] = self.mel[src][d]; }
        }
        // Encode the whole window; the center frame is the one we want (replicate-
        // pad in Conv1d is identical to replicate-padding the input for a single
        // kernel=31 conv, so the center output is bit-exact w.r.t. the batched path).
        let speech_win = self.zeggs.encode_speech(&window)?;
        let speech_frame = Zeggs::speech_frame_at(&speech_win, LOOKAHEAD);

        let (next_pose, next_hidden) = self.zeggs.decode_step(
            &self.pose, &self.gaze, &speech_frame, &self.style_emb, &self.hidden,
        )?;
        self.pose = next_pose.clone();
        self.hidden = next_hidden;
        self.decoder_cursor += 1;
        Ok(Some(next_pose))
    }

    /// Signal end-of-stream. After this, `poll` will drain the remaining
    /// `LOOKAHEAD` frames by replicate-padding the tail. Returns the drained
    /// poses for convenience.
    pub fn finish(&mut self) -> Result<Vec<PoseState>> {
        self.drain_limit = Some(self.mel.len());
        let mut out = Vec::new();
        while let Some(p) = self.poll()? { out.push(p); }
        Ok(out)
    }
}
