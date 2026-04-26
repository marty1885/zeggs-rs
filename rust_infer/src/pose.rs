use ndarray::{Array1, Array2, Array3, Array4};

/// Full autoregressive pose state threaded through the decoder loop.
/// All tensors have an outer batch dim of 1.
#[derive(Clone)]
pub struct PoseState {
    pub root_pos: Array2<f32>, // (1, 3)
    pub root_rot: Array2<f32>, // (1, 4) quaternion wxyz
    pub root_vel: Array2<f32>, // (1, 3)
    pub root_vrt: Array2<f32>, // (1, 3)
    pub lpos: Array3<f32>,     // (1, njoints, 3)
    pub ltxy: Array4<f32>,     // (1, njoints, 2, 3)
    pub lvel: Array3<f32>,     // (1, njoints, 3)
    pub lvrt: Array3<f32>,     // (1, njoints, 3)
}

impl PoseState {
    /// Neutral/zero pose. Root rotation is identity quaternion.
    /// The decoder is autoregressive so real products should bootstrap from a
    /// recorded neutral pose (e.g. T-pose features precomputed offline).
    #[allow(dead_code)]
    pub fn zero(njoints: usize) -> Self {
        let mut root_rot = Array2::<f32>::zeros((1, 4));
        root_rot[[0, 0]] = 1.0;
        Self {
            root_pos: Array2::zeros((1, 3)),
            root_rot,
            root_vel: Array2::zeros((1, 3)),
            root_vrt: Array2::zeros((1, 3)),
            lpos: Array3::zeros((1, njoints, 3)),
            ltxy: Array4::zeros((1, njoints, 2, 3)),
            lvel: Array3::zeros((1, njoints, 3)),
            lvrt: Array3::zeros((1, njoints, 3)),
        }
    }
}

/// Gaze target in world space (1, 3).
pub type GazePos = Array2<f32>;

/// GRU hidden state carried across frames: (num_rnn_layers, 1, hidden_size).
pub type HiddenState = Array3<f32>;

/// Style embedding: (1, 64).
pub type StyleEmbedding = Array2<f32>;

/// Speech encoding for one frame: (1, 64).
pub type SpeechFrame = Array2<f32>;

/// Speech encoding over a window: (1, T, 64).
pub type SpeechSequence = Array3<f32>;

/// Raw mel+energy features: (1, T, 81).
pub type AudioFeatures = Array3<f32>;

/// Style example: (1, T, 1134).
pub type StyleExample = Array3<f32>;

#[allow(dead_code)]
pub fn identity_quat() -> Array1<f32> {
    Array1::from(vec![1.0, 0.0, 0.0, 0.0])
}
