use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Meta {
    pub version: String,
    pub njoints: usize,
    pub hidden_size: usize,
    pub num_rnn_layers: usize,
    pub speech_encoding_size: usize,
    pub style_encoding_size: usize,
    pub audio_input_dim: usize,
    pub anim_input_dim: usize,
    pub anim_output_dim: usize,
    pub dt: f32,
    pub fps: u32,
    pub bone_names: Vec<String>,
    pub parents: Vec<i64>,
    pub label_names: Vec<String>,
    /// "example" (v1, BVH -> style_encoder.onnx -> 64-dim VAE mean) or "label"
    /// (v2, one-hot of length label_names.len() -> decoder directly, no encoder
    /// graph). Older exports without this field default to "example".
    #[serde(default = "default_style_kind")]
    pub style_kind: String,
}

fn default_style_kind() -> String { "example".to_string() }

impl Meta {
    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        let f = std::fs::File::open(path)?;
        Ok(serde_json::from_reader(f)?)
    }
}
