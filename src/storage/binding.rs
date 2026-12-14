//! On-disk embedding identities must also be recognized by model-free builds.
pub const FP16_MARKER: &str = "QWEN3_EMBEDDING_06B_FP16_V2";
pub(crate) const MPS_MARKER: &str = "QWEN3_EMBEDDING_06B_MPS_FP16_V2";
pub(crate) const Q8_MARKER: &str = "QWEN3_EMBEDDING_06B_GGML_Q8_0_V1";
pub(crate) const MODEL_MARKER: &str = "QWEN3_EMBEDDING_06B_INT8_V2";
pub(crate) const BUILTIN: [&str; 4] = [MPS_MARKER, FP16_MARKER, Q8_MARKER, MODEL_MARKER];
pub(crate) const LEGACY: [&str; 2] = [
    "QWEN3_EMBEDDING_06B_INT8_V1",
    "QWEN3_EMBEDDING_06B_MPS_FP16_V1",
];
pub(crate) const CUSTOM: &str = "MEMORYH_EMBED_SPACE_";

pub(super) fn is_marker(name: &str) -> bool {
    name.starts_with(CUSTOM) || BUILTIN.contains(&name) || LEGACY.contains(&name)
}
