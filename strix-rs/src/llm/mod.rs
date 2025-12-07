//! LLM 客户端与相关类型。

mod client;
mod types;
mod util;

pub use client::LlmClient;
pub use types::{ChatMessage, LlmConfig, LlmResponse, MessageRole, ToolInvocation};
