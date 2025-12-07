//! Strix Rust 重写的基础库。先聚焦无头模式的 LLM 与 Agent 内核。

pub mod agent;
pub mod llm;
pub mod runtime;
pub mod tools;

pub use agent::{
    Agent, AgentConfig, AgentObserver, AgentOutcome, AgentState, NoopObserver, ToolExecResult,
    ToolExecutor,
};
pub use llm::{ChatMessage, LlmClient, LlmConfig, LlmResponse, MessageRole, ToolInvocation};
pub use runtime::{Runtime, SandboxInfo, default_runtime, runtime_from_env};
pub use tools::{HybridToolExecutor, LocalToolExecutor};
