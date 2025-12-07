use async_trait::async_trait;

use crate::agent::state::AgentState;
use crate::llm::ToolInvocation;

/// 工具执行结果。
#[derive(Debug, Clone, serde::Serialize)]
pub struct ToolExecResult {
    pub message: String,
    pub should_finish: bool,
}

/// 未来可扩展的工具执行接口。
#[async_trait]
pub trait ToolExecutor: Send + Sync {
    async fn execute(&self, invocation: &ToolInvocation, state: &mut AgentState) -> ToolExecResult {
        let _ = (invocation, state);
        ToolExecResult {
            message: "工具未实现".to_string(),
            should_finish: false,
        }
    }
}

/// 空实现。
#[derive(Default)]
pub struct NoopToolExecutor;

#[async_trait]
impl ToolExecutor for NoopToolExecutor {}
