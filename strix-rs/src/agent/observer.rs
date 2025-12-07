use crate::MessageRole;
use crate::agent::{AgentOutcome, AgentState, ToolExecResult};
use crate::llm::ToolInvocation;

/// 事件观察者，用于轨迹输出或统计。
pub trait AgentObserver: Send + Sync {
    fn on_message(&self, _role: MessageRole, _content: &str, _iteration: usize) {}
    fn on_tool(&self, _invocation: &ToolInvocation, _result: &ToolExecResult, _iteration: usize) {}
    fn on_finish(&self, _outcome: &AgentOutcome, _state: &AgentState) {}
    fn on_iteration_end(&self, _iteration: usize, _duration_ms: u128) {}
}

/// 空观察者。
#[derive(Default)]
pub struct NoopObserver;

impl AgentObserver for NoopObserver {}
