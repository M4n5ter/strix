use chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::llm::{ChatMessage, MessageRole};

/// 运行结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentOutcome {
    Completed,
    HitIterationLimit,
}

/// Agent 状态，保持精简。
#[derive(Debug, Clone)]
pub struct AgentState {
    pub agent_id: String,
    pub parent_agent_id: Option<String>,
    pub owns_sandbox: bool,
    pub task: String,
    pub waiting: bool,
    pub inter_agent_pending: Vec<String>,
    pub iteration: usize,
    pub max_iterations: usize,
    pub messages: Vec<ChatMessage>,
    pub completed: bool,
    pub created_at: DateTime<Utc>,
    pub sandbox: Option<crate::runtime::SandboxInfo>,
}

impl AgentState {
    pub fn new_root() -> Self {
        Self {
            agent_id: format!("agent_{}", Uuid::new_v4().simple()),
            parent_agent_id: None,
            owns_sandbox: false,
            task: String::new(),
            waiting: false,
            inter_agent_pending: Vec::new(),
            iteration: 0,
            max_iterations: 300,
            messages: Vec::new(),
            completed: false,
            created_at: Utc::now(),
            sandbox: None,
        }
    }

    pub fn add_message(&mut self, role: MessageRole, content: impl Into<String>) {
        self.messages.push(ChatMessage::new(role, content));
    }

    pub fn add_message_with_images(
        &mut self,
        role: MessageRole,
        content: impl Into<String>,
        images: Vec<String>,
    ) {
        self.messages
            .push(ChatMessage::with_images(role, content, images));
    }

    pub fn push_inter_agent(&mut self, msg: String) {
        self.inter_agent_pending.push(msg);
    }
}
