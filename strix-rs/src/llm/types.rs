use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// openai 兼容角色。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// 对话消息。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: MessageRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

impl ChatMessage {
    pub fn new(role: MessageRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            images: Vec::new(),
        }
    }

    pub fn with_images(role: MessageRole, content: impl Into<String>, images: Vec<String>) -> Self {
        Self {
            role,
            content: content.into(),
            images,
        }
    }
}

/// LLM 配置。
#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub model: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub enable_prompt_cache: bool,
    /// 代理名称（用于多代理身份提示）。
    pub agent_name: Option<String>,
    /// 未来可注入的提示模块名。
    pub prompt_modules: Vec<String>,
    /// 最多保留的非 system 消息数量。
    pub max_messages: usize,
    /// 发送前总字符上限（避免超长请求）。
    pub max_chars: usize,
    /// 请求重试次数（含首发）。
    pub max_retries: usize,
    /// agent 身份，用于多代理标识。
    pub agent_id: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            model: std::env::var("STRIX_LLM").unwrap_or_else(|_| "openai/gpt-5".to_string()),
            base_url: std::env::var("LLM_API_BASE")
                .or_else(|_| std::env::var("OPENAI_API_BASE"))
                .unwrap_or_else(|_| "https://api.openai.com/v1".to_string()),
            api_key: std::env::var("LLM_API_KEY").ok(),
            timeout: Duration::from_secs(
                std::env::var("LLM_TIMEOUT")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(600),
            ),
            enable_prompt_cache: true,
            agent_name: std::env::var("STRIX_AGENT_NAME").ok(),
            prompt_modules: vec!["root_agent".to_string()],
            max_messages: 120,
            max_chars: 200_000,
            max_retries: 3,
            agent_id: None,
        }
    }
}

/// 函数调用描述。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolInvocation {
    pub name: String,
    pub args: BTreeMap<String, String>,
}

/// LLM 回复。
#[derive(Debug, Clone)]
pub struct LlmResponse {
    pub content: String,
    pub tool_invocations: Vec<ToolInvocation>,
}
