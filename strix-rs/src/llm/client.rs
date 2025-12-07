use askama::Template;
use reqwest::Client;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::PathBuf;
use tokio::time::{Duration, sleep};
use tracing::{instrument, warn};
use walkdir::WalkDir;

use super::types::{ChatMessage, LlmConfig, LlmResponse, MessageRole};
use super::util::parse_tool_invocations;

#[derive(RustEmbed)]
#[folder = "prompts"]
struct EmbeddedPrompts;

#[derive(RustEmbed)]
#[folder = "tool_schemas"]
struct EmbeddedToolSchemas;

/// 系统提示模板。
#[derive(Template)]
#[template(path = "system_prompt.jinja", escape = "none")]
struct SystemPromptTemplate {
    modules_text: String,
    tools_prompt: String,
}

#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("请求失败: {0}")]
    Http(#[from] reqwest::Error),
    #[error("渲染系统提示失败: {0}")]
    Template(#[from] askama::Error),
    #[error("LLM 返回为空")]
    EmptyResponse,
}

/// OpenAI 兼容客户端，尽量保持简单。
pub struct LlmClient {
    http: Client,
    config: LlmConfig,
}

impl LlmClient {
    pub fn new(config: LlmConfig) -> Result<Self, LlmError> {
        let mut default_headers = HeaderMap::new();
        default_headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        if let Some(key) = &config.api_key {
            let value = format!("Bearer {}", key);
            default_headers.insert(
                AUTHORIZATION,
                HeaderValue::from_str(&value).unwrap_or_else(|_| HeaderValue::from_static("")),
            );
        }

        let http = Client::builder()
            .default_headers(default_headers)
            .no_proxy()
            .timeout(config.timeout)
            .build()?;

        Ok(Self { http, config })
    }

    /// 发送对话并解析函数调用。
    #[instrument(skip_all, fields(model = %self.config.model))]
    pub async fn chat(&self, history: &[ChatMessage]) -> Result<LlmResponse, LlmError> {
        let modules_text = if self.config.prompt_modules.is_empty() {
            "无".to_string()
        } else {
            load_prompt_modules(&self.config.prompt_modules)
        };
        let tools_prompt = build_tools_prompt();

        let system_prompt = SystemPromptTemplate {
            modules_text,
            tools_prompt,
        }
        .render()?;

        let mut messages = Vec::new();
        messages.push(OpenAIMessage::new(
            "system",
            serde_json::Value::String(system_prompt),
        ));
        let agent_id = self
            .config
            .agent_id
            .as_deref()
            .unwrap_or("unknown_agent");
        let agent_name = self
            .config
            .agent_name
            .as_deref()
            .unwrap_or(agent_id);
        if let Some(id_msg) = build_identity_message(agent_name, agent_id) {
            messages.push(id_msg);
        }

        for msg in compress_history(history, self.config.max_messages, self.config.max_chars) {
            messages.push(OpenAIMessage::from(msg));
        }

        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );

        let stop = if should_include_stop(&self.config.model) {
            Some(vec!["</function>".to_string()])
        } else {
            None
        };

        let req = ChatRequest {
            model: self.config.model.clone(),
            messages,
            stop,
            stream: false,
        };

        let payload = self
            .send_with_retry(&url, &req, self.config.max_retries)
            .await?;

        if payload.choices.is_empty() {
            return Err(LlmError::EmptyResponse);
        }

        let content = payload.choices[0]
            .message
            .content
            .clone()
            .unwrap_or_default();

        if content.is_empty() {
            return Err(LlmError::EmptyResponse);
        }

        let tool_invocations = parse_tool_invocations(&content);

        Ok(LlmResponse {
            content,
            tool_invocations,
        })
    }
}

fn build_tools_prompt() -> String {
    // 优先加载 Python 工具 schema，保持与 sandbox 工具集一致。
    if let Some(xml) = load_tool_schemas() {
        return xml;
    }

    // 退化为本地最小工具列表。
    let specs = [
        ("think", "记录思考内容，参数: thought"),
        ("create_note", "写笔记，参数: content/note"),
        ("list_notes", "列出笔记摘要"),
        ("create_vulnerability_report", "记录漏洞报告，参数: title"),
        ("list_files", "列目录，参数: path"),
        (
            "search_files",
            "按 glob+正则搜索文件，参数: path, file_pattern, regex",
        ),
        (
            "str_replace_editor",
            "查看/替换文件片段，参数: path, command(view/replace), old_str, new_str, view_range",
        ),
        ("finish_scan", "结束主代理，返回 {\"scan_completed\": true}"),
        (
            "agent_finish",
            "结束子代理，返回 {\"agent_completed\": true}",
        ),
    ];
    let mut lines: Vec<String> = Vec::with_capacity(specs.len());
    for (name, desc) in specs {
        lines.push(format!(" - {name}: {desc}"));
    }
    lines.join("\n")
}

fn load_prompt_modules(module_names: &[String]) -> String {
    if module_names.is_empty() {
        return "无".to_string();
    }

    let base_dir = std::env::var("STRIX_PROMPTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("prompts"));

    let mut contents: Vec<String> = Vec::new();
    for name in module_names {
        if let Some(p) = resolve_module_path(&base_dir, name) {
            match fs::read_to_string(&p) {
                Ok(text) => {
                    contents.push(text);
                    continue;
                }
                Err(e) => warn!(module = name, "读取提示模块失败: {}", e),
            }
        }

        // fallback to embedded
        let path = format!("{name}.jinja");
        if let Some(file) = EmbeddedPrompts::get(&path)
            && let Ok(text) = std::str::from_utf8(file.data.as_ref())
        {
            contents.push(text.to_string());
            continue;
        }

        // search subfolders in embedded
        for f in EmbeddedPrompts::iter() {
            let fname = f.as_ref();
            if fname.ends_with(&path)
                && let Some(file) = EmbeddedPrompts::get(fname)
                && let Ok(text) = std::str::from_utf8(file.data.as_ref())
            {
                contents.push(text.to_string());
                break;
            }
        }

        if contents.is_empty() {
            warn!(module = name, "提示模块未找到");
        }
    }

    if contents.is_empty() {
        "无".to_string()
    } else {
        contents.join("\n\n")
    }
}

fn resolve_module_path(base_dir: &PathBuf, name: &str) -> Option<PathBuf> {
    // 支持 "category/module" 或直接 "module"（自动在子目录查找）。
    if name.contains('/') {
        let mut p = base_dir.clone();
        p.push(format!("{name}.jinja"));
        if p.exists() {
            return Some(p);
        }
    } else {
        // 在所有子目录里找
        if let Ok(entries) = fs::read_dir(base_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let candidate = path.join(format!("{name}.jinja"));
                    if candidate.exists() {
                        return Some(candidate);
                    }
                }
            }
        }
        let direct = base_dir.join(format!("{name}.jinja"));
        if direct.exists() {
            return Some(direct);
        }
    }
    None
}

/// 从 Python 工具 schema 目录收集 XML 片段。
fn load_tool_schemas() -> Option<String> {
    // 优先环境变量，其次 crate 内默认路径，最后尝试可执行文件同级目录。
    if let Ok(p) = env::var("STRIX_TOOLS_SCHEMA_DIR") {
        let pb = PathBuf::from(p);
        if let Some(xml) = load_tool_schemas_from(&pb) {
            return Some(xml);
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tool_schemas");
    if let Some(xml) = load_tool_schemas_from(&manifest_dir) {
        return Some(xml);
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let p = parent.join("tool_schemas");
        if let Some(xml) = load_tool_schemas_from(&p) {
            return Some(xml);
        }
    }

    None
}

fn load_tool_schemas_from(base: &PathBuf) -> Option<String> {
    let mut snippets: Vec<String> = Vec::new();

    if base.exists() {
        for entry in WalkDir::new(base)
            .follow_links(true)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if !name.ends_with("_schema.xml") {
                    continue;
                }
            } else {
                continue;
            }
            match fs::read_to_string(path) {
                Ok(content) => snippets.push(content),
                Err(e) => warn!("读取工具 schema 失败: {}", e),
            }
        }
    }

    // embedded fallback
    for f in EmbeddedToolSchemas::iter() {
        if let Some(file) = EmbeddedToolSchemas::get(f.as_ref())
            && let Ok(text) = std::str::from_utf8(file.data.as_ref())
            && text.contains("<tool ")
        {
            snippets.push(text.to_string());
        }
    }

    if snippets.is_empty() {
        None
    } else {
        Some(snippets.join("\n\n"))
    }
}

fn should_include_stop(model: &str) -> bool {
    let lowered = model.to_lowercase();
    let unsupported = [
        "o1",
        "o3",
        "o4",
        "o3-mini",
        "o4-mini",
        "grok-4-0709",
        "grok-code-fast-1",
        "deepseek-r1",
        "deepseek-r1-0528",
    ];
    for pat in &unsupported {
        if lowered.starts_with(pat) {
            return false;
        }
    }
    true
}

impl LlmClient {
    async fn send_with_retry(
        &self,
        url: &str,
        req: &ChatRequest,
        max_retries: usize,
    ) -> Result<ChatResponse, LlmError> {
        let mut attempt = 0;
        loop {
            let resp = self.http.post(url).json(req).send().await;
            match resp {
                Ok(r) => {
                    let status = r.status();
                    if status.is_success() {
                        return Ok(r.json().await?);
                    }
                    if status.as_u16() == 429 || status.is_server_error() {
                        attempt += 1;
                        if attempt >= max_retries {
                            return Ok(r.json().await?);
                        }
                        sleep(Duration::from_millis(200 * attempt as u64)).await;
                        continue;
                    }
                    return Ok(r.json().await?);
                }
                Err(e) => {
                    attempt += 1;
                    if attempt >= max_retries {
                        return Err(LlmError::Http(e));
                    }
                    sleep(Duration::from_millis(200 * attempt as u64)).await;
                }
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<OpenAIMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
    #[allow(dead_code)]
    usage: Option<serde_json::Value>,
    #[allow(dead_code)]
    #[serde(default)]
    #[serde(rename = "status")]
    status_field: Option<String>,
    #[allow(dead_code)]
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: OAResponseMessage,
}

#[derive(Debug, Deserialize)]
struct OAResponseMessage {
    content: Option<String>,
}

#[derive(Debug, Serialize)]
struct OpenAIMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<serde_json::Value>,
}

impl OpenAIMessage {
    fn new(role: impl Into<String>, content: serde_json::Value) -> Self {
        Self {
            role: role.into(),
            content: Some(content),
        }
    }
}

impl From<ChatMessage> for OpenAIMessage {
    fn from(value: ChatMessage) -> Self {
        let role = match value.role {
            MessageRole::System => "system",
            MessageRole::User => "user",
            MessageRole::Assistant => "assistant",
            MessageRole::Tool => "tool",
        };
        if value.images.is_empty() {
            Self::new(role, serde_json::Value::String(value.content))
        } else {
            let mut parts = Vec::new();
            parts.push(serde_json::json!({
                "type": "text",
                "text": value.content,
            }));
            for img in value.images {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": img },
                }));
            }
            Self::new(role, serde_json::Value::Array(parts))
        }
    }
}

fn build_identity_message(name: &str, id: &str) -> Option<OpenAIMessage> {
    if name.trim().is_empty() && id.trim().is_empty() {
        return None;
    }
    let agent_name = if name.trim().is_empty() { id } else { name };
    let content = format!(
        "<agent_identity>\n<meta>内部身份提示，勿在回复中回显。</meta>\n<agent_name>{}</agent_name>\n<agent_id>{}</agent_id>\n</agent_identity>",
        agent_name, id
    );
    Some(OpenAIMessage::new(
        "user",
        serde_json::Value::String(content),
    ))
}

/// 历史压缩：保留所有 system，保留最近若干条，其余截断。
fn compress_history(
    history: &[ChatMessage],
    max_messages: usize,
    max_chars: usize,
) -> Vec<ChatMessage> {
    let mut system: Vec<ChatMessage> = history
        .iter()
        .filter(|m| m.role == MessageRole::System)
        .cloned()
        .collect();
    let mut non_system: Vec<ChatMessage> = history
        .iter()
        .filter(|m| m.role != MessageRole::System)
        .cloned()
        .collect();

    if non_system.len() > max_messages {
        let keep = non_system.split_off(non_system.len() - max_messages);
        non_system = keep;
    }

    let mut combined = Vec::with_capacity(system.len() + non_system.len());
    combined.append(&mut system);
    combined.append(&mut non_system);

    let mut total_chars: usize = combined.iter().map(|m| m.content.len()).sum();
    total_chars += combined
        .iter()
        .map(|m| m.images.iter().map(|s| s.len()).sum::<usize>())
        .sum::<usize>();
    if total_chars <= max_chars {
        return combined;
    }

    let mut pruned: Vec<ChatMessage> = Vec::with_capacity(combined.len());
    for msg in combined.into_iter() {
        if msg.role == MessageRole::System {
            pruned.push(msg);
            continue;
        }

        if total_chars > max_chars {
            total_chars = total_chars.saturating_sub(msg.content.len());
            continue; // 丢弃当前非 system 消息
        }

        pruned.push(msg);
    }

    pruned
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::types::MessageRole;
    use std::io::Write;
    use tempfile::tempdir;

    #[tokio::test]
    async fn compress_keeps_recent() {
        let mut history = Vec::new();
        for i in 0..140 {
            history.push(ChatMessage::new(MessageRole::User, format!("msg {i}")));
        }
        let out = compress_history(&history, 120, 200_000);
        assert!(out.len() <= 121); // 120 non-system + maybe system
        assert!(out.last().unwrap().content.contains("msg 139"));
    }

    #[test]
    fn compress_respects_char_limit() {
        let mut history = Vec::new();
        // 100 msgs * 1000 chars = 100_000
        for i in 0..100 {
            history.push(ChatMessage::new(
                MessageRole::User,
                format!("{i}:{}", "x".repeat(1000)),
            ));
        }
        let out = compress_history(&history, 200, 10_000); // 10k cap
        let total: usize = out.iter().map(|m| m.content.len()).sum();
        assert!(total <= 10_000);
    }

    #[test]
    fn stop_param_skipped_for_unsupported_models() {
        assert!(!should_include_stop("o1-preview"));
        assert!(!should_include_stop("grok-4-0709"));
        assert!(should_include_stop("gpt-5"));
    }

    #[test]
    fn load_tool_schemas_reads_xml() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("browser_schema.xml");
        let mut f = std::fs::File::create(&file_path).unwrap();
        writeln!(
            f,
            "<tool name=\"browser\"><description>open pages</description></tool>"
        )
        .unwrap();

        let base = PathBuf::from(dir.path());
        let xml = load_tool_schemas_from(&base).unwrap();
        assert!(xml.contains("browser"));
    }

    #[test]
    fn default_prompt_dir_loads_root_agent() {
        let default_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("prompts");
        let prev = std::env::var("STRIX_PROMPTS_DIR").ok();
        unsafe {
            std::env::set_var("STRIX_PROMPTS_DIR", &default_path);
        }
        let out = load_prompt_modules(&[String::from("root_agent")]);
        assert_ne!(out, "无");
        assert!(!out.trim().is_empty());
        match prev {
            Some(v) => unsafe {
                std::env::set_var("STRIX_PROMPTS_DIR", v);
            },
            None => unsafe {
                std::env::set_var("STRIX_PROMPTS_DIR", "");
            },
        }
    }

    #[test]
    fn default_tool_schema_dir_loads_browser() {
        let default_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tool_schemas");
        let prev = std::env::var("STRIX_TOOLS_SCHEMA_DIR").ok();
        unsafe {
            std::env::set_var("STRIX_TOOLS_SCHEMA_DIR", &default_path);
        }
        let xml = load_tool_schemas().unwrap();
        assert!(xml.contains("<tool"));
        match prev {
            Some(v) => unsafe {
                std::env::set_var("STRIX_TOOLS_SCHEMA_DIR", v);
            },
            None => unsafe {
                std::env::set_var("STRIX_TOOLS_SCHEMA_DIR", "");
            },
        }
    }

    #[tokio::test]
    async fn injects_agent_identity_message() {
        use axum::{routing::post, Json, Router};
        use serde_json::json;
        use tokio::sync::mpsc;

        let (tx, mut rx) = mpsc::unbounded_channel();
        let app = Router::new().route(
            "/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let tx = tx.clone();
                async move {
                    let _ = tx.send(body);
                    Json(json!({
                        "choices": [{
                            "message": { "content": "hi" }
                        }]
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app.into_make_service()).await {
                eprintln!("mock server error: {e}");
            }
        });

        let client = LlmClient::new(LlmConfig {
            model: "gpt-mock".into(),
            base_url: format!("http://{}", addr),
            api_key: None,
            timeout: Duration::from_secs(5),
            enable_prompt_cache: false,
            agent_name: Some("Alpha".into()),
            prompt_modules: vec!["root_agent".into()],
            max_messages: 20,
            max_chars: 10_000,
            max_retries: 1,
            agent_id: Some("agent-123".into()),
        })
        .unwrap();

        let _ = client.chat(&[]).await.unwrap();
        let body = rx.recv().await.expect("no request received");
        let messages = body
            .get("messages")
            .and_then(|m| m.as_array())
            .expect("messages missing");
        assert!(messages.len() >= 2);
        let identity = messages[1].get("content").and_then(|c| c.as_str()).unwrap();
        assert!(identity.contains("<agent_identity>"));
        assert!(identity.contains("agent-123"));

        server.abort();
    }
}
