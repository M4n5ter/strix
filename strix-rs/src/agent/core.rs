use anyhow::Result;
use parking_lot::Mutex;
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::LazyLock;
use tokio::sync::Notify;
use tokio::{spawn, time::Duration};
use tracing::instrument;

use crate::ToolExecResult;
use crate::agent::{
    executor::{NoopToolExecutor, ToolExecutor},
    observer::{AgentObserver, NoopObserver},
    state::{AgentOutcome, AgentState},
};
use crate::llm::{LlmClient, LlmConfig, MessageRole};
use crate::runtime::Runtime;

static MESSAGE_BUS: LazyLock<Mutex<HashMap<String, Vec<String>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NOTIFY_MAP: LazyLock<Mutex<HashMap<String, std::sync::Arc<Notify>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn ensure_notify(agent_id: &str) -> std::sync::Arc<Notify> {
    let mut map = NOTIFY_MAP.lock();
    map.entry(agent_id.to_string())
        .or_insert_with(|| std::sync::Arc::new(Notify::new()))
        .clone()
}

fn bus_send(target: &str, msg: String) {
    let mut bus = MESSAGE_BUS.lock();
    bus.entry(target.to_string()).or_default().push(msg);
    if let Some(n) = NOTIFY_MAP.lock().get(target) {
        n.notify_one();
    }
}

fn bus_drain(target: &str) -> Vec<String> {
    let mut bus = MESSAGE_BUS.lock();
    bus.remove(target).unwrap_or_default()
}

async fn bus_wait_for_message(agent_id: &str) -> Vec<String> {
    // 先尝试立即获取
    let pending = bus_drain(agent_id);
    if !pending.is_empty() {
        return pending;
    }
    let notify = ensure_notify(agent_id);
    notify.notified().await;
    bus_drain(agent_id)
}

#[derive(Clone)]
pub struct AgentConfig {
    pub max_iterations: usize,
    pub llm: LlmConfig,
    pub tool_executor: Option<std::sync::Arc<dyn ToolExecutor>>,
    pub observer: Option<std::sync::Arc<dyn AgentObserver>>,
    pub runtime: Option<std::sync::Arc<dyn Runtime>>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_iterations: 300,
            llm: LlmConfig::default(),
            tool_executor: None,
            observer: None,
            runtime: None,
        }
    }
}

pub struct Agent {
    state: AgentState,
    llm: LlmClient,
    tool_executor: std::sync::Arc<dyn ToolExecutor>,
    observer: std::sync::Arc<dyn AgentObserver>,
    runtime: Option<std::sync::Arc<dyn Runtime>>,
    config: AgentConfig,
}

impl Agent {
    pub fn new(config: AgentConfig) -> Result<Self> {
        let cfg = config;
        let mut state = AgentState::new_root();
        state.max_iterations = cfg.max_iterations;
        state.agent_id = cfg
            .llm
            .agent_id
            .clone()
            .unwrap_or_else(|| format!("agent_{}", uuid::Uuid::new_v4().simple()));

        let llm = LlmClient::new(cfg.llm.clone())?;
        let tool_executor: std::sync::Arc<dyn ToolExecutor> = cfg
            .tool_executor
            .clone()
            .unwrap_or_else(|| std::sync::Arc::new(NoopToolExecutor));
        let observer: std::sync::Arc<dyn AgentObserver> = cfg
            .observer
            .clone()
            .unwrap_or_else(|| std::sync::Arc::new(NoopObserver));
        let runtime = cfg.runtime.clone();

        Ok(Self {
            state,
            llm,
            tool_executor,
            observer,
            runtime,
            config: cfg,
        })
    }

    /// 执行一次任务，直到完成或达到迭代上限。
    #[instrument(skip_all, fields(agent_id = %self.state.agent_id))]
    pub async fn run(&mut self, task: impl Into<String>) -> Result<AgentOutcome> {
        let result = self.run_inner(task.into()).await;

        if self.state.owns_sandbox
            && let Some(rt) = &self.runtime
            && let Some(sb) = &self.state.sandbox
        {
            let _ = rt.destroy_sandbox(&sb.workspace_id).await;
        }

        result
    }

    async fn run_inner(&mut self, task_text: String) -> Result<AgentOutcome> {
        self.state.task = task_text.clone();
        self.state.add_message(MessageRole::User, task_text.clone());
        self.observer
            .on_message(MessageRole::User, &task_text, self.state.iteration);

        // 初始化 sandbox（若提供 runtime）
        if let Some(rt) = &self.runtime {
            if self.state.sandbox.is_none() {
                let info = rt.create_sandbox().await?;
                rt.register_agent(&self.state.agent_id, &info).await?;
                self.state.sandbox = Some(info);
                self.state.owns_sandbox = true;
            } else if let Some(info) = &self.state.sandbox {
                // 已有 sandbox，确保在远端注册当前代理
                rt.register_agent(&self.state.agent_id, info).await?;
            }
        }

        while self.state.iteration < self.state.max_iterations {
            // 先处理外部消息，不计入迭代
            let mut pending_initial = bus_drain(&self.state.agent_id);
            if self.state.waiting {
                if pending_initial.is_empty() {
                    pending_initial = bus_wait_for_message(&self.state.agent_id).await;
                }
                self.state.waiting = false;
            }
            if !pending_initial.is_empty() {
                for msg in pending_initial {
                    self.state.add_message(MessageRole::User, msg.clone());
                    self.observer
                        .on_message(MessageRole::User, &msg, self.state.iteration);
                }
                // 外部消息抵达后继续下一轮迭代
            }

            // 再次 drain，确保不遗漏
            for msg in bus_drain(&self.state.agent_id) {
                self.state.add_message(MessageRole::User, msg.clone());
                self.observer
                    .on_message(MessageRole::User, &msg, self.state.iteration);
            }

            self.state.iteration += 1;
            let iter_start = std::time::Instant::now();

            let history = self.state.messages.clone();
            let resp = self.llm.chat(&history).await?;

            route_inter_agent_messages(&resp.content, &self.state.agent_id);

            let cleaned = strip_inter_agent_blocks(&resp.content);
            self.state
                .add_message(MessageRole::Assistant, cleaned.clone());
            self.observer
                .on_message(MessageRole::Assistant, &cleaned, self.state.iteration);

            for call in resp.tool_invocations {
                if call.name == "wait_for_message" {
                    self.state.waiting = true;
                    let result = ToolExecResult {
                        message: "waiting_for_message".to_string(),
                        should_finish: false,
                    };
                    self.state.add_message(MessageRole::Tool, "<tool_result><tool_name>wait_for_message</tool_name><result>waiting</result></tool_result>");
                    self.observer.on_tool(&call, &result, self.state.iteration);
                    continue;
                }

                if call.name == "agent_spawn" || call.name == "create_agent" {
                    let child_task = call
                        .args
                        .get("task")
                        .cloned()
                        .unwrap_or_else(|| "子任务".to_string());
                    let child_iters = call
                        .args
                        .get("max_iterations")
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(self.state.max_iterations.saturating_sub(1));
                    let child_id = self.spawn_child_detached(
                        child_task.clone(),
                        child_iters,
                        self.state.agent_id.clone(),
                        self.state.sandbox.clone(),
                    );
                    let child_outcome = format!("已创建子代理 {child_id} 处理任务: {child_task}");
                    let result = ToolExecResult {
                        message: child_outcome.clone(),
                        should_finish: false,
                    };
                    self.state.add_message(
                        MessageRole::Tool,
                        format!("<tool_result><tool_name>agent_spawn</tool_name><result>{}</result></tool_result>", escape_xml(&child_outcome)),
                    );
                    self.observer.on_tool(&call, &result, self.state.iteration);
                    continue;
                }

                if call.name == "send_message_to_agent" {
                    if let Some(target) = call.args.get("target_agent_id") {
                        let payload = build_inter_agent_message(
                            &self.state.agent_id,
                            target,
                            call.args.get("message").cloned().unwrap_or_default(),
                            call.args.get("message_type").cloned(),
                            call.args.get("priority").cloned(),
                        );
                        bus_send(target, payload.clone());
                        let result = ToolExecResult {
                            message: format!("已向 {target} 发送消息"),
                            should_finish: false,
                        };
                        self.state.add_message(
                            MessageRole::Tool,
                            format!(
                                "<tool_result><tool_name>send_message_to_agent</tool_name><result>{}</result></tool_result>",
                                escape_xml(&payload)
                            ),
                        );
                        self.observer.on_tool(&call, &result, self.state.iteration);
                    } else {
                        let result = ToolExecResult {
                            message: "缺少 target_agent_id".to_string(),
                            should_finish: false,
                        };
                        self.state.add_message(
                            MessageRole::Tool,
                            "<tool_result><tool_name>send_message_to_agent</tool_name><result>缺少 target_agent_id</result></tool_result>",
                        );
                        self.observer.on_tool(&call, &result, self.state.iteration);
                    }
                    continue;
                }

                let result = self.tool_executor.execute(&call, &mut self.state).await;
                let obs = format_tool_observation(&call.name, &result.message);
                if obs.images.is_empty() {
                    self.state.add_message(MessageRole::Tool, obs.text);
                } else {
                    self.state
                        .add_message_with_images(MessageRole::Tool, obs.text, obs.images);
                }
                self.observer.on_tool(&call, &result, self.state.iteration);
                if result.should_finish {
                    if let Some(parent) = &self.state.parent_agent_id {
                        let notice = format!(
                            "<inter_agent_message><sender><agent_id>{}</agent_id></sender><content>子代理任务完成，使用 {} 结束: {}</content></inter_agent_message>",
                            self.state.agent_id,
                            call.name,
                            escape_xml(&result.message)
                        );
                        bus_send(parent, notice);
                    }
                    self.state.completed = true;
                    let outcome = AgentOutcome::Completed;
                    self.observer.on_finish(&outcome, &self.state);
                    self.observer
                        .on_iteration_end(self.state.iteration, iter_start.elapsed().as_millis());
                    return Ok(outcome);
                }
            }

            self.observer
                .on_iteration_end(self.state.iteration, iter_start.elapsed().as_millis());

            if self.state.waiting {
                // 等待外部消息，不增加迭代
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        }

        self.state.completed = false;
        let outcome = AgentOutcome::HitIterationLimit;
        self.observer.on_finish(&outcome, &self.state);
        Ok(outcome)
    }

    fn spawn_child_detached(
        &self,
        task: String,
        max_iterations: usize,
        parent_id: String,
        sandbox: Option<crate::runtime::SandboxInfo>,
    ) -> String {
        let cfg = self.config.clone();
        let tool_executor = self.tool_executor.clone();
        let observer = self.observer.clone();
        let runtime = self.runtime.clone();
        let child_id = format!("agent_{}", uuid::Uuid::new_v4().simple());
        let child_id_clone = child_id.clone();
        let parent_clone = parent_id.clone();

        spawn(async move {
            let mut child = match Agent::new(AgentConfig {
                max_iterations,
                llm: cfg.llm.clone(),
                tool_executor: Some(tool_executor),
                observer: Some(observer),
                runtime: runtime.clone(),
            }) {
                Ok(a) => a,
                Err(e) => {
                    bus_send(&parent_clone, format!("子代理构建失败: {e}"));
                    return;
                }
            };
            child.state.agent_id = child_id_clone.clone();
            child.state.parent_agent_id = Some(parent_clone.clone());
            if let Some(sb) = sandbox.clone() {
                child.state.sandbox = Some(sb);
                child.state.owns_sandbox = false;
            }
            let outcome = child.run(task.clone()).await;
            match outcome {
                Ok(o) => bus_send(
                    &parent_clone,
                    format!(
                        "<inter_agent_message><sender><agent_id>{}</agent_id></sender><content>子代理完成: {:?}</content></inter_agent_message>",
                        child_id_clone, o
                    ),
                ),
                Err(e) => bus_send(
                    &parent_clone,
                    format!(
                        "<inter_agent_message><sender><agent_id>{}</agent_id></sender><content>子代理失败: {}</content></inter_agent_message>",
                        child_id_clone, e
                    ),
                ),
            }
        });

        child_id
    }

    pub fn state(&self) -> &AgentState {
        &self.state
    }
}

/// 工具输出：文本 + 可选截图。
struct ToolObservation {
    text: String,
    images: Vec<String>,
}

/// 将工具输出封装为 XML，并截断超长内容，截图作为图像消息返回。
fn format_tool_observation(tool_name: &str, raw: &str) -> ToolObservation {
    let mut images = Vec::new();
    let mut body = raw.to_string();

    if let Ok(mut v) = serde_json::from_str::<Value>(raw) {
        if let Some(obj) = v.as_object_mut()
            && let Some(s) = obj.remove("screenshot")
            && let Some(b64) = s.as_str()
        {
            images.push(format!("data:image/png;base64,{b64}"));
            obj.insert(
                "screenshot".to_string(),
                Value::String("[image extracted]".to_string()),
            );
        }
        body = v.to_string();
    }

    const MAX_LEN: usize = 8000;
    let display = if body.len() > MAX_LEN {
        let head = &body[..3000];
        let tail = &body[body.len().saturating_sub(3000)..];
        format!("{head}\n... [middle truncated] ...\n{tail}")
    } else {
        body
    };

    let escaped = escape_xml(&display);
    let mut text = String::with_capacity(escaped.len() + 128);
    text.push_str("<tool_result>\n<tool_name>");
    text.push_str(&escape_xml(tool_name));
    text.push_str("</tool_name>\n<result>");
    text.push_str(&escaped);
    text.push_str("</result>\n</tool_result>");

    ToolObservation { text, images }
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('\"', "&quot;")
        .replace('\'', "&apos;")
}

/// 去除 inter_agent_message/agent_identity 等内部块，避免污染对话。
fn strip_inter_agent_blocks(content: &str) -> String {
    let patterns = [
        r"(?is)<inter_agent_message>.*?</inter_agent_message>",
        r"(?is)<agent_identity>.*?</agent_identity>",
        r"(?is)<agent_completion_report>.*?</agent_completion_report>",
    ];
    let mut out = content.to_string();
    for p in &patterns {
        let re = Regex::new(p).unwrap();
        out = re.replace_all(&out, "").to_string();
    }
    out.trim().to_string()
}

fn extract_inter_agent_messages(content: &str) -> Vec<String> {
    let re = Regex::new(r"(?is)<inter_agent_message>(.*?)</inter_agent_message>").unwrap();
    re.captures_iter(content)
        .filter_map(|c| c.get(1))
        .map(|m| m.as_str().trim().to_string())
        .collect()
}

/// 将 inter_agent_message 按目标代理路由；若找不到目标则忽略转发。
fn route_inter_agent_messages(content: &str, current_agent: &str) {
    let blocks = extract_inter_agent_messages(content);
    for block in blocks {
        let target = extract_target_agent_id(&block);
        if let Some(t) = target
            && t != current_agent
        {
            bus_send(
                &t,
                format!("<inter_agent_message>{}</inter_agent_message>", block),
            );
        }
    }
}

fn extract_target_agent_id(block: &str) -> Option<String> {
    // 优先 target_agent_id，再尝试 recipient.agent_id
    let re_target = Regex::new(r"(?is)<target_agent_id>(.*?)</target_agent_id>").unwrap();
    if let Some(cap) = re_target.captures(block).and_then(|c| c.get(1)) {
        let id = cap.as_str().trim();
        if !id.is_empty() {
            return Some(id.to_string());
        }
    }
    let re_recipient =
        Regex::new(r"(?is)<recipient>.*?<agent_id>(.*?)</agent_id>.*?</recipient>").unwrap();
    if let Some(cap) = re_recipient.captures(block).and_then(|c| c.get(1)) {
        let id = cap.as_str().trim();
        if !id.is_empty() {
            return Some(id.to_string());
        }
    }
    None
}

fn build_inter_agent_message(
    sender: &str,
    target: &str,
    content: String,
    msg_type: Option<String>,
    priority: Option<String>,
) -> String {
    format!(
        "<inter_agent_message>\
<recipient><agent_id>{target}</agent_id></recipient>\
<sender><agent_id>{sender}</agent_id></sender>\
<message_metadata><type>{}</type><priority>{}</priority></message_metadata>\
<content>{}</content>\
</inter_agent_message>",
        msg_type.unwrap_or_else(|| "information".to_string()),
        priority.unwrap_or_else(|| "normal".to_string()),
        escape_xml(&content)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::agent::ToolExecResult;
    use crate::llm::ToolInvocation;
    use crate::runtime::SandboxInfo;

    struct MockRuntime {
        created: AtomicUsize,
        destroyed: AtomicUsize,
    }

    impl MockRuntime {
        fn new() -> Self {
            Self {
                created: AtomicUsize::new(0),
                destroyed: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl Runtime for MockRuntime {
        async fn create_sandbox(&self) -> anyhow::Result<SandboxInfo> {
            self.created.fetch_add(1, Ordering::SeqCst);
            Ok(SandboxInfo {
                workspace_id: "mock-ws".to_string(),
                api_url: "http://localhost".to_string(),
                auth_token: "t".to_string(),
                tool_port: 0,
                caido_port: 0,
            })
        }

        async fn destroy_sandbox(&self, _workspace_id: &str) -> anyhow::Result<()> {
            self.destroyed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    struct FinishToolExec;

    #[async_trait::async_trait]
    impl ToolExecutor for FinishToolExec {
        async fn execute(
            &self,
            invocation: &ToolInvocation,
            state: &mut AgentState,
        ) -> ToolExecResult {
            if invocation.name == "finish_scan" {
                state.completed = true;
                ToolExecResult {
                    message: "done".to_string(),
                    should_finish: true,
                }
            } else {
                ToolExecResult {
                    message: "noop".to_string(),
                    should_finish: false,
                }
            }
        }
    }

    #[tokio::test]
    async fn destroys_sandbox_after_run() {
        let runtime = Arc::new(MockRuntime::new());
        let tool_exec = Arc::new(FinishToolExec);

        let mut agent = Agent::new(AgentConfig {
            max_iterations: 0, // 跳过 LLM 调用，专注生命周期
            llm: LlmConfig {
                model: "gpt-mock".to_string(),
                base_url: "http://localhost".to_string(),
                api_key: None,
                timeout: std::time::Duration::from_secs(5),
                enable_prompt_cache: false,
                agent_name: None,
                prompt_modules: Vec::new(),
                max_messages: 10,
                max_chars: 10_000,
                max_retries: 1,
                agent_id: None,
            },
            tool_executor: Some(tool_exec),
            observer: None,
            runtime: Some(runtime.clone()),
        })
        .unwrap();

        let outcome = agent.run("do it").await.unwrap();
        assert!(matches!(outcome, AgentOutcome::HitIterationLimit));
        assert_eq!(runtime.created.load(Ordering::SeqCst), 1);
        assert_eq!(runtime.destroyed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn format_tool_strips_screenshot_and_truncates() {
        let msg = r#"{"screenshot":"AAAAABASE64","detail":"ok"}"#;
        let out = format_tool_observation("browser", msg);
        assert!(out.text.contains("<tool_result>"));
        assert!(out.text.contains("browser"));
        assert!(!out.text.contains("AAAAABASE64"));
        assert!(out.text.contains("[image extracted]"));
        assert_eq!(out.images.len(), 1);
    }

    #[test]
    fn format_tool_truncates_long_output() {
        let long = "a".repeat(20_000);
        let out = format_tool_observation("terminal", &long);
        assert!(out.text.contains("... [middle truncated] ..."));
        assert!(out.text.len() < 9000);
    }

    struct CountingObserver {
        ends: AtomicUsize,
    }

    impl CountingObserver {
        fn new() -> Self {
            Self {
                ends: AtomicUsize::new(0),
            }
        }
    }

    impl AgentObserver for CountingObserver {
        fn on_message(&self, _role: MessageRole, _content: &str, _iteration: usize) {}
        fn on_tool(
            &self,
            _invocation: &crate::llm::ToolInvocation,
            _result: &ToolExecResult,
            _iteration: usize,
        ) {
        }
        fn on_finish(&self, _outcome: &AgentOutcome, _state: &AgentState) {}
        fn on_iteration_end(&self, _iteration: usize, _duration_ms: u128) {
            self.ends.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn iteration_end_not_duplicated_on_limit() {
        let runtime = Arc::new(MockRuntime::new());
        let observer = Arc::new(CountingObserver::new());
        let tool_exec = Arc::new(FinishToolExec); // never called because llm returns no tools

        let app = axum::Router::new().route(
            "/chat/completions",
            axum::routing::post(|| async {
                axum::Json(serde_json::json!({
                    "choices": [{
                        "message": { "content": "idle" }
                    }]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app.into_make_service()).await {
                eprintln!("mock server error: {e}");
            }
        });

        let mut agent = Agent::new(AgentConfig {
            max_iterations: 1,
            llm: LlmConfig {
                model: "gpt-mock".to_string(),
                base_url: format!("http://{}", addr),
                api_key: None,
                timeout: std::time::Duration::from_secs(5),
                enable_prompt_cache: false,
                agent_name: None,
                prompt_modules: Vec::new(),
                max_messages: 10,
                max_chars: 10_000,
                max_retries: 1,
                agent_id: None,
            },
            tool_executor: Some(tool_exec),
            observer: Some(observer.clone()),
            runtime: Some(runtime.clone()),
        })
        .unwrap();

        let outcome = agent.run("noop").await.unwrap();
        assert!(matches!(outcome, AgentOutcome::HitIterationLimit));
        assert_eq!(observer.ends.load(Ordering::SeqCst), 1);

        handle.abort();
    }

    #[tokio::test]
    async fn wait_for_message_does_not_burn_iterations_and_wakes_on_bus() {
        use axum::{Json, Router, routing::post};
        use serde_json::json;
        use std::sync::atomic::AtomicUsize;
        use tokio::time::sleep;

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let app = Router::new().route(
            "/chat/completions",
            post(|| async {
                let idx = CALLS.fetch_add(1, Ordering::SeqCst);
                let payload = if idx == 0 {
                    json!({
                        "choices": [{
                            "message": { "content": "<function=wait_for_message></function>" }
                        }]
                    })
                } else {
                    json!({
                        "choices": [{
                            "message": { "content": "<function=finish_scan><parameter=scan_completed>true</parameter></function>" }
                        }]
                    })
                };
                Json(payload)
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app.into_make_service()).await {
                eprintln!("mock server error: {e}");
            }
        });

        let tool_exec = Arc::new(FinishToolExec);
        let mut agent = Agent::new(AgentConfig {
            max_iterations: 5,
            llm: LlmConfig {
                model: "gpt-mock".to_string(),
                base_url: format!("http://{}", addr),
                api_key: None,
                timeout: std::time::Duration::from_secs(5),
                enable_prompt_cache: false,
                agent_name: None,
                prompt_modules: Vec::new(),
                max_messages: 10,
                max_chars: 10_000,
                max_retries: 1,
                agent_id: None,
            },
            tool_executor: Some(tool_exec),
            observer: None,
            runtime: None,
        })
        .unwrap();

        // 模拟外部消息在 50ms 后送达
        let target = agent.state.agent_id.clone();
        tokio::spawn(async move {
            sleep(Duration::from_millis(50)).await;
            bus_send(
                &target,
                "<inter_agent_message><content>external</content></inter_agent_message>"
                    .to_string(),
            );
        });

        let outcome = agent.run("root task").await.unwrap();
        assert!(matches!(outcome, AgentOutcome::Completed));
        assert_eq!(agent.state.iteration, 2);

        handle.abort();
    }

    struct CountingRuntime {
        created: AtomicUsize,
        registered: AtomicUsize,
        destroyed: AtomicUsize,
    }

    impl CountingRuntime {
        fn new() -> Self {
            Self {
                created: AtomicUsize::new(0),
                registered: AtomicUsize::new(0),
                destroyed: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl Runtime for CountingRuntime {
        async fn create_sandbox(&self) -> anyhow::Result<SandboxInfo> {
            self.created.fetch_add(1, Ordering::SeqCst);
            Ok(SandboxInfo {
                workspace_id: "ws".into(),
                api_url: "http://localhost".into(),
                auth_token: "t".into(),
                tool_port: 0,
                caido_port: 0,
            })
        }

        async fn destroy_sandbox(&self, _workspace_id: &str) -> anyhow::Result<()> {
            self.destroyed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn register_agent(&self, _agent_id: &str, _info: &SandboxInfo) -> anyhow::Result<()> {
            self.registered.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn child代理共享sandbox并注册() {
        use axum::{Json, Router, routing::post};
        use serde_json::json;
        use tokio::sync::Mutex as AsyncMutex;

        // 根据最后一条 user 消息决定返回
        let router = Router::new().route(
            "/chat/completions",
            post({
                let state = std::sync::Arc::new(AsyncMutex::new(()));
                move |Json(body): Json<serde_json::Value>| {
                    let state = state.clone();
                    async move {
                        let _g = state.lock().await;
                        let messages = body.get("messages").and_then(|m| m.as_array()).cloned().unwrap_or_default();
                        let last = messages.last().and_then(|v| v.get("content")).and_then(|c| c.as_str()).unwrap_or_default();
                        let content = if last.contains("root task") {
                            "<function=create_agent><parameter=task>子任务</parameter><parameter=name>child</parameter></function>"
                        } else {
                            "<function=finish_scan><parameter=scan_completed>true</parameter></function>"
                        };
                        Json(json!({
                            "choices": [{
                                "message": { "content": content }
                            }]
                        }))
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, router.into_make_service()).await {
                eprintln!("mock server error: {e}");
            }
        });

        let runtime = Arc::new(CountingRuntime::new());
        let tool_exec = Arc::new(FinishToolExec);
        let mut agent = Agent::new(AgentConfig {
            max_iterations: 5,
            llm: LlmConfig {
                model: "gpt-mock".to_string(),
                base_url: format!("http://{}", addr),
                api_key: None,
                timeout: std::time::Duration::from_secs(5),
                enable_prompt_cache: false,
                agent_name: None,
                prompt_modules: Vec::new(),
                max_messages: 20,
                max_chars: 20_000,
                max_retries: 1,
                agent_id: None,
            },
            tool_executor: Some(tool_exec),
            observer: None,
            runtime: Some(runtime.clone()),
        })
        .unwrap();

        let outcome = agent.run("root task").await.unwrap();
        assert!(matches!(outcome, AgentOutcome::Completed));
        assert_eq!(runtime.created.load(Ordering::SeqCst), 1);
        assert_eq!(runtime.registered.load(Ordering::SeqCst), 2);
        assert_eq!(runtime.destroyed.load(Ordering::SeqCst), 1);

        server.abort();
    }

    #[tokio::test]
    async fn inter_agent_message_routes_to_target() {
        let payload = "<inter_agent_message><recipient><agent_id>agent_target</agent_id></recipient><sender><agent_id>agent_src</agent_id></sender><content>hi</content></inter_agent_message>";
        route_inter_agent_messages(payload, "agent_src");
        let target_msgs = bus_drain("agent_target");
        assert_eq!(target_msgs.len(), 1);
        assert!(target_msgs[0].contains("agent_target"));
        let self_msgs = bus_drain("agent_src");
        assert!(self_msgs.is_empty());
    }
}
