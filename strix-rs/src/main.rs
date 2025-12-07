//! 简易 CLI：无头运行一次任务，输出 JSON。

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

use strix_rs::{
    LlmConfig,
    agent::{Agent, AgentConfig, AgentObserver, AgentOutcome, AgentState, ToolExecResult},
    runtime_from_env,
    llm::ToolInvocation,
    tools::HybridToolExecutor,
};

#[derive(Parser, Debug)]
#[command(name = "strix-rs", version, about = "Strix Rust headless agent")]
struct Cli {
    /// 要执行的任务描述
    #[arg(long)]
    task: String,
    /// 模型名称，默认环境变量 STRIX_LLM
    #[arg(long)]
    model: Option<String>,
    /// OpenAI 兼容 base url
    #[arg(long, value_name = "URL")]
    base_url: Option<String>,
    /// API key
    #[arg(long, value_name = "KEY")]
    api_key: Option<String>,
    /// 加载的提示模块，可多次传入
    #[arg(long = "module", short = 'm', value_name = "NAME")]
    prompt_modules: Vec<String>,
    /// 最大消息数
    #[arg(long, value_name = "N")]
    max_messages: Option<usize>,
    /// 请求字符上限
    #[arg(long, value_name = "N")]
    max_chars: Option<usize>,
    /// 日志级别
    #[arg(long, value_name = "LEVEL", default_value = "info")]
    log_level: String,
    /// 输出 JSONL 轨迹
    #[arg(long)]
    trace_json: bool,
}

struct JsonlObserver {
    enabled: bool,
}

impl AgentObserver for JsonlObserver {
    fn on_message(&self, role: strix_rs::MessageRole, content: &str, iteration: usize) {
        if !self.enabled {
            return;
        }
        let payload = serde_json::json!({
            "event": "message",
            "role": role,
            "content": content,
            "iteration": iteration,
        });
        println!("{payload}");
    }

    fn on_tool(&self, invocation: &ToolInvocation, result: &ToolExecResult, iteration: usize) {
        if !self.enabled {
            return;
        }
        let payload = serde_json::json!({
            "event": "tool",
            "name": invocation.name,
            "args": invocation.args,
            "result": result.message,
            "should_finish": result.should_finish,
            "iteration": iteration,
        });
        println!("{payload}");
    }

    fn on_finish(&self, outcome: &AgentOutcome, state: &AgentState) {
        if !self.enabled {
            return;
        }
        let payload = serde_json::json!({
            "event": "finish",
            "outcome": match outcome {
                AgentOutcome::Completed => "completed",
                AgentOutcome::HitIterationLimit => "hit_iteration_limit",
            },
            "iterations": state.iteration,
            "completed": state.completed,
        });
        println!("{payload}");
    }

    fn on_iteration_end(&self, iteration: usize, duration_ms: u128) {
        if !self.enabled {
            return;
        }
        let payload = serde_json::json!({
            "event": "iteration_end",
            "iteration": iteration,
            "duration_ms": duration_ms,
        });
        println!("{payload}");
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let default_level = cli.log_level.clone();
    let env_level = std::env::var("RUST_LOG").unwrap_or_else(|_| default_level.clone());
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(env_level))
        .add_directive(
            default_level
                .parse()
                .unwrap_or_else(|_| "info".parse().unwrap()),
        );
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let mut llm_conf = LlmConfig::default();
    if let Some(model) = cli.model {
        llm_conf.model = model;
    }
    if let Some(url) = cli.base_url {
        llm_conf.base_url = url;
    }
    if let Some(key) = cli.api_key {
        llm_conf.api_key = Some(key);
    }
    if !cli.prompt_modules.is_empty() {
        llm_conf.prompt_modules = cli.prompt_modules.clone();
    }
    if let Some(m) = cli.max_messages {
        llm_conf.max_messages = m;
    }
    if let Some(c) = cli.max_chars {
        llm_conf.max_chars = c;
    }

    let observer = std::sync::Arc::new(JsonlObserver {
        enabled: cli.trace_json,
    });

    let cfg = AgentConfig {
        llm: llm_conf,
        tool_executor: Some(std::sync::Arc::new(HybridToolExecutor::new())),
        observer: Some(observer),
        runtime: runtime_from_env().map(|b| b.into()),
        ..AgentConfig::default()
    };

    let mut agent = Agent::new(cfg)?;
    let outcome = agent.run(cli.task).await?;

    let result = serde_json::json!({
        "outcome": match outcome {
            AgentOutcome::Completed => "completed",
            AgentOutcome::HitIterationLimit => "hit_iteration_limit",
        },
        "agent_id": agent.state().agent_id,
        "iterations": agent.state().iteration,
        "completed": agent.state().completed,
    });

    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
