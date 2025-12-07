use async_trait::async_trait;
use reqwest::Client;
use tracing::warn;

use crate::agent::{AgentState, ToolExecResult, ToolExecutor};
use crate::llm::ToolInvocation;
use crate::tools::LocalToolExecutor;

/// 组合执行器：优先调用 sandbox tool_server，失败则回退本地。
pub struct HybridToolExecutor {
    local: LocalToolExecutor,
    http: Client,
}

impl HybridToolExecutor {
    pub fn new() -> Self {
        Self {
            local: LocalToolExecutor::new(),
            http: Client::builder().build().unwrap(),
        }
    }
}

impl Default for HybridToolExecutor {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolExecutor for HybridToolExecutor {
    async fn execute(&self, invocation: &ToolInvocation, state: &mut AgentState) -> ToolExecResult {
        let mut remote_err: Option<String> = None;

        if let Some(sandbox) = &state.sandbox {
            match execute_remote(&self.http, invocation, state, sandbox).await {
                Ok(res) => return res,
                Err(e) => {
                    let msg = format!("远程工具失败: {e}");
                    warn!(error = %msg, "远程工具调用失败，改用本地工具执行");
                    remote_err = Some(msg);
                }
            }
        }

        let mut local_res = self.local.execute(invocation, state).await;
        if let Some(err) = remote_err {
            local_res.message = format!("{err}；本地结果: {}", local_res.message);
        }
        local_res
    }
}

async fn execute_remote(
    http: &Client,
    invocation: &ToolInvocation,
    state: &AgentState,
    sandbox: &crate::runtime::SandboxInfo,
) -> anyhow::Result<ToolExecResult> {
    let url = format!("{}/execute", sandbox.api_url);
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::AUTHORIZATION,
        format!("Bearer {}", sandbox.auth_token).parse()?,
    );

    let body = serde_json::json!({
        "agent_id": state.agent_id,
        "tool_name": invocation.name,
        "kwargs": invocation.args,
    });

    let resp = http.post(url).headers(headers).json(&body).send().await?;
    if !resp.status().is_success() {
        anyhow::bail!("HTTP {}", resp.status());
    }
    let value: serde_json::Value = resp.json().await?;
    if let Some(err) = value.get("error").and_then(|v| v.as_str()) {
        anyhow::bail!(err.to_string());
    }
    let result_val = value
        .get("result")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let should_finish = infer_should_finish(&invocation.name, &result_val);
    let msg = if result_val.is_null() {
        "OK".to_string()
    } else {
        result_val.to_string()
    };

    Ok(ToolExecResult {
        message: msg,
        should_finish,
    })
}

fn infer_should_finish(tool_name: &str, result_val: &serde_json::Value) -> bool {
    match tool_name {
        "finish_scan" => {
            if let Some(obj) = result_val.as_object()
                && let Some(flag) = obj.get("scan_completed").and_then(|v| v.as_bool())
            {
                return flag;
            }
            result_val.as_bool().unwrap_or(false)
        }
        "agent_finish" => {
            if let Some(obj) = result_val.as_object()
                && let Some(flag) = obj.get("agent_completed").and_then(|v| v.as_bool())
            {
                return flag;
            }
            result_val.as_bool().unwrap_or(false)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::infer_should_finish;
    use serde_json::json;

    #[test]
    fn finish_scan_respects_flag() {
        assert!(infer_should_finish(
            "finish_scan",
            &json!({"scan_completed": true})
        ));
        assert!(!infer_should_finish(
            "finish_scan",
            &json!({"scan_completed": false})
        ));
        assert!(infer_should_finish("finish_scan", &json!(true)));
    }

    #[test]
    fn agent_finish_respects_flag() {
        assert!(infer_should_finish(
            "agent_finish",
            &json!({"agent_completed": true})
        ));
        assert!(!infer_should_finish("agent_finish", &json!(false)));
    }
}
