use super::{Runtime, SandboxInfo};

use async_trait::async_trait;
use reqwest::Client;
use std::time::Duration;

/// 基于现有沙箱环境变量的轻量 Runtime，避免在容器内重复拉起 Docker。
pub struct EnvRuntime {
    api_url: String,
    auth_token: String,
    tool_port: u16,
    caido_port: u16,
    workspace_id: String,
}

impl EnvRuntime {
    /// 从环境变量构造 runtime，缺少关键参数时返回错误。
    pub fn from_env() -> anyhow::Result<Self> {
        Self::from_reader(|k| std::env::var(k).ok())
    }

    /// 便于测试的注入式构造。
    fn from_reader<F>(mut get: F) -> anyhow::Result<Self>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let tool_port = get("TOOL_SERVER_PORT")
            .ok_or_else(|| anyhow::anyhow!("TOOL_SERVER_PORT 未设置"))?
            .parse::<u16>()
            .map_err(|_| anyhow::anyhow!("TOOL_SERVER_PORT 非法"))?;

        let caido_port = get("CAIDO_PORT")
            .ok_or_else(|| anyhow::anyhow!("CAIDO_PORT 未设置"))?
            .parse::<u16>()
            .map_err(|_| anyhow::anyhow!("CAIDO_PORT 非法"))?;

        let auth_token = get("TOOL_SERVER_TOKEN")
            .or_else(|| get("STRIX_SANDBOX_TOKEN"))
            .ok_or_else(|| anyhow::anyhow!("TOOL_SERVER_TOKEN 未设置"))?;

        let api_url =
            get("TOOL_SERVER_URL").unwrap_or_else(|| format!("http://127.0.0.1:{tool_port}"));

        let workspace_id = get("STRIX_WORKSPACE_ID")
            .or_else(|| get("HOSTNAME"))
            .unwrap_or_else(|| "sandbox".to_string());

        Ok(Self {
            api_url,
            auth_token,
            tool_port,
            caido_port,
            workspace_id,
        })
    }
}

#[async_trait]
impl Runtime for EnvRuntime {
    async fn create_sandbox(&self) -> anyhow::Result<SandboxInfo> {
        Ok(SandboxInfo {
            workspace_id: self.workspace_id.clone(),
            api_url: self.api_url.clone(),
            auth_token: self.auth_token.clone(),
            tool_port: self.tool_port,
            caido_port: self.caido_port,
        })
    }

    async fn register_agent(&self, agent_id: &str, info: &SandboxInfo) -> anyhow::Result<()> {
        let url = format!("{}/register_agent", info.api_url);
        let client = Client::builder().timeout(Duration::from_secs(5)).build()?;

        let resp = client
            .post(url)
            .bearer_auth(&info.auth_token)
            .json(&serde_json::json!({ "agent_id": agent_id }))
            .send()
            .await?;

        if !resp.status().is_success() {
            anyhow::bail!("register_agent 失败: {}", resp.status());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_runtime_from_reader_requires_ports_and_token() {
        let builder = EnvRuntime::from_reader(|_| None);
        assert!(builder.is_err());

        let builder = EnvRuntime::from_reader(|key| match key {
            "TOOL_SERVER_PORT" => Some("7000".to_string()),
            "CAIDO_PORT" => Some("9000".to_string()),
            _ => None,
        });
        assert!(builder.is_err());
    }

    #[test]
    fn env_runtime_from_reader_builds_info() {
        let rt = EnvRuntime::from_reader(|key| match key {
            "TOOL_SERVER_PORT" => Some("7123".to_string()),
            "CAIDO_PORT" => Some("8456".to_string()),
            "TOOL_SERVER_TOKEN" => Some("tok".to_string()),
            "STRIX_WORKSPACE_ID" => Some("ws-1".to_string()),
            _ => None,
        })
        .expect("should build runtime");

        let info = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(rt.create_sandbox())
            .unwrap();

        assert_eq!(info.tool_port, 7123);
        assert_eq!(info.caido_port, 8456);
        assert_eq!(info.api_url, "http://127.0.0.1:7123");
        assert_eq!(info.auth_token, "tok");
        assert_eq!(info.workspace_id, "ws-1");
    }
}
