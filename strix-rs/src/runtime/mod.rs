//! Runtime 抽象：未来接入 Docker/Axum 工具服务器。

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

pub mod docker;
pub mod env;
pub fn default_runtime() -> Box<dyn Runtime> {
    match docker::DockerRuntime::new() {
        Ok(rt) => Box::new(rt),
        Err(e) => {
            tracing::error!(
                "Docker runtime 初始化失败: {}。核心工具(浏览器/终端/python等)不可用，任务将中止。",
                e
            );
            Box::new(UnavailableRuntime {
                reason: "Docker unavailable".to_string(),
            })
        }
    }
}

/// 根据环境决定是否启用 runtime：
/// - STRIX_SANDBOX_MODE=true 时复用容器内已存在的 tool_server（EnvRuntime）。
/// - 其他场景下尝试拉起 Docker runtime。
pub fn runtime_from_env() -> Option<Box<dyn Runtime>> {
    if std::env::var("STRIX_SANDBOX_MODE")
        .map(|v| v.to_lowercase() == "true")
        .unwrap_or(false)
    {
        match env::EnvRuntime::from_env() {
            Ok(rt) => Some(Box::new(rt)),
            Err(e) => {
                tracing::error!("沙箱 runtime 初始化失败: {e}");
                Some(Box::new(UnavailableRuntime {
                    reason: format!("env runtime unavailable: {e}"),
                }))
            }
        }
    } else {
        Some(default_runtime())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxInfo {
    pub workspace_id: String,
    pub api_url: String,
    pub auth_token: String,
    pub tool_port: u16,
    pub caido_port: u16,
}

#[async_trait]
pub trait Runtime: Send + Sync {
    async fn create_sandbox(&self) -> anyhow::Result<SandboxInfo>;
    async fn destroy_sandbox(&self, _workspace_id: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn register_agent(&self, _agent_id: &str, _info: &SandboxInfo) -> anyhow::Result<()> {
        Ok(())
    }
}

/// 占位 runtime，用于编译。
pub struct NoopRuntime;

#[async_trait]
impl Runtime for NoopRuntime {
    async fn create_sandbox(&self) -> anyhow::Result<SandboxInfo> {
        Ok(SandboxInfo {
            workspace_id: "noop".to_string(),
            api_url: "http://localhost".to_string(),
            auth_token: "noop".to_string(),
            tool_port: 0,
            caido_port: 0,
        })
    }
}

/// 用于显式传达“不可用”状态的占位 runtime。
pub struct UnavailableRuntime {
    pub reason: String,
}

#[async_trait]
impl Runtime for UnavailableRuntime {
    async fn create_sandbox(&self) -> anyhow::Result<SandboxInfo> {
        anyhow::bail!("sandbox 不可用: {}", self.reason);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_uses_env_in_sandbox_mode() {
        let prev_mode = std::env::var("STRIX_SANDBOX_MODE").ok();
        let prev_port = std::env::var("TOOL_SERVER_PORT").ok();
        let prev_caido = std::env::var("CAIDO_PORT").ok();
        let prev_token = std::env::var("TOOL_SERVER_TOKEN").ok();

        unsafe {
            std::env::set_var("STRIX_SANDBOX_MODE", "true");
            std::env::set_var("TOOL_SERVER_PORT", "7001");
            std::env::set_var("CAIDO_PORT", "9001");
            std::env::set_var("TOOL_SERVER_TOKEN", "tok");
        }

        let rt = runtime_from_env();
        assert!(rt.is_some());

        unsafe {
            if let Some(p) = prev_mode {
                std::env::set_var("STRIX_SANDBOX_MODE", p);
            } else {
                std::env::remove_var("STRIX_SANDBOX_MODE");
            }
            if let Some(p) = prev_port {
                std::env::set_var("TOOL_SERVER_PORT", p);
            } else {
                std::env::remove_var("TOOL_SERVER_PORT");
            }
            if let Some(p) = prev_caido {
                std::env::set_var("CAIDO_PORT", p);
            } else {
                std::env::remove_var("CAIDO_PORT");
            }
            if let Some(p) = prev_token {
                std::env::set_var("TOOL_SERVER_TOKEN", p);
            } else {
                std::env::remove_var("TOOL_SERVER_TOKEN");
            }
        }
    }
}
