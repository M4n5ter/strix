use super::{Runtime, SandboxInfo};
use async_trait::async_trait;
use bollard::exec::{CreateExecOptions, StartExecOptions};
use bollard::models::{ContainerCreateBody, HostConfig, Mount, MountTypeEnum, PortBinding};
use bollard::query_parameters::{
    CreateContainerOptions, CreateImageOptions, RemoveContainerOptions, StartContainerOptions,
    UploadToContainerOptions,
};
use bollard::{Docker, body_full};
use bytes::Bytes;
use futures_util::TryStreamExt;
use std::collections::HashMap;
use std::path::Path;
use tar::Builder;

pub struct DockerRuntime {
    client: Docker,
    image: String,
    workdir: String,
    auth_token: String,
}

impl DockerRuntime {
    pub fn new() -> anyhow::Result<Self> {
        let client = Docker::connect_with_local_defaults()?;
        let image = std::env::var("STRIX_IMAGE")
            .unwrap_or_else(|_| "ghcr.io/usestrix/strix-sandbox:0.1.10".to_string());
        let workdir = std::env::var("STRIX_WORKDIR").unwrap_or_else(|_| {
            std::env::current_dir()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| "/tmp".to_string())
        });
        let auth_token = uuid::Uuid::new_v4().simple().to_string();
        Ok(Self {
            client,
            image,
            workdir,
            auth_token,
        })
    }

    async fn ensure_image(&self) -> anyhow::Result<()> {
        let opts = CreateImageOptions {
            from_image: Some(self.image.clone()),
            ..Default::default()
        };
        let mut stream = self.client.create_image(Some(opts), None, None);
        while let Some(_progress) = stream.try_next().await? {}
        Ok(())
    }

    fn random_port() -> u16 {
        30000 + (fastrand::u16(..10000))
    }

    async fn create_container(&self, caido_port: u16, tool_port: u16) -> anyhow::Result<String> {
        let mut port_bindings: HashMap<String, Option<Vec<PortBinding>>> = HashMap::new();
        port_bindings.insert(
            format!("{caido_port}/tcp"),
            Some(vec![PortBinding {
                host_ip: Some("0.0.0.0".into()),
                host_port: Some(caido_port.to_string()),
            }]),
        );
        port_bindings.insert(
            format!("{tool_port}/tcp"),
            Some(vec![PortBinding {
                host_ip: Some("0.0.0.0".into()),
                host_port: Some(tool_port.to_string()),
            }]),
        );

        let host_config = HostConfig {
            port_bindings: Some(port_bindings),
            mounts: Some(vec![Mount {
                target: Some("/workspace".to_string()),
                source: Some(self.workdir.clone()),
                typ: Some(MountTypeEnum::BIND),
                ..Default::default()
            }]),
            ..Default::default()
        };

        let options = CreateContainerOptions {
            name: Some(format!("strix-scan-{tool_port}")),
            ..Default::default()
        };

        let config = ContainerCreateBody {
            image: Some(self.image.clone()),
            tty: Some(true),
            env: Some(vec![
                format!("CAIDO_PORT={caido_port}"),
                format!("TOOL_SERVER_PORT={tool_port}"),
            ]),
            host_config: Some(host_config),
            ..Default::default()
        };

        let resp = self.client.create_container(Some(options), config).await?;
        Ok(resp.id)
    }

    async fn copy_workspace(&self, container_id: &str) -> anyhow::Result<()> {
        let path = Path::new(&self.workdir);
        if !path.exists() || !path.is_dir() {
            return Ok(());
        }

        let mut ar = Vec::new();
        {
            let mut builder = Builder::new(&mut ar);
            builder.append_dir_all(".", path)?;
            builder.finish()?;
        }
        let opts = UploadToContainerOptions {
            path: "/workspace".to_string(),
            ..Default::default()
        };
        self.client
            .upload_to_container(container_id, Some(opts), body_full(Bytes::from(ar)))
            .await?;
        Ok(())
    }
}

#[async_trait]
impl Runtime for DockerRuntime {
    async fn create_sandbox(&self) -> anyhow::Result<SandboxInfo> {
        self.ensure_image().await?;

        let caido_port = Self::random_port();
        let tool_port = Self::random_port();

        let id = self.create_container(caido_port, tool_port).await?;
        let _ = self.copy_workspace(&id).await;

        self.client
            .start_container(&id, Some(StartContainerOptions { detach_keys: None }))
            .await?;

        // 启动 tool_server（简化版，不检查结果）
        let cmd = format!(
            "STRIX_SANDBOX_MODE=true CAIDO_PORT={caido_port} TOOL_SERVER_PORT={tool_port} \
             TOOL_SERVER_TOKEN={} poetry run python strix/runtime/tool_server.py --token {} --host 0.0.0.0 --port {tool_port} &",
            self.auth_token, self.auth_token
        );

        let exec = self
            .client
            .create_exec(
                &id,
                CreateExecOptions {
                    attach_stderr: Some(false),
                    attach_stdout: Some(false),
                    cmd: Some(vec!["/bin/bash", "-lc", &cmd]),
                    ..Default::default()
                },
            )
            .await?;

        let _ = self
            .client
            .start_exec(
                &exec.id,
                Some(StartExecOptions {
                    detach: true,
                    ..Default::default()
                }),
            )
            .await;

        // 简单健康检查
        let api_url = format!("http://127.0.0.1:{tool_port}");
        let health_url = format!("{api_url}/health");
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(3))
            .build()?;
        for _ in 0..10 {
            if let Ok(resp) = client.get(&health_url).send().await
                && resp.status().is_success()
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        }

        let api_url = format!("http://127.0.0.1:{tool_port}");

        Ok(SandboxInfo {
            workspace_id: id,
            api_url,
            auth_token: self.auth_token.clone(),
            tool_port,
            caido_port,
        })
    }

    async fn destroy_sandbox(&self, workspace_id: &str) -> anyhow::Result<()> {
        let options = RemoveContainerOptions {
            v: true,
            force: true,
            link: false,
        };
        let _ = self
            .client
            .remove_container(workspace_id, Some(options))
            .await;
        Ok(())
    }

    async fn register_agent(&self, agent_id: &str, info: &SandboxInfo) -> anyhow::Result<()> {
        let url = format!("{}/register_agent", info.api_url);
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()?;
        let resp = client
            .post(url)
            .bearer_auth(&info.auth_token)
            .json(&serde_json::json!({ "agent_id": agent_id }))
            .send()
            .await?;
        if !resp.status().is_success() {
            anyhow::bail!("register_agent failed: {}", resp.status());
        }
        Ok(())
    }
}
