use globset::{GlobBuilder, GlobMatcher};
use parking_lot::Mutex;
use regex::Regex;
use std::fs;
use std::io::Read;
use walkdir::WalkDir;

use async_trait::async_trait;

use crate::agent::{AgentState, ToolExecResult, ToolExecutor};
use crate::llm::ToolInvocation;

#[derive(Default)]
struct LocalStore {
    notes: Vec<String>,
    reports: Vec<String>,
}

/// 本地工具执行器：提供最小可用的功能，避免 LLM 工具调用报错。
pub struct LocalToolExecutor {
    store: Mutex<LocalStore>,
}

impl LocalToolExecutor {
    pub fn new() -> Self {
        Self {
            store: Mutex::new(LocalStore::default()),
        }
    }
}

impl Default for LocalToolExecutor {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolExecutor for LocalToolExecutor {
    async fn execute(&self, invocation: &ToolInvocation, state: &mut AgentState) -> ToolExecResult {
        match invocation.name.as_str() {
            // 完成类工具
            "finish_scan" | "agent_finish" => {
                state.completed = true;
                ToolExecResult {
                    message: "{\"status\":\"ok\",\"completed\":true}".to_string(),
                    should_finish: true,
                }
            }
            // 记录思考
            "think" => {
                let thought = invocation
                    .args
                    .get("thought")
                    .cloned()
                    .unwrap_or_else(|| "空想法".to_string());
                ToolExecResult {
                    message: format!("已记录想法: {}", thought),
                    should_finish: false,
                }
            }
            // 笔记
            "create_note" | "notes_add" => {
                let note = invocation
                    .args
                    .get("content")
                    .or_else(|| invocation.args.get("note"))
                    .cloned()
                    .unwrap_or_else(|| "空笔记".to_string());
                let mut store = self.store.lock();
                store.notes.push(note.clone());
                ToolExecResult {
                    message: format!("已创建笔记，共 {} 条", store.notes.len()),
                    should_finish: false,
                }
            }
            "list_notes" => {
                let store = self.store.lock();
                ToolExecResult {
                    message: format!("当前笔记数量: {}", store.notes.len()),
                    should_finish: false,
                }
            }
            // 报告
            "create_vulnerability_report" | "report_add" => {
                let title = invocation
                    .args
                    .get("title")
                    .cloned()
                    .unwrap_or_else(|| "未命名".to_string());
                let mut store = self.store.lock();
                store.reports.push(title.clone());
                ToolExecResult {
                    message: format!("报告已记录: {}", title),
                    should_finish: false,
                }
            }
            // 文件列表简化版
            "list_files" => {
                let path = invocation
                    .args
                    .get("path")
                    .cloned()
                    .unwrap_or_else(|| ".".to_string());
                ToolExecResult {
                    message: list_dir_brief(&path),
                    should_finish: false,
                }
            }
            // 搜索文件占位
            "search_files" => {
                let path = invocation
                    .args
                    .get("path")
                    .cloned()
                    .unwrap_or_else(|| ".".to_string());
                let pattern = invocation
                    .args
                    .get("file_pattern")
                    .cloned()
                    .unwrap_or_else(|| "*".to_string());
                let regex = invocation
                    .args
                    .get("regex")
                    .cloned()
                    .unwrap_or_else(|| ".*".to_string());
                let msg = search_files_brief(&path, &pattern, &regex);
                ToolExecResult {
                    message: msg,
                    should_finish: false,
                }
            }
            "str_replace_editor" => {
                let path = invocation
                    .args
                    .get("path")
                    .cloned()
                    .unwrap_or_else(|| "".to_string());
                let command = invocation
                    .args
                    .get("command")
                    .cloned()
                    .unwrap_or_else(|| "view".to_string());
                let old_str = invocation.args.get("old_str").cloned();
                let new_str = invocation.args.get("new_str").cloned();
                let view_range = invocation.args.get("view_range").cloned();
                let message = handle_file_edit(&path, &command, old_str, new_str, view_range);
                ToolExecResult {
                    message,
                    should_finish: false,
                }
            }
            other => ToolExecResult {
                message: format!("工具 {} 暂未实现", other),
                should_finish: false,
            },
        }
    }
}

fn list_dir_brief(path: &str) -> String {
    match fs::read_dir(path) {
        Ok(entries) => {
            let mut names: Vec<String> = entries
                .filter_map(|e| e.ok())
                .take(200)
                .map(|e| {
                    let mut n = e.file_name().to_string_lossy().to_string();
                    if let Ok(ft) = e.file_type()
                        && ft.is_dir()
                    {
                        n.push('/');
                    }
                    n
                })
                .collect();
            names.sort();
            format!("{} 项: {}", names.len(), names.join(", "))
        }
        Err(e) => format!("读取目录失败: {}", e),
    }
}

fn build_glob(pattern: &str) -> Option<GlobMatcher> {
    GlobBuilder::new(pattern)
        .literal_separator(true)
        .build()
        .ok()
        .map(|g| g.compile_matcher())
}

fn search_files_brief(path: &str, pattern: &str, regex_pat: &str) -> String {
    let matcher = match build_glob(pattern) {
        Some(m) => m,
        None => return "无效的 file_pattern".to_string(),
    };
    let re = match Regex::new(regex_pat) {
        Ok(r) => r,
        Err(e) => return format!("无效的正则: {e}"),
    };

    let mut hits: Vec<String> = Vec::new();
    for entry in WalkDir::new(path)
        .max_depth(4)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let file_path = entry.path();
        let file_str = file_path.to_string_lossy();
        if !matcher.is_match(&*file_str) {
            continue;
        }

        let mut buf = String::new();
        if let Ok(mut f) = fs::File::open(file_path)
            && f.read_to_string(&mut buf).is_ok()
            && re.is_match(&buf)
        {
            hits.push(file_str.to_string());
        }
        if hits.len() >= 50 {
            break;
        }
    }

    if hits.is_empty() {
        "未找到匹配".to_string()
    } else {
        format!("匹配 {} 项: {}", hits.len(), hits.join(", "))
    }
}

fn handle_file_edit(
    path: &str,
    command: &str,
    old_str: Option<String>,
    new_str: Option<String>,
    view_range: Option<String>,
) -> String {
    if path.is_empty() {
        return "path 不能为空".to_string();
    }
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => return format!("读取文件失败: {}", e),
    };

    if command == "view" || command.is_empty() {
        if let Some(r) = view_range {
            let parts: Vec<&str> = r.split(',').collect();
            if parts.len() == 2
                && let (Ok(start), Ok(end)) = (
                    parts[0].trim().parse::<usize>(),
                    parts[1].trim().parse::<usize>(),
                )
            {
                let lines: Vec<&str> = content.lines().collect();
                let start = start.min(lines.len());
                let end = end.min(lines.len());
                let slice = &lines[start..end];
                return slice.join("\n");
            }
        }
        return content;
    }

    if command == "replace" {
        if let (Some(old), Some(newv)) = (old_str, new_str) {
            let replaced = content.replace(&old, &newv);
            if let Err(e) = fs::write(path, replaced) {
                return format!("写入失败: {}", e);
            }
            return "替换完成".to_string();
        }
        return "缺少 old_str/new_str".to_string();
    }

    "不支持的命令".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentState;
    use std::collections::BTreeMap;

    #[test]
    fn finish_sets_flag() {
        let exec = LocalToolExecutor::new();
        let mut state = AgentState::new_root();
        let inv = ToolInvocation {
            name: "finish_scan".to_string(),
            args: BTreeMap::new(),
        };
        let rt = tokio::runtime::Runtime::new().unwrap();
        let res = rt.block_on(exec.execute(&inv, &mut state));
        assert!(res.should_finish);
        assert!(state.completed);
    }
}
