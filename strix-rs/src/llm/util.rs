//! 零散工具函数，保持逻辑简洁。

use regex::Regex;
use std::{borrow::Cow, collections::BTreeMap, sync::LazyLock};

use super::types::ToolInvocation;

static FN_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<function=([^>]+)>\s*(.*?)\s*</function>").unwrap());
static PARAM_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<parameter=([^>]+)>(.*?)</parameter>").unwrap());

/// 从 LLM 输出里提取工具调用 XML。
pub fn parse_tool_invocations(content: &str) -> Vec<ToolInvocation> {
    let content = truncate_to_first_function(content);
    let content = fix_stopword(&content);
    let content = content.as_ref();

    let mut calls = Vec::new();
    for caps in FN_REGEX.captures_iter(content) {
        let name = caps
            .get(1)
            .map(|m| m.as_str().trim().to_string())
            .unwrap_or_default();
        let body = caps.get(2).map(|m| m.as_str()).unwrap_or("");

        let mut args = BTreeMap::new();
        for pc in PARAM_REGEX.captures_iter(body) {
            let key = pc
                .get(1)
                .map(|m| m.as_str().trim().to_string())
                .unwrap_or_default();
            let raw_val = pc.get(2).map(|m| m.as_str().trim()).unwrap_or("");
            let val = html_unescape(raw_val);
            args.insert(key, val);
        }

        if !name.is_empty() {
            calls.push(ToolInvocation { name, args });
        }
    }
    calls
}

fn html_unescape(input: &str) -> String {
    // 不用额外依赖，够用即可。
    input
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

/// 若只有一个函数且被 stop 截断，则补全闭合标签。
fn fix_stopword(content: &str) -> Cow<'_, str> {
    if !content.contains("<function=") {
        return Cow::Borrowed(content);
    }
    let count = content.matches("<function=").count();
    if count != 1 {
        return Cow::Borrowed(content);
    }

    if content.trim_end().ends_with("</function>") {
        return Cow::Borrowed(content);
    }

    if content.trim_end().ends_with("</") {
        let mut s = content.to_owned();
        if s.ends_with("</") {
            s.push_str("function>");
        }
        return Cow::Owned(s);
    }

    let mut s = String::with_capacity(content.len() + 12);
    s.push_str(content);
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s.push_str("</function>");
    Cow::Owned(s)
}

/// 保留首个函数调用，避免多函数串联导致解析偏移。
fn truncate_to_first_function(content: &str) -> Cow<'_, str> {
    if !content.contains("<function=") {
        return Cow::Borrowed(content);
    }
    let mut positions = content.match_indices("<function=").map(|(i, _)| i);
    let first = match positions.next() {
        Some(p) => p,
        None => return Cow::Borrowed(content),
    };
    if let Some(second) = positions.next() {
        return Cow::Owned(content[..second].trim_end().to_string());
    }
    // 只有一个，保持原样
    let trimmed_front = content[first..].trim_start();
    if trimmed_front.as_ptr() == content.as_ptr() {
        Cow::Borrowed(content)
    } else {
        Cow::Owned(trimmed_front.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_call() {
        let out = parse_tool_invocations(
            "<function=foo>\n<parameter=a>1</parameter>\n<parameter=b>bar</parameter>\n</function>",
        );
        assert_eq!(out.len(), 1);
        let call = &out[0];
        assert_eq!(call.name, "foo");
        assert_eq!(call.args.get("a").unwrap(), "1");
        assert_eq!(call.args.get("b").unwrap(), "bar");
    }

    #[test]
    fn fix_stopword_appends_missing_close() {
        let out = parse_tool_invocations(
            "<function=finish_scan>\n<parameter=scan_completed>true</parameter>",
        );
        assert_eq!(out.len(), 1);
        let call = &out[0];
        assert_eq!(call.name, "finish_scan");
        assert_eq!(call.args.get("scan_completed").unwrap(), "true");
    }

    #[test]
    fn truncate_ignores_second_function() {
        let out = parse_tool_invocations(
            "<function=one><parameter=a>1</parameter></function><function=two><parameter=b>2</parameter></function>",
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "one");
    }
}
