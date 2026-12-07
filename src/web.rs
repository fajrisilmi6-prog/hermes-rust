//! Web tools: search via DuckDuckGo HTML endpoint, extract page text
//! by stripping tags. No JS rendering (that stays in the browser
//! automation unit — deliberately out of scope for the 1.8 GiB host).

fn http_get(url: &str, timeout_secs: u64) -> Result<(u16, String), String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .user_agent("hermes-rust/0.1 (+web tools)")
        .build()
        .new_agent();
    match agent.get(url).call() {
        Ok(resp) => {
            let status = resp.status().as_u16();
            let body = resp
                .into_body()
                .read_to_string()
                .map_err(|e| format!("read failed: {}", e))?;
            Ok((status, body))
        }
        Err(ureq::Error::StatusCode(code)) => Ok((code, String::new())),
        Err(e) => Err(format!("request failed: {}", e)),
    }
}

/// Decode the small set of HTML entities DDG returns.
fn decode_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&#x2F;", "/")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
}

/// Strip tags (and script/style bodies) and collapse whitespace;
/// used for both search snippets and article extraction. Handles
/// multi-byte UTF-8 by advancing on char boundaries.
pub fn strip_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut i = 0usize;
    while i < html.len() {
        let rest = &html[i..];
        if rest.starts_with("<!--") {
            match rest.find("-->") {
                Some(end) => {
                    i += end + 3;
                    continue;
                }
                None => break,
            }
        }
        if rest.starts_with("<script") || rest.starts_with("<style") {
            let close = if rest.starts_with("<script") {
                "</script>"
            } else {
                "</style>"
            };
            match rest.find(close) {
                Some(end) => {
                    i += end + close.len();
                    out.push(' ');
                    continue;
                }
                None => break,
            }
        }
        let c = rest.chars().next().unwrap_or('\0');
        if c == '<' {
            match rest.find('>') {
                Some(end) => {
                    i += end + 1;
                    out.push(' ');
                    continue;
                }
                None => break,
            }
        }
        out.push(c);
        i += c.len_utf8();
    }
    let decoded = decode_entities(&out);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_attr(tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{}=\"", attr);
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// Parse a DuckDuckGo html results page into (title, url, snippet).
pub fn parse_ddg_html(html: &str) -> Vec<(String, String, String)> {
    let mut results = Vec::new();
    let mut rest = html;
    while let Some(pos) = rest.find("<a") {
        let after = &rest[pos..];
        let tag_end = match after.find('>') {
            Some(e) => e,
            None => break,
        };
        let tag = &after[..=tag_end];
        if tag.contains("result__a") {
            if let Some(href) = extract_attr(tag, "href") {
                let url = if let Some(u) = href.find("uddg=") {
                    let tail = &href[u + 5..];
                    let enc = tail.split('&').next().unwrap_or("");
                    percent_decode(enc)
                } else {
                    href.clone()
                };
                let text_start = tag_end + 1;
                let text_end = after[text_start..]
                    .find("</a>")
                    .map(|e| text_start + e)
                    .unwrap_or(after.len());
                let title = strip_html(&after[text_start..text_end]);
                let snippet_from = text_end + 4;
                let remaining = if snippet_from <= after.len() {
                    &after[snippet_from..]
                } else {
                    ""
                };
                let snippet = match remaining.find("result__snippet") {
                    Some(sp) => {
                        let seg = &remaining[sp..];
                        match seg.find('>') {
                            Some(gt) => {
                                let inner = &seg[gt + 1..];
                                let end = inner.find("</a>").unwrap_or(inner.len());
                                strip_html(&inner[..end])
                            }
                            None => String::new(),
                        }
                    }
                    None => String::new(),
                };
                if !title.is_empty() {
                    results.push((title, url, snippet));
                }
            }
        }
        rest = &after[tag_end + 1..];
    }
    results
}

/// GET a URL; returns (status, body) text.
pub fn http_get_text(url: &str) -> Result<(u16, String), String> {
    http_get(url, 30)
}

/// DuckDuckGo search; returns a compact text digest.
pub fn web_search(query: &str, limit: usize) -> String {
    let url = format!("https://html.duckduckgo.com/html/?q={}", urlencode(query));
    match http_get(&url, 20) {
        Ok((status, body)) => {
            if status != 200 {
                return format!("search failed: HTTP {}", status);
            }
            let results = parse_ddg_html(&body);
            if results.is_empty() {
                return "no results".to_string();
            }
            let mut out = String::new();
            for (i, (title, link, snippet)) in results.iter().take(limit).enumerate() {
                out.push_str(&format!("{}. {}\n   {}\n", i + 1, title, link));
                if !snippet.is_empty() {
                    out.push_str(&format!("   {}\n", snippet));
                }
            }
            out.trim_end().to_string()
        }
        Err(e) => format!("search error: {}", e),
    }
}

/// Fetch a page and return its readable text (capped).
pub fn web_extract(url: &str, char_limit: usize) -> String {
    match http_get(url, 30) {
        Ok((status, body)) => {
            if status != 200 {
                return format!("extract failed: HTTP {}", status);
            }
            let text = strip_html(&body);
            if text.chars().count() > char_limit {
                text.chars().take(char_limit).collect::<String>() + "\n[truncated]"
            } else {
                text
            }
        }
        Err(e) => format!("extract error: {}", e),
    }
}
