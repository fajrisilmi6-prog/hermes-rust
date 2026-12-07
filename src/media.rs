//! Media tools via the local 9Router OpenAI-compatible API:
//! vision (image_url data URI), STT (/v1/audio/transcriptions,
//! hand-built multipart), TTS (/v1/audio/speech -> mp3 file).
//! All local HTTP to 127.0.0.1 — no external calls, no heavy deps.

use serde_json::{json, Value};
use std::io::Read;

const MIME_BY_EXT: [(&str, &str); 6] = [
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("webp", "image/webp"),
    ("bmp", "image/bmp"),
];

fn b64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        out.push(TABLE[(b[0] >> 2) as usize] as char);
        out.push(TABLE[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b[2] & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Test-visible alias for the base64 encoder.
#[cfg(test)]
pub fn b64_for_test(data: &[u8]) -> String {
    b64_encode(data)
}

fn mime_for(path: &str) -> &'static str {
    let ext = path.rsplit('.').next().unwrap_or("").to_lowercase();
    for (e, m) in MIME_BY_EXT.iter() {
        if *e == ext {
            return m;
        }
    }
    "image/png"
}

fn api_base() -> String {
    if let Ok(v) = std::env::var("HERMES_RUST_BASE_URL") {
        let v = v.trim_end_matches('/');
        if !v.is_empty() {
            return v.to_string();
        }
    }
    "http://127.0.0.1:20128/v1".to_string()
}

fn api_key() -> String {
    if let Ok(k) = std::env::var("HERMES_RUST_API_KEY") {
        if !k.is_empty() {
            return k;
        }
    }
    let home = crate::agent::home_dir_pub();
    // The key that actually works lives in .env under the provider
    // key_env name; fall back to the common names.
    for name in ["AGY_API_KEY", "OPENAI_API_KEY", "API_KEY"] {
        if let Some(k) = crate::agent::dotenv_key(&home, name) {
            return k;
        }
    }
    String::new()
}

/// Analyze an image with a vision-capable model (default AGY).
pub fn vision_analyze(image_path: &str, question: &str) -> String {
    let data = match std::fs::read(image_path) {
        Ok(d) => d,
        Err(e) => return format!("error reading {}: {}", image_path, e),
    };
    if data.len() > 8 * 1024 * 1024 {
        return "error: image larger than 8 MiB".to_string();
    }
    let model = std::env::var("HERMES_RUST_VISION_MODEL").unwrap_or_else(|_| "AGY".to_string());
    let uri = format!("data:{};base64,{}", mime_for(image_path), b64_encode(&data));
    let body = json!({
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": uri}}
            ]
        }],
        "max_tokens": 800
    });
    let url = format!("{}/chat/completions", api_base());
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(120)))
        .build()
        .new_agent();
    let key = api_key();
    let resp = agent
        .post(&url)
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {}", key))
        .send(body.to_string().as_bytes());
    match resp {
        Ok(r) => {
            let text = r.into_body().read_to_string().unwrap_or_default();
            match serde_json::from_str::<Value>(&text) {
                Ok(v) => v
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("message"))
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("vision: unexpected response: {}", text)),
                Err(_) => format!("vision: bad json ({} bytes)", text.len()),
            }
        }
        Err(ureq::Error::StatusCode(code)) => format!("vision failed: HTTP {}", code),
        Err(e) => format!("vision error: {}", e),
    }
}

/// Transcribe an audio file via /v1/audio/transcriptions (multipart).
pub fn speech_to_text(audio_path: &str) -> String {
    let data = match std::fs::read(audio_path) {
        Ok(d) => d,
        Err(e) => return format!("error reading {}: {}", audio_path, e),
    };
    if data.len() > 25 * 1024 * 1024 {
        return "error: audio larger than 25 MiB".to_string();
    }
    let fname = std::path::Path::new(audio_path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string());
    let boundary = "----hermesrustboundary7f3a9c1e";
    let mut body: Vec<u8> = Vec::with_capacity(data.len() + 512);
    body.extend_from_slice(
        format!(
            "--{}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{}\"\r\nContent-Type: application/octet-stream\r\n\r\n",
            boundary, fname
        )
        .as_bytes(),
    );
    body.extend_from_slice(&data);
    body.extend_from_slice(
        format!(
            "\r\n--{}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--{}--\r\n",
            boundary, boundary
        )
        .as_bytes(),
    );
    let url = format!("{}/audio/transcriptions", api_base());
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(180)))
        .build()
        .new_agent();
    let key = api_key();
    let resp = agent
        .post(&url)
        .header(
            "content-type",
            format!("multipart/form-data; boundary={}", boundary),
        )
        .header("authorization", format!("Bearer {}", key))
        .send(&body[..]);
    match resp {
        Ok(r) => {
            let text = r.into_body().read_to_string().unwrap_or_default();
            match serde_json::from_str::<Value>(&text) {
                Ok(v) => v
                    .get("text")
                    .and_then(|t| t.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("transcription: unexpected: {}", text)),
                Err(_) => format!("transcription: bad json ({} bytes)", text.len()),
            }
        }
        Err(ureq::Error::StatusCode(code)) => format!("transcription failed: HTTP {}", code),
        Err(e) => format!("transcription error: {}", e),
    }
}

/// Synthesize speech to an mp3 file via /v1/audio/speech.
pub fn text_to_speech(text: &str, out_path: &str) -> String {
    let body = json!({
        "model": "tts-1",
        "input": text,
        "voice": "alloy",
        "response_format": "mp3"
    });
    let url = format!("{}/audio/speech", api_base());
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(120)))
        .build()
        .new_agent();
    let key = api_key();
    let resp = agent
        .post(&url)
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {}", key))
        .send(body.to_string().as_bytes());
    match resp {
        Ok(r) => {
            let mut bytes = Vec::new();
            let mut reader = r.into_body().into_reader();
            match reader.read_to_end(&mut bytes) {
                Ok(_) => match std::fs::write(out_path, &bytes) {
                    Ok(()) => format!("wrote {} bytes of mp3 to {}", bytes.len(), out_path),
                    Err(e) => format!("error writing {}: {}", out_path, e),
                },
                Err(e) => format!("error reading audio: {}", e),
            }
        }
        Err(ureq::Error::StatusCode(code)) => format!("tts failed: HTTP {}", code),
        Err(e) => format!("tts error: {}", e),
    }
}
