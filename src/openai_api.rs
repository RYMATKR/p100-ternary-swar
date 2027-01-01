use crate::constrained::OutputConstraint;
use crate::sampling::SamplingParams;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// サーバー設定 & <think> モード定義
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkMode {
    /// 生成された <think>...</think> をそのまま content に素通しする（既定・既存互換）
    Passthrough,
    /// <think>...</think> を reasoning_content へ分離し、本回答のみ content に返す
    Split,
    /// <think>...</think> ブロックを除去して本回答のみ content に返す
    Strip,
}

impl ThinkMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "passthrough" | "raw" | "keep" => Some(Self::Passthrough),
            "split" | "separate" | "reasoning" => Some(Self::Split),
            "strip" | "remove" | "drop" => Some(Self::Strip),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Passthrough => "passthrough",
            Self::Split => "split",
            Self::Strip => "strip",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    Qwen35,
    MuseGlimmer,
}

#[derive(Debug, Clone)]
pub struct ApiServerConfig {
    pub model_name: String,
    pub chat_template: ChatTemplateKind,
    pub max_ctx: usize,
    pub planes: u32,
    pub sparse_budget: usize,
    pub speculative: bool,
    pub eagle_enabled: bool,
    pub eagle_thresh: f32,
    pub default_enable_thinking: bool,
    pub default_think_mode: ThinkMode,
    /// 既定の思考トークン上限（None = 無制限、上限到達で本文生成へ強制移行）
    pub default_max_thinking_tokens: Option<usize>,
    /// 実行中 1 件を除いた最大待機キュー長（超過時は 429 Too Many Requests）
    pub max_queue: usize,
    /// キュー待機タイムアウト秒数（超過時は 503 Service Unavailable）
    pub queue_timeout_secs: u64,
    /// 1 リクエストの最大推論時間秒数（0 で無制限）
    pub request_timeout_secs: u64,
    /// モデルライセンス要件に応じた帰属表示（例: Loyal Puli 1.5 の NAL 第 10 条クレジット）
    pub model_attribution: Option<String>,
}

impl Default for ApiServerConfig {
    fn default() -> Self {
        Self {
            model_name: "ternary-bonsai-2.5-27b".to_string(),
            chat_template: ChatTemplateKind::Qwen35,
            max_ctx: 32768,
            planes: 3,
            sparse_budget: 0,
            speculative: false,
            eagle_enabled: false,
            eagle_thresh: 0.50,
            default_enable_thinking: false,
            default_think_mode: ThinkMode::Passthrough,
            default_max_thinking_tokens: None,
            max_queue: 8,
            queue_timeout_secs: 60,
            request_timeout_secs: 300,
            model_attribution: None,
        }
    }
}

// ---------------------------------------------------------------------------
// 推論バックエンド抽象化トレイト（実機 P100 とローカルモックで共通利用）
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub deadline: Option<Instant>,
    pub enable_thinking: bool,
    pub max_thinking_tokens: Option<usize>,
    pub constraint: Option<OutputConstraint>,
    pub has_tools: bool,
}

#[derive(Debug, Clone)]
pub struct BackendGenStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub cached_prefix_len: usize,
    pub timed_out: bool,
}

pub trait InferenceBackend: Send {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn cached_tokens_len(&self) -> usize;
    fn generate(
        &mut self,
        req: &GenerationRequest,
        on_piece: &mut dyn FnMut(&str) -> bool,
    ) -> Result<BackendGenStats, String>;
}

// ---------------------------------------------------------------------------
// FIFO 同時リクエスト直列化キュー & タイムアウト制御
// ---------------------------------------------------------------------------

struct QueueInner {
    active: bool,
    waiting: VecDeque<u64>,
    next_ticket: u64,
}

pub struct RequestQueue {
    inner: Mutex<QueueInner>,
    cv: Condvar,
    max_queue: usize,
    queue_timeout: Duration,
}

#[derive(Debug, Clone, Copy)]
pub struct QueueSnapshot {
    pub active: bool,
    pub waiting: usize,
    pub max_queue: usize,
}

#[derive(Debug, Clone)]
pub enum QueueError {
    Full { waiting: usize, max_queue: usize },
    Timeout { waited_secs: u64 },
    Cancelled,
}

pub struct QueuePermit<'a> {
    queue: &'a RequestQueue,
}

impl Drop for QueuePermit<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.queue.inner.lock() {
            g.active = false;
            self.queue.cv.notify_all();
        }
    }
}

impl RequestQueue {
    pub fn new(max_queue: usize, queue_timeout: Duration) -> Self {
        Self {
            inner: Mutex::new(QueueInner {
                active: false,
                waiting: VecDeque::new(),
                next_ticket: 1,
            }),
            cv: Condvar::new(),
            max_queue,
            queue_timeout,
        }
    }

    pub fn snapshot(&self) -> QueueSnapshot {
        match self.inner.lock() {
            Ok(g) => QueueSnapshot {
                active: g.active,
                waiting: g.waiting.len(),
                max_queue: self.max_queue,
            },
            Err(_) => QueueSnapshot {
                active: true,
                waiting: 0,
                max_queue: self.max_queue,
            },
        }
    }

    pub fn acquire(&self) -> Result<QueuePermit<'_>, QueueError> {
        self.acquire_with_cancel(|| false)
    }

    /// クライアント切断を 200ms 周期で監視しながら FIFO スロットを取得する
    pub fn acquire_with_cancel<F>(&self, mut is_cancelled: F) -> Result<QueuePermit<'_>, QueueError>
    where
        F: FnMut() -> bool,
    {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.active && guard.waiting.is_empty() {
            if is_cancelled() {
                return Err(QueueError::Cancelled);
            }
            guard.active = true;
            return Ok(QueuePermit { queue: self });
        }

        if guard.waiting.len() >= self.max_queue {
            return Err(QueueError::Full {
                waiting: guard.waiting.len(),
                max_queue: self.max_queue,
            });
        }

        let ticket = guard.next_ticket;
        guard.next_ticket = guard.next_ticket.wrapping_add(1);
        guard.waiting.push_back(ticket);

        let deadline = Instant::now() + self.queue_timeout;
        loop {
            if is_cancelled() {
                guard.waiting.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(QueueError::Cancelled);
            }

            if !guard.active && guard.waiting.front().copied() == Some(ticket) {
                guard.waiting.pop_front();
                guard.active = true;
                return Ok(QueuePermit { queue: self });
            }

            let now = Instant::now();
            if now >= deadline {
                guard.waiting.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(QueueError::Timeout {
                    waited_secs: self.queue_timeout.as_secs(),
                });
            }

            let wait_dur = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(200));
            let (new_guard, _) = self
                .cv
                .wait_timeout(guard, wait_dur)
                .unwrap_or_else(|e| e.into_inner());
            guard = new_guard;
        }
    }
}

// ---------------------------------------------------------------------------
// 共有アプリケーション状態
// ---------------------------------------------------------------------------

pub struct SharedApiApp<B: InferenceBackend> {
    pub cfg: ApiServerConfig,
    pub queue: RequestQueue,
    pub backend: Mutex<B>,
}

impl<B: InferenceBackend> SharedApiApp<B> {
    pub fn new(cfg: ApiServerConfig, backend: B) -> Self {
        let queue = RequestQueue::new(cfg.max_queue, Duration::from_secs(cfg.queue_timeout_secs));
        Self {
            cfg,
            queue,
            backend: Mutex::new(backend),
        }
    }
}

// ---------------------------------------------------------------------------
// OpenAI 互換 リクエスト / レスポンス型定義
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub think_mode: Option<String>,
    #[serde(default)]
    pub separate_thinking: Option<bool>,
    #[serde(default)]
    pub max_thinking_tokens: Option<usize>,
    #[serde(default)]
    pub thinking_budget: Option<usize>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub stop: Option<StopParam>,
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            StopParam::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default = "default_null_content")]
    pub content: MessageContent,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

fn default_null_content() -> MessageContent {
    MessageContent::Null
}

#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
    #[default]
    Null,
}

#[derive(Debug, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub text: Option<String>,
}

impl MessageContent {
    pub fn as_plain_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if p.kind.as_deref().unwrap_or("text") == "text" {
                        if let Some(t) = &p.text {
                            out.push_str(t);
                        }
                    }
                }
                out
            }
            MessageContent::Null => String::new(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct UsageInfo {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

// ---------------------------------------------------------------------------
// UTF-8 安全ストリーミングバッファ（日本語等のマルチバイト途中切れを防止）
// ---------------------------------------------------------------------------

pub struct Utf8StreamBuf {
    pending: Vec<u8>,
}

impl Default for Utf8StreamBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl Utf8StreamBuf {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(std::str::from_utf8(&self.pending[..valid_up_to]).unwrap());
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    self.pending.drain(..valid_up_to + err_len);
                } else {
                    self.pending.drain(..valid_up_to);
                }
                out
            }
        }
    }

    pub fn flush_remaining(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

// ---------------------------------------------------------------------------
// Stop Sequence スライディングフィルタ（SSE でストップ文字列の途中漏れを防止）
// ---------------------------------------------------------------------------

pub struct StopSequenceFilter {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
    hit_stop: bool,
}

impl StopSequenceFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
            hit_stop: false,
        }
    }

    pub fn hit_stop(&self) -> bool {
        self.hit_stop
    }

    /// 確定出力可能なテキストと、ストップ文字列にヒットしたか否かを返す
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.hit_stop {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }

        self.pending.push_str(piece);

        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(pos) = self.pending.find(st.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }

        if let Some(pos) = earliest {
            let emitted = self.pending[..pos].to_string();
            self.pending.clear();
            self.hit_stop = true;
            return (emitted, true);
        }

        // max_len - 1 バイトだけ末尾を保留（UTF-8 文字境界安全に調整）
        let keep = self.max_len.saturating_sub(1);
        if self.pending.len() > keep {
            let mut flush_end = self.pending.len() - keep;
            while flush_end > 0 && !self.pending.is_char_boundary(flush_end) {
                flush_end -= 1;
            }
            if flush_end > 0 {
                let emitted: String = self.pending.drain(..flush_end).collect();
                return (emitted, false);
            }
        }

        (String::new(), false)
    }

    pub fn flush(&mut self) -> String {
        if self.hit_stop || self.pending.is_empty() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

// ---------------------------------------------------------------------------
// <think>...</think> ストリーム対応フィルタ（Passthrough / Split / Strip）
// ---------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq, Eq)]
pub struct FilteredDelta {
    pub content: String,
    pub reasoning: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MgFilterState {
    InitialDetect,
    WaitHeader,
    InSelf,
    InUser,
    InTool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MgRecipientKind {
    Self_,
    User,
    Tool,
}

pub struct ThinkStreamFilter {
    mode: ThinkMode,
    template: ChatTemplateKind,
    in_think: bool,
    mg_state: MgFilterState,
    pending: String,
    trim_after_think: bool,
    tool_buf: String,
}

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const MG_EOM: &str = "<|eom|>";
const MG_MSG: &str = "<|message|>";
const MG_START: &str = "<|start|>";

fn trailing_partial_tag_len(s: &str, tag: &str) -> usize {
    let max_check = s.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if s.is_char_boundary(s.len() - len) && s.ends_with(&tag[..len]) {
            return len;
        }
    }
    0
}

fn is_prefix_of_or_starts_with(s: &str, target: &str) -> bool {
    if s.len() <= target.len() {
        target.starts_with(s)
    } else {
        s.starts_with(target)
    }
}

fn mg_header_kind(header: &str) -> MgRecipientKind {
    if let Some(pos) = header.rfind("to=") {
        let after = &header[pos + 3..];
        let recipient = after
            .split(|c: char| c.is_ascii_whitespace() || c == '<')
            .next()
            .unwrap_or("");
        match recipient {
            "self" => MgRecipientKind::Self_,
            "" | "user" | "commentary" => MgRecipientKind::User,
            _ => MgRecipientKind::Tool,
        }
    } else {
        MgRecipientKind::User
    }
}

impl ThinkStreamFilter {
    pub fn new(mode: ThinkMode) -> Self {
        Self::new_for_template(mode, ChatTemplateKind::Qwen35)
    }

    pub fn new_for_template(mode: ThinkMode, template: ChatTemplateKind) -> Self {
        Self {
            mode,
            template,
            in_think: false,
            mg_state: MgFilterState::InitialDetect,
            pending: String::new(),
            trim_after_think: false,
            tool_buf: String::new(),
        }
    }

    pub fn take_tool_raw(&mut self) -> String {
        std::mem::take(&mut self.tool_buf)
    }

    pub fn push(&mut self, piece: &str) -> FilteredDelta {
        if piece.is_empty() {
            return FilteredDelta::default();
        }
        if self.mode == ThinkMode::Passthrough {
            return FilteredDelta {
                content: piece.to_string(),
                reasoning: String::new(),
            };
        }

        match self.template {
            ChatTemplateKind::Qwen35 => self.push_qwen35(piece),
            ChatTemplateKind::MuseGlimmer => self.push_muse_glimmer(piece),
        }
    }

    fn push_qwen35(&mut self, piece: &str) -> FilteredDelta {
        self.pending.push_str(piece);
        let mut out = FilteredDelta::default();

        loop {
            if !self.in_think {
                if self.trim_after_think {
                    let trimmed = self.pending.trim_start_matches(['\n', '\r']);
                    let dropped = self.pending.len() - trimmed.len();
                    if dropped > 0 {
                        self.pending.drain(..dropped);
                    }
                    if !self.pending.is_empty() {
                        self.trim_after_think = false;
                    } else {
                        break;
                    }
                }

                if let Some(pos) = self.pending.find(OPEN_THINK) {
                    if pos > 0 {
                        out.content.push_str(&self.pending[..pos]);
                    }
                    self.pending.drain(..pos + OPEN_THINK.len());
                    self.in_think = true;
                    continue;
                }

                let keep = trailing_partial_tag_len(&self.pending, OPEN_THINK);
                let flush_end = self.pending.len() - keep;
                if flush_end > 0 {
                    out.content.push_str(&self.pending[..flush_end]);
                    self.pending.drain(..flush_end);
                }
                break;
            } else {
                if let Some(pos) = self.pending.find(CLOSE_THINK) {
                    if self.mode == ThinkMode::Split && pos > 0 {
                        out.reasoning.push_str(&self.pending[..pos]);
                    }
                    self.pending.drain(..pos + CLOSE_THINK.len());
                    self.in_think = false;
                    self.trim_after_think = true;
                    continue;
                }

                let keep = trailing_partial_tag_len(&self.pending, CLOSE_THINK);
                let flush_end = self.pending.len() - keep;
                if flush_end > 0 {
                    if self.mode == ThinkMode::Split {
                        out.reasoning.push_str(&self.pending[..flush_end]);
                    }
                    self.pending.drain(..flush_end);
                }
                break;
            }
        }

        out
    }

    fn push_muse_glimmer(&mut self, piece: &str) -> FilteredDelta {
        self.pending.push_str(piece);
        let mut out = FilteredDelta::default();

        loop {
            match self.mg_state {
                MgFilterState::InitialDetect => {
                    let rest = self.pending.strip_prefix(' ').unwrap_or(&self.pending);
                    if rest.is_empty() {
                        break;
                    }
                    let maybe_to = is_prefix_of_or_starts_with(rest, "to=");
                    let maybe_start = is_prefix_of_or_starts_with(rest, MG_START);
                    if !maybe_to && !maybe_start {
                        self.mg_state = MgFilterState::InUser;
                        continue;
                    }

                    if let Some(msg_pos_in_rest) = rest.find(MG_MSG) {
                        let lead = self.pending.len() - rest.len();
                        let header = rest[..msg_pos_in_rest].to_string();
                        self.pending.drain(..lead + msg_pos_in_rest + MG_MSG.len());
                        match mg_header_kind(&header) {
                            MgRecipientKind::Self_ => {
                                self.mg_state = MgFilterState::InSelf;
                            }
                            MgRecipientKind::Tool => {
                                if !self.tool_buf.is_empty() {
                                    self.tool_buf.push('\n');
                                }
                                self.mg_state = MgFilterState::InTool;
                            }
                            MgRecipientKind::User => {
                                self.mg_state = MgFilterState::InUser;
                                self.trim_after_think = true;
                            }
                        }
                        continue;
                    }

                    // 通常の文章（例: "to=..." の後に改行や巨大文字列）ならヘッダではない
                    let invalid_to = maybe_to && rest.len() > 3 && {
                        let after_eq = &rest[3..];
                        after_eq.contains('\n')
                            || after_eq.contains('\r')
                            || after_eq.len() > 64
                            || after_eq
                                .chars()
                                .take_while(|&c| c != '<')
                                .any(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.'))
                    };
                    let invalid_start = maybe_start
                        && (rest.contains('\n') || rest.contains('\r') || rest.len() > 96);
                    if invalid_to || invalid_start {
                        self.mg_state = MgFilterState::InUser;
                        continue;
                    }
                    break;
                }
                MgFilterState::WaitHeader => {
                    if let Some(pos) = self.pending.find(MG_MSG) {
                        let header = self.pending[..pos].to_string();
                        self.pending.drain(..pos + MG_MSG.len());
                        match mg_header_kind(&header) {
                            MgRecipientKind::Self_ => {
                                self.mg_state = MgFilterState::InSelf;
                            }
                            MgRecipientKind::Tool => {
                                if !self.tool_buf.is_empty() {
                                    self.tool_buf.push('\n');
                                }
                                self.mg_state = MgFilterState::InTool;
                            }
                            MgRecipientKind::User => {
                                self.mg_state = MgFilterState::InUser;
                                self.trim_after_think = true;
                            }
                        }
                        continue;
                    }
                    if self.pending.len() > 128 {
                        self.mg_state = MgFilterState::InUser;
                        continue;
                    }
                    break;
                }
                MgFilterState::InSelf => {
                    if let Some(pos) = self.pending.find(MG_EOM) {
                        if self.mode == ThinkMode::Split && pos > 0 {
                            out.reasoning.push_str(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + MG_EOM.len());
                        self.mg_state = MgFilterState::WaitHeader;
                        continue;
                    }

                    let keep = trailing_partial_tag_len(&self.pending, MG_EOM);
                    let flush_end = self.pending.len() - keep;
                    if flush_end > 0 {
                        if self.mode == ThinkMode::Split {
                            out.reasoning.push_str(&self.pending[..flush_end]);
                        }
                        self.pending.drain(..flush_end);
                    }
                    break;
                }
                MgFilterState::InTool => {
                    if let Some(pos) = self.pending.find(MG_EOM) {
                        if pos > 0 {
                            self.tool_buf.push_str(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + MG_EOM.len());
                        self.mg_state = MgFilterState::WaitHeader;
                        continue;
                    }
                    let keep = trailing_partial_tag_len(&self.pending, MG_EOM);
                    let flush_end = self.pending.len() - keep;
                    if flush_end > 0 {
                        self.tool_buf.push_str(&self.pending[..flush_end]);
                        self.pending.drain(..flush_end);
                    }
                    break;
                }
                MgFilterState::InUser => {
                    if self.trim_after_think {
                        let trimmed = self.pending.trim_start_matches(['\n', '\r']);
                        let dropped = self.pending.len() - trimmed.len();
                        if dropped > 0 {
                            self.pending.drain(..dropped);
                        }
                        if !self.pending.is_empty() {
                            self.trim_after_think = false;
                        } else {
                            break;
                        }
                    }

                    if let Some(pos) = self.pending.find(MG_EOM) {
                        if pos > 0 {
                            out.content.push_str(&self.pending[..pos]);
                        }
                        self.pending.drain(..pos + MG_EOM.len());
                        self.mg_state = MgFilterState::WaitHeader;
                        continue;
                    }

                    let keep = trailing_partial_tag_len(&self.pending, MG_EOM);
                    let flush_end = self.pending.len() - keep;
                    if flush_end > 0 {
                        out.content.push_str(&self.pending[..flush_end]);
                        self.pending.drain(..flush_end);
                    }
                    break;
                }
            }
        }

        out
    }

    pub fn flush(&mut self) -> FilteredDelta {
        if self.pending.is_empty() {
            return FilteredDelta::default();
        }
        let mut out = FilteredDelta::default();
        let rem = std::mem::take(&mut self.pending);
        match self.template {
            ChatTemplateKind::Qwen35 => {
                if self.in_think {
                    if self.mode == ThinkMode::Split {
                        out.reasoning = rem;
                    }
                } else if self.trim_after_think {
                    out.content = rem.trim_start_matches(['\n', '\r']).to_string();
                } else {
                    out.content = rem;
                }
            }
            ChatTemplateKind::MuseGlimmer => match self.mg_state {
                MgFilterState::InSelf => {
                    if self.mode == ThinkMode::Split {
                        out.reasoning = rem;
                    }
                }
                MgFilterState::InUser => {
                    if self.trim_after_think {
                        out.content = rem.trim_start_matches(['\n', '\r']).to_string();
                    } else {
                        out.content = rem;
                    }
                }
                MgFilterState::InitialDetect => {
                    // 未完の "to=self..." ヘッダだけで終わっていなければ通常テキストとして返す
                    let rest = rem.strip_prefix(' ').unwrap_or(&rem);
                    let looks_like_partial_header =
                        rest.starts_with("to=") || rest.starts_with(MG_START);
                    if !looks_like_partial_header {
                        out.content = rem;
                    }
                }
                MgFilterState::InTool => {
                    self.tool_buf.push_str(&rem);
                }
                MgFilterState::WaitHeader => {
                    // `<|eom|>` 直後の未完制御ヘッダは破棄
                }
            },
        }
        out
    }
}

// ---------------------------------------------------------------------------
// OpenAI 互換 Tools / Function Calling ヘルパー（Muse Glimmer 公式 <atem:*> & Qwen <tool_call>）
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

fn mg_esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn mg_esc_header(s: &str) -> String {
    mg_esc(s).replace('\r', " ").replace('\n', " ")
}

fn mg_esc_attr(s: &str) -> String {
    mg_esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn xml_unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn tool_choice_is_none(tool_choice: Option<&Value>) -> bool {
    matches!(tool_choice, Some(Value::String(s)) if s.eq_ignore_ascii_case("none"))
}

fn tool_choice_instruction(tool_choice: Option<&Value>) -> Option<String> {
    match tool_choice {
        Some(Value::String(s)) if s.eq_ignore_ascii_case("required") => Some(
            "You MUST call at least one of the available tools to answer this request. Do not respond directly to the user without calling a tool.".to_string(),
        ),
        Some(Value::Object(obj)) => {
            let fname = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| obj.get("name").and_then(|n| n.as_str()));
            fname.map(|n| {
                format!(
                    "You MUST call the tool function \"{}\" to answer this request.",
                    n
                )
            })
        }
        _ => None,
    }
}

fn extract_tool_fn_obj(tool: &Value) -> Option<(&str, String, Value)> {
    let f = tool.get("function").unwrap_or(tool);
    let name = f.get("name")?.as_str()?;
    let desc = f
        .get("description")
        .and_then(|d| d.as_str())
        .unwrap_or("")
        .to_string();
    let params = f.get("parameters").cloned().unwrap_or_else(|| json!({}));
    Some((name, desc, params))
}

fn render_mg_tool_defs(tools: &[Value]) -> String {
    let mut out = String::new();
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");
    out.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");

    for tool in tools {
        if let Some((name, desc, mut params)) = extract_tool_fn_obj(tool) {
            let p_str = if let Some(map) = params.as_object_mut() {
                if map.is_empty() {
                    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                        .to_string()
                } else {
                    if !map.contains_key("additionalProperties") {
                        map.insert("additionalProperties".to_string(), Value::Bool(false));
                    }
                    serde_json::to_string(&params).unwrap_or_else(|_| "{}".to_string())
                }
            } else {
                serde_json::to_string(&params).unwrap_or_else(|_| "{}".to_string())
            };
            let name_json = serde_json::to_string(name).unwrap_or_else(|_| format!("\"{}\"", name));
            let desc_json = serde_json::to_string(&desc).unwrap_or_else(|_| "\"\"".to_string());
            out.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                mg_esc(&name_json),
                mg_esc(&desc_json),
                mg_esc(&p_str)
            ));
        }
    }

    out.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_mg_valid_recipients(tools: Option<&[Value]>) -> String {
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if let Some(ts) = tools {
        if let Some(first_name) = ts
            .iter()
            .filter_map(extract_tool_fn_obj)
            .map(|(n, _, _)| n.to_string())
            .next()
        {
            recipients.push(format!("\"[func_name] (e.g., {})\"", mg_esc_header(&first_name)));
            out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }
    recipients.push("\"user\"".to_string());
    out.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n",
    );
    out.push_str(&format!("# Valid recipients: {}.", recipients.join(", ")));
    out
}

fn render_mg_atem_call(tc: &Value) -> Option<(String, String)> {
    let func = tc.get("function")?;
    let name = func.get("name")?.as_str()?.to_string();
    let args_val = match func.get("arguments") {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
        Some(v) => v.clone(),
        None => json!({}),
    };
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        mg_esc_attr(&name)
    );
    if let Some(map) = args_val.as_object() {
        for (k, v) in map {
            out.push_str(&format!("<atem:parameter name=\"{}\">", mg_esc_attr(k)));
            match v {
                Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Value::Null => out.push_str("null"),
                Value::String(s) => out.push_str(&mg_esc(s)),
                other => out.push_str(&mg_esc(&other.to_string())),
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Some((name, out))
}

fn lookup_param_type<'a>(tools: Option<&'a [Value]>, fn_name: &str, param_name: &str) -> Option<&'a str> {
    let ts = tools?;
    for tool in ts {
        let f = tool.get("function").unwrap_or(tool);
        if f.get("name").and_then(|n| n.as_str()) == Some(fn_name) {
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|pr| pr.get(param_name))
                .and_then(|prop| prop.get("type"))
                .and_then(|t| t.as_str());
        }
    }
    None
}

fn coerce_atem_param_value(raw: &str, expected_type: Option<&str>) -> Value {
    match expected_type {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") => {
            if let Ok(i) = raw.trim().parse::<i64>() {
                Value::Number(i.into())
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if let Ok(n) = serde_json::from_str::<serde_json::Number>(raw.trim()) {
                Value::Number(n)
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => match raw.trim() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("array") | Some("object") => {
            serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => {
            let trimmed = raw.trim();
            if trimmed == "true" {
                Value::Bool(true)
            } else if trimmed == "false" {
                Value::Bool(false)
            } else if trimmed == "null" {
                Value::Null
            } else if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                serde_json::from_str::<Value>(trimmed)
                    .unwrap_or_else(|_| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

fn parse_atem_invokes_from_str(src: &str, tools: Option<&[Value]>, calls: &mut Vec<ParsedToolCall>) {
    let mut rest = src;
    while let Some(inv_start) = rest.find("<atem:invoke") {
        let after_tag = &rest[inv_start + "<atem:invoke".len()..];
        let Some(gt_pos) = after_tag.find('>') else {
            break;
        };
        let header_attrs = &after_tag[..gt_pos];
        let fn_name = extract_xml_attr(header_attrs, "name")
            .map(|s| xml_unescape_attr(&s))
            .unwrap_or_default();
        let body_start = &after_tag[gt_pos + 1..];
        let (body, next_rest) = if let Some(end_pos) = body_start.find("</atem:invoke>") {
            (&body_start[..end_pos], &body_start[end_pos + "</atem:invoke>".len()..])
        } else {
            (body_start, "")
        };
        if !fn_name.is_empty() {
            let mut args = serde_json::Map::new();
            let mut p_rest = body;
            while let Some(p_start) = p_rest.find("<atem:parameter") {
                let p_after = &p_rest[p_start + "<atem:parameter".len()..];
                let Some(p_gt) = p_after.find('>') else {
                    break;
                };
                let p_attrs = &p_after[..p_gt];
                let p_name = extract_xml_attr(p_attrs, "name")
                    .map(|s| xml_unescape_attr(&s))
                    .unwrap_or_default();
                let val_start = &p_after[p_gt + 1..];
                let (val_raw, p_next) = if let Some(p_end) = val_start.find("</atem:parameter>") {
                    (&val_start[..p_end], &val_start[p_end + "</atem:parameter>".len()..])
                } else {
                    (val_start, "")
                };
                if !p_name.is_empty() {
                    let expected = lookup_param_type(tools, &fn_name, &p_name);
                    args.insert(p_name, coerce_atem_param_value(val_raw, expected));
                }
                p_rest = p_next;
            }
            let cid = format!("call_p100_{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
            let arguments = serde_json::to_string(&Value::Object(args))
                .unwrap_or_else(|_| "{}".to_string());
            calls.push(ParsedToolCall {
                id: cid,
                name: fn_name,
                arguments,
            });
        }
        rest = next_rest;
    }
}

fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{}={}", key, quote);
        if let Some(pos) = attrs.find(&pat) {
            let after = &attrs[pos + pat.len()..];
            if let Some(end) = after.find(quote) {
                return Some(after[..end].to_string());
            }
        }
    }
    None
}

fn parse_qwen_tool_calls_from_str(src: &str, calls: &mut Vec<ParsedToolCall>) -> String {
    let mut cleaned = String::new();
    let mut rest = src;
    while let Some(s) = rest.find("<tool_call>") {
        cleaned.push_str(&rest[..s]);
        let after = &rest[s + "<tool_call>".len()..];
        let (inner, next_rest) = if let Some(e) = after.find("</tool_call>") {
            (&after[..e], &after[e + "</tool_call>".len()..])
        } else {
            (after, "")
        };
        if let Ok(v) = serde_json::from_str::<Value>(inner.trim()) {
            if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                let args = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                let cid = format!("call_p100_{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
                calls.push(ParsedToolCall {
                    id: cid,
                    name: name.to_string(),
                    arguments: args,
                });
            }
        }
        rest = next_rest;
    }
    cleaned.push_str(rest);
    cleaned
}

fn strip_atem_blocks(src: &str) -> String {
    let mut cleaned = String::new();
    let mut rest = src;
    while let Some(s) = rest.find("<atem:function_calls>") {
        cleaned.push_str(&rest[..s]);
        let after = &rest[s + "<atem:function_calls>".len()..];
        if let Some(e) = after.find("</atem:function_calls>") {
            rest = &after[e + "</atem:function_calls>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    cleaned.push_str(rest);
    cleaned
}

/// 生成テキスト (`content`) と `ThinkStreamFilter::take_tool_raw()` から OpenAI 互換 `tool_calls` を抽出する
pub fn extract_tool_calls_from_text(
    content: &mut String,
    tool_raw: &str,
    tools: Option<&[Value]>,
) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    if !tool_raw.is_empty() {
        parse_atem_invokes_from_str(tool_raw, tools, &mut calls);
    }
    if content.contains("<atem:invoke") {
        parse_atem_invokes_from_str(content, tools, &mut calls);
        *content = strip_atem_blocks(content).trim().to_string();
    }
    if content.contains("<tool_call>") {
        let cleaned = parse_qwen_tool_calls_from_str(content, &mut calls);
        *content = cleaned.trim().to_string();
    }
    calls
}

// ---------------------------------------------------------------------------
// Qwen3.5 / Bonsai チャットテンプレート整形
// ---------------------------------------------------------------------------

pub fn format_qwen35_chat(messages: &[ChatMessage], enable_thinking: bool) -> String {
    format_qwen35_chat_full(messages, enable_thinking, None, None, None)
}

pub fn format_qwen35_chat_full(
    messages: &[ChatMessage],
    enable_thinking: bool,
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
) -> String {
    let active_tools = tools.filter(|t| !t.is_empty() && !tool_choice_is_none(tool_choice));
    let mut extra_sys = Vec::new();
    if let Some(ts) = active_tools {
        let mut tblock = String::from(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in ts {
            tblock.push_str(&t.to_string());
            tblock.push('\n');
        }
        tblock.push_str(
            "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
             <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
        if let Some(inst) = tool_choice_instruction(tool_choice) {
            tblock.push_str("\n\n");
            tblock.push_str(&inst);
        }
        extra_sys.push(tblock);
    }
    if let Some(rf) = response_format {
        if let Some(kind) = rf.get("type").and_then(|t| t.as_str()) {
            if kind == "json_schema" {
                if let Some(schema) = rf.get("json_schema").and_then(|js| js.get("schema")) {
                    extra_sys.push(format!(
                        "Respond strictly with valid JSON conforming to this schema: {}",
                        schema
                    ));
                }
            } else if kind == "json_object" {
                extra_sys.push("Respond strictly with a valid JSON object only.".to_string());
            }
        }
    }

    let mut s = String::new();
    let has_leading_sys = messages
        .first()
        .map(|m| matches!(m.role.trim(), "system" | "developer"))
        .unwrap_or(false);
    if !has_leading_sys && !extra_sys.is_empty() {
        s.push_str("<|im_start|>system\n");
        s.push_str(&extra_sys.join("\n\n"));
        s.push_str("<|im_end|>\n");
    }

    for (idx, m) in messages.iter().enumerate() {
        let raw_role = m.role.trim();
        let role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        let mut content = m.content.as_plain_text();
        if idx == 0 && has_leading_sys && !extra_sys.is_empty() {
            if !content.is_empty() {
                content.push_str("\n\n");
            }
            content.push_str(&extra_sys.join("\n\n"));
        }

        if role == "tool" {
            s.push_str("<|im_start|>user\n<tool_response>\n");
            s.push_str(&content);
            s.push_str("\n</tool_response><|im_end|>\n");
            continue;
        }

        s.push_str("<|im_start|>");
        s.push_str(role);
        s.push('\n');
        if role == "assistant" {
            if !enable_thinking && !content.starts_with("<think>") {
                s.push_str("<think>\n\n</think>\n\n");
            }
            s.push_str(&content);
            if let Some(ref tcs) = m.tool_calls {
                for tc in tcs {
                    if let Some(func) = tc.get("function") {
                        let name = func.get("name").and_then(|n| n.as_str()).unwrap_or("");
                        let args = match func.get("arguments") {
                            Some(Value::String(st)) => {
                                serde_json::from_str::<Value>(st).unwrap_or_else(|_| json!({}))
                            }
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        if !content.is_empty() {
                            s.push('\n');
                        }
                        s.push_str("<tool_call>\n");
                        s.push_str(&json!({"name": name, "arguments": args}).to_string());
                        s.push_str("\n</tool_call>");
                    }
                }
            }
        } else {
            s.push_str(&content);
        }
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

pub fn format_muse_glimmer_chat(messages: &[ChatMessage], enable_thinking: bool) -> String {
    format_muse_glimmer_chat_full(messages, enable_thinking, None, None, None, None)
}

pub fn format_muse_glimmer_chat_with_budget(
    messages: &[ChatMessage],
    enable_thinking: bool,
    max_thinking_tokens: Option<usize>,
) -> String {
    format_muse_glimmer_chat_full(
        messages,
        enable_thinking,
        max_thinking_tokens,
        None,
        None,
        None,
    )
}

/// OpenAI / LiteLLM 互換 `reasoning_effort` を
/// `(enable_thinking, default_budget_tokens, reasoning_strength)` へ解決する
pub fn parse_reasoning_effort(s: &str) -> Option<(bool, Option<usize>, u32)> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" => Some((false, None, 8)),
        "minimal" => Some((true, Some(512), 64)),
        "low" => Some((true, Some(2048), 128)),
        "medium" | "default" => Some((true, Some(4096), 256)),
        "high" => Some((true, Some(6144), 384)),
        "xhigh" | "max" => Some((true, Some(8192), 512)),
        _ => None,
    }
}

/// 思考予算 (`max_thinking_tokens`) と任意の上書き強度から Muse Glimmer 1.5 公式の
/// `Reasoning strength` (8..=512, 既定 256) を適切に算出する
pub fn muse_glimmer_reasoning_strength(
    enable_thinking: bool,
    max_thinking_tokens: Option<usize>,
    explicit_strength: Option<u32>,
) -> u32 {
    if !enable_thinking {
        return 8;
    }
    if let Some(s) = explicit_strength {
        return s.clamp(16, 512);
    }
    match max_thinking_tokens {
        None | Some(0) => 256,
        Some(b) if b <= 512 => 64,
        Some(b) if b <= 1536 => 96,
        Some(b) if b <= 2560 => 128,
        Some(b) if b <= 6144 => 256,
        Some(b) if b <= 8192 => 384,
        Some(_) => 512,
    }
}

/// `max_tokens` に対して本文出力用の予約枠（25%, 最小128〜最大1024 tok）を確保し、
/// 思考だけで `max_tokens` を使い切って `content=""` になる事故を防ぐ実効思考予算を算出する
pub fn clamp_thinking_budget_to_max_tokens(
    configured_budget: Option<usize>,
    max_tokens: usize,
) -> Option<usize> {
    let budget = configured_budget.filter(|&n| n > 0)?;
    if max_tokens <= 64 {
        return Some(budget.min(max_tokens / 2).max(16));
    }
    let reserve = (max_tokens / 4).clamp(128, 1024).min(max_tokens.saturating_sub(32));
    let cap = max_tokens.saturating_sub(reserve).max(16);
    Some(budget.min(cap))
}

pub fn format_muse_glimmer_chat_full(
    messages: &[ChatMessage],
    enable_thinking: bool,
    max_thinking_tokens: Option<usize>,
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
) -> String {
    format_muse_glimmer_chat_ex(
        messages,
        enable_thinking,
        max_thinking_tokens,
        None,
        tools,
        tool_choice,
        response_format,
    )
}

pub fn format_muse_glimmer_chat_ex(
    messages: &[ChatMessage],
    enable_thinking: bool,
    max_thinking_tokens: Option<usize>,
    reasoning_strength_override: Option<u32>,
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
) -> String {
    let active_tools = tools.filter(|t| !t.is_empty() && !tool_choice_is_none(tool_choice));

    let mut s = String::from("<|begin_of_text|>");
    let mut sys_instructions: Option<String> = None;
    let mut rest_start = 0usize;
    if let Some(first) = messages.first() {
        let r = first.role.trim();
        if r == "system" || r == "developer" {
            sys_instructions = Some(mg_esc(&first.content.as_plain_text()));
            rest_start = 1;
        }
    }

    let mut sys_parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(inst) = sys_instructions {
        if !inst.is_empty() {
            sys_parts.push(inst);
        }
    }
    if let Some(ts) = active_tools {
        sys_parts.push(render_mg_tool_defs(ts));
        if let Some(inst) = tool_choice_instruction(tool_choice) {
            sys_parts.push(inst);
        }
    }
    if let Some(rf) = response_format {
        if let Some(kind) = rf.get("type").and_then(|t| t.as_str()) {
            if kind == "json_schema" {
                if let Some(schema) = rf.get("json_schema").and_then(|js| js.get("schema")) {
                    sys_parts.push(format!(
                        "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                        mg_esc(&schema.to_string())
                    ));
                }
            } else if kind == "json_object" {
                sys_parts.push(
                    "In your final response to the user's latest message the output must be a valid JSON object only."
                        .to_string(),
                );
            }
        }
    }

    let effort = muse_glimmer_reasoning_strength(
        enable_thinking,
        max_thinking_tokens,
        reasoning_strength_override,
    );
    sys_parts.push(format!("Reasoning strength: {}.", effort));
    sys_parts.push(render_mg_valid_recipients(active_tools));
    s.push_str("<|start|>system<|message|>");
    s.push_str(&sys_parts.join("\n\n"));
    s.push_str("<|eot|>");

    let rest = &messages[rest_start..];
    for (idx, m) in rest.iter().enumerate() {
        let role = m.role.trim();
        let content = mg_esc(&m.content.as_plain_text());
        let end_tok = if idx + 1 < rest.len() && rest[idx + 1].role.trim() == role {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match role {
            "system" | "developer" => {
                s.push_str("<|start|>");
                s.push_str(role);
                s.push_str("<|message|>");
                s.push_str(&content);
                s.push_str("<|eot|>");
            }
            "user" => {
                s.push_str("<|start|>user<|message|>");
                s.push_str(&content);
                s.push_str("<|eot|>");
            }
            "tool" => {
                // name 未指定時は直前の assistant.tool_calls から tool_call_id 逆引き
                let resolved_name = m
                    .name
                    .clone()
                    .filter(|n| !n.is_empty())
                    .or_else(|| {
                        let tcid = m.tool_call_id.as_deref()?;
                        for prev in messages {
                            if let Some(ref tcs) = prev.tool_calls {
                                for tc in tcs {
                                    if tc.get("id").and_then(|i| i.as_str()) == Some(tcid) {
                                        if let Some(n) = tc
                                            .get("function")
                                            .and_then(|f| f.get("name"))
                                            .and_then(|n| n.as_str())
                                        {
                                            return Some(n.to_string());
                                        }
                                    }
                                }
                            }
                        }
                        Some(tcid.to_string())
                    })
                    .unwrap_or_else(|| "tool".to_string());
                s.push_str("<|start|>tool ");
                s.push_str(&mg_esc_header(&resolved_name));
                s.push_str("<|message|><tool_output name=\"");
                s.push_str(&mg_esc_attr(&resolved_name));
                s.push_str("\">\n");
                s.push_str(&content);
                s.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                if let Some(ref reasoning) = m.reasoning_content {
                    if !reasoning.is_empty() {
                        s.push_str("<|start|>assistant to=self<|message|>");
                        s.push_str(&mg_esc(reasoning));
                        s.push_str("<|eom|>");
                    }
                }
                if let Some(ref tcs) = m.tool_calls {
                    if !tcs.is_empty() {
                        if !content.is_empty() {
                            s.push_str("<|start|>assistant to=commentary<|message|>");
                            s.push_str(&content);
                            s.push_str("<|eom|>");
                        }
                        for (ti, tc) in tcs.iter().enumerate() {
                            if let Some((tname, atem)) = render_mg_atem_call(tc) {
                                s.push_str("<|start|>assistant to=");
                                s.push_str(&mg_esc_header(&tname));
                                s.push_str("<|message|>");
                                s.push_str(&atem);
                                s.push_str(if ti + 1 == tcs.len() {
                                    end_tok
                                } else {
                                    "<|eom|>"
                                });
                            }
                        }
                        continue;
                    }
                }
                s.push_str("<|start|>assistant to=user<|message|>");
                s.push_str(&content);
                s.push_str("<|eot|>");
            }
            _ => {
                s.push_str("<|start|>");
                s.push_str(role);
                s.push_str("<|message|>");
                s.push_str(&content);
                s.push_str("<|eot|>");
            }
        }
    }

    // tools 有効時はモデルが to=<tool_name> も選べるよう recipient を開いたまま開始する
    if enable_thinking || active_tools.is_some() {
        s.push_str("<|start|>assistant");
    } else {
        s.push_str("<|start|>assistant to=user<|message|>");
    }
    s
}

pub fn format_chat_messages(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    enable_thinking: bool,
) -> String {
    format_chat_messages_full(kind, messages, enable_thinking, None, None, None, None)
}

pub fn format_chat_messages_with_budget(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    enable_thinking: bool,
    max_thinking_tokens: Option<usize>,
) -> String {
    format_chat_messages_full(
        kind,
        messages,
        enable_thinking,
        max_thinking_tokens,
        None,
        None,
        None,
    )
}

pub fn format_chat_messages_full(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    enable_thinking: bool,
    max_thinking_tokens: Option<usize>,
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
) -> String {
    format_chat_messages_ex(
        kind,
        messages,
        enable_thinking,
        max_thinking_tokens,
        None,
        tools,
        tool_choice,
        response_format,
    )
}

pub fn format_chat_messages_ex(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    enable_thinking: bool,
    max_thinking_tokens: Option<usize>,
    reasoning_strength_override: Option<u32>,
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
) -> String {
    match kind {
        ChatTemplateKind::Qwen35 => {
            format_qwen35_chat_full(messages, enable_thinking, tools, tool_choice, response_format)
        }
        ChatTemplateKind::MuseGlimmer => format_muse_glimmer_chat_ex(
            messages,
            enable_thinking,
            max_thinking_tokens,
            reasoning_strength_override,
            tools,
            tool_choice,
            response_format,
        ),
    }
}

/// 非ブロッキング peek でクライアント切断（FIN/RST）を即座に検知する
fn is_stream_disconnected(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut probe = [0u8; 1];
    let dead = match stream.peek(&mut probe) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    dead
}

fn build_timings_json(g: &BackendGenStats, queue_wait_ms: f64) -> Value {
    let pf_toks = g.prompt_tokens.saturating_sub(g.cached_prefix_len);
    let pf_tps = if g.prefill_s > 0.0 {
        pf_toks as f64 / g.prefill_s
    } else {
        0.0
    };
    let dec_tps = if g.decode_s > 0.0 {
        g.completion_tokens as f64 / g.decode_s
    } else {
        0.0
    };
    json!({
        "queue_wait_ms": queue_wait_ms,
        "prompt_n": pf_toks,
        "cache_n": g.cached_prefix_len,
        "prompt_ms": g.prefill_s * 1000.0,
        "prompt_per_second": pf_tps,
        "predicted_n": g.completion_tokens,
        "predicted_ms": g.decode_s * 1000.0,
        "predicted_per_second": dec_tps,
    })
}

// ---------------------------------------------------------------------------
// OpenAI 標準エラー JSON & HTTP/1.1 + SSE ヘルパー
// ---------------------------------------------------------------------------

pub fn openai_error_body(
    message: impl Into<String>,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Value {
    json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": param,
            "code": code
        }
    })
}

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

pub fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed HTTP request line".to_string());
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_length: usize = 0;
    let mut is_chunked = false;
    let mut expect_continue = false;
    loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if bytes == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_length = vl.parse().unwrap_or(0);
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if kl == "expect" && vl.to_ascii_lowercase().contains("100-continue") {
                expect_continue = true;
            }
        }
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            reader.read_line(&mut sz_line).map_err(|e| e.to_string())?;
            let sz_str = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(sz_str, 16).unwrap_or(0);
            if sz == 0 {
                let mut trail = String::new();
                let _ = reader.read_line(&mut trail);
                break;
            }
            let mut chunk = vec![0u8; sz];
            reader.read_exact(&mut chunk).map_err(|e| e.to_string())?;
            body.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_length > 0 {
        if content_length > 64 * 1024 * 1024 {
            return Err("request body too large (limit 64 MB)".to_string());
        }
        body.resize(content_length, 0);
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_json_response_with_headers(
    stream: &mut TcpStream,
    status: &str,
    extra_headers: &str,
    body: &Value,
) {
    let payload = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let resp = format!(
        "HTTP/1.1 {}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         {}Connection: close\r\n\r\n{}",
        status,
        payload.len(),
        extra_headers,
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) {
    write_json_response_with_headers(stream, status, "", body);
}

fn write_queue_error(stream: &mut TcpStream, err: QueueError) {
    match err {
        QueueError::Full { waiting, max_queue } => {
            write_json_response_with_headers(
                stream,
                "429 Too Many Requests",
                "Retry-After: 5\r\n",
                &openai_error_body(
                    format!(
                        "Server is busy: request queue is full ({}/{} waiting). Please retry later.",
                        waiting, max_queue
                    ),
                    "rate_limit_error",
                    None,
                    Some("server_busy"),
                ),
            );
        }
        QueueError::Timeout { waited_secs } => {
            write_json_response_with_headers(
                stream,
                "503 Service Unavailable",
                "Retry-After: 5\r\n",
                &openai_error_body(
                    format!(
                        "Server is busy: timed out waiting in request queue after {}s.",
                        waited_secs
                    ),
                    "server_error",
                    None,
                    Some("queue_timeout"),
                ),
            );
        }
        QueueError::Cancelled => {}
    }
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let resp = "HTTP/1.1 204 No Content\r\n\
                Access-Control-Allow-Origin: *\r\n\
                Access-Control-Allow-Headers: *\r\n\
                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                Content-Length: 0\r\n\
                Connection: close\r\n\r\n";
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn attribution_header(cfg: &ApiServerConfig) -> String {
    match &cfg.model_attribution {
        Some(attr) if !attr.is_empty() => format!("X-Model-Attribution: {}\r\n", attr),
        _ => String::new(),
    }
}

fn write_sse_headers_with_extra(
    stream: &mut TcpStream,
    extra_headers: &str,
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         Transfer-Encoding: chunked\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         {}Connection: close\r\n\r\n",
        extra_headers
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_chunk(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    let payload = format!("data: {}\n\n", data);
    let frame = format!("{:x}\r\n{}\r\n", payload.len(), payload);
    stream.write_all(frame.as_bytes())?;
    stream.flush()
}

fn write_sse_end(stream: &mut TcpStream) {
    let _ = write_sse_chunk(stream, "[DONE]");
    let _ = stream.write_all(b"0\r\n\r\n");
    let _ = stream.flush();
}

// ---------------------------------------------------------------------------
// エンドポイントハンドラ
// ---------------------------------------------------------------------------

fn validate_response_format(
    rf: &Option<Value>,
) -> Result<Option<OutputConstraint>, (String, &'static str)> {
    let Some(v) = rf else {
        return Ok(None);
    };
    let Some(obj) = v.as_object() else {
        return Err((
            "response_format must be a JSON object".to_string(),
            "response_format",
        ));
    };
    let kind = obj
        .get("type")
        .and_then(|t| t.as_str())
        .unwrap_or("text");
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(OutputConstraint::JsonObject)),
        "json_schema" => {
            let schema = obj
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .or_else(|| obj.get("schema"));
            match schema {
                Some(s) if s.is_object() => Ok(Some(OutputConstraint::JsonSchema(s.clone()))),
                _ => Err((
                    "response_format.type='json_schema' requires a JSON object in json_schema.schema"
                        .to_string(),
                    "response_format",
                )),
            }
        }
        other => Err((
            format!(
                "unsupported response_format.type '{}'; supported: text, json_object, json_schema",
                other
            ),
            "response_format",
        )),
    }
}

fn handle_chat_completions<B: InferenceBackend>(
    app: &SharedApiApp<B>,
    req: HttpRequest,
    stream: &mut TcpStream,
) {
    let parsed: ChatCompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                "400 Bad Request",
                &openai_error_body(
                    format!("Invalid JSON: {}", e),
                    "invalid_request_error",
                    None,
                    Some("invalid_json"),
                ),
            );
            return;
        }
    };

    if parsed.messages.is_empty() {
        write_json_response(
            stream,
            "400 Bad Request",
            &openai_error_body(
                "messages must be a non-empty array",
                "invalid_request_error",
                Some("messages"),
                Some("invalid_messages"),
            ),
        );
        return;
    }

    let sampling = SamplingParams {
        temperature: parsed.temperature.unwrap_or(0.0),
        top_p: parsed.top_p.unwrap_or(1.0),
        seed: parsed.seed,
    };
    if let Err((msg, param)) = sampling.validate() {
        write_json_response(
            stream,
            "400 Bad Request",
            &openai_error_body(msg, "invalid_request_error", Some(param), Some("invalid_parameter")),
        );
        return;
    }

    let output_constraint = match validate_response_format(&parsed.response_format) {
        Ok(c) => c,
        Err((msg, param)) => {
            write_json_response(
                stream,
                "400 Bad Request",
                &openai_error_body(msg, "invalid_request_error", Some(param), Some("invalid_parameter")),
            );
            return;
        }
    };
    let active_tools_flag = parsed
        .tools
        .as_deref()
        .map(|t| !t.is_empty() && !tool_choice_is_none(parsed.tool_choice.as_ref()))
        .unwrap_or(false);
    // tools 有効時は tool_calls 形式を阻害しないよう JSON 制約は未適用（tools 無し時のみ厳密制約）
    let active_constraint = if active_tools_flag {
        None
    } else {
        output_constraint
    };

    let think_mode = if let Some(ref tm) = parsed.think_mode {
        match ThinkMode::parse(tm) {
            Some(m) => m,
            None => {
                write_json_response(
                    stream,
                    "400 Bad Request",
                    &openai_error_body(
                        format!(
                            "invalid think_mode '{}'; expected passthrough, split, or strip",
                            tm
                        ),
                        "invalid_request_error",
                        Some("think_mode"),
                        Some("invalid_parameter"),
                    ),
                );
                return;
            }
        }
    } else if parsed.separate_thinking == Some(true) {
        ThinkMode::Split
    } else {
        app.cfg.default_think_mode
    };

    let model_id = parsed
        .model
        .clone()
        .unwrap_or_else(|| app.cfg.model_name.clone());
    let max_tokens = parsed
        .max_completion_tokens
        .or(parsed.max_tokens)
        .unwrap_or(512)
        .min(app.cfg.max_ctx);
    let is_stream = parsed.stream.unwrap_or(false);
    let include_usage = parsed
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let stop_strings = parsed.stop.map(|s| s.into_vec()).unwrap_or_default();
    let effort_spec = if let Some(ref re) = parsed.reasoning_effort {
        match parse_reasoning_effort(re) {
            Some(spec) => Some(spec),
            None => {
                write_json_response(
                    stream,
                    "400 Bad Request",
                    &openai_error_body(
                        format!(
                            "invalid reasoning_effort '{}'; expected none, minimal, low, medium, high, or xhigh",
                            re
                        ),
                        "invalid_request_error",
                        Some("reasoning_effort"),
                        Some("invalid_parameter"),
                    ),
                );
                return;
            }
        }
    } else {
        None
    };
    let enable_thinking = parsed
        .enable_thinking
        .or_else(|| effort_spec.map(|(en, _, _)| en))
        .unwrap_or(app.cfg.default_enable_thinking);
    let explicit_budget = parsed.max_thinking_tokens.or(parsed.thinking_budget);
    let raw_thinking_tokens = explicit_budget
        .or_else(|| effort_spec.and_then(|(_, b, _)| b))
        .or(app.cfg.default_max_thinking_tokens)
        .filter(|&n| n > 0);
    // 本文回答用の予約枠を確保して content="" 事故を防止（明示的 0=無制限はそのまま None）
    let max_thinking_tokens = clamp_thinking_budget_to_max_tokens(raw_thinking_tokens, max_tokens);
    // reasoning_effort が明示されている場合はその強度を使用（ただし明示予算のみなら予算から自動算出）
    let reasoning_strength_override = effort_spec.map(|(_, _, s)| s);

    // 1. FIFO 推論スロット取得（待機中もクライアント切断を監視、混雑時は 429 / 503 JSON）
    let t_queue = Instant::now();
    let _permit = match app.queue.acquire_with_cancel(|| is_stream_disconnected(stream)) {
        Ok(p) => p,
        Err(QueueError::Cancelled) => {
            eprintln!("[queue] /v1/chat/completions client disconnected while waiting in queue");
            return;
        }
        Err(qerr) => {
            write_queue_error(stream, qerr);
            return;
        }
    };
    let queue_wait_ms = t_queue.elapsed().as_secs_f64() * 1000.0;

    let mut backend = match app.backend.lock() {
        Ok(g) => g,
        Err(_) => {
            write_json_response(
                stream,
                "500 Internal Server Error",
                &openai_error_body(
                    "inference backend mutex poisoned",
                    "server_error",
                    None,
                    Some("internal_error"),
                ),
            );
            return;
        }
    };

    // 2. チャットテンプレート整形 & トークン化 & 長さバリデーション
    let formatted = format_chat_messages_ex(
        app.cfg.chat_template,
        &parsed.messages,
        enable_thinking,
        max_thinking_tokens,
        reasoning_strength_override,
        parsed.tools.as_deref(),
        parsed.tool_choice.as_ref(),
        parsed.response_format.as_ref(),
    );
    let prompt_tokens = backend.encode(&formatted);
    if prompt_tokens.is_empty() {
        write_json_response(
            stream,
            "400 Bad Request",
            &openai_error_body(
                "prompt produced 0 tokens",
                "invalid_request_error",
                Some("messages"),
                Some("empty_prompt"),
            ),
        );
        return;
    }
    if prompt_tokens.len() >= app.cfg.max_ctx {
        write_json_response(
            stream,
            "400 Bad Request",
            &openai_error_body(
                format!(
                    "prompt length {} exceeds max context length {}",
                    prompt_tokens.len(),
                    app.cfg.max_ctx
                ),
                "invalid_request_error",
                Some("messages"),
                Some("context_length_exceeded"),
            ),
        );
        return;
    }

    let req_id = format!("chatcmpl-p100-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp();
    let deadline = if app.cfg.request_timeout_secs > 0 {
        Some(Instant::now() + Duration::from_secs(app.cfg.request_timeout_secs))
    } else {
        None
    };

    let gen_req = GenerationRequest {
        prompt_tokens,
        max_tokens,
        sampling,
        deadline,
        enable_thinking,
        max_thinking_tokens,
        constraint: active_constraint,
        has_tools: active_tools_flag,
    };

    let mut stop_filter = StopSequenceFilter::new(stop_strings);
    // Muse Glimmer で tools が有効な場合、Passthrough であっても to=<tool_name> を分離してパースする
    let effective_filter_mode = if active_tools_flag
        && app.cfg.chat_template == ChatTemplateKind::MuseGlimmer
        && think_mode == ThinkMode::Passthrough
    {
        ThinkMode::Split
    } else {
        think_mode
    };
    let mut think_filter =
        ThinkStreamFilter::new_for_template(effective_filter_mode, app.cfg.chat_template);

    if is_stream {
        let attr_hdr = attribution_header(&app.cfg);
        if write_sse_headers_with_extra(stream, &attr_hdr).is_err() {
            return;
        }
        let first_chunk = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "logprobs": Value::Null,
                "finish_reason": Value::Null
            }]
        });
        if write_sse_chunk(stream, &first_chunk.to_string()).is_err() {
            return;
        }

        let mut disconnected = false;
        let mut piece_ticks = 0usize;
        let mut sse_content_buf = String::new();
        let buffer_for_tools = active_tools_flag;
        let send_filtered = |stream: &mut TcpStream, fd: FilteredDelta, buf_content: &mut String| -> bool {
            if !fd.reasoning.is_empty() && think_mode == ThinkMode::Split {
                let chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {"reasoning_content": fd.reasoning},
                        "logprobs": Value::Null,
                        "finish_reason": Value::Null
                    }]
                });
                if write_sse_chunk(stream, &chunk.to_string()).is_err() {
                    return false;
                }
            }
            if !fd.content.is_empty() {
                if buffer_for_tools {
                    buf_content.push_str(&fd.content);
                } else {
                    let chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": fd.content},
                            "logprobs": Value::Null,
                            "finish_reason": Value::Null
                        }]
                    });
                    if write_sse_chunk(stream, &chunk.to_string()).is_err() {
                        return false;
                    }
                }
            }
            true
        };

        let res = backend.generate(&gen_req, &mut |piece| {
            piece_ticks += 1;
            let (emitted, hit_stop) = stop_filter.push(piece);
            let mut wrote_any = false;
            if !emitted.is_empty() {
                let fd = think_filter.push(&emitted);
                wrote_any = !fd.reasoning.is_empty() || (!buffer_for_tools && !fd.content.is_empty());
                if !send_filtered(stream, fd, &mut sse_content_buf) {
                    disconnected = true;
                    return false;
                }
            }
            if !wrote_any && (piece_ticks & 3) == 0 && is_stream_disconnected(stream) {
                disconnected = true;
                return false;
            }
            !hit_stop
        });

        match res {
            Ok(mut g) => {
                let timings = build_timings_json(&g, queue_wait_ms);
                if !disconnected {
                    let rem_stop = stop_filter.flush();
                    if !rem_stop.is_empty() {
                        let fd = think_filter.push(&rem_stop);
                        let _ = send_filtered(stream, fd, &mut sse_content_buf);
                    }
                    let fd_tail = think_filter.flush();
                    let _ = send_filtered(stream, fd_tail, &mut sse_content_buf);

                    if stop_filter.hit_stop() {
                        g.finish_reason = "stop".to_string();
                    }

                    if buffer_for_tools {
                        let tool_raw = think_filter.take_tool_raw();
                        let calls = extract_tool_calls_from_text(
                            &mut sse_content_buf,
                            &tool_raw,
                            parsed.tools.as_deref(),
                        );
                        if !sse_content_buf.is_empty() {
                            let c_chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": sse_content_buf},
                                    "logprobs": Value::Null,
                                    "finish_reason": Value::Null
                                }]
                            });
                            let _ = write_sse_chunk(stream, &c_chunk.to_string());
                        }
                        if !calls.is_empty() {
                            for (ci, tc) in calls.iter().enumerate() {
                                let tc_chunk = json!({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": ci,
                                                "id": tc.id,
                                                "type": "function",
                                                "function": {
                                                    "name": tc.name,
                                                    "arguments": tc.arguments
                                                }
                                            }]
                                        },
                                        "logprobs": Value::Null,
                                        "finish_reason": Value::Null
                                    }]
                                });
                                let _ = write_sse_chunk(stream, &tc_chunk.to_string());
                            }
                            g.finish_reason = "tool_calls".to_string();
                        }
                    }

                    let end_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "logprobs": Value::Null,
                            "finish_reason": g.finish_reason
                        }],
                        "timings": timings
                    });
                    let _ = write_sse_chunk(stream, &end_chunk.to_string());
                    if include_usage {
                        let usage_chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": UsageInfo {
                                prompt_tokens: g.prompt_tokens,
                                completion_tokens: g.completion_tokens,
                                total_tokens: g.prompt_tokens + g.completion_tokens,
                            },
                            "timings": timings
                        });
                        let _ = write_sse_chunk(stream, &usage_chunk.to_string());
                    }
                    write_sse_end(stream);
                }

                let pf_toks = g.prompt_tokens.saturating_sub(g.cached_prefix_len);
                let pf_tps = if g.prefill_s > 0.0 {
                    pf_toks as f64 / g.prefill_s
                } else {
                    0.0
                };
                let dec_tps = if g.decode_s > 0.0 {
                    g.completion_tokens as f64 / g.decode_s
                } else {
                    0.0
                };
                eprintln!(
                    "[{}] SSE /v1/chat/completions | qwait={:.0}ms prompt={} (cache_hit={}) pf={:.1} tok/s | gen={} dec={:.2} tok/s ({:.2}s) temp={:.2} top_p={:.2} think={}{}{}",
                    req_id,
                    queue_wait_ms,
                    g.prompt_tokens,
                    g.cached_prefix_len,
                    pf_tps,
                    g.completion_tokens,
                    dec_tps,
                    g.decode_s,
                    sampling.temperature,
                    sampling.top_p,
                    think_mode.as_str(),
                    if g.timed_out { " [REQUEST_TIMEOUT]" } else { "" },
                    if disconnected { " [CLIENT_DISCONNECTED]" } else { "" }
                );
            }
            Err(e) => {
                if !disconnected {
                    let err_chunk = openai_error_body(e, "server_error", None, Some("internal_error"));
                    let _ = write_sse_chunk(stream, &err_chunk.to_string());
                    write_sse_end(stream);
                }
            }
        }
    } else {
        let mut content_acc = String::new();
        let mut reasoning_acc = String::new();
        let mut disconnected = false;
        let mut piece_ticks = 0usize;

        let res = backend.generate(&gen_req, &mut |piece| {
            piece_ticks += 1;
            if (piece_ticks & 1) == 0 && is_stream_disconnected(stream) {
                disconnected = true;
                return false;
            }
            let (emitted, hit_stop) = stop_filter.push(piece);
            if !emitted.is_empty() {
                let fd = think_filter.push(&emitted);
                content_acc.push_str(&fd.content);
                reasoning_acc.push_str(&fd.reasoning);
            }
            !hit_stop
        });

        match res {
            Ok(mut g) => {
                let timings = build_timings_json(&g, queue_wait_ms);
                let pf_toks = g.prompt_tokens.saturating_sub(g.cached_prefix_len);
                let pf_tps = if g.prefill_s > 0.0 {
                    pf_toks as f64 / g.prefill_s
                } else {
                    0.0
                };
                let dec_tps = if g.decode_s > 0.0 {
                    g.completion_tokens as f64 / g.decode_s
                } else {
                    0.0
                };

                if !disconnected {
                    let rem_stop = stop_filter.flush();
                    if !rem_stop.is_empty() {
                        let fd = think_filter.push(&rem_stop);
                        content_acc.push_str(&fd.content);
                        reasoning_acc.push_str(&fd.reasoning);
                    }
                    let fd_tail = think_filter.flush();
                    content_acc.push_str(&fd_tail.content);
                    reasoning_acc.push_str(&fd_tail.reasoning);

                    if stop_filter.hit_stop() {
                        g.finish_reason = "stop".to_string();
                    }

                    let parsed_calls = if active_tools_flag {
                        let tool_raw = think_filter.take_tool_raw();
                        extract_tool_calls_from_text(
                            &mut content_acc,
                            &tool_raw,
                            parsed.tools.as_deref(),
                        )
                    } else {
                        Vec::new()
                    };

                    let mut msg = if !parsed_calls.is_empty() {
                        g.finish_reason = "tool_calls".to_string();
                        let tc_json: Vec<Value> = parsed_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments
                                    }
                                })
                            })
                            .collect();
                        json!({
                            "role": "assistant",
                            "content": if content_acc.is_empty() { Value::Null } else { json!(content_acc) },
                            "tool_calls": tc_json
                        })
                    } else {
                        json!({
                            "role": "assistant",
                            "content": content_acc
                        })
                    };
                    if think_mode == ThinkMode::Split && !reasoning_acc.is_empty() {
                        msg["reasoning_content"] = json!(reasoning_acc);
                    }

                    let body = json!({
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "logprobs": Value::Null,
                            "finish_reason": g.finish_reason
                        }],
                        "usage": UsageInfo {
                            prompt_tokens: g.prompt_tokens,
                            completion_tokens: g.completion_tokens,
                            total_tokens: g.prompt_tokens + g.completion_tokens,
                        },
                        "timings": timings
                    });
                    let attr_hdr = attribution_header(&app.cfg);
                    write_json_response_with_headers(stream, "200 OK", &attr_hdr, &body);
                }
                eprintln!(
                    "[{}] JSON /v1/chat/completions | qwait={:.0}ms prompt={} (cache_hit={}) pf={:.1} tok/s | gen={} dec={:.2} tok/s ({:.2}s) temp={:.2} top_p={:.2} think={}{}{}",
                    req_id,
                    queue_wait_ms,
                    g.prompt_tokens,
                    g.cached_prefix_len,
                    pf_tps,
                    g.completion_tokens,
                    dec_tps,
                    g.decode_s,
                    sampling.temperature,
                    sampling.top_p,
                    think_mode.as_str(),
                    if g.timed_out { " [REQUEST_TIMEOUT]" } else { "" },
                    if disconnected { " [CLIENT_DISCONNECTED]" } else { "" }
                );
            }
            Err(e) => {
                if !disconnected {
                    write_json_response(
                        stream,
                        "500 Internal Server Error",
                        &openai_error_body(e, "server_error", None, Some("internal_error")),
                    );
                }
            }
        }
    }
}

fn handle_completions<B: InferenceBackend>(
    app: &SharedApiApp<B>,
    req: HttpRequest,
    stream: &mut TcpStream,
) {
    let parsed: CompletionRequest = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                "400 Bad Request",
                &openai_error_body(
                    format!("Invalid JSON: {}", e),
                    "invalid_request_error",
                    None,
                    Some("invalid_json"),
                ),
            );
            return;
        }
    };

    let sampling = SamplingParams {
        temperature: parsed.temperature.unwrap_or(0.0),
        top_p: parsed.top_p.unwrap_or(1.0),
        seed: parsed.seed,
    };
    if let Err((msg, param)) = sampling.validate() {
        write_json_response(
            stream,
            "400 Bad Request",
            &openai_error_body(msg, "invalid_request_error", Some(param), Some("invalid_parameter")),
        );
        return;
    }

    let model_id = parsed
        .model
        .clone()
        .unwrap_or_else(|| app.cfg.model_name.clone());
    let max_tokens = parsed.max_tokens.unwrap_or(256).min(app.cfg.max_ctx);
    let is_stream = parsed.stream.unwrap_or(false);
    let include_usage = parsed
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let stop_strings = parsed.stop.map(|s| s.into_vec()).unwrap_or_default();

    let t_queue = Instant::now();
    let _permit = match app.queue.acquire_with_cancel(|| is_stream_disconnected(stream)) {
        Ok(p) => p,
        Err(QueueError::Cancelled) => return,
        Err(qerr) => {
            write_queue_error(stream, qerr);
            return;
        }
    };
    let queue_wait_ms = t_queue.elapsed().as_secs_f64() * 1000.0;

    let mut backend = match app.backend.lock() {
        Ok(g) => g,
        Err(_) => {
            write_json_response(
                stream,
                "500 Internal Server Error",
                &openai_error_body(
                    "inference backend mutex poisoned",
                    "server_error",
                    None,
                    Some("internal_error"),
                ),
            );
            return;
        }
    };

    let prompt_tokens = backend.encode(&parsed.prompt);
    if prompt_tokens.is_empty() {
        write_json_response(
            stream,
            "400 Bad Request",
            &openai_error_body(
                "prompt produced 0 tokens",
                "invalid_request_error",
                Some("prompt"),
                Some("empty_prompt"),
            ),
        );
        return;
    }
    if prompt_tokens.len() >= app.cfg.max_ctx {
        write_json_response(
            stream,
            "400 Bad Request",
            &openai_error_body(
                format!(
                    "prompt length {} exceeds max context length {}",
                    prompt_tokens.len(),
                    app.cfg.max_ctx
                ),
                "invalid_request_error",
                Some("prompt"),
                Some("context_length_exceeded"),
            ),
        );
        return;
    }

    let req_id = format!("cmpl-p100-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp();
    let deadline = if app.cfg.request_timeout_secs > 0 {
        Some(Instant::now() + Duration::from_secs(app.cfg.request_timeout_secs))
    } else {
        None
    };

    let gen_req = GenerationRequest {
        prompt_tokens,
        max_tokens,
        sampling,
        deadline,
        enable_thinking: false,
        max_thinking_tokens: None,
        constraint: None,
        has_tools: false,
    };

    let mut stop_filter = StopSequenceFilter::new(stop_strings);

    if is_stream {
        let attr_hdr = attribution_header(&app.cfg);
        if write_sse_headers_with_extra(stream, &attr_hdr).is_err() {
            return;
        }
        let mut disconnected = false;
        let res = backend.generate(&gen_req, &mut |piece| {
            let (emitted, hit_stop) = stop_filter.push(piece);
            if !emitted.is_empty() {
                let chunk = json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "text": emitted,
                        "logprobs": Value::Null,
                        "finish_reason": Value::Null
                    }]
                });
                if write_sse_chunk(stream, &chunk.to_string()).is_err() {
                    disconnected = true;
                    return false;
                }
            }
            !hit_stop
        });

        match res {
            Ok(mut g) => {
                let timings = build_timings_json(&g, queue_wait_ms);
                if !disconnected {
                    let rem = stop_filter.flush();
                    if !rem.is_empty() {
                        let chunk = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "text": rem,
                                "logprobs": Value::Null,
                                "finish_reason": Value::Null
                            }]
                        });
                        let _ = write_sse_chunk(stream, &chunk.to_string());
                    }
                    if stop_filter.hit_stop() {
                        g.finish_reason = "stop".to_string();
                    }
                    let end_chunk = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "text": "",
                            "logprobs": Value::Null,
                            "finish_reason": g.finish_reason
                        }],
                        "timings": timings
                    });
                    let _ = write_sse_chunk(stream, &end_chunk.to_string());
                    if include_usage {
                        let usage_chunk = json!({
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": UsageInfo {
                                prompt_tokens: g.prompt_tokens,
                                completion_tokens: g.completion_tokens,
                                total_tokens: g.prompt_tokens + g.completion_tokens,
                            },
                            "timings": timings
                        });
                        let _ = write_sse_chunk(stream, &usage_chunk.to_string());
                    }
                    write_sse_end(stream);
                }
            }
            Err(e) => {
                if !disconnected {
                    let err_chunk = openai_error_body(e, "server_error", None, Some("internal_error"));
                    let _ = write_sse_chunk(stream, &err_chunk.to_string());
                    write_sse_end(stream);
                }
            }
        }
    } else {
        let mut full_text = String::new();
        let mut disconnected = false;
        let mut piece_ticks = 0usize;
        let res = backend.generate(&gen_req, &mut |piece| {
            piece_ticks += 1;
            if (piece_ticks & 1) == 0 && is_stream_disconnected(stream) {
                disconnected = true;
                return false;
            }
            let (emitted, hit_stop) = stop_filter.push(piece);
            full_text.push_str(&emitted);
            !hit_stop
        });

        match res {
            Ok(mut g) => {
                if !disconnected {
                    full_text.push_str(&stop_filter.flush());
                    if stop_filter.hit_stop() {
                        g.finish_reason = "stop".to_string();
                    }
                    let timings = build_timings_json(&g, queue_wait_ms);
                    let body = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "text": full_text,
                            "logprobs": Value::Null,
                            "finish_reason": g.finish_reason
                        }],
                        "usage": UsageInfo {
                            prompt_tokens: g.prompt_tokens,
                            completion_tokens: g.completion_tokens,
                            total_tokens: g.prompt_tokens + g.completion_tokens,
                        },
                        "timings": timings
                    });
                    let attr_hdr = attribution_header(&app.cfg);
                    write_json_response_with_headers(stream, "200 OK", &attr_hdr, &body);
                }
            }
            Err(e) => {
                if !disconnected {
                    write_json_response(
                        stream,
                        "500 Internal Server Error",
                        &openai_error_body(e, "server_error", None, Some("internal_error")),
                    );
                }
            }
        }
    }
}

pub fn handle_client<B: InferenceBackend>(app: Arc<SharedApiApp<B>>, mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_nodelay(true);

    let req = match read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &openai_error_body(e, "invalid_request_error", None, Some("bad_request")),
            );
            return;
        }
    };

    if req.method == "OPTIONS" {
        write_cors_preflight(&mut stream);
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/") => {
            let cached = app
                .backend
                .try_lock()
                .map(|g| g.cached_tokens_len())
                .unwrap_or(0);
            let q = app.queue.snapshot();
            let mut body = json!({
                "status": "ok",
                "engine": "p100-ternary-swar",
                "model": app.cfg.model_name,
                "max_ctx": app.cfg.max_ctx,
                "planes": app.cfg.planes,
                "sparse_budget": app.cfg.sparse_budget,
                "speculative": app.cfg.speculative,
                "eagle": app.cfg.eagle_enabled,
                "eagle_thresh": app.cfg.eagle_thresh,
                "cached_tokens": cached,
                "default_thinking": app.cfg.default_enable_thinking,
                "think_mode": app.cfg.default_think_mode.as_str(),
                "default_max_thinking_tokens": app.cfg.default_max_thinking_tokens,
                "queue_active": q.active,
                "queue_waiting": q.waiting,
                "max_queue": q.max_queue,
                "queue_timeout_secs": app.cfg.queue_timeout_secs,
                "request_timeout_secs": app.cfg.request_timeout_secs
            });
            if let Some(ref attr) = app.cfg.model_attribution {
                body["attribution"] = json!(attr);
            }
            let attr_hdr = attribution_header(&app.cfg);
            write_json_response_with_headers(&mut stream, "200 OK", &attr_hdr, &body);
        }
        ("GET", "/v1/models") => {
            let mut item = json!({
                "id": app.cfg.model_name,
                "object": "model",
                "created": unix_timestamp(),
                "owned_by": "p100-ternary-swar",
                "max_model_len": app.cfg.max_ctx
            });
            if let Some(ref attr) = app.cfg.model_attribution {
                item["attribution"] = json!(attr);
            }
            let attr_hdr = attribution_header(&app.cfg);
            write_json_response_with_headers(
                &mut stream,
                "200 OK",
                &attr_hdr,
                &json!({
                    "object": "list",
                    "data": [item]
                }),
            );
        }
        ("GET", path) if path.starts_with("/v1/models/") => {
            let requested = &path["/v1/models/".len()..];
            if requested == app.cfg.model_name {
                let mut item = json!({
                    "id": app.cfg.model_name,
                    "object": "model",
                    "created": unix_timestamp(),
                    "owned_by": "p100-ternary-swar",
                    "max_model_len": app.cfg.max_ctx
                });
                if let Some(ref attr) = app.cfg.model_attribution {
                    item["attribution"] = json!(attr);
                }
                let attr_hdr = attribution_header(&app.cfg);
                write_json_response_with_headers(&mut stream, "200 OK", &attr_hdr, &item);
            } else {
                write_json_response(
                    &mut stream,
                    "404 Not Found",
                    &openai_error_body(
                        format!("The model '{}' does not exist", requested),
                        "invalid_request_error",
                        Some("model"),
                        Some("model_not_found"),
                    ),
                );
            }
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&app, req, &mut stream);
        }
        ("POST", "/v1/completions") => {
            handle_completions(&app, req, &mut stream);
        }
        _ => {
            write_json_response(
                &mut stream,
                "404 Not Found",
                &openai_error_body(
                    format!("Unknown endpoint: {} {}", req.method, req.path),
                    "invalid_request_error",
                    None,
                    Some("not_found"),
                ),
            );
        }
    }
}

pub fn serve_listener<B: InferenceBackend + 'static>(
    listener: TcpListener,
    app: Arc<SharedApiApp<B>>,
) {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let app_clone = Arc::clone(&app);
                thread::spawn(move || handle_client(app_clone, stream));
            }
            Err(e) => eprintln!("Accept error: {}", e),
        }
    }
}

// ---------------------------------------------------------------------------
// ユニットテスト & ローカル HTTP/SSE 統合テスト（CUDA 不要で実行可能）
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    struct MockBackend {
        pieces: Vec<String>,
        delay_per_piece: Duration,
        last_sampling: Option<SamplingParams>,
    }

    impl MockBackend {
        fn new(pieces: Vec<&str>, delay_ms: u64) -> Self {
            Self {
                pieces: pieces.into_iter().map(|s| s.to_string()).collect(),
                delay_per_piece: Duration::from_millis(delay_ms),
                last_sampling: None,
            }
        }
    }

    impl InferenceBackend for MockBackend {
        fn encode(&self, text: &str) -> Vec<u32> {
            // 簡易トークン化: 空白区切り + 最低 1 トークン
            let mut toks: Vec<u32> = text
                .split_whitespace()
                .enumerate()
                .map(|(i, _)| (i as u32) + 1)
                .collect();
            if toks.is_empty() && !text.is_empty() {
                toks.push(1);
            }
            toks
        }

        fn cached_tokens_len(&self) -> usize {
            0
        }

        fn generate(
            &mut self,
            req: &GenerationRequest,
            on_piece: &mut dyn FnMut(&str) -> bool,
        ) -> Result<BackendGenStats, String> {
            self.last_sampling = Some(req.sampling);
            let mut generated = 0usize;
            let mut finish_reason = "stop".to_string();
            let mut timed_out = false;

            for p in &self.pieces {
                if generated >= req.max_tokens {
                    finish_reason = "length".to_string();
                    break;
                }
                if let Some(dl) = req.deadline {
                    if Instant::now() >= dl {
                        finish_reason = "length".to_string();
                        timed_out = true;
                        break;
                    }
                }
                if !self.delay_per_piece.is_zero() {
                    thread::sleep(self.delay_per_piece);
                }
                generated += 1;
                if !on_piece(p) {
                    break;
                }
            }

            Ok(BackendGenStats {
                prompt_tokens: req.prompt_tokens.len(),
                completion_tokens: generated,
                finish_reason,
                prefill_s: 0.001,
                decode_s: 0.01,
                cached_prefix_len: 0,
                timed_out,
            })
        }
    }

    fn spawn_mock_server(cfg: ApiServerConfig, backend: MockBackend) -> (String, Arc<SharedApiApp<MockBackend>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let app = Arc::new(SharedApiApp::new(cfg, backend));
        let app_srv = Arc::clone(&app);
        thread::spawn(move || serve_listener(listener, app_srv));
        (addr, app)
    }

    fn http_raw(addr: &str, req_text: &str) -> (u16, String, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req_text.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut buf = String::new();
        let _ = s.read_to_string(&mut buf);
        let (head, body) = buf.split_once("\r\n\r\n").unwrap_or((&buf, ""));
        let status_line = head.lines().next().unwrap_or("");
        let code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        (code, head.to_string(), body.to_string())
    }

    fn post_json(addr: &str, path: &str, payload: &Value) -> (u16, String, String) {
        let body = payload.to_string();
        let req = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            path,
            addr,
            body.len(),
            body
        );
        http_raw(addr, &req)
    }

    #[test]
    fn test_stop_sequence_filter_across_chunks() {
        let mut f = StopSequenceFilter::new(vec!["\nSTOP".to_string()]);
        let mut out = String::new();
        for ch in ["Hello", " world", "\nST", "OP", " ignored"] {
            let (em, hit) = f.push(ch);
            out.push_str(&em);
            if hit {
                break;
            }
        }
        out.push_str(&f.flush());
        assert_eq!(out, "Hello world");
        assert!(f.hit_stop());
    }

    #[test]
    fn test_think_filter_modes_split_and_strip() {
        let chunks = ["<thi", "nk>Step 1", "\nStep 2</th", "ink>\n\n{\"ok\": true}"];

        // Passthrough
        let mut fp = ThinkStreamFilter::new(ThinkMode::Passthrough);
        let mut cp = String::new();
        for c in chunks {
            cp.push_str(&fp.push(c).content);
        }
        cp.push_str(&fp.flush().content);
        assert_eq!(cp, "<think>Step 1\nStep 2</think>\n\n{\"ok\": true}");

        // Split
        let mut fs = ThinkStreamFilter::new(ThinkMode::Split);
        let (mut cs, mut rs) = (String::new(), String::new());
        for c in chunks {
            let d = fs.push(c);
            cs.push_str(&d.content);
            rs.push_str(&d.reasoning);
        }
        let tail = fs.flush();
        cs.push_str(&tail.content);
        rs.push_str(&tail.reasoning);
        assert_eq!(rs, "Step 1\nStep 2");
        assert_eq!(cs, "{\"ok\": true}");

        // Strip
        let mut fr = ThinkStreamFilter::new(ThinkMode::Strip);
        let mut cr = String::new();
        for c in chunks {
            let d = fr.push(c);
            assert!(d.reasoning.is_empty());
            cr.push_str(&d.content);
        }
        cr.push_str(&fr.flush().content);
        assert_eq!(cr, "{\"ok\": true}");
    }

    #[test]
    fn test_muse_glimmer_think_filter_split_strip_and_plain() {
        let chunks = [
            " ",
            "to=se",
            "lf<|mes",
            "sage|>",
            "Step 1: 17*24=408.\n",
            "Step 2: 408-18=390.<|e",
            "om|><|start|>",
            "assistant to=us",
            "er<|message|>",
            "\n答えは390です。",
        ];

        // Passthrough
        let mut fp = ThinkStreamFilter::new_for_template(
            ThinkMode::Passthrough,
            ChatTemplateKind::MuseGlimmer,
        );
        let mut cp = String::new();
        for c in chunks {
            cp.push_str(&fp.push(c).content);
        }
        cp.push_str(&fp.flush().content);
        assert_eq!(
            cp,
            " to=self<|message|>Step 1: 17*24=408.\nStep 2: 408-18=390.<|eom|><|start|>assistant to=user<|message|>\n答えは390です。"
        );

        // Split
        let mut fs = ThinkStreamFilter::new_for_template(
            ThinkMode::Split,
            ChatTemplateKind::MuseGlimmer,
        );
        let (mut cs, mut rs) = (String::new(), String::new());
        for c in chunks {
            let d = fs.push(c);
            cs.push_str(&d.content);
            rs.push_str(&d.reasoning);
        }
        let tail = fs.flush();
        cs.push_str(&tail.content);
        rs.push_str(&tail.reasoning);
        assert_eq!(rs, "Step 1: 17*24=408.\nStep 2: 408-18=390.");
        assert_eq!(cs, "答えは390です。");

        // Strip
        let mut fr = ThinkStreamFilter::new_for_template(
            ThinkMode::Strip,
            ChatTemplateKind::MuseGlimmer,
        );
        let mut cr = String::new();
        for c in chunks {
            let d = fr.push(c);
            assert!(d.reasoning.is_empty());
            cr.push_str(&d.content);
        }
        cr.push_str(&fr.flush().content);
        assert_eq!(cr, "答えは390です。");

        // 複数 to=self ブロック + to=commentary + to=user
        let multi = [
            "to=self<|message|>A<|eom|><|start|>assistant to=self<|message|>B",
            "<|eom|><|start|>assistant to=user<|message|>FINAL",
        ];
        let mut fm = ThinkStreamFilter::new_for_template(
            ThinkMode::Split,
            ChatTemplateKind::MuseGlimmer,
        );
        let (mut cm, mut rm) = (String::new(), String::new());
        for c in multi {
            let d = fm.push(c);
            cm.push_str(&d.content);
            rm.push_str(&d.reasoning);
        }
        let t = fm.flush();
        cm.push_str(&t.content);
        rm.push_str(&t.reasoning);
        assert_eq!(rm, "AB");
        assert_eq!(cm, "FINAL");

        // enable_thinking=false の通常回答（" to be" のように紛らわしい先頭でも欠損なし）
        let plain_chunks = [" ", "to", " be or not to be"];
        let mut fplain = ThinkStreamFilter::new_for_template(
            ThinkMode::Split,
            ChatTemplateKind::MuseGlimmer,
        );
        let (mut cplain, mut rplain) = (String::new(), String::new());
        for c in plain_chunks {
            let d = fplain.push(c);
            cplain.push_str(&d.content);
            rplain.push_str(&d.reasoning);
        }
        let t = fplain.flush();
        cplain.push_str(&t.content);
        rplain.push_str(&t.reasoning);
        assert_eq!(rplain, "");
        assert_eq!(cplain, " to be or not to be");
    }

    #[test]
    fn test_muse_glimmer_http_json_and_sse_think_modes() {
        let cfg = ApiServerConfig {
            model_name: "muse-glimmer-1.5-30b-ternary".to_string(),
            chat_template: ChatTemplateKind::MuseGlimmer,
            ..ApiServerConfig::default()
        };
        let backend = MockBackend::new(
            vec![
                " to=self<|message|>",
                "思考中...",
                "<|eom|><|start|>assistant to=user<|message|>",
                "最終回答です。",
            ],
            0,
        );
        let (addr, _) = spawn_mock_server(cfg, backend);

        // JSON split
        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "テスト"}],
                "enable_thinking": true,
                "think_mode": "split"
            }),
        );
        assert_eq!(code, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "思考中...");
        assert_eq!(v["choices"][0]["message"]["content"], "最終回答です。");

        // JSON strip
        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "テスト"}],
                "enable_thinking": true,
                "think_mode": "strip"
            }),
        );
        assert_eq!(code, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["choices"][0]["message"].get("reasoning_content").is_none());
        assert_eq!(v["choices"][0]["message"]["content"], "最終回答です。");

        // SSE split
        let (code, head, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "テスト"}],
                "enable_thinking": true,
                "think_mode": "split",
                "stream": true
            }),
        );
        assert_eq!(code, 200);
        assert!(head.contains("text/event-stream"));
        assert!(body.contains("\"reasoning_content\":\"思考中...\""));
        assert!(body.contains("\"content\":\"最終回答です。\""));
        assert!(!body.contains("<|eom|>"));
        assert!(!body.contains("to=self"));
    }

    #[test]
    fn test_models_and_chat_completions_json_and_sse() {
        let cfg = ApiServerConfig::default();
        let backend = MockBackend::new(
            vec!["<think>", "check", "</think>", "\n\n", "OK", "!"],
            0,
        );
        let (addr, app) = spawn_mock_server(cfg, backend);

        // 1. GET /v1/models
        let (code, _, body) = http_raw(&addr, &format!("GET /v1/models HTTP/1.1\r\nHost: {}\r\n\r\n", addr));
        assert_eq!(code, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "ternary-bonsai-2.5-27b");

        // 2. POST /v1/chat/completions (non-stream, passthrough default, temperature/top_p)
        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "model": "ternary-bonsai-2.5-27b",
                "messages": [
                    {"role": "system", "content": "You are a QA reviewer."},
                    {"role": "user", "content": "Review this."}
                ],
                "temperature": 0.3,
                "top_p": 0.9,
                "max_tokens": 32
            }),
        );
        assert_eq!(code, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["content"], "<think>check</think>\n\nOK!");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
        assert_eq!(v["usage"]["completion_tokens"], 6);
        assert_eq!(
            v["usage"]["total_tokens"].as_u64().unwrap(),
            v["usage"]["prompt_tokens"].as_u64().unwrap() + 6
        );
        let last_s = app.backend.lock().unwrap().last_sampling.unwrap();
        assert!((last_s.temperature - 0.3).abs() < 1e-5);
        assert!((last_s.top_p - 0.9).abs() < 1e-5);

        // 3. POST /v1/chat/completions (non-stream, think_mode=split + stop)
        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "think_mode": "split",
                "stop": ["!"]
            }),
        );
        assert_eq!(code, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "check");
        assert_eq!(v["choices"][0]["message"]["content"], "OK");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");

        // 4. POST /v1/chat/completions (SSE stream + include_usage + think_mode=strip)
        let (code, head, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "stream test"}],
                "stream": true,
                "stream_options": {"include_usage": true},
                "think_mode": "strip"
            }),
        );
        assert_eq!(code, 200);
        assert!(head.contains("text/event-stream"));
        assert!(body.contains("data: [DONE]"));
        assert!(body.contains("\"completion_tokens\":6"));
        assert!(!body.contains("<think>"));
        assert!(body.contains("\"content\":\"OK\""));
    }

    #[test]
    fn test_openai_error_responses() {
        let cfg = ApiServerConfig::default();
        let backend = MockBackend::new(vec!["hi"], 0);
        let (addr, _) = spawn_mock_server(cfg, backend);

        // Invalid temperature
        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": -1.0
            }),
        );
        assert_eq!(code, 400);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "temperature");
        assert_eq!(v["error"]["code"], "invalid_parameter");

        // Empty messages
        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({"messages": []}),
        );
        assert_eq!(code, 400);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_messages");

        // 404 endpoint
        let (code, _, body) = http_raw(&addr, &format!("GET /v1/unknown HTTP/1.1\r\nHost: {}\r\n\r\n", addr));
        assert_eq!(code, 404);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "not_found");
    }

    #[test]
    fn test_queue_serialization_busy_429_and_timeout_503() {
        // max_queue = 1, queue_timeout = 1s, 各リクエストは約 400ms
        let cfg = ApiServerConfig {
            max_queue: 1,
            queue_timeout_secs: 1,
            ..ApiServerConfig::default()
        };
        let backend = MockBackend::new(vec!["a", "b", "c", "d"], 120);
        let (addr, _) = spawn_mock_server(cfg, backend);

        let payload = json!({"messages": [{"role": "user", "content": "slow"}]});
        let a1 = addr.clone();
        let p1 = payload.clone();
        let h1 = thread::spawn(move || post_json(&a1, "/v1/chat/completions", &p1));

        thread::sleep(Duration::from_millis(60));
        let a2 = addr.clone();
        let p2 = payload.clone();
        let h2 = thread::spawn(move || post_json(&a2, "/v1/chat/completions", &p2));

        thread::sleep(Duration::from_millis(60));
        // 1件実行中 + 1件待機中 (= max_queue) なので 3件目は即 429
        let (code3, head3, body3) = post_json(&addr, "/v1/chat/completions", &payload);
        assert_eq!(code3, 429);
        assert!(head3.contains("Retry-After: 5"));
        let v3: Value = serde_json::from_str(&body3).unwrap();
        assert_eq!(v3["error"]["type"], "rate_limit_error");
        assert_eq!(v3["error"]["code"], "server_busy");

        let (code1, _, _) = h1.join().unwrap();
        let (code2, _, _) = h2.join().unwrap();
        assert_eq!(code1, 200);
        assert_eq!(code2, 200);
    }

    #[test]
    fn test_queue_timeout_returns_503_before_sse_headers() {
        // max_queue = 2, queue_timeout = 1s, 1件目が約 1.6s かかる -> 2件目 (stream=true) が 503 JSON で返る
        let cfg = ApiServerConfig {
            max_queue: 2,
            queue_timeout_secs: 1,
            ..ApiServerConfig::default()
        };
        let backend = MockBackend::new(vec!["1", "2", "3", "4"], 420);
        let (addr, _) = spawn_mock_server(cfg, backend);

        let a1 = addr.clone();
        let h1 = thread::spawn(move || {
            post_json(
                &a1,
                "/v1/chat/completions",
                &json!({"messages": [{"role": "user", "content": "long"}]}),
            )
        });

        thread::sleep(Duration::from_millis(80));
        let (code2, head2, body2) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "waiting sse"}],
                "stream": true
            }),
        );
        assert_eq!(code2, 503);
        assert!(head2.contains("application/json"));
        assert!(head2.contains("Retry-After: 5"));
        let v2: Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(v2["error"]["type"], "server_error");
        assert_eq!(v2["error"]["code"], "queue_timeout");

        let (code1, _, _) = h1.join().unwrap();
        assert_eq!(code1, 200);
    }

    #[test]
    fn test_model_attribution_header_json_sse_and_models() {
        let attr = "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)";
        let cfg = ApiServerConfig {
            model_name: "loyal-puli-1.5-30b-ternary".to_string(),
            chat_template: ChatTemplateKind::MuseGlimmer,
            model_attribution: Some(attr.to_string()),
            ..ApiServerConfig::default()
        };
        let backend = MockBackend::new(vec!["Paris", "."], 0);
        let (addr, _) = spawn_mock_server(cfg, backend);

        let (mc, mhead, mbody) =
            http_raw(&addr, &format!("GET /v1/models HTTP/1.1\r\nHost: {}\r\n\r\n", addr));
        assert_eq!(mc, 200);
        assert!(mhead.contains(&format!("X-Model-Attribution: {}", attr)));
        let mv: Value = serde_json::from_str(&mbody).unwrap();
        assert_eq!(mv["data"][0]["attribution"], attr);

        let (jc, jhead, _) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "hi"}]}),
        );
        assert_eq!(jc, 200);
        assert!(jhead.contains(&format!("X-Model-Attribution: {}", attr)));

        let (sc, shead, sbody) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "hi"}], "stream": true}),
        );
        assert_eq!(sc, 200);
        assert!(shead.contains(&format!("X-Model-Attribution: {}", attr)));
        assert!(sbody.contains("\"timings\""));
        assert!(sbody.contains("\"queue_wait_ms\""));
    }

    #[test]
    fn test_client_disconnect_aborts_non_streaming_generation_and_frees_slot() {
        let cfg = ApiServerConfig {
            max_queue: 2,
            queue_timeout_secs: 5,
            ..ApiServerConfig::default()
        };
        // 40 tokens × 50ms = 2.0s かかる遅い生成
        let pieces: Vec<&str> = vec!["tok "; 40];
        let backend = MockBackend::new(pieces, 50);
        let (addr, _) = spawn_mock_server(cfg, backend);

        // クライアント1: 非ストリーム POST を送った直後に切断!
        let payload = json!({"messages": [{"role": "user", "content": "slow"}]}).to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            addr,
            payload.len(),
            payload
        );
        {
            let mut s1 = TcpStream::connect(&addr).unwrap();
            s1.write_all(req.as_bytes()).unwrap();
            s1.flush().unwrap();
            thread::sleep(Duration::from_millis(90));
            drop(s1);
        }

        // 切断検知で即座に中断・枠解放されるため、2.0s 待たずに次リクエストがすぐ通る!
        let t0 = Instant::now();
        let (code2, _, body2) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "fast"}], "max_tokens": 2}),
        );
        let elapsed = t0.elapsed();
        assert_eq!(code2, 200);
        assert!(
            elapsed < Duration::from_millis(800),
            "expected prompt abort on client disconnect, took {:?}",
            elapsed
        );
        let v2: Value = serde_json::from_str(&body2).unwrap();
        assert!(v2["timings"]["queue_wait_ms"].as_f64().is_some());
        assert!(v2["timings"]["predicted_per_second"].as_f64().is_some());
    }

    #[test]
    fn test_muse_glimmer_thinking_budget_sets_reasoning_strength() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: MessageContent::Text("Solve x+1=2".to_string()),
            ..Default::default()
        }];
        let p_min = format_muse_glimmer_chat_with_budget(&msgs, true, Some(512));
        assert!(p_min.contains("Reasoning strength: 64."));
        let p_low = format_muse_glimmer_chat_with_budget(&msgs, true, Some(2048));
        assert!(p_low.contains("Reasoning strength: 128."));
        let p_med = format_muse_glimmer_chat_with_budget(&msgs, true, Some(4096));
        assert!(p_med.contains("Reasoning strength: 256."));
        let p_6k = format_muse_glimmer_chat_with_budget(&msgs, true, Some(6144));
        assert!(p_6k.contains("Reasoning strength: 256."));
        let p_hi = format_muse_glimmer_chat_with_budget(&msgs, true, Some(8192));
        assert!(p_hi.contains("Reasoning strength: 384."));
        let p_max = format_muse_glimmer_chat_with_budget(&msgs, true, Some(12000));
        assert!(p_max.contains("Reasoning strength: 512."));
        let p_off = format_muse_glimmer_chat_with_budget(&msgs, false, Some(4096));
        assert!(p_off.contains("Reasoning strength: 8."));
    }

    #[test]
    fn test_reasoning_effort_mapping_validation_and_soft_winddown_split() {
        assert_eq!(parse_reasoning_effort("none"), Some((false, None, 8)));
        assert_eq!(parse_reasoning_effort("low"), Some((true, Some(2048), 128)));
        assert_eq!(parse_reasoning_effort("medium"), Some((true, Some(4096), 256)));
        assert_eq!(parse_reasoning_effort("high"), Some((true, Some(6144), 384)));
        assert_eq!(parse_reasoning_effort("xhigh"), Some((true, Some(8192), 512)));
        assert_eq!(parse_reasoning_effort("bogus"), None);

        // 本文予約枠付きクランプの検証（content="" 防止）
        assert_eq!(clamp_thinking_budget_to_max_tokens(Some(6144), 4096), Some(3072));
        assert_eq!(clamp_thinking_budget_to_max_tokens(Some(6144), 8192), Some(6144));
        assert_eq!(clamp_thinking_budget_to_max_tokens(Some(6144), 512), Some(384));
        assert_eq!(clamp_thinking_budget_to_max_tokens(Some(128), 1024), Some(128));
        assert_eq!(clamp_thinking_budget_to_max_tokens(None, 4096), None);
        assert_eq!(clamp_thinking_budget_to_max_tokens(Some(0), 4096), None);

        // Soft wind-down 注入文字列が reasoning_content 側へ綺麗に分離され content へ漏れないこと
        let mut f = ThinkStreamFilter::new_for_template(ThinkMode::Split, ChatTemplateKind::MuseGlimmer);
        let d1 = f.push(" to=self<|message|>Step 1 analysis.");
        let d2 = f.push("\n\nThinking budget reached. I will now output only the final answer.<|eom|><|start|>assistant to=user<|message|>");
        let d3 = f.push("def solve():\n    return 42");
        let df = f.flush();
        let reasoning = format!("{}{}{}{}", d1.reasoning, d2.reasoning, d3.reasoning, df.reasoning);
        let content = format!("{}{}{}{}", d1.content, d2.content, d3.content, df.content);
        assert!(reasoning.contains("Step 1 analysis."));
        assert!(reasoning.contains("Thinking budget reached."));
        assert_eq!(content, "def solve():\n    return 42");

        // HTTP API レベルで reasoning_effort=high / invalid の挙動を検証
        let cfg = ApiServerConfig {
            chat_template: ChatTemplateKind::MuseGlimmer,
            default_enable_thinking: true,
            default_think_mode: ThinkMode::Split,
            default_max_thinking_tokens: Some(4096),
            ..ApiServerConfig::default()
        };
        let (addr, _) = spawn_mock_server(cfg, MockBackend::new(vec![" to=user<|message|>OK"], 0));
        let (ok_code, _, _) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "high"
            }),
        );
        assert_eq!(ok_code, 200);
        let (bad_code, _, bad_body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "ultra_invalid"
            }),
        );
        assert_eq!(bad_code, 400);
        assert!(bad_body.contains("invalid reasoning_effort"));
    }

    #[test]
    fn test_muse_glimmer_tools_prompt_and_atem_tool_calls_json_and_sse() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "detailed": {"type": "boolean"}
                    },
                    "required": ["city"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: MessageContent::Text("Tokyo weather?".to_string()),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: MessageContent::Null,
                tool_calls: Some(vec![json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\",\"days\":3}"}
                })]),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".to_string(),
                tool_call_id: Some("call_1".to_string()),
                content: MessageContent::Text("{\"temp\":22}".to_string()),
                ..Default::default()
            },
        ];
        let prompt = format_muse_glimmer_chat_full(&msgs, false, None, Some(&tools), None, None);
        assert!(prompt.contains("<atem:function_calls>"));
        assert!(prompt.contains("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">"));
        assert!(prompt.ends_with("<|start|>assistant"));

        let cfg = ApiServerConfig {
            chat_template: ChatTemplateKind::MuseGlimmer,
            default_enable_thinking: true,
            default_think_mode: ThinkMode::Split,
            ..ApiServerConfig::default()
        };
        let pieces = vec![
            " to=self<|message|>Need weather.",
            "<|eom|><|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "<atem:parameter name=\"detailed\">true</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>",
        ];
        let (addr, _) = spawn_mock_server(cfg, MockBackend::new(pieces, 0));

        // JSON mode
        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                "tools": tools
            }),
        );
        assert_eq!(code, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "Need weather.");
        assert!(v["choices"][0]["message"]["content"].is_null());
        let tc = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
        let parsed_args: Value =
            serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_args["city"], "Tokyo");
        assert_eq!(parsed_args["days"], 3);
        assert_eq!(parsed_args["detailed"], true);

        // SSE mode
        let (scode, _, sbody) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                "tools": tools,
                "stream": true
            }),
        );
        assert_eq!(scode, 200);
        assert!(sbody.contains("\"tool_calls\""));
        assert!(sbody.contains("\"finish_reason\":\"tool_calls\""));
    }

    #[test]
    fn test_qwen35_tool_calls_and_response_format_validation() {
        let cfg = ApiServerConfig {
            chat_template: ChatTemplateKind::Qwen35,
            default_think_mode: ThinkMode::Split,
            ..ApiServerConfig::default()
        };
        let pieces = vec![
            "<tool_call>\n{\"name\":\"calc\",\"arguments\":{\"expr\":\"2+2\"}}\n</tool_call>",
        ];
        let (addr, _) = spawn_mock_server(cfg, MockBackend::new(pieces, 0));

        let (code, _, body) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "2+2?"}],
                "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
            }),
        );
        assert_eq!(code, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "calc");

        // json_schema without schema object -> 400
        let (bad_code, _, _) = post_json(
            &addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_schema"}
            }),
        );
        assert_eq!(bad_code, 400);
    }
}
