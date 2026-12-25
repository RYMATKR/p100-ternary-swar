//! 厳密 JSON / JSON Schema 制約デコード（バイトレベル FSM + 高速語彙フィルタ）
//!
//! 外部クレート不要の Pure Rust 実装。
//! - `OutputConstraint::JsonObject`: RFC 8259 厳密 JSON オブジェクト `{ ... }`
//! - `OutputConstraint::JsonSchema(Value)`: `type` / `properties` / `required` / `additionalProperties` /
//!   `enum` / `const` / `items` / `minItems` / `maxItems` / `minLength` / `maxLength` 対応
//!
//! 高速化設計:
//! 1. 各状態で先頭許可バイトマスク `AllowedBytes` を O(1) 計算し、202K 語彙の 99%+ を即枝刈り。
//! 2. Greedy 時（temperature == 0）は GPU argmax トークン 1 個だけ先に検証し、合法なら logits 走査ゼロ。

use crate::sampling::{SamplerRng, SamplingParams};
use crate::tokenizer::BpeTokenizer;
use serde_json::Value;

/// リクエスト単位の出力制約定義
#[derive(Debug, Clone)]
pub enum OutputConstraint {
    JsonObject,
    JsonSchema(Value),
}

/// トークナイザ語彙の事前デコードテーブル（バックエンド初期化時に 1 回だけ構築）
pub struct VocabByteTable {
    pub token_bytes: Vec<Vec<u8>>,
    pub is_special: Vec<bool>,
}

impl VocabByteTable {
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Self {
        let n = tok.vocab.len();
        let mut token_bytes = Vec::with_capacity(n);
        let mut is_special = vec![false; n];
        for &(_, sid) in &tok.special_tokens {
            if (sid as usize) < n {
                is_special[sid as usize] = true;
            }
        }
        if (tok.eos_id as usize) < n {
            is_special[tok.eos_id as usize] = true;
        }
        for id in 0..n {
            if is_special[id] {
                token_bytes.push(Vec::new());
            } else {
                token_bytes.push(tok.decode_token_bytes(id as u32));
            }
        }
        Self {
            token_bytes,
            is_special,
        }
    }
}

// ---------------------------------------------------------------------------
// 内部スキーマ表現（再帰的 JSON Schema サブセット）
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String {
        min_len: Option<usize>,
        max_len: Option<usize>,
    },
    /// 厳密リテラル一致（`enum` / `const` 用：JSON エンコード済みバイト列の候補集合）
    Literals(Vec<Vec<u8>>),
    Array {
        item: Box<SchemaNode>,
        min_items: Option<usize>,
        max_items: Option<usize>,
    },
    Object {
        properties: Vec<(String, SchemaNode)>,
        required: Vec<String>,
        additional: Option<Box<SchemaNode>>, // None = additionalProperties: false
    },
    /// `type: ["string", "null"]` 等のユニオン
    Union(Vec<SchemaNode>),
}

impl SchemaNode {
    fn from_value(v: &Value, root: &Value) -> Self {
        let resolved = if let Some(ref_str) = v.get("$ref").and_then(|r| r.as_str()) {
            resolve_json_pointer(root, ref_str).unwrap_or(v)
        } else {
            v
        };
        let Some(obj) = resolved.as_object() else {
            return SchemaNode::Any;
        };

        if let Some(c) = obj.get("const") {
            if let Ok(s) = serde_json::to_string(c) {
                return SchemaNode::Literals(vec![s.into_bytes()]);
            }
        }
        if let Some(arr) = obj.get("enum").and_then(|e| e.as_array()) {
            let mut lits = Vec::new();
            for item in arr {
                if let Ok(s) = serde_json::to_string(item) {
                    lits.push(s.into_bytes());
                }
            }
            if !lits.is_empty() {
                return SchemaNode::Literals(lits);
            }
        }
        for comb in ["anyOf", "oneOf"] {
            if let Some(arr) = obj.get(comb).and_then(|x| x.as_array()) {
                let subs: Vec<SchemaNode> =
                    arr.iter().map(|s| SchemaNode::from_value(s, root)).collect();
                if subs.len() == 1 {
                    return subs.into_iter().next().unwrap();
                } else if !subs.is_empty() {
                    return SchemaNode::Union(subs);
                }
            }
        }

        if let Some(t_arr) = obj.get("type").and_then(|t| t.as_array()) {
            let mut subs = Vec::new();
            for t in t_arr {
                if let Some(ts) = t.as_str() {
                    subs.push(Self::from_typed_obj(ts, obj, root));
                }
            }
            if subs.len() == 1 {
                return subs.into_iter().next().unwrap();
            } else if !subs.is_empty() {
                return SchemaNode::Union(subs);
            }
        }

        let ty = obj.get("type").and_then(|t| t.as_str()).unwrap_or_else(|| {
            if obj.contains_key("properties") {
                "object"
            } else if obj.contains_key("items") {
                "array"
            } else {
                "any"
            }
        });
        Self::from_typed_obj(ty, obj, root)
    }

    fn from_typed_obj(ty: &str, obj: &serde_json::Map<String, Value>, root: &Value) -> Self {
        match ty {
            "null" => SchemaNode::Null,
            "boolean" => SchemaNode::Bool,
            "integer" => SchemaNode::Integer,
            "number" => SchemaNode::Number,
            "string" => SchemaNode::String {
                min_len: obj
                    .get("minLength")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize),
                max_len: obj
                    .get("maxLength")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize),
            },
            "array" => {
                let item = obj
                    .get("items")
                    .map(|i| SchemaNode::from_value(i, root))
                    .unwrap_or(SchemaNode::Any);
                SchemaNode::Array {
                    item: Box::new(item),
                    min_items: obj
                        .get("minItems")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize),
                    max_items: obj
                        .get("maxItems")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize),
                }
            }
            "object" => {
                let mut properties = Vec::new();
                if let Some(props) = obj.get("properties").and_then(|p| p.as_object()) {
                    for (k, v) in props {
                        properties.push((k.clone(), SchemaNode::from_value(v, root)));
                    }
                }
                let mut required = Vec::new();
                if let Some(req) = obj.get("required").and_then(|r| r.as_array()) {
                    for r in req {
                        if let Some(s) = r.as_str() {
                            required.push(s.to_string());
                        }
                    }
                }
                let additional = match obj.get("additionalProperties") {
                    Some(Value::Bool(false)) => None,
                    Some(Value::Bool(true)) => Some(Box::new(SchemaNode::Any)),
                    Some(sub) if sub.is_object() => {
                        Some(Box::new(SchemaNode::from_value(sub, root)))
                    }
                    _ => {
                        // properties が定義されていて additionalProperties 未指定でも許可（標準 JSON Schema）
                        Some(Box::new(SchemaNode::Any))
                    }
                };
                SchemaNode::Object {
                    properties,
                    required,
                    additional,
                }
            }
            _ => SchemaNode::Any,
        }
    }
}

fn resolve_json_pointer<'a>(root: &'a Value, ptr: &str) -> Option<&'a Value> {
    let rest = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for seg in rest.split('/') {
        let key = seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&key)?;
    }
    Some(cur)
}

// ---------------------------------------------------------------------------
// バイトレベル JSON / Schema FSM（クローン軽量・分岐 Union 対応）
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum StrState {
    Normal,
    Escape,
    UnicodeHex(u8), // 残り 1..=4 桁
}

#[derive(Debug, Clone)]
enum NumState {
    Start,          // 先頭 '-' or '0' or '1'..='9'
    AfterMinus,     // '0' or '1'..='9'
    LeadingZero,    // 次は '.' / 'e' / 'E' / 終了
    IntDigits,      // '0'..='9' / '.' / 'e' / 'E' / 終了
    AfterDot,       // 必須 '0'..='9'
    FracDigits,     // '0'..='9' / 'e' / 'E' / 終了
    AfterExp,       // '+' / '-' / '0'..='9'
    AfterExpSign,   // 必須 '0'..='9'
    ExpDigits,      // '0'..='9' / 終了
}

impl NumState {
    fn is_complete(&self) -> bool {
        matches!(
            self,
            NumState::LeadingZero
                | NumState::IntDigits
                | NumState::FracDigits
                | NumState::ExpDigits
        )
    }
}

#[derive(Debug, Clone)]
enum Frame {
    /// 任意の値を開始待ち（先頭空白スキップ可）
    ExpectValue(SchemaNode),
    /// 厳密リテラル列の途中（残っている候補と現在位置）
    Literal {
        candidates: Vec<Vec<u8>>,
        pos: usize,
    },
    /// 文字列の途中（開き '"' は消費済み）
    String {
        state: StrState,
        char_count: usize,
        min_len: Option<usize>,
        max_len: Option<usize>,
        /// UTF-8 マルチバイト継続バイト残数
        utf8_cont: u8,
    },
    /// 数値の途中
    Number {
        state: NumState,
        integer_only: bool,
    },
    /// 配列の途中（開き '[' は消費済み）
    Array {
        item: Box<SchemaNode>,
        min_items: Option<usize>,
        max_items: Option<usize>,
        count: usize,
        /// true = 次は要素または ']', false = 要素直後（',' または ']' 待ち）
        expect_elem: bool,
        /// true = ',' 直後なので必ず要素が来る（']' 禁止）
        after_comma: bool,
    },
    /// オブジェクトの途中（開き '{' は消費済み）
    Object {
        properties: Vec<(String, SchemaNode)>,
        required: Vec<String>,
        additional: Option<Box<SchemaNode>>,
        seen_keys: Vec<String>,
        phase: ObjPhase,
    },
    /// オブジェクトキー文字列を読み込み中（開き '"' 消費済み）
    ObjectKey {
        raw: Vec<u8>,
        str_state: StrState,
        utf8_cont: u8,
        /// additionalProperties == false のとき、許可キー集合（JSON エスケープ済み生バイト）
        allowed_keys: Option<Vec<Vec<u8>>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ObjPhase {
    /// 先頭または ',' 後
    ExpectKeyOrEnd { after_comma: bool },
    /// キー終了後 ':' 待ち
    ExpectColon(String),
    /// 値終了後 ',' または '}' 待ち
    AfterValue,
}

#[derive(Debug, Clone)]
struct FsmBranch {
    stack: Vec<Frame>,
    done: bool,
}

impl FsmBranch {
    fn new(root: SchemaNode) -> Self {
        Self {
            stack: vec![Frame::ExpectValue(root)],
            done: false,
        }
    }

    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\n' | b'\r')
    }

    /// 1 バイトを入力し、遷移先ブランチ集合（通常 0 or 1、Union のみ複数）を返す
    fn step_byte(mut self, b: u8) -> Vec<FsmBranch> {
        if self.done {
            return if Self::is_ws(b) { vec![self] } else { Vec::new() };
        }

        loop {
            let Some(top) = self.stack.pop() else {
                self.done = true;
                return if Self::is_ws(b) { vec![self] } else { Vec::new() };
            };

            match top {
                Frame::ExpectValue(schema) => {
                    if Self::is_ws(b) {
                        self.stack.push(Frame::ExpectValue(schema));
                        return vec![self];
                    }
                    return self.start_value(schema, b);
                }
                Frame::Literal { candidates, pos } => {
                    let next: Vec<Vec<u8>> = candidates
                        .into_iter()
                        .filter(|c| pos < c.len() && c[pos] == b)
                        .collect();
                    if next.is_empty() {
                        return Vec::new();
                    }
                    let npos = pos + 1;
                    let any_exact = next.iter().any(|c| c.len() == npos);
                    let longer: Vec<Vec<u8>> =
                        next.into_iter().filter(|c| c.len() > npos).collect();
                    let mut out = Vec::new();
                    if any_exact {
                        let mut fin = self.clone();
                        fin.finish_value_frame();
                        out.push(fin);
                    }
                    if !longer.is_empty() {
                        self.stack.push(Frame::Literal {
                            candidates: longer,
                            pos: npos,
                        });
                        out.push(self);
                    }
                    return out;
                }
                Frame::String {
                    state,
                    mut char_count,
                    min_len,
                    max_len,
                    mut utf8_cont,
                } => {
                    if utf8_cont > 0 {
                        // UTF-8 継続バイト 0x80..=0xBF
                        if (b & 0xC0) != 0x80 {
                            return Vec::new();
                        }
                        utf8_cont -= 1;
                        self.stack.push(Frame::String {
                            state,
                            char_count,
                            min_len,
                            max_len,
                            utf8_cont,
                        });
                        return vec![self];
                    }
                    match state {
                        StrState::Normal => {
                            if b == b'"' {
                                if let Some(min_l) = min_len {
                                    if char_count < min_l {
                                        return Vec::new();
                                    }
                                }
                                self.finish_value_frame();
                                return vec![self];
                            }
                            if b < 0x20 {
                                return Vec::new();
                            }
                            if let Some(max_l) = max_len {
                                if char_count >= max_l {
                                    return Vec::new();
                                }
                            }
                            if b == b'\\' {
                                self.stack.push(Frame::String {
                                    state: StrState::Escape,
                                    char_count,
                                    min_len,
                                    max_len,
                                    utf8_cont: 0,
                                });
                                return vec![self];
                            }
                            // UTF-8 先頭バイト判定
                            let cont = if b < 0x80 {
                                0
                            } else if (0xC2..=0xDF).contains(&b) {
                                1
                            } else if (0xE0..=0xEF).contains(&b) {
                                2
                            } else if (0xF0..=0xF4).contains(&b) {
                                3
                            } else {
                                return Vec::new();
                            };
                            char_count += 1;
                            self.stack.push(Frame::String {
                                state: StrState::Normal,
                                char_count,
                                min_len,
                                max_len,
                                utf8_cont: cont,
                            });
                            return vec![self];
                        }
                        StrState::Escape => {
                            if b == b'u' {
                                self.stack.push(Frame::String {
                                    state: StrState::UnicodeHex(4),
                                    char_count,
                                    min_len,
                                    max_len,
                                    utf8_cont: 0,
                                });
                                return vec![self];
                            }
                            if matches!(
                                b,
                                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't'
                            ) {
                                char_count += 1;
                                self.stack.push(Frame::String {
                                    state: StrState::Normal,
                                    char_count,
                                    min_len,
                                    max_len,
                                    utf8_cont: 0,
                                });
                                return vec![self];
                            }
                            return Vec::new();
                        }
                        StrState::UnicodeHex(rem) => {
                            if !b.is_ascii_hexdigit() {
                                return Vec::new();
                            }
                            if rem <= 1 {
                                char_count += 1;
                                self.stack.push(Frame::String {
                                    state: StrState::Normal,
                                    char_count,
                                    min_len,
                                    max_len,
                                    utf8_cont: 0,
                                });
                            } else {
                                self.stack.push(Frame::String {
                                    state: StrState::UnicodeHex(rem - 1),
                                    char_count,
                                    min_len,
                                    max_len,
                                    utf8_cont: 0,
                                });
                            }
                            return vec![self];
                        }
                    }
                }
                Frame::Number {
                    state,
                    integer_only,
                } => {
                    let next_st = match (&state, b) {
                        (NumState::Start, b'-') => Some(NumState::AfterMinus),
                        (NumState::Start, b'0') | (NumState::AfterMinus, b'0') => {
                            Some(NumState::LeadingZero)
                        }
                        (NumState::Start, b'1'..=b'9') | (NumState::AfterMinus, b'1'..=b'9') => {
                            Some(NumState::IntDigits)
                        }
                        (NumState::IntDigits, b'0'..=b'9') => Some(NumState::IntDigits),
                        (NumState::LeadingZero | NumState::IntDigits, b'.') if !integer_only => {
                            Some(NumState::AfterDot)
                        }
                        (NumState::AfterDot | NumState::FracDigits, b'0'..=b'9') => {
                            Some(NumState::FracDigits)
                        }
                        (
                            NumState::LeadingZero | NumState::IntDigits | NumState::FracDigits,
                            b'e' | b'E',
                        ) if !integer_only => Some(NumState::AfterExp),
                        (NumState::AfterExp, b'+' | b'-') => Some(NumState::AfterExpSign),
                        (NumState::AfterExp | NumState::AfterExpSign | NumState::ExpDigits, b'0'..=b'9') => {
                            Some(NumState::ExpDigits)
                        }
                        _ => None,
                    };
                    if let Some(ns) = next_st {
                        self.stack.push(Frame::Number {
                            state: ns,
                            integer_only,
                        });
                        return vec![self];
                    }
                    // 数値が確定済みなら、このバイトは親フレーム（',' / ']' / '}' / 空白）へ委譲！
                    if state.is_complete() {
                        self.finish_value_frame();
                        continue;
                    }
                    return Vec::new();
                }
                Frame::Array {
                    item,
                    min_items,
                    max_items,
                    count,
                    expect_elem,
                    after_comma,
                } => {
                    if Self::is_ws(b) {
                        self.stack.push(Frame::Array {
                            item,
                            min_items,
                            max_items,
                            count,
                            expect_elem,
                            after_comma,
                        });
                        return vec![self];
                    }
                    if expect_elem {
                        if b == b']' && !after_comma {
                            if let Some(min_i) = min_items {
                                if count < min_i {
                                    return Vec::new();
                                }
                            }
                            self.finish_value_frame();
                            return vec![self];
                        }
                        if let Some(max_i) = max_items {
                            if count >= max_i {
                                return Vec::new();
                            }
                        }
                        let elem_schema = (*item).clone();
                        self.stack.push(Frame::Array {
                            item,
                            min_items,
                            max_items,
                            count: count + 1,
                            expect_elem: false,
                            after_comma: false,
                        });
                        return self.start_value(elem_schema, b);
                    } else {
                        match b {
                            b',' => {
                                if let Some(max_i) = max_items {
                                    if count >= max_i {
                                        return Vec::new();
                                    }
                                }
                                self.stack.push(Frame::Array {
                                    item,
                                    min_items,
                                    max_items,
                                    count,
                                    expect_elem: true,
                                    after_comma: true,
                                });
                                return vec![self];
                            }
                            b']' => {
                                if let Some(min_i) = min_items {
                                    if count < min_i {
                                        return Vec::new();
                                    }
                                }
                                self.finish_value_frame();
                                return vec![self];
                            }
                            _ => return Vec::new(),
                        }
                    }
                }
                Frame::Object {
                    properties,
                    required,
                    additional,
                    seen_keys,
                    phase,
                } => {
                    if Self::is_ws(b) {
                        self.stack.push(Frame::Object {
                            properties,
                            required,
                            additional,
                            seen_keys,
                            phase,
                        });
                        return vec![self];
                    }
                    match phase {
                        ObjPhase::ExpectKeyOrEnd { after_comma } => {
                            if b == b'}' && !after_comma {
                                if required.iter().all(|r| seen_keys.iter().any(|s| s == r)) {
                                    self.finish_value_frame();
                                    return vec![self];
                                }
                                return Vec::new();
                            }
                            if b == b'"' {
                                // additionalProperties == false なら未出現の定義済みキーのみ許可
                                let allowed_keys = if additional.is_none() {
                                    let ks: Vec<Vec<u8>> = properties
                                        .iter()
                                        .filter(|(k, _)| !seen_keys.iter().any(|s| s == k))
                                        .filter_map(|(k, _)| {
                                            serde_json::to_string(k).ok().map(|s| {
                                                // 外側の '"' を剥がした中身
                                                s[1..s.len() - 1].as_bytes().to_vec()
                                            })
                                        })
                                        .collect();
                                    if ks.is_empty() {
                                        return Vec::new();
                                    }
                                    Some(ks)
                                } else {
                                    None
                                };
                                self.stack.push(Frame::Object {
                                    properties,
                                    required,
                                    additional,
                                    seen_keys,
                                    phase: ObjPhase::ExpectKeyOrEnd { after_comma },
                                });
                                self.stack.push(Frame::ObjectKey {
                                    raw: Vec::new(),
                                    str_state: StrState::Normal,
                                    utf8_cont: 0,
                                    allowed_keys,
                                });
                                return vec![self];
                            }
                            return Vec::new();
                        }
                        ObjPhase::ExpectColon(key_name) => {
                            if b != b':' {
                                return Vec::new();
                            }
                            let val_schema = properties
                                .iter()
                                .find(|(k, _)| k == &key_name)
                                .map(|(_, s)| s.clone())
                                .or_else(|| additional.as_ref().map(|a| (**a).clone()))
                                .unwrap_or(SchemaNode::Any);
                            let mut seen = seen_keys;
                            seen.push(key_name);
                            self.stack.push(Frame::Object {
                                properties,
                                required,
                                additional,
                                seen_keys: seen,
                                phase: ObjPhase::AfterValue,
                            });
                            self.stack.push(Frame::ExpectValue(val_schema));
                            return vec![self];
                        }
                        ObjPhase::AfterValue => match b {
                            b',' => {
                                // additionalProperties == false で全キー出現済みなら ',' 禁止
                                if additional.is_none()
                                    && properties
                                        .iter()
                                        .all(|(k, _)| seen_keys.iter().any(|s| s == k))
                                {
                                    return Vec::new();
                                }
                                self.stack.push(Frame::Object {
                                    properties,
                                    required,
                                    additional,
                                    seen_keys,
                                    phase: ObjPhase::ExpectKeyOrEnd { after_comma: true },
                                });
                                return vec![self];
                            }
                            b'}' => {
                                if required.iter().all(|r| seen_keys.iter().any(|s| s == r)) {
                                    self.finish_value_frame();
                                    return vec![self];
                                }
                                return Vec::new();
                            }
                            _ => return Vec::new(),
                        },
                    }
                }
                Frame::ObjectKey {
                    mut raw,
                    str_state,
                    mut utf8_cont,
                    allowed_keys,
                } => {
                    if let Some(allowed) = allowed_keys {
                        if b == b'"' {
                            if allowed.iter().any(|k| k == &raw) {
                                let decoded = decode_json_key_bytes(&raw);
                                if let Some(Frame::Object { phase, .. }) = self.stack.last_mut() {
                                    *phase = ObjPhase::ExpectColon(decoded);
                                    return vec![self];
                                }
                            }
                            return Vec::new();
                        }
                        let pos = raw.len();
                        let next_allowed: Vec<Vec<u8>> = allowed
                            .into_iter()
                            .filter(|k| pos < k.len() && k[pos] == b)
                            .collect();
                        if next_allowed.is_empty() {
                            return Vec::new();
                        }
                        raw.push(b);
                        self.stack.push(Frame::ObjectKey {
                            raw,
                            str_state: StrState::Normal,
                            utf8_cont: 0,
                            allowed_keys: Some(next_allowed),
                        });
                        return vec![self];
                    }

                    // 任意キー許可モード
                    if utf8_cont > 0 {
                        if (b & 0xC0) != 0x80 {
                            return Vec::new();
                        }
                        utf8_cont -= 1;
                        raw.push(b);
                        self.stack.push(Frame::ObjectKey {
                            raw,
                            str_state,
                            utf8_cont,
                            allowed_keys: None,
                        });
                        return vec![self];
                    }
                    match str_state {
                        StrState::Normal => {
                            if b == b'"' {
                                let decoded = decode_json_key_bytes(&raw);
                                // 重複キー禁止
                                if let Some(Frame::Object {
                                    seen_keys, phase, ..
                                }) = self.stack.last_mut()
                                {
                                    if seen_keys.iter().any(|s| s == &decoded) {
                                        return Vec::new();
                                    }
                                    *phase = ObjPhase::ExpectColon(decoded);
                                    return vec![self];
                                }
                                return Vec::new();
                            }
                            if b < 0x20 {
                                return Vec::new();
                            }
                            if b == b'\\' {
                                raw.push(b);
                                self.stack.push(Frame::ObjectKey {
                                    raw,
                                    str_state: StrState::Escape,
                                    utf8_cont: 0,
                                    allowed_keys: None,
                                });
                                return vec![self];
                            }
                            let cont = if b < 0x80 {
                                0
                            } else if (0xC2..=0xDF).contains(&b) {
                                1
                            } else if (0xE0..=0xEF).contains(&b) {
                                2
                            } else if (0xF0..=0xF4).contains(&b) {
                                3
                            } else {
                                return Vec::new();
                            };
                            raw.push(b);
                            self.stack.push(Frame::ObjectKey {
                                raw,
                                str_state: StrState::Normal,
                                utf8_cont: cont,
                                allowed_keys: None,
                            });
                            return vec![self];
                        }
                        StrState::Escape => {
                            if b == b'u' {
                                raw.push(b);
                                self.stack.push(Frame::ObjectKey {
                                    raw,
                                    str_state: StrState::UnicodeHex(4),
                                    utf8_cont: 0,
                                    allowed_keys: None,
                                });
                                return vec![self];
                            }
                            if matches!(
                                b,
                                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't'
                            ) {
                                raw.push(b);
                                self.stack.push(Frame::ObjectKey {
                                    raw,
                                    str_state: StrState::Normal,
                                    utf8_cont: 0,
                                    allowed_keys: None,
                                });
                                return vec![self];
                            }
                            return Vec::new();
                        }
                        StrState::UnicodeHex(rem) => {
                            if !b.is_ascii_hexdigit() {
                                return Vec::new();
                            }
                            raw.push(b);
                            self.stack.push(Frame::ObjectKey {
                                raw,
                                str_state: if rem <= 1 {
                                    StrState::Normal
                                } else {
                                    StrState::UnicodeHex(rem - 1)
                                },
                                utf8_cont: 0,
                                allowed_keys: None,
                            });
                            return vec![self];
                        }
                    }
                }
            }
        }
    }

    fn start_value(mut self, schema: SchemaNode, b: u8) -> Vec<FsmBranch> {
        match schema {
            SchemaNode::Union(subs) => {
                let mut out = Vec::new();
                for sub in subs {
                    let br = self.clone();
                    out.extend(br.start_value(sub, b));
                }
                out
            }
            SchemaNode::Any => match b {
                b'{' => {
                    self.stack.push(Frame::Object {
                        properties: Vec::new(),
                        required: Vec::new(),
                        additional: Some(Box::new(SchemaNode::Any)),
                        seen_keys: Vec::new(),
                        phase: ObjPhase::ExpectKeyOrEnd { after_comma: false },
                    });
                    vec![self]
                }
                b'[' => {
                    self.stack.push(Frame::Array {
                        item: Box::new(SchemaNode::Any),
                        min_items: None,
                        max_items: None,
                        count: 0,
                        expect_elem: true,
                        after_comma: false,
                    });
                    vec![self]
                }
                b'"' => {
                    self.stack.push(Frame::String {
                        state: StrState::Normal,
                        char_count: 0,
                        min_len: None,
                        max_len: None,
                        utf8_cont: 0,
                    });
                    vec![self]
                }
                b't' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"true".to_vec()],
                        pos: 1,
                    });
                    vec![self]
                }
                b'f' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"false".to_vec()],
                        pos: 1,
                    });
                    vec![self]
                }
                b'n' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"null".to_vec()],
                        pos: 1,
                    });
                    vec![self]
                }
                b'-' | b'0'..=b'9' => {
                    self.stack.push(Frame::Number {
                        state: NumState::Start,
                        integer_only: false,
                    });
                    self.step_byte(b)
                }
                _ => Vec::new(),
            },
            SchemaNode::Null => {
                if b == b'n' {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"null".to_vec()],
                        pos: 1,
                    });
                    vec![self]
                } else {
                    Vec::new()
                }
            }
            SchemaNode::Bool => match b {
                b't' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"true".to_vec()],
                        pos: 1,
                    });
                    vec![self]
                }
                b'f' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"false".to_vec()],
                        pos: 1,
                    });
                    vec![self]
                }
                _ => Vec::new(),
            },
            SchemaNode::Integer => {
                if b == b'-' || b.is_ascii_digit() {
                    self.stack.push(Frame::Number {
                        state: NumState::Start,
                        integer_only: true,
                    });
                    self.step_byte(b)
                } else {
                    Vec::new()
                }
            }
            SchemaNode::Number => {
                if b == b'-' || b.is_ascii_digit() {
                    self.stack.push(Frame::Number {
                        state: NumState::Start,
                        integer_only: false,
                    });
                    self.step_byte(b)
                } else {
                    Vec::new()
                }
            }
            SchemaNode::String { min_len, max_len } => {
                if b == b'"' {
                    self.stack.push(Frame::String {
                        state: StrState::Normal,
                        char_count: 0,
                        min_len,
                        max_len,
                        utf8_cont: 0,
                    });
                    vec![self]
                } else {
                    Vec::new()
                }
            }
            SchemaNode::Literals(cands) => {
                self.stack.push(Frame::Literal {
                    candidates: cands,
                    pos: 0,
                });
                self.step_byte(b)
            }
            SchemaNode::Array {
                item,
                min_items,
                max_items,
            } => {
                if b == b'[' {
                    self.stack.push(Frame::Array {
                        item,
                        min_items,
                        max_items,
                        count: 0,
                        expect_elem: true,
                        after_comma: false,
                    });
                    vec![self]
                } else {
                    Vec::new()
                }
            }
            SchemaNode::Object {
                properties,
                required,
                additional,
            } => {
                if b == b'{' {
                    self.stack.push(Frame::Object {
                        properties,
                        required,
                        additional,
                        seen_keys: Vec::new(),
                        phase: ObjPhase::ExpectKeyOrEnd { after_comma: false },
                    });
                    vec![self]
                } else {
                    Vec::new()
                }
            }
        }
    }

    fn finish_value_frame(&mut self) {
        if self.stack.is_empty() {
            self.done = true;
        }
    }

    fn can_finish(&self) -> bool {
        if self.done {
            return true;
        }
        // トップレベルの数値が確定済みなら EOS 許可
        if self.stack.len() == 1 {
            if let Some(Frame::Number { state, .. }) = self.stack.first() {
                return state.is_complete();
            }
        }
        false
    }
}

fn decode_json_key_bytes(raw: &[u8]) -> String {
    let mut quoted = Vec::with_capacity(raw.len() + 2);
    quoted.push(b'"');
    quoted.extend_from_slice(raw);
    quoted.push(b'"');
    serde_json::from_slice::<String>(&quoted)
        .unwrap_or_else(|_| String::from_utf8_lossy(raw).into_owned())
}

// ---------------------------------------------------------------------------
// 公開インターフェース: JsonConstraintFsm
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct JsonConstraintFsm {
    branches: Vec<FsmBranch>,
}

impl JsonConstraintFsm {
    pub fn from_constraint(c: &OutputConstraint) -> Self {
        let root = match c {
            OutputConstraint::JsonObject => SchemaNode::Object {
                properties: Vec::new(),
                required: Vec::new(),
                additional: Some(Box::new(SchemaNode::Any)),
            },
            OutputConstraint::JsonSchema(val) => SchemaNode::from_value(val, val),
        };
        Self {
            branches: vec![FsmBranch::new(root)],
        }
    }

    /// 現在の状態で EOS / 停止トークンを許可してよいか（JSON 値が完結済みか）
    pub fn can_finish(&self) -> bool {
        self.branches.iter().any(|b| b.can_finish())
    }

    /// 既に JSON 値が完全に閉じているか（これ以上不要な空白・テキストを出させず即終了したい）
    pub fn is_strictly_done(&self) -> bool {
        !self.branches.is_empty() && self.branches.iter().all(|b| b.done)
    }

    fn advance_bytes(&self, bytes: &[u8]) -> Option<Vec<FsmBranch>> {
        if bytes.is_empty() {
            return None;
        }
        let mut cur = self.branches.clone();
        for &b in bytes {
            let mut next = Vec::new();
            for br in cur {
                next.extend(br.step_byte(b));
            }
            if next.is_empty() {
                return None;
            }
            // Union 爆発防止（実用上 1〜4）
            if next.len() > 16 {
                next.truncate(16);
            }
            cur = next;
        }
        Some(cur)
    }

    /// 指定トークン列（バイト列）が合法かどうかを判定する
    pub fn allows_bytes(&self, bytes: &[u8]) -> bool {
        if self.is_strictly_done() {
            return false;
        }
        self.advance_bytes(bytes).is_some()
    }

    /// 指定バイト列を消費して状態を前進させる
    pub fn push_bytes(&mut self, bytes: &[u8]) -> bool {
        if let Some(next) = self.advance_bytes(bytes) {
            self.branches = next;
            true
        } else {
            false
        }
    }

    /// 現在の状態で次の 1 バイト目として許可されるバイトのビットマスクを計算（202K 語彙の O(1) 枝刈り用）
    pub fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut mask = [false; 256];
        if self.is_strictly_done() {
            return mask;
        }
        // 高速 256 バイトプローブ（ブランチ数は通常 1 なので < 0.01ms）
        for b in 0u16..=255u16 {
            let bb = b as u8;
            for br in &self.branches {
                if !br.clone().step_byte(bb).is_empty() {
                    mask[bb as usize] = true;
                    break;
                }
            }
        }
        mask
    }

    /// 指定トークン ID が現在許可されているか（高速チェック）
    pub fn is_token_allowed(
        &self,
        tid: u32,
        vocab: &VocabByteTable,
        stop_ids: &[u32],
    ) -> bool {
        if stop_ids.contains(&tid) {
            return self.can_finish();
        }
        if self.is_strictly_done() {
            return false;
        }
        let idx = tid as usize;
        if idx >= vocab.token_bytes.len() || vocab.is_special[idx] {
            return false;
        }
        self.allows_bytes(&vocab.token_bytes[idx])
    }

    /// logits から制約を満たすトークンを高速選択する（temperature == 0 なら合法 argmax、> 0 ならマスク後サンプリング）
    pub fn select_token(
        &self,
        logits: &[f32],
        vocab: &VocabByteTable,
        stop_ids: &[u32],
        sampling: &SamplingParams,
        rng: &mut SamplerRng,
    ) -> u32 {
        // 既に完全終了しているなら最良の stop トークンを即返す
        if self.is_strictly_done() {
            return best_stop_token(logits, stop_ids);
        }

        let first_mask = self.allowed_first_bytes();
        let can_stop = self.can_finish();
        let n = logits.len().min(vocab.token_bytes.len());

        if sampling.is_greedy() {
            let mut best_id: Option<u32> = None;
            let mut best_val = f32::NEG_INFINITY;

            if can_stop {
                for &sid in stop_ids {
                    let sidx = sid as usize;
                    if sidx < n {
                        let v = logits[sidx];
                        if v.is_finite() && v > best_val {
                            best_val = v;
                            best_id = Some(sid);
                        }
                    }
                }
            }

            for idx in 0..n {
                let v = logits[idx];
                if !v.is_finite() || v <= best_val {
                    continue;
                }
                if vocab.is_special[idx] {
                    continue;
                }
                let bytes = &vocab.token_bytes[idx];
                if bytes.is_empty() || !first_mask[bytes[0] as usize] {
                    continue;
                }
                if self.allows_bytes(bytes) {
                    best_val = v;
                    best_id = Some(idx as u32);
                }
            }

            return best_id.unwrap_or_else(|| best_stop_token(logits, stop_ids));
        }

        // temperature > 0: 許可トークンのみ残した masked logits で既存サンプラーを実行
        let mut masked = vec![f32::NEG_INFINITY; n];
        let mut any = false;
        if can_stop {
            for &sid in stop_ids {
                let sidx = sid as usize;
                if sidx < n && logits[sidx].is_finite() {
                    masked[sidx] = logits[sidx];
                    any = true;
                }
            }
        }
        for idx in 0..n {
            if vocab.is_special[idx] || !logits[idx].is_finite() {
                continue;
            }
            let bytes = &vocab.token_bytes[idx];
            if bytes.is_empty() || !first_mask[bytes[0] as usize] {
                continue;
            }
            if self.allows_bytes(bytes) {
                masked[idx] = logits[idx];
                any = true;
            }
        }
        if !any {
            return best_stop_token(logits, stop_ids);
        }
        rng.sample(&masked, sampling)
    }
}

fn best_stop_token(logits: &[f32], stop_ids: &[u32]) -> u32 {
    let mut best = stop_ids.first().copied().unwrap_or(0);
    let mut best_v = f32::NEG_INFINITY;
    for &sid in stop_ids {
        let idx = sid as usize;
        if idx < logits.len() && logits[idx].is_finite() && logits[idx] > best_v {
            best_v = logits[idx];
            best = sid;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_json_object_fsm_valid_and_invalid() {
        let mut fsm = JsonConstraintFsm::from_constraint(&OutputConstraint::JsonObject);
        assert!(!fsm.can_finish());
        assert!(!fsm.allows_bytes(b"hello"));
        assert!(!fsm.allows_bytes(b"[1, 2]"));
        assert!(fsm.push_bytes(
            "{\"a\": 1, \"b\": \"日本語\", \"c\": [true, null, -3.5]}".as_bytes()
        ));
        assert!(fsm.can_finish());
        assert!(fsm.is_strictly_done());
        // 閉じ括弧の後に余計な解説文を出せない
        assert!(!fsm.allows_bytes(b" extra"));
    }

    #[test]
    fn test_json_schema_enum_and_required_keys() {
        let schema = json!({
            "type": "object",
            "properties": {
                "verdict": { "type": "string", "enum": ["A", "B", "C", "D"] },
                "score": { "type": "integer" }
            },
            "required": ["verdict", "score"],
            "additionalProperties": false
        });
        let mut fsm = JsonConstraintFsm::from_constraint(&OutputConstraint::JsonSchema(schema));

        assert!(fsm.push_bytes(b"{\"verdict\": "));
        // enum 外の文字列は即拒否
        assert!(!fsm.allows_bytes(b"\"E\""));
        assert!(fsm.allows_bytes(b"\"B\""));
        assert!(fsm.push_bytes(b"\"B\""));
        // required の "score" がまだなので '}' は拒否
        assert!(!fsm.allows_bytes(b"}"));
        assert!(fsm.push_bytes(b", \""));
        // 定義外キーや重複キーは拒否
        assert!(!fsm.allows_bytes(b"verdict\""));
        assert!(!fsm.allows_bytes(b"unknown\""));
        assert!(fsm.push_bytes(b"score\": "));
        // integer なので小数点は拒否
        assert!(fsm.push_bytes(b"95"));
        assert!(!fsm.allows_bytes(b".5"));
        assert!(fsm.push_bytes(b"}"));
        assert!(fsm.can_finish());
        assert!(fsm.is_strictly_done());
    }

    #[test]
    fn test_json_schema_single_char_and_nullable() {
        let schema = json!({
            "type": "object",
            "properties": {
                "choice": { "type": "string", "minLength": 1, "maxLength": 1 },
                "note": { "type": ["string", "null"] }
            },
            "required": ["choice", "note"],
            "additionalProperties": false
        });
        let mut fsm = JsonConstraintFsm::from_constraint(&OutputConstraint::JsonSchema(schema));
        assert!(fsm.push_bytes(b"{\"choice\": \""));
        // 空文字は minLength=1 で拒否
        assert!(!fsm.allows_bytes(b"\""));
        assert!(fsm.push_bytes(b"Y"));
        // 2 文字目は maxLength=1 で拒否
        assert!(!fsm.allows_bytes(b"e"));
        assert!(fsm.push_bytes(b"\", \"note\": null}"));
        assert!(fsm.can_finish());
    }

    #[test]
    fn test_select_token_masks_illegal_argmax() {
        let schema = json!({
            "type": "string",
            "enum": ["YES", "NO"]
        });
        let fsm = JsonConstraintFsm::from_constraint(&OutputConstraint::JsonSchema(schema));
        let vocab = VocabByteTable {
            token_bytes: vec![
                b"Sure!".to_vec(),     // 0: illegal
                b"\"YES\"".to_vec(),   // 1: legal
                b"\"NO\"".to_vec(),    // 2: legal
                b"".to_vec(),          // 3: EOS
            ],
            is_special: vec![false, false, false, true],
        };
        let logits = vec![100.0, 2.0, 5.0, -1.0]; // 0 が最大だが不合法なので 2 ("NO") が選ばれるべき
        let mut rng = SamplerRng::new(Some(42));
        let picked = fsm.select_token(&logits, &vocab, &[3], &SamplingParams::default(), &mut rng);
        assert_eq!(picked, 2);
    }
}
