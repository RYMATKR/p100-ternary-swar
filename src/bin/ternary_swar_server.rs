use p100_ternary_swar::constrained::{JsonConstraintFsm, VocabByteTable};
use p100_ternary_swar::ffi::get_device_info;
use p100_ternary_swar::gguf::GgufFile;
use p100_ternary_swar::model::{Qwen35Engine, Qwen35GdnCheckpoint};
use p100_ternary_swar::muse_glimmer::{MgSwaCheckpoint, MuseGlimmerEngine};
use p100_ternary_swar::openai_api::{
    serve_listener, ApiServerConfig, BackendGenStats, ChatTemplateKind, GenerationRequest,
    InferenceBackend, SharedApiApp, ThinkMode, Utf8StreamBuf,
};
use p100_ternary_swar::sampling::SamplerRng;
use p100_ternary_swar::tokenizer::BpeTokenizer;
use std::env;
use std::net::TcpListener;
use std::sync::Arc;
use std::time::Instant;

struct CliOptions {
    model_path: String,
    model_name_explicit: bool,
    host: String,
    port: u16,
    eagle_path: Option<String>,
    dflash_draft: Option<String>,
    dflash_block: usize,
    dflash_verify: usize,
    use_graph: bool,
    attn_q8: bool,
    api_cfg: ApiServerConfig,
}

// ---------------------------------------------------------------------------
// 3段階 Adaptive Prompt Lookup (bonsai_cli と同一)
// ---------------------------------------------------------------------------

/// `cached_tokens` + 未プッシュの `next_tok` を末尾として N-gram (4-gram / 3-gram) 一致を検索
fn lookup_draft_with_next(cached: &[u32], next_tok: u32, max_draft: usize) -> Vec<u32> {
    let len = cached.len();
    if len < 4 || max_draft == 0 {
        return Vec::new();
    }
    for &(n, cap) in &[(4usize, max_draft), (3usize, max_draft.min(2))] {
        if len < n + 1 {
            continue;
        }
        // パターン末尾は next_tok、先頭 n-1 個は cached[len-(n-1)..len]
        let prefix = &cached[len - (n - 1)..len];
        let mut i = len - n;
        loop {
            if &cached[i..i + (n - 1)] == prefix && cached[i + (n - 1)] == next_tok {
                let start = i + n;
                let avail = len.saturating_sub(start).min(max_draft).min(cap);
                if avail > 0 {
                    return cached[start..start + avail].to_vec();
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
    Vec::new()
}
fn lookup_draft(hist: &[u32], max_draft: usize) -> Vec<u32> {
    let len = hist.len();
    if len < 4 || max_draft == 0 {
        return Vec::new();
    }
    for &(n, cap) in &[(4usize, 3usize), (3usize, 1usize)] {
        if len <= n + 1 {
            continue;
        }
        let pat = &hist[len - n..len];
        let mut i = len - n - 1;
        loop {
            if &hist[i..i + n] == pat {
                let avail = (len - (i + n)).min(max_draft).min(cap);
                if avail > 0 {
                    return hist[i + n..i + n + avail].to_vec();
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
    Vec::new()
}

const MAX_PREFIX_CHECKPOINTS: usize = 4;

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// 最初のシステムプロンプト／ツール定義セクション末尾を自動検出する。
/// (例: Muse Glimmer は最初の `<|eot|>` / `<|eom|>` 直後、Qwen3.5 は最初の `<|im_end|>` 直後)
fn find_system_prefix_boundary(prompt: &[u32], boundary_ids: &[u32]) -> Option<usize> {
    if prompt.len() < 96 || boundary_ids.is_empty() {
        return None;
    }
    for (i, &tid) in prompt.iter().enumerate() {
        if i >= 48 && boundary_ids.contains(&tid) {
            let end = i + 1;
            if end + 16 < prompt.len() {
                return Some(end);
            }
            break;
        }
    }
    None
}

fn push_lru_checkpoint<T>(
    list: &mut Vec<T>,
    get_tokens: impl Fn(&T) -> &[u32],
    ckpt: T,
    max_slots: usize,
) {
    let new_toks = get_tokens(&ckpt).to_vec();
    if let Some(pos) = list.iter().position(|c| get_tokens(c) == new_toks.as_slice()) {
        list.remove(pos);
    }
    list.push(ckpt);
    while list.len() > max_slots {
        // 先頭(最小長=システムプロンプト境界であることが多い)を極力残し、2番目に古い要素を退避
        if list.len() >= 2 && get_tokens(&list[0]).len() < get_tokens(&list[1]).len() {
            list.remove(1);
        } else {
            list.remove(0);
        }
    }
}

// ---------------------------------------------------------------------------
// Tesla P100 実機バックエンド（Qwen35Engine + Prefix KV/GDN キャッシュ + サンプリング）
// ---------------------------------------------------------------------------

struct Qwen35Backend {
    engine: Qwen35Engine,
    tokenizer: BpeTokenizer,
    vocab_table: VocabByteTable,
    cfg: ApiServerConfig,
    /// 現在 GPU の 48層 GDN 状態 + 16層 KV キャッシュに厳密に格納されているトークン列
    cached_tokens: Vec<u32>,
    /// ホスト RAM 上の GDN チェックポイント (最大 4 スロット, VRAM 0 MiB)
    gdn_checkpoints: Vec<Qwen35GdnCheckpoint>,
    /// `cached_tokens` 末尾からモデルが既に予測済みの次トークン（greedy 時）
    last_next_tok: Option<u32>,
    /// temperature > 0 サンプリング用の再利用可能ホスト logits バッファ
    logits_buf: Vec<f32>,
}

impl Qwen35Backend {
    fn sample_if_needed(
        &mut self,
        greedy_tok: u32,
        req: &GenerationRequest,
        rng: &mut SamplerRng,
        fsm_opt: Option<&JsonConstraintFsm>,
        constraint_active: bool,
        stop_ids: &[u32],
    ) -> Result<u32, String> {
        if constraint_active {
            if let Some(fsm) = fsm_opt {
                if fsm.is_strictly_done() {
                    return Ok(stop_ids.first().copied().unwrap_or(self.tokenizer.eos_id));
                }
                if req.sampling.is_greedy()
                    && fsm.is_token_allowed(greedy_tok, &self.vocab_table, stop_ids)
                {
                    return Ok(greedy_tok);
                }
                self.engine.copy_last_logits(&mut self.logits_buf)?;
                return Ok(fsm.select_token(
                    &self.logits_buf,
                    &self.vocab_table,
                    stop_ids,
                    &req.sampling,
                    rng,
                ));
            }
        }
        if req.sampling.is_greedy() {
            Ok(greedy_tok)
        } else {
            self.engine.copy_last_logits(&mut self.logits_buf)?;
            Ok(rng.sample(&self.logits_buf, &req.sampling))
        }
    }
}

fn emit_token_piece(
    tokenizer: &BpeTokenizer,
    tid: u32,
    utf8_buf: &mut Utf8StreamBuf,
    on_piece: &mut dyn FnMut(&str) -> bool,
    stop_requested: &mut bool,
) -> bool {
    let bytes = tokenizer.decode_token_bytes(tid);
    let piece = utf8_buf.push_bytes(&bytes);
    if piece.is_empty() {
        return false;
    }
    if !on_piece(&piece) {
        *stop_requested = true;
        return true;
    }
    false
}

impl InferenceBackend for Qwen35Backend {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn cached_tokens_len(&self) -> usize {
        self.cached_tokens.len()
    }

    fn generate(
        &mut self,
        req: &GenerationRequest,
        on_piece: &mut dyn FnMut(&str) -> bool,
    ) -> Result<BackendGenStats, String> {
        let prompt_tokens = &req.prompt_tokens;
        let max_ctx = self.cfg.max_ctx;
        if prompt_tokens.is_empty() {
            return Err("prompt produced 0 tokens".to_string());
        }
        if prompt_tokens.len() >= max_ctx {
            return Err(format!(
                "prompt length {} exceeds max_ctx {}",
                prompt_tokens.len(),
                max_ctx
            ));
        }

        let is_greedy = req.sampling.is_greedy();
        let mut rng = SamplerRng::new(req.sampling.seed);

        let eos_id = self.tokenizer.eos_id;
        let im_end_id = self.tokenizer.token_to_id.get("<|im_end|>").copied();
        let eot_id = self.tokenizer.token_to_id.get("<|endoftext|>").copied();
        let mut stop_ids = vec![eos_id];
        if let Some(id) = im_end_id {
            if !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }
        if let Some(id) = eot_id {
            if !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }
        let is_stop_tok =
            |tid: u32| -> bool { tid == eos_id || im_end_id == Some(tid) || eot_id == Some(tid) };

        let mut fsm_opt = req
            .constraint
            .as_ref()
            .map(JsonConstraintFsm::from_constraint);
        let mut constraint_active = fsm_opt.is_some() && !req.enable_thinking;
        let mut think_tail = String::new();

        // 1. マルチターン Prefix KV + 48層 GDN キャッシュ再利用判定 (前方延長 + チェックポイント復元!)
        let t_prefill = Instant::now();
        let cached_prefix_len: usize;
        let mut next_tok: u32;

        if is_greedy
            && fsm_opt.is_none()
            && !self.cached_tokens.is_empty()
            && prompt_tokens.as_slice() == self.cached_tokens.as_slice()
            && self.last_next_tok.is_some()
        {
            cached_prefix_len = prompt_tokens.len();
            next_tok = self.last_next_tok.unwrap();
        } else {
            let live_extend = if !self.cached_tokens.is_empty()
                && prompt_tokens.len() > self.cached_tokens.len()
                && prompt_tokens.starts_with(&self.cached_tokens)
            {
                self.cached_tokens.len()
            } else {
                0
            };

            let best_ckpt_idx = self
                .gdn_checkpoints
                .iter()
                .enumerate()
                .filter(|(_, cp)| {
                    !cp.tokens.is_empty()
                        && cp.tokens.len() < prompt_tokens.len()
                        && self.cached_tokens.starts_with(&cp.tokens)
                        && prompt_tokens.starts_with(&cp.tokens)
                })
                .max_by_key(|(_, cp)| cp.tokens.len())
                .map(|(i, _)| i);
            let best_ckpt_len = best_ckpt_idx
                .map(|i| self.gdn_checkpoints[i].tokens.len())
                .unwrap_or(0);

            let start = if live_extend >= best_ckpt_len && live_extend > 0 {
                live_extend
            } else if let Some(ci) = best_ckpt_idx {
                let ckpt_len = self.gdn_checkpoints[ci].tokens.len();
                self.engine.restore_gdn_checkpoint(&self.gdn_checkpoints[ci])?;
                self.cached_tokens.truncate(ckpt_len);
                ckpt_len
            } else {
                self.engine.reset_ssm_state()?;
                self.cached_tokens.clear();
                self.gdn_checkpoints.clear();
                self.last_next_tok = None;
                0
            };

            cached_prefix_len = start;
            let mut cur_start = start;
            let sys_boundaries: Vec<u32> = im_end_id.into_iter().collect();
            if let Some(sys_end) = find_system_prefix_boundary(prompt_tokens, &sys_boundaries) {
                let has_sys = self
                    .gdn_checkpoints
                    .iter()
                    .any(|c| c.tokens.as_slice() == &prompt_tokens[..sys_end]);
                if cur_start < sys_end && !has_sys {
                    let _ = self
                        .engine
                        .forward_prefill(&prompt_tokens[cur_start..sys_end], cur_start)?;
                    self.cached_tokens
                        .extend_from_slice(&prompt_tokens[cur_start..sys_end]);
                    if let Ok(cp) = self.engine.save_gdn_checkpoint(&self.cached_tokens) {
                        push_lru_checkpoint(
                            &mut self.gdn_checkpoints,
                            |c| &c.tokens,
                            cp,
                            MAX_PREFIX_CHECKPOINTS,
                        );
                    }
                    cur_start = sys_end;
                }
            }

            let diff = &prompt_tokens[cur_start..];
            let greedy = self.engine.forward_prefill(diff, cur_start)?;
            self.cached_tokens.extend_from_slice(diff);
            self.last_next_tok = Some(greedy);

            // プロンプト末尾 (思考/回答生成直前) をチェックポイント保存:
            // 次ターンで思考が削られても全過去履歴をスキップ可能!
            if self.cached_tokens.len() >= 64
                && !self
                    .gdn_checkpoints
                    .iter()
                    .any(|c| c.tokens.as_slice() == self.cached_tokens.as_slice())
            {
                if let Ok(cp) = self.engine.save_gdn_checkpoint(&self.cached_tokens) {
                    push_lru_checkpoint(
                        &mut self.gdn_checkpoints,
                        |c| &c.tokens,
                        cp,
                        MAX_PREFIX_CHECKPOINTS,
                    );
                }
            }
            self.gdn_checkpoints
                .retain(|c| self.cached_tokens.starts_with(&c.tokens));

            next_tok = self.sample_if_needed(
                greedy,
                req,
                &mut rng,
                fsm_opt.as_ref(),
                constraint_active,
                &stop_ids,
            )?;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        // 2. Decode ループ
        //    - greedy (temperature == 0) かつ制約なし: 既存最速の Batch=1 CUDA Graph / Prompt Lookup / Confidence-Gated EAGLE
        //    - sampled (temperature > 0) または制約デコード: Batch=1 + ホスト FP32 マスク/サンプリング
        let t_decode = Instant::now();
        let mut pos = prompt_tokens.len();
        let mut generated = 0usize;
        let mut utf8_buf = Utf8StreamBuf::new();
        let mut finish_reason = "length".to_string();
        let mut timed_out = false;
        let mut stop_requested = false;

        let use_spec = is_greedy && fsm_opt.is_none() && self.cfg.speculative && self.cfg.planes == 3;
        let use_eagle = is_greedy && fsm_opt.is_none() && self.cfg.eagle_enabled;
        let eagle_thresh = self.cfg.eagle_thresh;

        let mut history: Vec<u32> = prompt_tokens.to_vec();
        let mut eagle_pos = 0usize;

        if use_spec {
            while generated < req.max_tokens && pos < max_ctx {
                if let Some(dl) = req.deadline {
                    if Instant::now() >= dl {
                        timed_out = true;
                        finish_reason = "length".to_string();
                        break;
                    }
                }
                if is_stop_tok(next_tok) {
                    finish_reason = "stop".to_string();
                    break;
                }
                let should_stop = emit_token_piece(
                    &self.tokenizer,
                    next_tok,
                    &mut utf8_buf,
                    &mut *on_piece,
                    &mut stop_requested,
                );
                history.push(next_tok);
                generated += 1;
                if should_stop || generated >= req.max_tokens || pos >= max_ctx {
                    break;
                }

                let rem = (req.max_tokens - generated).min(max_ctx - pos - 1);
                let max_draft = rem.min(3);
                let mut draft = lookup_draft(&history, max_draft);
                if draft.is_empty() && use_eagle && max_draft >= 1 {
                    draft = self
                        .engine
                        .eagle_draft_tokens(next_tok, eagle_pos, max_draft, eagle_thresh)?;
                }

                if draft.is_empty() {
                    let fed_tok = next_tok;
                    next_tok = self.engine.forward_token(fed_tok, pos)?;
                    self.cached_tokens.push(fed_tok);
                    self.last_next_tok = Some(next_tok);
                    pos += 1;
                } else {
                    let mut verify_toks = Vec::with_capacity(1 + draft.len());
                    verify_toks.push(next_tok);
                    verify_toks.extend_from_slice(&draft);
                    let b = verify_toks.len();

                    let preds = self.engine.forward_verify_batch(&verify_toks, pos)?;
                    let mut matched = 0usize;
                    while matched < draft.len() && preds[matched] == draft[matched] {
                        matched += 1;
                    }
                    let n_accept = matched + 1;
                    if n_accept < b {
                        self.engine.rollback_gdn_and_commit(n_accept)?;
                    }
                    if use_eagle {
                        self.engine.eagle_sync_accepted_hidden(n_accept)?;
                        eagle_pos += n_accept;
                    }
                    self.cached_tokens.extend_from_slice(&verify_toks[..n_accept]);
                    self.last_next_tok = Some(preds[matched]);
                    pos += n_accept;

                    let mut hit_stop = false;
                    for &acc_tok in &draft[..matched] {
                        if is_stop_tok(acc_tok) {
                            finish_reason = "stop".to_string();
                            hit_stop = true;
                            break;
                        }
                        let stop_now = emit_token_piece(
                            &self.tokenizer,
                            acc_tok,
                            &mut utf8_buf,
                            &mut *on_piece,
                            &mut stop_requested,
                        );
                        history.push(acc_tok);
                        generated += 1;
                        if stop_now || generated >= req.max_tokens {
                            hit_stop = true;
                            break;
                        }
                    }
                    next_tok = preds[matched];
                    if hit_stop {
                        break;
                    }
                }
            }
        } else {
            while generated < req.max_tokens && pos < max_ctx {
                if let Some(dl) = req.deadline {
                    if Instant::now() >= dl {
                        timed_out = true;
                        finish_reason = "length".to_string();
                        break;
                    }
                }
                if is_stop_tok(next_tok) {
                    finish_reason = "stop".to_string();
                    break;
                }
                let should_stop = emit_token_piece(
                    &self.tokenizer,
                    next_tok,
                    &mut utf8_buf,
                    &mut *on_piece,
                    &mut stop_requested,
                );
                generated += 1;
                if constraint_active {
                    if let Some(ref mut fsm) = fsm_opt {
                        let idx = next_tok as usize;
                        if idx < self.vocab_table.token_bytes.len() {
                            fsm.push_bytes(&self.vocab_table.token_bytes[idx]);
                        }
                    }
                } else if fsm_opt.is_some() {
                    let bytes = self.tokenizer.decode_token_bytes(next_tok);
                    think_tail.push_str(&String::from_utf8_lossy(&bytes));
                    if think_tail.contains("</think>") {
                        constraint_active = true;
                        think_tail.clear();
                    } else if think_tail.len() > 32 {
                        let drain_n = think_tail.len() - 16;
                        let mut cut = drain_n;
                        while cut < think_tail.len() && !think_tail.is_char_boundary(cut) {
                            cut += 1;
                        }
                        think_tail.drain(..cut);
                    }
                }
                if should_stop || generated >= req.max_tokens || pos >= max_ctx {
                    break;
                }
                if constraint_active {
                    if let Some(ref fsm) = fsm_opt {
                        if fsm.is_strictly_done() {
                            finish_reason = "stop".to_string();
                            break;
                        }
                    }
                }
                let fed_tok = next_tok;
                let greedy = self.engine.forward_token(fed_tok, pos)?;
                self.cached_tokens.push(fed_tok);
                self.last_next_tok = Some(greedy);
                next_tok = self.sample_if_needed(
                    greedy,
                    req,
                    &mut rng,
                    fsm_opt.as_ref(),
                    constraint_active,
                    &stop_ids,
                )?;
                pos += 1;
            }
        }

        if !stop_requested {
            let tail = utf8_buf.flush_remaining();
            if !tail.is_empty() {
                let _ = on_piece(&tail);
            }
        }

        let decode_s = t_decode.elapsed().as_secs_f64();
        Ok(BackendGenStats {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: generated,
            finish_reason,
            prefill_s,
            decode_s,
            cached_prefix_len,
            timed_out,
        })
    }
}

struct MuseGlimmerBackend {
    engine: MuseGlimmerEngine,
    tokenizer: BpeTokenizer,
    vocab_table: VocabByteTable,
    cfg: ApiServerConfig,
    dflash_block: usize,
    dflash_verify: usize,
    cached_tokens: Vec<u32>,
    /// ホスト RAM 上の SWA 39層 + DFlash-2 5層 チェックポイント (最大 4 スロット, VRAM 0 MiB)
    swa_checkpoints: Vec<MgSwaCheckpoint>,
    last_next_tok: Option<u32>,
    logits_buf: Vec<f32>,
}

impl MuseGlimmerBackend {
    fn sample_if_needed(
        &mut self,
        greedy_tok: u32,
        req: &GenerationRequest,
        rng: &mut SamplerRng,
        fsm_opt: Option<&JsonConstraintFsm>,
        constraint_active: bool,
        stop_ids: &[u32],
    ) -> Result<u32, String> {
        if constraint_active {
            if let Some(fsm) = fsm_opt {
                if fsm.is_strictly_done() {
                    return Ok(stop_ids.first().copied().unwrap_or(self.tokenizer.eos_id));
                }
                if req.sampling.is_greedy()
                    && fsm.is_token_allowed(greedy_tok, &self.vocab_table, stop_ids)
                {
                    return Ok(greedy_tok);
                }
                self.engine.copy_last_logits(&mut self.logits_buf)?;
                return Ok(fsm.select_token(
                    &self.logits_buf,
                    &self.vocab_table,
                    stop_ids,
                    &req.sampling,
                    rng,
                ));
            }
        }
        if req.sampling.is_greedy() {
            Ok(greedy_tok)
        } else {
            self.engine.copy_last_logits(&mut self.logits_buf)?;
            Ok(rng.sample(&self.logits_buf, &req.sampling))
        }
    }

    /// 思考→本文への強制遷移トークン列を KV キャッシュ & DFlash-2 Context KV へ安全に同期注入する
    fn feed_transition_tokens(&mut self, feed_seq: &[u32], start_pos: usize) -> Result<u32, String> {
        if self.engine.has_dflash2() {
            let mut cur_pos = start_pos;
            let mut last_pred = 0u32;
            for chunk in feed_seq.chunks(16) {
                let preds = self.engine.forward_verify_batch(chunk, cur_pos)?;
                self.engine
                    .dflash2_commit_verified_context(chunk.len(), cur_pos)?;
                last_pred = *preds.last().unwrap();
                cur_pos += chunk.len();
            }
            Ok(last_pred)
        } else {
            self.engine.forward_prefill(feed_seq, start_pos)
        }
    }
}

/// 思考予算到達後のソフト境界待ちで「自然な文末・改行」とみなすトークン判定
fn is_soft_think_boundary(tokenizer: &BpeTokenizer, tid: u32) -> bool {
    let bytes = tokenizer.decode_token_bytes(tid);
    let s = String::from_utf8_lossy(&bytes);
    s.contains('\n')
        || s.contains('.')
        || s.contains('。')
        || s.contains('!')
        || s.contains('?')
        || s.contains('！')
        || s.contains('？')
        || s.contains(';')
}

impl InferenceBackend for MuseGlimmerBackend {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn cached_tokens_len(&self) -> usize {
        self.cached_tokens.len()
    }

    fn generate(
        &mut self,
        req: &GenerationRequest,
        on_piece: &mut dyn FnMut(&str) -> bool,
    ) -> Result<BackendGenStats, String> {
        let prompt_tokens = &req.prompt_tokens;
        let max_ctx = self.cfg.max_ctx;
        if prompt_tokens.is_empty() {
            return Err("prompt produced 0 tokens".to_string());
        }
        if prompt_tokens.len() >= max_ctx {
            return Err(format!(
                "prompt length {} exceeds max_ctx {}",
                prompt_tokens.len(),
                max_ctx
            ));
        }

        let is_greedy = req.sampling.is_greedy();
        let mut rng = SamplerRng::new(req.sampling.seed);

        let eos_id = self.tokenizer.eos_id;
        let eot_id = self.tokenizer.token_to_id.get("<|eot|>").copied();
        let end_text_id = self.tokenizer.token_to_id.get("<|end_of_text|>").copied();
        let eom_id = self.tokenizer.token_to_id.get("<|eom|>").copied();
        let msg_id = self.tokenizer.token_to_id.get("<|message|>").copied();
        let mut stop_ids = Vec::with_capacity(3);
        if let Some(id) = eot_id {
            stop_ids.push(id);
        }
        if !stop_ids.contains(&eos_id) {
            stop_ids.push(eos_id);
        }
        if let Some(id) = end_text_id {
            if !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }
        let is_stop_tok = |tid: u32| -> bool {
            tid == eos_id || eot_id == Some(tid) || end_text_id == Some(tid)
        };

        let mut fsm_opt = req
            .constraint
            .as_ref()
            .map(JsonConstraintFsm::from_constraint);
        let mut constraint_active = fsm_opt.is_some() && !req.enable_thinking;

        // 1. マルチターン Prefix Cache (前方延長 + SWA 未周回ゼロコピー LCP + ホスト RAM チェックポイント復元)
        let t_prefill = Instant::now();
        let cached_prefix_len: usize;
        let mut next_tok: u32;

        if is_greedy
            && fsm_opt.is_none()
            && !self.cached_tokens.is_empty()
            && prompt_tokens.as_slice() == self.cached_tokens.as_slice()
            && self.last_next_tok.is_some()
        {
            cached_prefix_len = prompt_tokens.len();
            next_tok = self.last_next_tok.unwrap();
        } else {
            let swa_w = self.engine.effective_swa_window();
            let live_lcp = common_prefix_len(&self.cached_tokens, prompt_tokens);

            // 候補 A (ゼロコピー・ライブ GPU 状態のまま引き継ぎ):
            //  - 前方延長 (live_lcp == cached_len < prompt_len)
            //  - SWA リング未周回 (cached_len <= swa_w) なら任意の共通プレフィックスへ無傷巻き戻し可能!
            let live_reuse = if !self.cached_tokens.is_empty()
                && live_lcp == self.cached_tokens.len()
                && live_lcp < prompt_tokens.len()
            {
                live_lcp
            } else if !self.cached_tokens.is_empty()
                && live_lcp > 0
                && self.cached_tokens.len() <= swa_w
            {
                live_lcp.min(prompt_tokens.len() - 1)
            } else {
                0
            };

            // 候補 B (ホスト RAM SWA+DFlash2 チェックポイント復元):
            // Full-Attention 13層の線形 KV (0..cp.len) が GPU 上で無傷な範囲で最長一致を選択!
            let best_ckpt_idx = self
                .swa_checkpoints
                .iter()
                .enumerate()
                .filter(|(_, cp)| {
                    !cp.tokens.is_empty()
                        && cp.tokens.len() < prompt_tokens.len()
                        && self.cached_tokens.starts_with(&cp.tokens)
                        && prompt_tokens.starts_with(&cp.tokens)
                })
                .max_by_key(|(_, cp)| cp.tokens.len())
                .map(|(i, _)| i);
            let best_ckpt_len = best_ckpt_idx
                .map(|i| self.swa_checkpoints[i].tokens.len())
                .unwrap_or(0);

            let start = if live_reuse >= best_ckpt_len && live_reuse > 0 {
                self.cached_tokens.truncate(live_reuse);
                live_reuse
            } else if let Some(ci) = best_ckpt_idx {
                let ckpt_len = self.swa_checkpoints[ci].tokens.len();
                self.engine.restore_swa_checkpoint(&self.swa_checkpoints[ci])?;
                self.cached_tokens.truncate(ckpt_len);
                ckpt_len
            } else {
                self.engine.reset_cache()?;
                self.cached_tokens.clear();
                self.swa_checkpoints.clear();
                self.last_next_tok = None;
                0
            };

            cached_prefix_len = start;
            let mut cur_start = start;

            // システムプロンプト／ツール定義末尾を自動チェックポイント化 (複数エージェント分岐でもヒット!)
            let mut sys_boundaries = Vec::new();
            if let Some(id) = eot_id {
                sys_boundaries.push(id);
            }
            if let Some(id) = eom_id {
                if !sys_boundaries.contains(&id) {
                    sys_boundaries.push(id);
                }
            }
            if let Some(sys_end) = find_system_prefix_boundary(prompt_tokens, &sys_boundaries) {
                let has_sys = self
                    .swa_checkpoints
                    .iter()
                    .any(|c| c.tokens.as_slice() == &prompt_tokens[..sys_end]);
                if cur_start < sys_end && !has_sys {
                    let _ = self
                        .engine
                        .forward_prefill(&prompt_tokens[cur_start..sys_end], cur_start)?;
                    self.cached_tokens
                        .extend_from_slice(&prompt_tokens[cur_start..sys_end]);
                    if let Ok(cp) = self.engine.save_swa_checkpoint(&self.cached_tokens) {
                        push_lru_checkpoint(
                            &mut self.swa_checkpoints,
                            |c| &c.tokens,
                            cp,
                            MAX_PREFIX_CHECKPOINTS,
                        );
                    }
                    cur_start = sys_end;
                }
            }

            let diff = &prompt_tokens[cur_start..];
            let greedy = self.engine.forward_prefill(diff, cur_start)?;
            self.cached_tokens.extend_from_slice(diff);
            self.last_next_tok = Some(greedy);

            // プロンプト末尾 (思考/回答生成直前) をチェックポイント保存:
            // 思考を 2048 tok 以上生成して SWA リングが周回しても、次ターンで全履歴を 10ms 復元!
            if self.cached_tokens.len() >= 64
                && !self
                    .swa_checkpoints
                    .iter()
                    .any(|c| c.tokens.as_slice() == self.cached_tokens.as_slice())
            {
                if let Ok(cp) = self.engine.save_swa_checkpoint(&self.cached_tokens) {
                    push_lru_checkpoint(
                        &mut self.swa_checkpoints,
                        |c| &c.tokens,
                        cp,
                        MAX_PREFIX_CHECKPOINTS,
                    );
                }
            }
            self.swa_checkpoints
                .retain(|c| self.cached_tokens.starts_with(&c.tokens));

            next_tok = self.sample_if_needed(
                greedy,
                req,
                &mut rng,
                fsm_opt.as_ref(),
                constraint_active,
                &stop_ids,
            )?;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        let t_decode = Instant::now();
        let mut pos = prompt_tokens.len();
        let mut generated = 0usize;
        let mut utf8_buf = Utf8StreamBuf::new();
        let mut finish_reason = "length".to_string();
        let mut timed_out = false;
        let mut stop_requested = false;

        // 思考予算 (max_thinking_tokens) & 制約デコード開始検出:
        // to=self の生成が上限に達したら強制的に to=user へ遷移し、to=user<|message|> 到達で制約デコードを有効化!
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum MgThinkPhase {
            Detect,
            InSelf,
            WaitUserHeader,
            InUser,
        }
        let think_budget = if req.enable_thinking {
            req.max_thinking_tokens
        } else {
            None
        };
        let track_phases = think_budget.is_some() || (fsm_opt.is_some() && req.enable_thinking);
        let mut think_phase = if track_phases {
            MgThinkPhase::Detect
        } else {
            MgThinkPhase::InUser
        };
        const THINK_SOFT_GRACE: usize = 32;
        let mut think_header_buf = String::new();
        let mut think_tok_count = 0usize;
        let trans_str = if req.has_tools {
            "\n\nThinking budget reached. I will now proceed directly to the tool call or final answer.<|eom|><|start|>assistant"
        } else {
            "\n\nThinking budget reached. I will now output only the final answer.<|eom|><|start|>assistant to=user<|message|>"
        };
        let trans_toks = if think_budget.is_some() {
            self.tokenizer.encode(trans_str)
        } else {
            Vec::new()
        };
        let observe_think_tok = |tokenizer: &BpeTokenizer,
                                 tid: u32,
                                 phase: &mut MgThinkPhase,
                                 hdr: &mut String,
                                 cnt: &mut usize| {
            match *phase {
                MgThinkPhase::InUser => {}
                MgThinkPhase::Detect => {
                    let bytes = tokenizer.decode_token_bytes(tid);
                    let piece = String::from_utf8_lossy(&bytes);
                    hdr.push_str(&piece);
                    if msg_id == Some(tid) || hdr.contains("<|message|>") {
                        if hdr.contains("to=self") {
                            *phase = MgThinkPhase::InSelf;
                        } else {
                            *phase = MgThinkPhase::InUser;
                        }
                        hdr.clear();
                    } else if hdr.len() > 64 {
                        *phase = MgThinkPhase::InUser;
                        hdr.clear();
                    }
                }
                MgThinkPhase::InSelf => {
                    if eom_id == Some(tid) {
                        *phase = MgThinkPhase::WaitUserHeader;
                        hdr.clear();
                    } else {
                        *cnt += 1;
                    }
                }
                MgThinkPhase::WaitUserHeader => {
                    let bytes = tokenizer.decode_token_bytes(tid);
                    let piece = String::from_utf8_lossy(&bytes);
                    hdr.push_str(&piece);
                    if msg_id == Some(tid) || hdr.contains("<|message|>") {
                        if hdr.contains("to=self") {
                            *phase = MgThinkPhase::InSelf;
                        } else {
                            *phase = MgThinkPhase::InUser;
                        }
                        hdr.clear();
                    } else if hdr.len() > 96 {
                        *phase = MgThinkPhase::InUser;
                        hdr.clear();
                    }
                }
            }
        };

        let use_dflash2 = is_greedy && fsm_opt.is_none() && self.engine.has_dflash2();
        let mut ngram_cooldown = 0usize;

        if use_dflash2 {
            while generated < req.max_tokens && pos < max_ctx {
                if let Some(dl) = req.deadline {
                    if Instant::now() >= dl {
                        timed_out = true;
                        finish_reason = "length".to_string();
                        break;
                    }
                }
                if is_stop_tok(next_tok) {
                    finish_reason = "stop".to_string();
                    break;
                }
                let should_stop = emit_token_piece(
                    &self.tokenizer,
                    next_tok,
                    &mut utf8_buf,
                    &mut *on_piece,
                    &mut stop_requested,
                );
                generated += 1;
                observe_think_tok(
                    &self.tokenizer,
                    next_tok,
                    &mut think_phase,
                    &mut think_header_buf,
                    &mut think_tok_count,
                );
                if should_stop || generated >= req.max_tokens || pos >= max_ctx {
                    break;
                }

                // 思考予算ソフト収束クローズ: 予算到達後、最大 +32 tok だけ改行/文末境界を待ってから
                // 思考締めフレーズ + 遷移トークン列を DFlash-2 Context KV ごと同期注入して本文生成へ!
                if let Some(budget) = think_budget {
                    let soft_ready = think_tok_count >= budget + THINK_SOFT_GRACE
                        || (think_tok_count >= budget
                            && is_soft_think_boundary(&self.tokenizer, next_tok));
                    if think_phase == MgThinkPhase::InSelf
                        && soft_ready
                        && !trans_toks.is_empty()
                        && pos + 1 + trans_toks.len() < max_ctx
                    {
                        let mut feed_seq = Vec::with_capacity(1 + trans_toks.len());
                        feed_seq.push(next_tok);
                        feed_seq.extend_from_slice(&trans_toks);
                        let after_greedy = self.feed_transition_tokens(&feed_seq, pos)?;
                        self.cached_tokens.extend_from_slice(&feed_seq);
                        pos += feed_seq.len();
                        self.last_next_tok = Some(after_greedy);
                        next_tok = after_greedy;
                        think_phase = MgThinkPhase::InUser;
                        let tail = utf8_buf.flush_remaining();
                        if !tail.is_empty() && !on_piece(&tail) {
                            stop_requested = true;
                            break;
                        }
                        if !on_piece(trans_str) {
                            stop_requested = true;
                            break;
                        }
                        continue;
                    }
                }

                let mut rem = (req.max_tokens - generated).min(max_ctx - pos - 1);
                if let Some(budget) = think_budget {
                    if think_phase == MgThinkPhase::InSelf {
                        rem = rem.min(budget.saturating_sub(think_tok_count));
                    }
                }
                let k_draft = rem
                    .min(self.dflash_verify)
                    .min(self.dflash_block.saturating_sub(1));
                if k_draft == 0 {
                    let fed_tok = next_tok;
                    let preds = self.engine.forward_verify_batch(&[fed_tok], pos)?;
                    self.engine.dflash2_commit_verified_context(1, pos)?;
                    self.cached_tokens.push(fed_tok);
                    self.last_next_tok = Some(preds[0]);
                    next_tok = preds[0];
                    pos += 1;
                    continue;
                }

                // ハイブリッド投機: 0.01ms N-gram Prompt Lookup を先に試行し、一致時は DFlash-2 (10ms) をスキップ!
                let (draft, from_ngram) = if ngram_cooldown == 0 {
                    let ng = lookup_draft_with_next(&self.cached_tokens, next_tok, k_draft);
                    if !ng.is_empty() {
                        (ng, true)
                    } else {
                        (
                            self.engine.dflash2_draft_tokens(
                                next_tok,
                                pos,
                                self.dflash_block,
                                k_draft,
                            )?,
                            false,
                        )
                    }
                } else {
                    ngram_cooldown -= 1;
                    (
                        self.engine.dflash2_draft_tokens(
                            next_tok,
                            pos,
                            self.dflash_block,
                            k_draft,
                        )?,
                        false,
                    )
                };
                let mut verify_toks = Vec::with_capacity(1 + draft.len());
                verify_toks.push(next_tok);
                verify_toks.extend_from_slice(&draft);

                let preds = self.engine.forward_verify_batch(&verify_toks, pos)?;
                let mut matched = 0usize;
                while matched < draft.len() && preds[matched] == draft[matched] {
                    matched += 1;
                }
                if from_ngram && matched == 0 {
                    ngram_cooldown = 2;
                }
                let n_accept = matched + 1;
                self.engine.dflash2_commit_verified_context(n_accept, pos)?;
                self.cached_tokens.extend_from_slice(&verify_toks[..n_accept]);
                self.last_next_tok = Some(preds[matched]);
                pos += n_accept;

                let mut hit_stop = false;
                for &acc_tok in &draft[..matched] {
                    if is_stop_tok(acc_tok) {
                        finish_reason = "stop".to_string();
                        hit_stop = true;
                        break;
                    }
                    let stop_now = emit_token_piece(
                        &self.tokenizer,
                        acc_tok,
                        &mut utf8_buf,
                        &mut *on_piece,
                        &mut stop_requested,
                    );
                    generated += 1;
                    observe_think_tok(
                        &self.tokenizer,
                        acc_tok,
                        &mut think_phase,
                        &mut think_header_buf,
                        &mut think_tok_count,
                    );
                    if stop_now || generated >= req.max_tokens {
                        hit_stop = true;
                        break;
                    }
                }
                next_tok = preds[matched];
                if hit_stop {
                    break;
                }
            }
        } else {
            while generated < req.max_tokens && pos < max_ctx {
                if let Some(dl) = req.deadline {
                    if Instant::now() >= dl {
                        timed_out = true;
                        finish_reason = "length".to_string();
                        break;
                    }
                }
                if is_stop_tok(next_tok) {
                    finish_reason = "stop".to_string();
                    break;
                }
                let should_stop = emit_token_piece(
                    &self.tokenizer,
                    next_tok,
                    &mut utf8_buf,
                    &mut *on_piece,
                    &mut stop_requested,
                );
                generated += 1;
                let was_in_user = think_phase == MgThinkPhase::InUser;
                observe_think_tok(
                    &self.tokenizer,
                    next_tok,
                    &mut think_phase,
                    &mut think_header_buf,
                    &mut think_tok_count,
                );
                if constraint_active && was_in_user {
                    if let Some(ref mut fsm) = fsm_opt {
                        let idx = next_tok as usize;
                        if idx < self.vocab_table.token_bytes.len() {
                            fsm.push_bytes(&self.vocab_table.token_bytes[idx]);
                        }
                    }
                } else if fsm_opt.is_some() && !was_in_user && think_phase == MgThinkPhase::InUser {
                    constraint_active = true;
                }
                if should_stop || generated >= req.max_tokens || pos >= max_ctx {
                    break;
                }
                if constraint_active {
                    if let Some(ref fsm) = fsm_opt {
                        if fsm.is_strictly_done() {
                            finish_reason = "stop".to_string();
                            break;
                        }
                    }
                }

                if let Some(budget) = think_budget {
                    let soft_ready = think_tok_count >= budget + THINK_SOFT_GRACE
                        || (think_tok_count >= budget
                            && is_soft_think_boundary(&self.tokenizer, next_tok));
                    if think_phase == MgThinkPhase::InSelf
                        && soft_ready
                        && !trans_toks.is_empty()
                        && pos + 1 + trans_toks.len() < max_ctx
                    {
                        let mut feed_seq = Vec::with_capacity(1 + trans_toks.len());
                        feed_seq.push(next_tok);
                        feed_seq.extend_from_slice(&trans_toks);
                        let after_greedy = self.feed_transition_tokens(&feed_seq, pos)?;
                        self.cached_tokens.extend_from_slice(&feed_seq);
                        pos += feed_seq.len();
                        self.last_next_tok = Some(after_greedy);
                        think_phase = MgThinkPhase::InUser;
                        if fsm_opt.is_some() {
                            constraint_active = true;
                        }
                        next_tok = self.sample_if_needed(
                            after_greedy,
                            req,
                            &mut rng,
                            fsm_opt.as_ref(),
                            constraint_active,
                            &stop_ids,
                        )?;
                        let tail = utf8_buf.flush_remaining();
                        if !tail.is_empty() && !on_piece(&tail) {
                            stop_requested = true;
                            break;
                        }
                        if !on_piece(trans_str) {
                            stop_requested = true;
                            break;
                        }
                        continue;
                    }
                }

                let fed_tok = next_tok;
                let greedy = if self.engine.has_dflash2() {
                    let p = self.engine.forward_verify_batch(&[fed_tok], pos)?;
                    self.engine.dflash2_commit_verified_context(1, pos)?;
                    p[0]
                } else {
                    self.engine.forward_token(fed_tok, pos)?
                };
                self.cached_tokens.push(fed_tok);
                self.last_next_tok = Some(greedy);
                next_tok = self.sample_if_needed(
                    greedy,
                    req,
                    &mut rng,
                    fsm_opt.as_ref(),
                    constraint_active,
                    &stop_ids,
                )?;
                pos += 1;
            }
        }

        if !stop_requested {
            let tail = utf8_buf.flush_remaining();
            if !tail.is_empty() {
                let _ = on_piece(&tail);
            }
        }

        let decode_s = t_decode.elapsed().as_secs_f64();
        Ok(BackendGenStats {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: generated,
            finish_reason,
            prefill_s,
            decode_s,
            cached_prefix_len,
            timed_out,
        })
    }
}

fn parse_args() -> Option<CliOptions> {
    let args: Vec<String> = env::args().collect();
    let default_model = env::var("BONSAI_MODEL_PATH")
        .unwrap_or_else(|_| "./Ternary-Bonsai-2.5-27B-Unlock.gguf".to_string());
    let mut opts = CliOptions {
        model_path: default_model,
        model_name_explicit: false,
        host: "0.0.0.0".to_string(),
        port: 8080,
        eagle_path: None,
        dflash_draft: None,
        dflash_block: 4,
        dflash_verify: 3,
        use_graph: true,
        attn_q8: false,
        api_cfg: ApiServerConfig::default(),
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                opts.model_path = args[i + 1].clone();
                i += 2;
            }
            "--model-name" if i + 1 < args.len() => {
                opts.api_cfg.model_name = args[i + 1].clone();
                opts.model_name_explicit = true;
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                opts.host = args[i + 1].clone();
                i += 2;
            }
            "--port" | "-p" if i + 1 < args.len() => {
                opts.port = args[i + 1].parse().unwrap_or(8080);
                i += 2;
            }
            "--planes" if i + 1 < args.len() => {
                opts.api_cfg.planes = args[i + 1].parse().unwrap_or(3);
                i += 2;
            }
            "--max-ctx" | "-c" if i + 1 < args.len() => {
                opts.api_cfg.max_ctx = args[i + 1].parse().unwrap_or(32768);
                i += 2;
            }
            "--sparse-budget" if i + 1 < args.len() => {
                opts.api_cfg.sparse_budget = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--speculative" => {
                opts.api_cfg.speculative = true;
                i += 1;
            }
            "--eagle" if i + 1 < args.len() => {
                opts.eagle_path = Some(args[i + 1].clone());
                opts.api_cfg.eagle_enabled = true;
                opts.api_cfg.speculative = true;
                i += 2;
            }
            "--eagle-thresh" if i + 1 < args.len() => {
                opts.api_cfg.eagle_thresh = args[i + 1].parse().unwrap_or(0.50);
                i += 2;
            }
            "--no-graph" => {
                opts.use_graph = false;
                i += 1;
            }
            "--attn-q8" => {
                opts.attn_q8 = true;
                i += 1;
            }
            "--dflash-draft" if i + 1 < args.len() => {
                opts.dflash_draft = Some(args[i + 1].clone());
                i += 2;
            }
            "--dflash-block" if i + 1 < args.len() => {
                opts.dflash_block = args[i + 1].parse().unwrap_or(16);
                i += 2;
            }
            "--dflash-verify" if i + 1 < args.len() => {
                opts.dflash_verify = args[i + 1].parse().unwrap_or(7);
                i += 2;
            }
            "--enable-thinking" => {
                opts.api_cfg.default_enable_thinking = true;
                i += 1;
            }
            "--think-mode" if i + 1 < args.len() => {
                if let Some(m) = ThinkMode::parse(&args[i + 1]) {
                    opts.api_cfg.default_think_mode = m;
                } else {
                    eprintln!(
                        "Warning: unknown --think-mode '{}', using 'passthrough'",
                        args[i + 1]
                    );
                }
                i += 2;
            }
            "--max-thinking-tokens" if i + 1 < args.len() => {
                let v: usize = args[i + 1].parse().unwrap_or(0);
                opts.api_cfg.default_max_thinking_tokens = if v > 0 { Some(v) } else { None };
                i += 2;
            }
            "--max-queue" if i + 1 < args.len() => {
                opts.api_cfg.max_queue = args[i + 1].parse().unwrap_or(8);
                i += 2;
            }
            "--queue-timeout" if i + 1 < args.len() => {
                opts.api_cfg.queue_timeout_secs = args[i + 1].parse().unwrap_or(60);
                i += 2;
            }
            "--request-timeout" if i + 1 < args.len() => {
                opts.api_cfg.request_timeout_secs = args[i + 1].parse().unwrap_or(300);
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: ternary-swar-server [OPTIONS]\n\
                     Options:\n\
                       --model, -m <PATH>       GGUF model path\n\
                       --model-name <NAME>      Model ID returned by /v1/models (default: ternary-bonsai-2.5-27b)\n\
                       --host <ADDR>            Bind host (default: 0.0.0.0)\n\
                       --port, -p <PORT>        Bind port (default: 8080)\n\
                       --planes <3|2|1>         3=T-MAC LUT (default), 2=half2, 1=INT32 SWAR\n\
                       --max-ctx, -c <N>        Max context length (default: 32768, up to 262144)\n\
                       --sparse-budget <N>      Quest Sparse budget (0=Dense, e.g. 16384/32768 for 256K)\n\
                       --speculative            Enable Adaptive Prompt Lookup Speculative Decoding\n\
                       --eagle <PATH>           Enable Bottleneck EAGLE + Prompt Lookup\n\
                       --eagle-thresh <F32>     Confidence gating threshold (default: 0.50)\n\
                       --no-graph               Disable CUDA Graph\n\
                       --enable-thinking        Enable <think> generation by default (default: false)\n\
                       --think-mode <MODE>      <think> handling: passthrough (default) | split | strip\n\
                       --max-thinking-tokens <N> Default hard cap on thinking tokens (0=unlimited)\n\
                       --max-queue <N>          Max queued requests before HTTP 429 (default: 8)\n\
                       --queue-timeout <SEC>    Queue wait timeout before HTTP 503 (default: 60)\n\
                       --request-timeout <SEC>  Max inference duration per request, 0=unlimited (default: 300)"
                );
                return None;
            }
            _ => i += 1,
        }
    }
    Some(opts)
}

fn main() {
    let Some(opts) = parse_args() else {
        return;
    };

    let info = get_device_info().expect("get_device_info");
    eprintln!(
        "=== ternary-swar-server (OpenAI-Compatible API + SSE) ===\n\
         GPU: {} (sm_{}{}, {} SMs)",
        info.name, info.cc_major, info.cc_minor, info.sm_count
    );

    let gguf = GgufFile::open(&opts.model_path).unwrap_or_else(|e| {
        eprintln!(
            "Error: failed to open GGUF model '{}': {}\n\
             Hint: pass --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf (or set BONSAI_MODEL_PATH).\n\
             Download a PQ2_0 GGUF model from https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            opts.model_path, e
        );
        std::process::exit(1);
    });
    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("failed to load tokenizer");
    let arch = gguf
        .get_str("general.architecture")
        .unwrap_or("qwen35")
        .to_string();

    let bind_addr = format!("{}:{}", opts.host, opts.port);

    if arch == "muse_glimmer" || arch == "muse-glimmer" {
        let mut api_cfg = opts.api_cfg;
        api_cfg.chat_template = ChatTemplateKind::MuseGlimmer;
        api_cfg.speculative = false;
        api_cfg.eagle_enabled = false;
        let mut engine = MuseGlimmerEngine::load(gguf, api_cfg.max_ctx, opts.attn_q8)
            .expect("failed to load MuseGlimmerEngine");
        if engine.is_puli {
            api_cfg.model_attribution =
                Some("Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)".to_string());
        }
        if !opts.model_name_explicit {
            api_cfg.model_name = if engine.is_puli {
                "loyal-puli-1.5-30b-ternary".to_string()
            } else {
                "muse-glimmer-1.5-30b-ternary".to_string()
            };
        }
        engine.set_use_graph(opts.use_graph);
        if let Some(ref df_path) = opts.dflash_draft {
            engine.load_dflash2(df_path).expect("failed to load DFlash-2 drafter");
            api_cfg.speculative = true;
        }

        let listener = TcpListener::bind(&bind_addr)
            .unwrap_or_else(|e| panic!("failed to bind {}: {}", bind_addr, e));
        eprintln!(
            "Listening on http://{} (arch={}, puli={}, model={}, max_ctx={}, attn={}, dflash2={}, think_mode={}, max_queue={})",
            bind_addr,
            arch,
            engine.is_puli,
            api_cfg.model_name,
            api_cfg.max_ctx,
            if engine.is_puli { "TQ1_G+Q8" } else if opts.attn_q8 { "Q8_0" } else { "Q4_0" },
            engine.has_dflash2(),
            api_cfg.default_think_mode.as_str(),
            api_cfg.max_queue
        );

        let vocab_table = VocabByteTable::from_tokenizer(&tokenizer);
        let backend = MuseGlimmerBackend {
            engine,
            tokenizer,
            vocab_table,
            cfg: api_cfg.clone(),
            dflash_block: opts.dflash_block,
            dflash_verify: opts.dflash_verify,
            cached_tokens: Vec::new(),
            swa_checkpoints: Vec::new(),
            last_next_tok: None,
            logits_buf: Vec::new(),
        };
        let app = Arc::new(SharedApiApp::new(api_cfg, backend));
        serve_listener(listener, app);
        return;
    }

    let mut engine = Qwen35Engine::load(gguf, opts.api_cfg.max_ctx, opts.api_cfg.planes)
        .expect("failed to load engine");
    engine.set_use_graph(opts.use_graph);
    engine.set_sparse_budget(opts.api_cfg.sparse_budget);
    if let Some(ref ep) = opts.eagle_path {
        engine.load_eagle_head(ep).expect("load_eagle_head failed");
    } else if opts.api_cfg.speculative && opts.api_cfg.planes == 3 {
        engine
            .prepare_speculative()
            .expect("prepare_speculative failed");
    }

    let listener = TcpListener::bind(&bind_addr)
        .unwrap_or_else(|e| panic!("failed to bind {}: {}", bind_addr, e));
    eprintln!(
        "Listening on http://{} (model={}, max_ctx={}, planes={}, sparse={}, spec={}, eagle={}, think_mode={}, max_queue={}, queue_timeout={}s, req_timeout={}s)",
        bind_addr,
        opts.api_cfg.model_name,
        opts.api_cfg.max_ctx,
        opts.api_cfg.planes,
        opts.api_cfg.sparse_budget,
        opts.api_cfg.speculative,
        opts.api_cfg.eagle_enabled,
        opts.api_cfg.default_think_mode.as_str(),
        opts.api_cfg.max_queue,
        opts.api_cfg.queue_timeout_secs,
        opts.api_cfg.request_timeout_secs
    );

    let vocab_table = VocabByteTable::from_tokenizer(&tokenizer);
    let backend = Qwen35Backend {
        engine,
        tokenizer,
        vocab_table,
        cfg: opts.api_cfg.clone(),
        cached_tokens: Vec::new(),
        gdn_checkpoints: Vec::new(),
        last_next_tok: None,
        logits_buf: Vec::new(),
    };
    let app = Arc::new(SharedApiApp::new(opts.api_cfg, backend));
    serve_listener(listener, app);
}
