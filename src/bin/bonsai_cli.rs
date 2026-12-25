use p100_ternary_swar::ffi::get_device_info;
use p100_ternary_swar::gguf::GgufFile;
use p100_ternary_swar::model::Qwen35Engine;
use p100_ternary_swar::muse_glimmer::MuseGlimmerEngine;
use p100_ternary_swar::openai_api::{format_muse_glimmer_chat, ChatMessage, MessageContent, Utf8StreamBuf};
use p100_ternary_swar::tokenizer::BpeTokenizer;
use std::env;
use std::io::{self, Write};
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_path = env::var("BONSAI_MODEL_PATH")
        .unwrap_or_else(|_| "./Ternary-Bonsai-2.5-27B-Unlock.gguf".to_string());
    let mut prompt = "Explain in one paragraph why Tesla P100 is great for ternary LLM inference.".to_string();
    let mut max_tokens: usize = 64;
    let mut planes: u32 = 2;
    let mut max_ctx: usize = 1024;
    let mut bench_ctx: Option<usize> = None;
    let mut bench_prefill: Option<usize> = None;
    let mut sparse_budget: usize = 0;
    let mut speculative = false;
    let mut eagle_path: Option<String> = None;
    let mut eagle_thresh: f32 = 0.45;
    let mut export_eagle_base: Option<String> = None;
    let mut dump_eagle_corpus: Option<String> = None;
    let mut dump_eagle_out: Option<String> = None;
    let mut raw_prompt = false;
    let mut use_graph = true;
    let mut attn_q8 = false;
    let mut dflash_draft: Option<String> = None;
    let mut dflash_block: usize = 4;
    let mut dflash_verify: usize = 3;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--planes" if i + 1 < args.len() => {
                planes = args[i + 1].parse().unwrap_or(2);
                i += 2;
            }
            "--max-ctx" if i + 1 < args.len() => {
                max_ctx = args[i + 1].parse().unwrap_or(1024);
                i += 2;
            }
            "--bench-ctx" if i + 1 < args.len() => {
                bench_ctx = args[i + 1].parse().ok();
                i += 2;
            }
            "--bench-prefill" if i + 1 < args.len() => {
                bench_prefill = args[i + 1].parse().ok();
                i += 2;
            }
            "--sparse-budget" if i + 1 < args.len() => {
                sparse_budget = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--speculative" => {
                speculative = true;
                i += 1;
            }
            "--eagle" if i + 1 < args.len() => {
                eagle_path = Some(args[i + 1].clone());
                speculative = true;
                i += 2;
            }
            "--eagle-thresh" if i + 1 < args.len() => {
                eagle_thresh = args[i + 1].parse().unwrap_or(0.45);
                i += 2;
            }
            "--export-eagle-base" if i + 1 < args.len() => {
                export_eagle_base = Some(args[i + 1].clone());
                i += 2;
            }
            "--dump-eagle-data" if i + 2 < args.len() => {
                dump_eagle_corpus = Some(args[i + 1].clone());
                dump_eagle_out = Some(args[i + 2].clone());
                i += 3;
            }
            "--raw" => {
                raw_prompt = true;
                i += 1;
            }
            "--no-graph" => {
                use_graph = false;
                i += 1;
            }
            "--attn-q8" => {
                attn_q8 = true;
                i += 1;
            }
            "--dflash-draft" if i + 1 < args.len() => {
                dflash_draft = Some(args[i + 1].clone());
                i += 2;
            }
            "--dflash-block" if i + 1 < args.len() => {
                dflash_block = args[i + 1].parse().unwrap_or(16);
                i += 2;
            }
            "--dflash-verify" if i + 1 < args.len() => {
                dflash_verify = args[i + 1].parse().unwrap_or(7);
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: bonsai_cli [OPTIONS]\n\
                     Options:\n\
                       --model, -m <PATH>             GGUF model path (or env BONSAI_MODEL_PATH)\n\
                       --prompt <TEXT>                Input prompt\n\
                       --max-tokens <N>               Max tokens to generate (default: 64)\n\
                       --planes <3|2|1>               3=T-MAC LUT, 2=half2, 1=INT32 SWAR\n\
                       --max-ctx <N>                  Max context length (default: 1024, up to 262144)\n\
                       --sparse-budget <N>            Quest Sparse budget (0=Dense, e.g. 16384/32768)\n\
                       --speculative                  Enable Adaptive Prompt Lookup Speculative Decoding\n\
                       --eagle <PATH>                 Enable Bottleneck EAGLE + Prompt Lookup\n\
                       --eagle-thresh <F32>           Confidence gating threshold (default: 0.45)\n\
                       --bench-ctx <N>                Long-context decode benchmark (0=sweep 128..256K)\n\
                       --bench-prefill <N>            Chunked prefill benchmark for N tokens\n\
                       --export-eagle-base <DIR>      Export frozen FP16 embed/lm_head for EAGLE training\n\
                       --dump-eagle-data <TXT> <BIN>  Collect hidden states from corpus for EAGLE training\n\
                       --raw                          Do not wrap prompt in Qwen3.5 chat template\n\
                       --no-graph                     Disable CUDA Graph"
                );
                return;
            }
            _ => i += 1,
        }
    }

    let info = get_device_info().expect("get_device_info");
    eprintln!(
        "=== P100 Ternary SWAR Standalone Engine (Rust + CUDA sm_60) ===\nGPU: {} (sm_{}{}, {} SMs)",
        info.name, info.cc_major, info.cc_minor, info.sm_count
    );

    let gguf = GgufFile::open(&model_path).unwrap_or_else(|e| {
        eprintln!(
            "Error: failed to open GGUF model '{}': {}\n\
             Hint: pass --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf (or set BONSAI_MODEL_PATH).",
            model_path, e
        );
        std::process::exit(1);
    });
    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("failed to load tokenizer");
    if matches!(
        gguf.get_str("general.architecture"),
        Some("muse_glimmer") | Some("muse-glimmer")
    ) {
        let mut engine = MuseGlimmerEngine::load(gguf, max_ctx, attn_q8)
            .expect("failed to load MuseGlimmerEngine");
        engine.set_use_graph(use_graph);
        if let Some(ref df_path) = dflash_draft {
            engine.load_dflash2(df_path).expect("failed to load DFlash-2 drafter");
        }

        let formatted = if raw_prompt {
            prompt.clone()
        } else {
            format_muse_glimmer_chat(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: MessageContent::Text(prompt.clone()),
                    ..Default::default()
                }],
                false,
            )
        };
        let prompt_tokens = tokenizer.encode(&formatted);
        eprintln!(
            "Prompt tokens: {} (arch={}, puli={}, attn={}, max_ctx={}, dflash2={})",
            prompt_tokens.len(),
            if engine.is_puli { "loyal_puli_1.5" } else { "muse_glimmer" },
            engine.is_puli,
            if engine.is_puli { "TQ1_G+Q8" } else if attn_q8 { "Q8_0" } else { "Q4_0" },
            max_ctx,
            engine.has_dflash2()
        );

        let t_pf = Instant::now();
        let mut next_tok = engine
            .forward_prefill(&prompt_tokens, 0)
            .expect("mg prefill");
        let pf_s = t_pf.elapsed().as_secs_f64();

        let eos_id = tokenizer.eos_id;
        let eot_id = tokenizer.token_to_id.get("<|eot|>").copied();
        let end_text_id = tokenizer.token_to_id.get("<|end_of_text|>").copied();
        let is_stop = |t: u32| t == eos_id || eot_id == Some(t) || end_text_id == Some(t);
        let mut utf8_buf = Utf8StreamBuf::new();
        let mut pos = prompt_tokens.len();
        let mut gen = 0usize;
        let t_dec = Instant::now();

        if engine.has_dflash2() {
            let run_df2 = |eng: &mut MuseGlimmerEngine, blk: usize, vk: usize, do_print: bool| -> (Vec<u32>, f64, usize, usize, usize, f64, f64, f64) {
                let mut next_t = eng.forward_prefill(&prompt_tokens, 0).expect("mg prefill");
                let mut p = prompt_tokens.len();
                let mut out_ids = Vec::new();
                let mut ubuf = Utf8StreamBuf::new();
                let mut df_steps = 0usize;
                let mut df_proposed = 0usize;
                let mut df_accepted = 0usize;
                let mut t_draft = 0.0f64;
                let mut t_verify = 0.0f64;
                let mut t_commit = 0.0f64;
                let t0 = Instant::now();
                while out_ids.len() < max_tokens && p < max_ctx {
                    if is_stop(next_t) {
                        break;
                    }
                    if do_print {
                        let piece = ubuf.push_bytes(&tokenizer.decode_token_bytes(next_t));
                        if !piece.is_empty() {
                            print!("{}", piece);
                            let _ = io::stdout().flush();
                        }
                    }
                    out_ids.push(next_t);
                    if out_ids.len() >= max_tokens || p >= max_ctx {
                        break;
                    }
                    let rem = (max_tokens - out_ids.len()).min(max_ctx - p - 1);
                    let k_draft = rem.min(vk).min(blk.saturating_sub(1));
                    if k_draft == 0 {
                        let tv = Instant::now();
                        let preds = eng.forward_verify_batch(&[next_t], p).expect("mg verify1");
                        t_verify += tv.elapsed().as_secs_f64();
                        let tc = Instant::now();
                        eng.dflash2_commit_verified_context(1, p).expect("df2 commit1");
                        t_commit += tc.elapsed().as_secs_f64();
                        next_t = preds[0];
                        p += 1;
                        df_steps += 1;
                        continue;
                    }
                    let td = Instant::now();
                    let draft = eng.dflash2_draft_tokens(next_t, p, blk, k_draft).expect("df2 draft");
                    t_draft += td.elapsed().as_secs_f64();

                    let mut verify_toks = Vec::with_capacity(1 + draft.len());
                    verify_toks.push(next_t);
                    verify_toks.extend_from_slice(&draft);
                    df_proposed += draft.len();

                    let tv = Instant::now();
                    let preds = eng.forward_verify_batch(&verify_toks, p).expect("mg verify");
                    t_verify += tv.elapsed().as_secs_f64();

                    let mut matched = 0usize;
                    while matched < draft.len() && preds[matched] == draft[matched] {
                        matched += 1;
                    }
                    let n_accept = matched + 1;
                    df_accepted += matched;
                    df_steps += 1;

                    let tc = Instant::now();
                    eng.dflash2_commit_verified_context(n_accept, p).expect("df2 commit");
                    t_commit += tc.elapsed().as_secs_f64();

                    let mut hit_stop = false;
                    for &acc_tok in &draft[..matched] {
                        if is_stop(acc_tok) {
                            hit_stop = true;
                            break;
                        }
                        if do_print {
                            let piece = ubuf.push_bytes(&tokenizer.decode_token_bytes(acc_tok));
                            if !piece.is_empty() {
                                print!("{}", piece);
                                let _ = io::stdout().flush();
                            }
                        }
                        out_ids.push(acc_tok);
                        if out_ids.len() >= max_tokens {
                            hit_stop = true;
                            break;
                        }
                    }
                    p += n_accept;
                    next_t = preds[matched];
                    if hit_stop {
                        break;
                    }
                }
                if do_print {
                    let tail = ubuf.flush_remaining();
                    if !tail.is_empty() {
                        print!("{}", tail);
                        let _ = io::stdout().flush();
                    }
                    println!();
                }
                (out_ids, t0.elapsed().as_secs_f64(), df_steps, df_accepted, df_proposed, t_draft, t_verify, t_commit)
            };

            let sweep = env::var("MG_DF2_SWEEP").map(|v| v == "1").unwrap_or(false);
            if sweep {
                // Baseline Batch=1 (CUDA Graph) 出力と速度を取得
                let t_b0 = Instant::now();
                let mut ref_ids = Vec::new();
                let mut rt = next_tok;
                let mut rp = prompt_tokens.len();
                while ref_ids.len() < max_tokens && rp < max_ctx {
                    if is_stop(rt) { break; }
                    ref_ids.push(rt);
                    if ref_ids.len() >= max_tokens || rp >= max_ctx { break; }
                    rt = engine.forward_token(rt, rp).expect("ref decode");
                    rp += 1;
                }
                let ref_s = t_b0.elapsed().as_secs_f64();
                eprintln!(
                    "[BASELINE B=1] {} tok in {:.3}s ({:.2} tok/s, {:.2} ms/tok)",
                    ref_ids.len(), ref_s, ref_ids.len() as f64 / ref_s.max(1e-9), ref_s * 1000.0 / ref_ids.len().max(1) as f64
                );
                let configs = [
                    (4usize, 3usize),
                    (6, 5),
                    (8, 3),
                    (8, 5),
                    (8, 7),
                    (12, 7),
                    (12, 11),
                    (16, 3),
                    (16, 7),
                    (16, 11),
                    (16, 15),
                ];
                for &(blk, vk) in &configs {
                    let (ids, ds, st, acc, prop, td, tv, tc) = run_df2(&mut engine, blk, vk, false);
                    let exact = ids == ref_ids;
                    let match_prefix = ids.iter().zip(ref_ids.iter()).take_while(|(a, b)| a == b).count();
                    let st_f = st.max(1) as f64;
                    eprintln!(
                        "[SWEEP blk={:2} vk={:2}] {:3} tok in {:.3}s = {:5.2} tok/s | step={:5.1}ms (draft={:4.1} ver={:5.1} com={:3.1}) | mean={:.2} acc={}/{} ({:4.1}%) | exact={} ({}/{})",
                        blk, vk, ids.len(), ds, ids.len() as f64 / ds.max(1e-9),
                        ds * 1000.0 / st_f, td * 1000.0 / st_f, tv * 1000.0 / st_f, tc * 1000.0 / st_f,
                        ids.len() as f64 / st_f, acc, prop,
                        if prop > 0 { 100.0 * acc as f64 / prop as f64 } else { 0.0 },
                        exact, match_prefix, ref_ids.len()
                    );
                }
                return;
            }

            let (ids, dec_s, df_steps, df_accepted, df_proposed, t_draft, t_verify, t_commit) =
                run_df2(&mut engine, dflash_block, dflash_verify, true);
            let gen = ids.len();
            let st_f = df_steps.max(1) as f64;
            eprintln!(
                "\n=== MuseGlimmer + DFlash-2 Stats ===\nPrefill: {} tok in {:.3}s ({:.2} tok/s)\nDecode : {} tok in {:.3}s ({:.2} tok/s, {:.2} ms/tok) [steps={}, block={}, verify_k={}, step={:.1}ms (draft={:.1} ver={:.1} com={:.1}), accepted={}/{} ({:.1}%), mean_tok/step={:.2}]",
                prompt_tokens.len(),
                pf_s,
                prompt_tokens.len() as f64 / pf_s.max(1e-9),
                gen,
                dec_s,
                gen as f64 / dec_s.max(1e-9),
                if gen > 0 { dec_s * 1000.0 / gen as f64 } else { 0.0 },
                df_steps,
                dflash_block,
                dflash_verify,
                dec_s * 1000.0 / st_f,
                t_draft * 1000.0 / st_f,
                t_verify * 1000.0 / st_f,
                t_commit * 1000.0 / st_f,
                df_accepted,
                df_proposed,
                if df_proposed > 0 { 100.0 * df_accepted as f64 / df_proposed as f64 } else { 0.0 },
                gen as f64 / st_f
            );
            return;
        }

        while gen < max_tokens && pos < max_ctx {
            if next_tok == eos_id || eot_id == Some(next_tok) || end_text_id == Some(next_tok) {
                break;
            }
            let piece = utf8_buf.push_bytes(&tokenizer.decode_token_bytes(next_tok));
            if !piece.is_empty() {
                print!("{}", piece);
                let _ = io::stdout().flush();
            }
            gen += 1;
            if gen >= max_tokens || pos >= max_ctx {
                break;
            }
            next_tok = engine.forward_token(next_tok, pos).expect("mg decode");
            pos += 1;
        }
        let tail = utf8_buf.flush_remaining();
        if !tail.is_empty() {
            print!("{}", tail);
            let _ = io::stdout().flush();
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        println!();
        eprintln!(
            "\n=== MuseGlimmer Stats ===\nPrefill: {} tok in {:.3}s ({:.2} tok/s)\nDecode : {} tok in {:.3}s ({:.2} tok/s, {:.2} ms/tok)",
            prompt_tokens.len(),
            pf_s,
            prompt_tokens.len() as f64 / pf_s.max(1e-9),
            gen,
            dec_s,
            gen as f64 / dec_s.max(1e-9),
            if gen > 0 { dec_s * 1000.0 / gen as f64 } else { 0.0 }
        );
        return;
    }

    if let Some(target_ctx) = bench_ctx {
        // 長文コンテキスト長ベンチマークモード:
        // 指定コンテキスト長 target_ctx (例: 4096, 32768, 65536, 131072) で
        // 全 16 層の Full Attention KV キャッシュを実際にフルスキャンする Decode 速度を計測!
        let actual_max_ctx = max_ctx.max(target_ctx + max_tokens + 8);
        let mut engine = Qwen35Engine::load(gguf, actual_max_ctx, planes).expect("failed to load engine");
        engine.set_use_graph(use_graph);
        engine.set_sparse_budget(sparse_budget);
        // ウォームアップ (CUDA Graph キャプチャ含む)
        let mut tok = engine.forward_token(1, 0).expect("warmup 0");
        tok = engine.forward_token(tok, 1).expect("warmup 1");

        // 各ターゲット長で計測 (target_ctx が 0 なら 128, 4096, 16384, 32768, 65536, 131072 を一括スイープ!)
        let ctx_list: Vec<usize> = if target_ctx == 0 {
            vec![128, 4096, 16384, 32768, 65536, 131072, 262144]
        } else {
            vec![target_ctx]
        };
        eprintln!(
            "=== Long-Context Decode Benchmark (max_ctx={}, planes={}, gen={} tokens) ===",
            actual_max_ctx, planes, max_tokens
        );
        for &ctx_pos in &ctx_list {
            if ctx_pos + max_tokens >= actual_max_ctx {
                continue;
            }
            // ウォームアップ 2 トークン
            tok = engine.forward_token(tok, ctx_pos).expect("ctx warmup");
            let t0 = Instant::now();
            for step in 1..=max_tokens {
                tok = engine.forward_token(tok, ctx_pos + step).expect("ctx decode");
            }
            let dt = t0.elapsed().as_secs_f64();
            let tps = max_tokens as f64 / dt;
            let ms_per_tok = dt * 1000.0 / max_tokens as f64;
            println!(
                "CTX={:6} | {:2} tokens in {:.3}s | {:6.2} tok/s ({:6.2} ms/tok)",
                ctx_pos, max_tokens, dt, tps, ms_per_tok
            );
        }
        return;
    }

    if let Some(out_dir) = export_eagle_base {
        let engine = Qwen35Engine::load(gguf, 64, planes).expect("failed to load engine");
        engine.export_eagle_base(&out_dir).expect("export_eagle_base failed");
        return;
    }

    if let (Some(corpus_path), Some(out_path)) = (dump_eagle_corpus, dump_eagle_out) {
        use std::fs::{self, File};
        use std::io::BufWriter;
        let text = fs::read_to_string(&corpus_path).expect("failed to read corpus");
        let lines: Vec<&str> = text.lines().map(|s| s.trim()).filter(|s| s.len() >= 16).collect();
        let mut engine = Qwen35Engine::load(gguf, max_ctx.max(2048), planes).expect("failed to load engine");
        let file = File::create(&out_path).expect("failed to create dump file");
        let mut w = BufWriter::new(file);
        let t_all = Instant::now();
        let mut total_toks = 0usize;
        for (idx, line) in lines.iter().enumerate() {
            let unescaped = line.replace("\\n", "\n");
            let mut toks = tokenizer.encode(&unescaped);
            if toks.len() < 8 {
                continue;
            }
            if toks.len() > max_ctx.max(2048) {
                toks.truncate(max_ctx.max(2048));
            }
            engine.reset_ssm_state().expect("reset_ssm_state");
            let h_f16 = engine.forward_prefill_collect_hidden(&toks).expect("collect hidden");
            let seq_len = toks.len() as u32;
            w.write_all(&seq_len.to_le_bytes()).unwrap();
            for &t in &toks {
                w.write_all(&t.to_le_bytes()).unwrap();
            }
            let h_bytes = unsafe { std::slice::from_raw_parts(h_f16.as_ptr() as *const u8, h_f16.len() * 2) };
            w.write_all(h_bytes).unwrap();
            total_toks += toks.len();
            if (idx + 1) % 20 == 0 || idx + 1 == lines.len() {
                eprintln!(
                    "Dumped {}/{} samples ({} tokens, {:.1} tok/s)",
                    idx + 1,
                    lines.len(),
                    total_toks,
                    total_toks as f64 / t_all.elapsed().as_secs_f64()
                );
            }
        }
        w.flush().unwrap();
        eprintln!(
            "Done! Total {} tokens dumped to {} in {:.1}s ({:.1} tok/s)",
            total_toks,
            out_path,
            t_all.elapsed().as_secs_f64(),
            total_toks as f64 / t_all.elapsed().as_secs_f64()
        );
        return;
    }

    if let Some(pf_len) = bench_prefill {
        let actual_max_ctx = max_ctx.max(pf_len + 64);
        let mut engine = Qwen35Engine::load(gguf, actual_max_ctx, planes).expect("failed to load engine");
        engine.set_use_graph(use_graph);
        engine.set_sparse_budget(sparse_budget);
        let dummy_tokens: Vec<u32> = (0..pf_len).map(|i| ((i % 1000) + 100) as u32).collect();
        // ウォームアップ (16 tokens)
        let _ = engine.forward_prefill(&dummy_tokens[..16.min(pf_len)], 0).expect("pf warmup");
        let t0 = Instant::now();
        let next_tok = engine.forward_prefill(&dummy_tokens, 0).expect("pf bench");
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "=== Hybrid Chunked Prefill Benchmark ===\nPrefill {} tokens in {:.3}s ({:.2} tok/s, {:.2} ms/tok) [next_tok={}]",
            pf_len, dt, pf_len as f64 / dt, dt * 1000.0 / pf_len as f64, next_tok
        );
        return;
    }

    let mut engine = Qwen35Engine::load(gguf, max_ctx, planes).expect("failed to load engine");
    engine.set_use_graph(use_graph);
    engine.set_sparse_budget(sparse_budget);
    if let Some(ref ep) = eagle_path {
        engine.load_eagle_head(ep).expect("load_eagle_head failed");
    } else if speculative && planes == 3 {
        engine.prepare_speculative().expect("prepare_speculative failed");
    }

    let formatted = if raw_prompt {
        prompt.clone()
    } else {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            prompt
        )
    };

    let prompt_tokens = tokenizer.encode(&formatted);
    eprintln!(
        "Prompt ({} tokens), generating up to {} tokens (planes={})...\n---",
        prompt_tokens.len(),
        max_tokens,
        planes
    );

    // Hybrid Chunked Prefill!
    let t_prefill = Instant::now();
    let mut next_tok = engine.forward_prefill(&prompt_tokens, 0).expect("prefill failed");
    let mut pos = prompt_tokens.len();
    let prefill_s = t_prefill.elapsed().as_secs_f64();

    // Decode (通常 Batch=1 CUDA Graph または Adaptive Prompt Lookup Speculative Decoding!)
    let t_decode = Instant::now();
    let mut generated = 0usize;
    let stdout = io::stdout();
    let mut out = stdout.lock();

    if speculative && planes == 3 {
        // 3段階 Adaptive Prompt Lookup:
        // - 4-gram 以上一致 -> 最大 3 トークン (B=4, 高的中率!)
        // - 3-gram 一致     -> 1 トークン (B=2, 軽量 24ms!)
        // - 2-gram 以下     -> ドラフトなし (B=1 CUDA Graph, 劣化 0%!)
        let lookup_draft = |hist: &[u32], max_draft: usize| -> Vec<u32> {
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
        };

        let mut history: Vec<u32> = prompt_tokens.clone();
        let mut spec_steps = 0usize;
        let mut spec_verify_calls = 0usize;
        let mut spec_draft_proposed = 0usize;
        let mut spec_draft_accepted = 0usize;
        let mut eagle_pos = 0usize;
        let use_eagle = eagle_path.is_some();

        while generated < max_tokens && pos < max_ctx {
            if next_tok == tokenizer.eos_id {
                break;
            }
            let piece = tokenizer.decode_token(next_tok);
            let _ = write!(out, "{}", piece);
            let _ = out.flush();
            history.push(next_tok);
            generated += 1;
            if generated >= max_tokens || pos >= max_ctx {
                break;
            }

            let rem = (max_tokens - generated).min(max_ctx - pos - 1);
            let max_draft = rem.min(3);
            let mut draft = lookup_draft(&history, max_draft);
            if draft.is_empty() && use_eagle && max_draft >= 1 {
                // Prompt Lookup 非ヒット時 (一般会話等): 確信度ゲーティング付き Bottleneck EAGLE 先読み!
                draft = engine
                    .eagle_draft_tokens(next_tok, eagle_pos, max_draft, eagle_thresh)
                    .expect("eagle_draft_tokens failed");
            }

            if draft.is_empty() {
                // ドラフトなし: 最速の Batch=1 CUDA Graph をそのまま実行 (劣化ゼロ!)
                next_tok = engine.forward_token(next_tok, pos).expect("decode failed");
                pos += 1;
                spec_steps += 1;
            } else {
                // Adaptive Batch-B Verify (B = 2..=4)
                let mut verify_toks = Vec::with_capacity(1 + draft.len());
                verify_toks.push(next_tok);
                verify_toks.extend_from_slice(&draft);
                let b = verify_toks.len();
                spec_verify_calls += 1;
                spec_draft_proposed += draft.len();

                let preds = engine
                    .forward_verify_batch(&verify_toks, pos)
                    .expect("verify batch failed");

                // 厳密 Greedy 照合: preds[j] == draft[j] の連続一致数をカウント
                let mut matched = 0usize;
                while matched < draft.len() && preds[matched] == draft[matched] {
                    matched += 1;
                }
                let n_accept = matched + 1;
                spec_draft_accepted += matched;
                spec_steps += 1;

                // 部分棄却時は 48 層 GDN 状態を 0.5ms ロールバック＆再コミット!
                if n_accept < b {
                    engine
                        .rollback_gdn_and_commit(n_accept)
                        .expect("gdn rollback failed");
                }
                if use_eagle {
                    engine
                        .eagle_sync_accepted_hidden(n_accept)
                        .expect("eagle_sync_accepted_hidden failed");
                    eagle_pos += n_accept;
                }

                // 受理されたドラフトトークン draft[0..matched] を出力
                let mut hit_eos = false;
                for &acc_tok in &draft[..matched] {
                    if acc_tok == tokenizer.eos_id {
                        hit_eos = true;
                        break;
                    }
                    let piece = tokenizer.decode_token(acc_tok);
                    let _ = write!(out, "{}", piece);
                    let _ = out.flush();
                    history.push(acc_tok);
                    generated += 1;
                    if generated >= max_tokens {
                        break;
                    }
                }
                pos += n_accept;
                next_tok = preds[matched];
                if hit_eos {
                    break;
                }
            }
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        println!("\n---");
        eprintln!(
            "Prefill: {} tokens in {:.2}s ({:.2} tok/s)",
            prompt_tokens.len(),
            prefill_s,
            prompt_tokens.len() as f64 / prefill_s
        );
        eprintln!(
            "Decode:  {} tokens in {:.2}s ({:.2} tok/s, {:.2} ms/tok) [Speculative: steps={}, verify_calls={}, accepted={}/{} ({:.1}%), mean_tok/step={:.2}]",
            generated,
            decode_s,
            generated as f64 / decode_s.max(1e-6),
            (decode_s * 1000.0) / (generated.max(1) as f64),
            spec_steps,
            spec_verify_calls,
            spec_draft_accepted,
            spec_draft_proposed,
            if spec_draft_proposed > 0 { 100.0 * spec_draft_accepted as f64 / spec_draft_proposed as f64 } else { 0.0 },
            generated as f64 / spec_steps.max(1) as f64,
        );
        return;
    }

    for _ in 0..max_tokens {
        if next_tok == tokenizer.eos_id {
            break;
        }
        let piece = tokenizer.decode_token(next_tok);
        let _ = write!(out, "{}", piece);
        let _ = out.flush();
        generated += 1;

        if generated >= max_tokens || pos >= max_ctx {
            break;
        }
        next_tok = engine.forward_token(next_tok, pos).expect("decode failed");
        pos += 1;
    }
    let decode_s = t_decode.elapsed().as_secs_f64();

    println!("\n---");
    eprintln!(
        "Prefill: {} tokens in {:.2}s ({:.2} tok/s)",
        prompt_tokens.len(),
        prefill_s,
        prompt_tokens.len() as f64 / prefill_s
    );
    eprintln!(
        "Decode:  {} tokens in {:.2}s ({:.2} tok/s, {:.2} ms/tok)",
        generated,
        decode_s,
        generated as f64 / decode_s.max(1e-6),
        (decode_s * 1000.0) / (generated.max(1) as f64)
    );
}
