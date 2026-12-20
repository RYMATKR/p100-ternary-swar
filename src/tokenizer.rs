use crate::gguf::GgufFile;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const NONE_IDX: usize = usize::MAX;

/// GGUF 埋め込み GPT-2 バイトレベル BPE トークナイザー（Qwen3.5 / Bonsai / Muse Glimmer 対応）
pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub eos_id: u32,
    pub special_tokens: Vec<(String, u32)>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    byte_token_ids: [u32; 256],
    merges_id: HashMap<(u32, u32), (usize, u32)>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

impl BpeTokenizer {
    fn build_fast_tables(
        token_to_id: &HashMap<String, u32>,
        merges: &HashMap<(String, String), usize>,
        byte_encoder: &[char; 256],
    ) -> ([u32; 256], HashMap<(u32, u32), (usize, u32)>) {
        let mut byte_token_ids = [u32::MAX; 256];
        let mut tmp = String::with_capacity(4);
        for (b, &ch) in byte_encoder.iter().enumerate() {
            tmp.clear();
            tmp.push(ch);
            if let Some(&id) = token_to_id.get(&tmp) {
                byte_token_ids[b] = id;
            }
        }

        let mut merges_id = HashMap::with_capacity(merges.len());
        let mut merged_str = String::new();
        for ((a, b), &rank) in merges {
            if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
                merged_str.clear();
                merged_str.push_str(a);
                merged_str.push_str(b);
                if let Some(&merged_id) = token_to_id.get(&merged_str) {
                    merges_id.insert((id_a, id_b), (rank, merged_id));
                }
            }
        }
        (byte_token_ids, merges_id)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab = gguf
            .get_str_array("tokenizer.ggml.tokens")
            .ok_or("missing tokenizer.ggml.tokens")?
            .to_vec();
        let merges_raw = gguf
            .get_str_array("tokenizer.ggml.merges")
            .ok_or("missing tokenizer.ggml.merges")?;
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(248046);

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || tok == "<think>"
                || tok == "</think>"
            {
                special_tokens.push((tok.clone(), id));
            }
        }
        // 長い特殊トークンから優先マッチ
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();
        let (byte_token_ids, merges_id) =
            Self::build_fast_tables(&token_to_id, &merges, &byte_encoder);
        Ok(Self {
            vocab,
            token_to_id,
            merges,
            eos_id,
            special_tokens,
            byte_encoder,
            byte_decoder,
            byte_token_ids,
            merges_id,
        })
    }

    /// 高速 O(N log N) 整数 ID ベース BPE エンコード（二重連結リスト + 優先度キュー）
    /// 同 rank のペアが複数ある場合は最左位置優先でマージし、ナイーブ実装と完全一致する。
    fn bpe_encode_chunk_fast(&self, bytes: &[u8]) -> Option<Vec<u32>> {
        let n = bytes.len();
        if n == 0 {
            return Some(Vec::new());
        }
        let mut ids = Vec::with_capacity(n);
        for &b in bytes {
            let id = self.byte_token_ids[b as usize];
            if id == u32::MAX {
                return None;
            }
            ids.push(id);
        }
        if n == 1 {
            return Some(ids);
        }

        let mut prev = vec![NONE_IDX; n];
        let mut next = vec![NONE_IDX; n];
        let mut ver = vec![0u32; n];
        let mut alive = vec![true; n];
        for i in 0..n {
            if i > 0 {
                prev[i] = i - 1;
            }
            if i + 1 < n {
                next[i] = i + 1;
            }
        }

        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.merges_id.get(&(ids[i], ids[i + 1])) {
                heap.push(Reverse((rank, i, 0, 0)));
            }
        }

        while let Some(Reverse((_, l, vl, vr))) = heap.pop() {
            if !alive[l] || ver[l] != vl {
                continue;
            }
            let r = next[l];
            if r == NONE_IDX || !alive[r] || ver[r] != vr {
                continue;
            }
            let Some(&(_, merged_id)) = self.merges_id.get(&(ids[l], ids[r])) else {
                continue;
            };

            ids[l] = merged_id;
            ver[l] = ver[l].wrapping_add(1);
            alive[r] = false;

            let nr = next[r];
            next[l] = nr;
            if nr != NONE_IDX {
                prev[nr] = l;
            }

            let pl = prev[l];
            if pl != NONE_IDX {
                if let Some(&(rk, _)) = self.merges_id.get(&(ids[pl], ids[l])) {
                    heap.push(Reverse((rk, pl, ver[pl], ver[l])));
                }
            }
            if nr != NONE_IDX {
                if let Some(&(rk, _)) = self.merges_id.get(&(ids[l], ids[nr])) {
                    heap.push(Reverse((rk, l, ver[l], ver[nr])));
                }
            }
        }

        let mut out = Vec::with_capacity(n / 2 + 1);
        let mut cur = 0usize;
        while cur != NONE_IDX {
            out.push(ids[cur]);
            cur = next[cur];
        }
        Some(out)
    }

    fn bpe_encode_chunk_naive(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut syms: Vec<String> = text
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize].to_string())
            .collect();

        while syms.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..syms.len() - 1 {
                if let Some(&r) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            match best_idx {
                Some(i) => {
                    let merged = format!("{}{}", syms[i], syms[i + 1]);
                    syms[i] = merged;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }

        let mut ids = Vec::with_capacity(syms.len());
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                ids.push(id);
            }
        }
        ids
    }

    fn bpe_encode_chunk(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if let Some(ids) = self.bpe_encode_chunk_fast(text.as_bytes()) {
            return ids;
        }
        self.bpe_encode_chunk_naive(text)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // `<` が含まれないチャンクには特殊トークン (<|...|>, <think>, </think>) が存在しないため即高速終了
            let Some(lt_pos) = rest.find('<') else {
                out.extend(self.bpe_encode_chunk(rest));
                break;
            };
            // 特殊トークンの最も早い出現位置を探す (lt_pos 以降のみ探索)
            let search_slice = &rest[lt_pos..];
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (st, id) in &self.special_tokens {
                if let Some(rel_pos) = search_slice.find(st.as_str()) {
                    let pos = lt_pos + rel_pos;
                    if earliest.map_or(true, |(ep, _, _)| pos < ep) {
                        earliest = Some((pos, st.len(), *id));
                    }
                }
            }
            if let Some((pos, len, id)) = earliest {
                if pos > 0 {
                    out.extend(self.bpe_encode_chunk(&rest[..pos]));
                }
                out.push(id);
                rest = &rest[pos + len..];
            } else {
                out.extend(self.bpe_encode_chunk(rest));
                break;
            }
        }
        out
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        if (tok.starts_with("<|") && tok.ends_with("|>"))
            || tok == "<think>"
            || tok == "</think>"
        {
            return tok.as_bytes().to_vec();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    pub fn decode_token(&self, id: u32) -> String {
        let bytes = self.decode_token_bytes(id);
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_test_tokenizer() -> BpeTokenizer {
        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();
        let mut vocab = Vec::new();
        let mut token_to_id = HashMap::new();
        for b in 0u8..=255u8 {
            let s = byte_encoder[b as usize].to_string();
            token_to_id.insert(s.clone(), vocab.len() as u32);
            vocab.push(s);
        }
        let merge_pairs = [
            ("t", "h"),
            ("th", "e"),
            ("i", "n"),
            ("in", "g"),
            ("a", "a"),
            ("aa", "a"),
            (" ", "t"),
            (" t", "he"),
            ("a", "b"),
            ("ab", "c"),
            ("f", "o"),
            ("fo", "x"),
        ];
        let mut merges = HashMap::new();
        for (rank, &(a_raw, b_raw)) in merge_pairs.iter().enumerate() {
            let enc = |s: &str| -> String {
                s.as_bytes().iter().map(|&x| byte_encoder[x as usize]).collect()
            };
            let a = enc(a_raw);
            let b = enc(b_raw);
            let m = format!("{}{}", a, b);
            if !token_to_id.contains_key(&m) {
                token_to_id.insert(m.clone(), vocab.len() as u32);
                vocab.push(m);
            }
            merges.insert((a, b), rank);
        }
        let specials = ["<|begin_of_text|>", "<|eot|>", "<think>", "</think>"];
        let mut special_tokens = Vec::new();
        for sp in specials {
            let id = vocab.len() as u32;
            token_to_id.insert(sp.to_string(), id);
            vocab.push(sp.to_string());
            special_tokens.push((sp.to_string(), id));
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (byte_token_ids, merges_id) =
            BpeTokenizer::build_fast_tables(&token_to_id, &merges, &byte_encoder);
        BpeTokenizer {
            vocab,
            token_to_id,
            merges,
            eos_id: 0,
            special_tokens,
            byte_encoder,
            byte_decoder,
            byte_token_ids,
            merges_id,
        }
    }

    #[test]
    fn test_fast_bpe_matches_naive_exactly() {
        let tok = make_test_tokenizer();
        let samples = [
            "the quick brown fox jumping over the aaaaaa abcabc testing the fox",
            "aaaaaaaaaa aaaaa abcabca the the the thinking",
            "日本語とEnglishと12345と<記号>の混在テスト aaaa the fox",
            "a",
            "",
        ];
        for s in samples {
            let fast = tok.bpe_encode_chunk(s);
            let naive = tok.bpe_encode_chunk_naive(s);
            assert_eq!(fast, naive, "mismatch on sample: {:?}", s);
        }
        let with_sp = "<|begin_of_text|>the fox <not_special> aaaa<|eot|>";
        let ids = tok.encode(with_sp);
        assert_eq!(ids.first(), tok.token_to_id.get("<|begin_of_text|>"));
        assert_eq!(ids.last(), tok.token_to_id.get("<|eot|>"));
    }

    #[test]
    fn test_fast_bpe_30kb_performance() {
        let tok = make_test_tokenizer();
        let chunk = "The quick brown fox jumps over the lazy dog while testing abc and aaaaaa in thinking mode. ";
        let long_text = chunk.repeat(350); // ~31 KB
        let t0 = Instant::now();
        let ids = tok.encode(&long_text);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(ids.len() > 1000);
        assert!(elapsed_ms < 500.0, "expected fast BPE (<500ms), got {:.1}ms", elapsed_ms);
    }
}
