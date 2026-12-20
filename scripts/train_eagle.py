#!/usr/bin/env python3
"""
Bottleneck EAGLE (24.6M params, FP16 49.2 MB) 学習スクリプト (Tesla P100 sm_60 専用)
- Bonsai 2.5 27B の凍結 embed_f16.bin / lm_head_f16.bin を共有
- Feature Smooth-L1 Loss + 教師 Top-1/Top-K Distillation Loss + 3-Step Unroll で学習
- 学習済み重みを自作 Rust+CUDA エンジン直読形式 (eagle_head.bin) へエクスポート
"""
import argparse
import math
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(x.dtype)


def apply_rope(q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor, theta: float = 1_000_000.0):
    # q: [B, H, T, D], k: [B, Hkv, T, D], pos: [T]
    D = q.shape[-1]
    half = D // 2
    freqs = theta ** (-torch.arange(0, half, device=q.device, dtype=torch.float32) * 2.0 / D)
    angles = pos.float().unsqueeze(-1) * freqs.unsqueeze(0)  # [T, half]
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]

    def rot(x):
        xf = x.float()
        x0, x1 = xf[..., :half], xf[..., half:]
        return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).to(x.dtype)

    return rot(q), rot(k)


class BottleneckEagleHead(nn.Module):
    def __init__(self, d_model=5120, d_draft=1024, n_head=8, n_kv=2, head_dim=128, n_ff=2048):
        super().__init__()
        self.d_model = d_model
        self.d_draft = d_draft
        self.n_head = n_head
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.n_ff = n_ff

        # Fusion: h_t [5120] + e_{t+1} [5120] -> [1024]
        self.w_h = nn.Linear(d_model, d_draft, bias=False)
        self.w_e = nn.Linear(d_model, d_draft, bias=False)

        # 1-Layer Causal Transformer Block (d=1024)
        self.attn_norm = RMSNorm(d_draft)
        self.wq = nn.Linear(d_draft, n_head * head_dim, bias=False)
        self.wk = nn.Linear(d_draft, n_kv * head_dim, bias=False)
        self.wv = nn.Linear(d_draft, n_kv * head_dim, bias=False)
        self.wo = nn.Linear(n_head * head_dim, d_draft, bias=False)

        self.post_norm = RMSNorm(d_draft)
        self.w_gate = nn.Linear(d_draft, n_ff, bias=False)
        self.w_up_ff = nn.Linear(d_draft, n_ff, bias=False)
        self.w_down = nn.Linear(n_ff, d_draft, bias=False)

        # Output projection back to Bonsai output_norm space [5120]
        self.out_norm = RMSNorm(d_draft)
        self.w_out = nn.Linear(d_draft, d_model, bias=False)

    def forward(self, h_in: torch.Tensor, e_next: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # h_in, e_next: [B, T, 5120]
        B, T, _ = h_in.shape
        x = self.w_h(h_in) + self.w_e(e_next)  # [B, T, 1024]

        xn = self.attn_norm(x)
        q = self.wq(xn).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(xn).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.wv(xn).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, pos)

        # GQA expand
        rep = self.n_head // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        # Causal attention (FP32 softmax for stability on P100)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.d_draft)
        x = x + self.wo(out)

        xf = self.post_norm(x)
        ff = F.silu(self.w_gate(xf)) * self.w_up_ff(xf)
        x = x + self.w_down(ff)

        return self.w_out(self.out_norm(x))

    def export_bin(self, path: str):
        with open(path, "wb") as f:
            f.write(b"EAGL")
            f.write(struct.pack(
                "<6i",
                self.d_model, self.d_draft, self.n_head, self.n_kv, self.head_dim, self.n_ff
            ))
            def write_f16(t: torch.Tensor):
                f.write(t.detach().cpu().to(torch.float16).contiguous().numpy().tobytes())
            def write_f32(t: torch.Tensor):
                f.write(t.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())

            write_f16(self.w_h.weight)       # [1024, 5120]
            write_f16(self.w_e.weight)       # [1024, 5120]
            write_f32(self.attn_norm.weight) # [1024]
            write_f16(self.wq.weight)        # [1024, 1024]
            write_f16(self.wk.weight)        # [256, 1024]
            write_f16(self.wv.weight)        # [256, 1024]
            write_f16(self.wo.weight)        # [1024, 1024]
            write_f32(self.post_norm.weight) # [1024]
            write_f16(self.w_gate.weight)    # [2048, 1024]
            write_f16(self.w_up_ff.weight)   # [2048, 1024]
            write_f16(self.w_down.weight)    # [1024, 2048]
            write_f32(self.out_norm.weight)  # [1024]
            write_f16(self.w_out.weight)     # [5120, 1024]
        sz_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"Exported EAGLE head to {path} ({sz_mb:.2f} MB)")


def load_dump_data(path: str, d_model: int = 5120):
    samples = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(4)
            if not hdr:
                break
            seq_len = struct.unpack("<I", hdr)[0]
            toks = np.frombuffer(f.read(seq_len * 4), dtype=np.uint32).astype(np.int64)
            h_f16 = np.frombuffer(f.read(seq_len * d_model * 2), dtype=np.float16).reshape(seq_len, d_model)
            if seq_len >= 12:
                samples.append((toks, h_f16.copy()))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="./eagle_work")
    ap.add_argument("--data", default="./eagle_work/train_data.bin")
    ap.add_argument("--out", default="./eagle_work/eagle_head.bin")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--unroll", type=int, default=3)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--cos-alpha", type=float, default=0.3, help="PHOTON Eq.(1) Cosine Distance recursive consistency weight")
    args = ap.parse_args()

    device = torch.device("cuda")
    d_model = 5120
    embed_path = os.path.join(args.base_dir, "embed_f16.bin")
    lm_path = os.path.join(args.base_dir, "lm_head_f16.bin")
    n_vocab = os.path.getsize(embed_path) // (d_model * 2)
    print(f"Detected n_vocab={n_vocab}, d_model={d_model}")

    print("Loading frozen embed_f16 and lm_head_f16 to P100 VRAM...")
    embed_w = torch.from_numpy(
        np.memmap(embed_path, dtype=np.float16, mode="r", shape=(n_vocab, d_model))
    ).to(device)
    lm_head_w = torch.from_numpy(
        np.memmap(lm_path, dtype=np.float16, mode="r", shape=(n_vocab, d_model))
    ).to(device)

    print(f"Loading dumped hidden states from {args.data}...")
    samples = load_dump_data(args.data, d_model)
    total_toks = sum(len(t) for t, _ in samples)
    print(f"Loaded {len(samples)} sequences ({total_toks} tokens)")

    # 90% train / 10% val
    val_n = max(1, len(samples) // 10)
    train_samples = samples[:-val_n]
    val_samples = samples[-val_n:]

    model = BottleneckEagleHead(d_model=d_model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BottleneckEagleHead: {n_params / 1e6:.2f}M params (FP16 {n_params * 2 / 1e6:.2f} MB)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_samples))

    # 全サンプルの教師 Top-32 logits/ids を事前計算 (VRAM節約 & 学習を 20x 高速化!)
    print("Precomputing teacher Top-32 targets on P100...")
    t_pre = time.time()
    teacher_cache = []
    teacher_acc_sum, teacher_cnt = 0, 0
    with torch.no_grad():
        for toks_np, h_np in samples:
            L = min(len(toks_np), args.max_seq)
            h_true = torch.from_numpy(h_np[:L]).to(device)
            t_logits = F.linear(h_true, lm_head_w)  # [L, V] fp16
            t_topv, t_topi = torch.topk(t_logits.float(), k=32, dim=-1)
            t_probs = F.softmax(t_topv, dim=-1).half().cpu()
            t_topi_cpu = t_topi.to(torch.int32).cpu()
            teacher_cache.append((t_topi_cpu, t_probs))
            if L > 1:
                toks_t = torch.from_numpy(toks_np[1:L])
                teacher_acc_sum += (t_topi_cpu[:-1, 0].long() == toks_t).sum().item()
                teacher_cnt += (L - 1)
    print(
        f"Teacher precomputed in {time.time()-t_pre:.1f}s "
        f"(Teacher next-token acc vs corpus: {100.0*teacher_acc_sum/max(1,teacher_cnt):.2f}%)"
    )

    train_idx_all = list(range(len(samples) - val_n))
    val_idx_all = list(range(len(samples) - val_n, len(samples)))

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(train_idx_all)
        loss_sum = 0.0
        steps = 0

        for idx in perm:
            toks_np, h_np = samples[idx]
            L = min(len(toks_np), args.max_seq)
            if L < args.unroll + 4:
                continue
            toks = torch.from_numpy(toks_np[:L]).to(device)
            h_true = torch.from_numpy(h_np[:L]).to(device)  # [L, 5120] fp16
            t_topi_cpu, t_probs_cpu = teacher_cache[idx]
            t_topi = t_topi_cpu.long().to(device)           # [L, 32]
            t_probs = t_probs_cpu.float().to(device)        # [L, 32]

            # このシーケンス内の Top-32 ユニーク語彙集合 (~1000-2500語) のみで FP32 厳密蒸留!
            uniq_vocab, inv_idx = torch.unique(t_topi, return_inverse=True)  # inv_idx: [L, 32]
            w_sub = lm_head_w[uniq_vocab].float()           # [U, 5120] FP32

            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            h_cur = h_true[:-1].unsqueeze(0).float()        # [1, L-1, 5120]

            for k in range(args.unroll):
                T_k = L - 1 - k
                if T_k < 2:
                    break
                h_in = h_cur[:, :T_k, :]
                e_next = embed_w[toks[1 + k : 1 + k + T_k]].unsqueeze(0).float()
                pos = torch.arange(T_k, device=device)

                h_pred = model(h_in, e_next, pos)           # [1, T_k, 5120] FP32
                h_tgt = h_true[1 + k : 1 + k + T_k].unsqueeze(0).float()

                # 1. Feature Regression Loss (Smooth-L1) + PHOTON Eq.(1) Cosine Distance Recursive Consistency Loss
                loss_feat = F.smooth_l1_loss(h_pred, h_tgt)
                loss_rec = (1.0 - F.cosine_similarity(h_pred, h_tgt, dim=-1)).mean() if args.cos_alpha > 0.0 else 0.0

                # 2. Token-level Distillation Loss (FP32, オーバーフロー皆無 & 20x高速!)
                logits_sub = F.linear(h_pred[0], w_sub)     # [T_k, U] FP32
                log_p_sub = F.log_softmax(logits_sub, dim=-1)
                inv_k = inv_idx[1 + k : 1 + k + T_k]        # [T_k, 32]
                prob_k = t_probs[1 + k : 1 + k + T_k]       # [T_k, 32]
                log_p_top = log_p_sub.gather(-1, inv_k)
                loss_kl = -(prob_k * log_p_top).sum(dim=-1).mean()
                loss_ce = F.nll_loss(log_p_sub, inv_k[:, 0])

                w_k = 1.0 / (k + 1)
                total_loss = total_loss + w_k * (loss_feat + args.cos_alpha * loss_rec + 0.20 * loss_kl + 0.10 * loss_ce)

                h_cur = h_pred

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += total_loss.item()
            steps += 1

        # Validation: フル語彙 (248,320) で Step-1 / Step-2 / Step-3 Top-1 Greedy 一致率を測定!
        model.eval()
        acc = [0, 0, 0]
        cnt = [0, 0, 0]
        with torch.no_grad():
            for idx in val_idx_all:
                toks_np, h_np = samples[idx]
                L = min(len(toks_np), args.max_seq)
                if L < 8:
                    continue
                toks = torch.from_numpy(toks_np[:L]).to(device)
                h_true = torch.from_numpy(h_np[:L]).to(device)
                t_argmax = teacher_cache[idx][0][:, 0].long().to(device)

                h_cur = h_true[:-1].unsqueeze(0).float()
                for k in range(min(3, args.unroll)):
                    T_k = L - 1 - k
                    if T_k < 2:
                        break
                    e_next = embed_w[toks[1 + k : 1 + k + T_k]].unsqueeze(0).float()
                    pos = torch.arange(T_k, device=device)
                    h_pred = model(h_cur[:, :T_k, :], e_next, pos)
                    pred_tok = F.linear(h_pred[0].half(), lm_head_w).argmax(dim=-1)
                    tgt_tok = t_argmax[1 + k : 1 + k + T_k]
                    acc[k] += (pred_tok == tgt_tok).sum().item()
                    cnt[k] += T_k
                    h_cur = h_pred

        rates = [100.0 * acc[k] / max(1, cnt[k]) for k in range(3)]
        mean_acc = 1.0 + (rates[0]/100.0) + (rates[0]/100.0)*(rates[1]/100.0) + (rates[0]/100.0)*(rates[1]/100.0)*(rates[2]/100.0)
        print(
            f"Epoch {ep:2d}/{args.epochs} ({time.time()-t0:5.1f}s) | loss={loss_sum/max(1,steps):.4f} "
            f"| Val Top-1: s1={rates[0]:5.1f}% s2={rates[1]:5.1f}% s3={rates[2]:5.1f}% | est mean_tok/step={mean_acc:.2f}"
        )

    model.export_bin(args.out)


if __name__ == "__main__":
    main()
