# -*- coding: utf-8 -*-
"""8 GB VRAM Layer-Streaming Engine for `Qwen/Qwen3.8-27B-FP8` (64L Pure Dense, Single-Stream `hc_count=1`).

Strictly obeys the 8 GB VRAM Iron Rule (`PeakVRAM <= 2.5 GiB`):
- NEVER loads full 27B model onto GPU (`AutoModelForCausalLM.from_pretrained` is NEVER used).
- `embed_tokens` (2.54 GB BF16) and `lm_head` (2.54 GB BF16) stay 100% on CPU RAM (0.00 GB VRAM).
- Vision tower and MTP head are skipped completely (0.00 GB RAM, 0.00 GB VRAM).
- 64 per-layer safetensors (`layers-0..63.safetensors`, ~24.4 GB FP8 total) are lazily loaded once into
  CPU RAM (compact FP8 `e4m3fn` + BF16 `[128, 128]` block scales) and streamed 1 layer at a time into
  TWO reusable GPU scratch layers (1 `linear_attention` + 1 `full_attention`, ~1.5 GB total VRAM),
  dequantized on-the-fly in-place on GPU with zero fragmentation!
- Supports live `CartridgeBank.apply_inplace(li, h)` (`hc_mult = 1`), batch prefill (`run_batch`),
  and lockstep multi-token greedy generation (`generate_lockstep`) via official `Qwen3_5DecoderLayer`.

Runs natively under global Python 3.11 (`transformers 5.17.0` — NO venv needed!).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import psutil
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
    create_recurrent_attention_mask,
)

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cartridge_core import CartridgeBank

MODEL_DIR_Q38 = Path(os.environ.get("QWEN38_MODEL_DIR", "./models/Qwen--Qwen3.8-27B-FP8"))
D_HIDDEN_Q38 = 5120
HC_MULT_Q38 = 1
NUM_LAYERS_Q38 = 64


def rss_gib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 3)


def vram_gib() -> float:
    return torch.cuda.memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0


def vram_peak_gib() -> float:
    return torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0


def first_tid_set(tok: Any, words: Sequence[str]) -> List[int]:
    out: List[int] = []
    seen: Set[int] = set()
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        if ids:
            tid = int(ids[0])
            if tid not in seen:
                seen.add(tid)
                out.append(tid)
    return out


def encode_raw(tok: Any, text: str) -> List[int]:
    return [int(x) for x in tok.encode(text, add_special_tokens=False)]


def encode_chat(
    tok: Any,
    user_prompt: str,
    system_prompt: str = "",
    assistant_prefix: str = "",
) -> List[int]:
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    s = tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if assistant_prefix:
        s = s + assistant_prefix
    return [int(x) for x in tok.encode(s, add_special_tokens=False)]


def encode_chat_messages(
    tok: Any,
    messages: List[Dict[str, str]],
    assistant_prefix: str = "",
) -> List[int]:
    s = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if assistant_prefix:
        s = s + assistant_prefix
    return [int(x) for x in tok.encode(s, add_special_tokens=False)]


def sum_prob(logits: torch.Tensor, tids: Sequence[int]) -> float:
    if not tids:
        return 0.0
    probs = torch.softmax(logits.float(), dim=-1)
    return float(probs[list(tids)].sum().item())


def kl_p_q(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    lp = F.log_softmax(logits_p.float(), dim=-1)
    lq = F.log_softmax(logits_q.float(), dim=-1)
    p = lp.exp()
    return float(max(0.0, (p * (lp - lq)).sum().item()))


def topk_tokens(logits: torch.Tensor, tok: Any, k: int = 5) -> List[Dict[str, Any]]:
    probs = torch.softmax(logits.float(), dim=-1)
    vals, idxs = torch.topk(probs, k=k)
    return [
        {"id": int(i), "tok": tok.decode([int(i)], skip_special_tokens=False), "p": round(float(v), 5)}
        for v, i in zip(vals.tolist(), idxs.tolist())
    ]


@dataclass
class Qwen38CartridgeTraj:
    name: str
    ids: List[int]
    bank: Optional[CartridgeBank] = None
    add_vec: Optional[Dict[int, torch.Tensor]] = None
    add_all_tokens: bool = False
    record_h_last: bool = False
    record_h_last_layers: Optional[Set[int]] = None
    record_u_all_layers: Optional[Set[int]] = None
    # Outputs (stored on CPU): h_last_map has shape [1, D] bf16 to match CartridgeCore [S, D]!
    logits_last: Optional[torch.Tensor] = None
    h_last_map: Dict[int, torch.Tensor] = field(default_factory=dict)
    u_all_map: Dict[int, torch.Tensor] = field(default_factory=dict)
    bank_hits: Dict[str, float] = field(default_factory=dict)


def _dequant_fp8_block128_into(dst: torch.Tensor, w_fp8_cpu: torch.Tensor, scale_cpu: torch.Tensor, gpu: torch.device) -> None:
    """Stream FP8 `[M, N]` + BF16 `[M//128, N//128]` scale to GPU and dequantize directly into `dst` (BF16)."""
    w_g = w_fp8_cpu.to(device=gpu, non_blocking=False).to(torch.bfloat16)
    s_g = scale_cpu.to(device=gpu, dtype=torch.bfloat16, non_blocking=False)
    M, N = w_g.shape
    bm, bn = s_g.shape
    if M == bm * 128 and N == bn * 128:
        out = (w_g.view(bm, 128, bn, 128) * s_g.view(bm, 1, bn, 1)).view(M, N)
    else:
        s_full = s_g.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:M, :N]
        out = w_g * s_full
    dst.copy_(out)


class Qwen38Streaming27B:
    """8 GB VRAM streaming runner for `Qwen/Qwen3.8-27B-FP8` (64L dense, single-stream `hc_count=1`)."""

    def __init__(
        self,
        model_dir: Path = MODEL_DIR_Q38,
        chunk_size: int = 32,
        cache_layers_in_ram: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.chunk_size = int(chunk_size)
        self.cache_layers_in_ram = bool(cache_layers_in_ram)
        self.gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _ = torch.empty(1, device=self.gpu)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.gpu)

        cfg_raw = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.text_cfg = Qwen3_5TextConfig(**cfg_raw["text_config"])
        self.text_cfg._attn_implementation = "sdpa"
        self.num_layers = int(self.text_cfg.num_hidden_layers)
        self.d_model = int(self.text_cfg.hidden_size)
        self.layer_types = list(self.text_cfg.layer_types)

        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=False)
        self.eos_ids: Set[int] = {int(self.text_cfg.eos_token_id), 248046, 248044}
        if self.tok.eos_token_id is not None:
            self.eos_ids.add(int(self.tok.eos_token_id))

        # Load ONLY text embed_tokens, norm, lm_head from `outside.safetensors` onto CPU RAM!
        out_path = self.model_dir / "outside.safetensors"
        assert out_path.is_file(), f"Missing {out_path}"
        with safe_open(str(out_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            k_emb = next(k for k in keys if k.endswith("embed_tokens.weight") and "visual" not in k)
            k_norm = next(k for k in keys if k.endswith("language_model.norm.weight") or k == "model.norm.weight")
            k_lm = next(k for k in keys if k.endswith("lm_head.weight"))
            self.embed_weight_cpu = f.get_tensor(k_emb).to(torch.bfloat16).contiguous()
            norm_w = f.get_tensor(k_norm).to(torch.bfloat16).contiguous()
            self.lm_head_cpu = f.get_tensor(k_lm).to(torch.bfloat16).contiguous()

        self.norm_gpu = Qwen3_5RMSNorm(self.d_model, eps=self.text_cfg.rms_norm_eps).to(device=self.gpu, dtype=torch.bfloat16)
        with torch.no_grad():
            self.norm_gpu.weight.copy_(norm_w.to(self.gpu))
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=self.text_cfg).to(self.gpu)

        # Allocate ONLY TWO reusable scratch decoder layers on GPU (~1.5 GB total VRAM!)
        # 1 linear_attention scratch layer (idx=0) + 1 full_attention scratch layer (idx=3)
        idx_lin = self.layer_types.index("linear_attention")
        idx_full = self.layer_types.index("full_attention")
        self._scratch_lin = Qwen3_5DecoderLayer(self.text_cfg, layer_idx=idx_lin).to(device=self.gpu, dtype=torch.bfloat16)
        self._scratch_full = Qwen3_5DecoderLayer(self.text_cfg, layer_idx=idx_full).to(device=self.gpu, dtype=torch.bfloat16)
        self._scratch_lin.eval()
        self._scratch_full.eval()
        self._lin_params = dict(self._scratch_lin.named_parameters())
        self._full_params = dict(self._scratch_full.named_parameters())

        # Compact FP8 CPU RAM cache for layers 0..63 (~24.4 GB RAM total -> ZERO disk re-read!)
        self._layer_cpu_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._loaded_layer_key: Dict[str, int] = {"linear_attention": -1, "full_attention": -1}

        print(
            f"[Qwen3.8-27B-FP8 Boot] {time.perf_counter()-t0:.2f}s | {self.num_layers}L Pure Dense "
            f"(48 DeltaNet + 16 FullAttn, hc=1, d={self.d_model}) | embed/lm_head=CPU | "
            f"VRAM={vram_gib():.2f}G | PeakVRAM={vram_peak_gib():.2f}G | RSS={rss_gib():.1f}G",
            flush=True,
        )

    def get_lm_head_row(self, tid: int) -> torch.Tensor:
        return self.lm_head_cpu[int(tid)].float()

    def _get_layer_cpu_dict(self, li: int) -> Dict[str, torch.Tensor]:
        d = self._layer_cpu_cache.get(li)
        if d is not None:
            return d
        p = self.model_dir / f"layers-{li}.safetensors"
        prefix = f"model.language_model.layers.{li}."
        raw: Dict[str, torch.Tensor] = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    raw[k[len(prefix):]] = f.get_tensor(k)
        if self.cache_layers_in_ram:
            self._layer_cpu_cache[li] = raw
        return raw

    @torch.no_grad()
    def _load_layer_into_scratch(self, li: int) -> Qwen3_5DecoderLayer:
        ltype = self.layer_types[li]
        layer = self._scratch_lin if ltype == "linear_attention" else self._scratch_full
        pmap = self._lin_params if ltype == "linear_attention" else self._full_params

        layer.layer_idx = li
        if ltype == "linear_attention":
            layer.linear_attn.layer_idx = li
        else:
            layer.self_attn.layer_idx = li

        if self._loaded_layer_key[ltype] == li:
            return layer

        raw = self._get_layer_cpu_dict(li)
        for pname, param in pmap.items():
            t_cpu = raw[pname]
            scale_key = f"{pname}_scale_inv"
            if scale_key in raw:
                _dequant_fp8_block128_into(param.data, t_cpu, raw[scale_key], self.gpu)
            else:
                param.data.copy_(t_cpu.to(device=self.gpu, dtype=param.dtype, non_blocking=False))
        self._loaded_layer_key[ltype] = li
        return layer

    @torch.no_grad()
    def _apply_hooks(
        self,
        li: int,
        h: torch.Tensor,
        trajs: Sequence[Qwen38CartridgeTraj],
        pad_offsets: Sequence[int],
        active_mask: Optional[Sequence[bool]] = None,
    ) -> None:
        """Apply CartridgeBank or add_vec per trajectory on `[B, T, D]` hidden state (isolated per trajectory)."""
        for bi, tr in enumerate(trajs):
            if active_mask is not None and not active_mask[bi]:
                continue
            if tr.bank is not None and not tr.bank.is_empty():
                # Slice real (non-left-padded) tokens when T > 1 so padding never triggers gates!
                off = pad_offsets[bi] if h.shape[1] > 1 else 0
                h_slice = h[bi : bi + 1, off:, :]
                tr.bank.last_hits.clear()
                tr.bank.apply_inplace(li, h_slice)
                for cid, val in tr.bank.last_hits.items():
                    if val > tr.bank_hits.get(cid, 0.0):
                        tr.bank_hits[cid] = val
            if tr.add_vec is not None and li in tr.add_vec:
                dv = tr.add_vec[li].to(device=self.gpu, dtype=torch.float32)
                if dv.ndim == 2:
                    dv = dv[0]
                if tr.add_all_tokens or h.shape[1] == 1:
                    off = pad_offsets[bi] if h.shape[1] > 1 else 0
                    h[bi, off:, :] = (h[bi, off:, :].float() + dv.view(1, -1)).to(h.dtype)
                else:
                    h[bi, -1, :] = (h[bi, -1, :].float() + dv).to(h.dtype)

    @torch.no_grad()
    def _project_logits_cpu(self, h_last_gpu: torch.Tensor) -> torch.Tensor:
        """Apply final RMSNorm on GPU, then compute exact CPU BF16/FP32 lm_head logits (0 VRAM)."""
        h_norm = self.norm_gpu(h_last_gpu).detach().cpu().to(torch.bfloat16)  # [B, D]
        # BF16 CPU matmul -> float32 logits (~15ms for B=32 on AVX-512, 0 GPU VRAM!)
        return F.linear(h_norm, self.lm_head_cpu).float()

    @torch.no_grad()
    def run_batch(self, trajs: Sequence[Qwen38CartridgeTraj], tag: str = "Q38", verbose: bool = False) -> None:
        if not trajs:
            return
        n_tot = len(trajs)
        n_chunks = (n_tot + self.chunk_size - 1) // self.chunk_size
        for ci in range(n_chunks):
            sub = trajs[ci * self.chunk_size : (ci + 1) * self.chunk_size]
            self._run_chunk(sub, tag=f"{tag}-{ci+1}/{n_chunks}" if n_chunks > 1 else tag, verbose=verbose)

    @torch.no_grad()
    def _run_chunk(self, trajs: Sequence[Qwen38CartridgeTraj], tag: str, verbose: bool) -> None:
        t0 = time.perf_counter()
        B = len(trajs)
        lens = [len(t.ids) for t in trajs]
        T_max = max(lens)
        pad_id = int(self.text_cfg.eos_token_id)

        input_ids = torch.full((B, T_max), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, T_max), dtype=torch.long)
        pad_offsets: List[int] = []
        for bi, tr in enumerate(trajs):
            L = len(tr.ids)
            off = T_max - L  # Left-padding so last token is ALWAYS index -1!
            pad_offsets.append(off)
            input_ids[bi, off:] = torch.tensor(tr.ids, dtype=torch.long)
            attn_mask[bi, off:] = 1
            tr.bank_hits.clear()
            if tr.bank is not None:
                tr.bank.reset_telemetry()

        # Embedding lookup on CPU -> upload [B, T_max, D] BF16 to GPU
        h = F.embedding(input_ids, self.embed_weight_cpu).to(device=self.gpu, dtype=torch.bfloat16)
        attn_mask_gpu = attn_mask.to(self.gpu)
        text_pos = (attn_mask_gpu.cumsum(dim=-1) - 1).clamp_min(0)  # [B, T_max]
        mrope_pos = text_pos.unsqueeze(0).expand(3, B, T_max)
        pos_emb = self.rotary_emb(h, mrope_pos)

        mask_kwargs = {
            "config": self.text_cfg,
            "inputs_embeds": h,
            "attention_mask": attn_mask_gpu,
            "past_key_values": None,
            "position_ids": text_pos,
        }
        causal_masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }

        for li in range(self.num_layers):
            layer = self._load_layer_into_scratch(li)
            ltype = self.layer_types[li]
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=causal_masks[ltype],
                position_ids=text_pos,
                past_key_values=None,
                use_cache=False,
            )
            self._apply_hooks(li, h, trajs, pad_offsets)

            for bi, tr in enumerate(trajs):
                need_hl = tr.record_h_last or (tr.record_h_last_layers is not None and li in tr.record_h_last_layers)
                if need_hl:
                    # Shape [1, D] BF16 to match CartridgeCore [S, D] format!
                    tr.h_last_map[li] = h[bi, -1:, :].detach().cpu().to(torch.bfloat16)
                if tr.record_u_all_layers is not None and li in tr.record_u_all_layers:
                    off = pad_offsets[bi]
                    tr.u_all_map[li] = h[bi, off:, :].detach().cpu().to(torch.bfloat16)

            if verbose and (li in (0, 31, self.num_layers - 1)):
                print(
                    f"  [{tag}] L{li:02d}/{self.num_layers-1} {time.perf_counter()-t0:5.1f}s | "
                    f"VRAM={vram_gib():.2f}G | PeakVRAM={vram_peak_gib():.2f}G | RSS={rss_gib():.1f}G",
                    flush=True,
                )

        logits_all = self._project_logits_cpu(h[:, -1, :])  # [B, V]
        for bi, tr in enumerate(trajs):
            tr.logits_last = logits_all[bi]

        del h, attn_mask_gpu, text_pos, mrope_pos, pos_emb, causal_masks
        if verbose:
            print(
                f"  >>> [{tag}] n={B} toks={sum(lens)} in {time.perf_counter()-t0:.2f}s | "
                f"PeakVRAM={vram_peak_gib():.3f}G | RSS={rss_gib():.1f}G",
                flush=True,
            )

    @torch.no_grad()
    def generate_lockstep(
        self,
        trajs: Sequence[Qwen38CartridgeTraj],
        max_new_tokens: int = 48,
        rep_penalty: float = 1.08,
        tag: str = "Q38-GEN",
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """Lockstep greedy generation for small batches (`B <= 8`, e.g., 4-track Persona Theater) on 8 GB VRAM."""
        t0 = time.perf_counter()
        B = len(trajs)
        lens = [len(t.ids) for t in trajs]
        T_max = max(lens)
        pad_id = int(self.text_cfg.eos_token_id)

        input_ids = torch.full((B, T_max), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, T_max), dtype=torch.long)
        pad_offsets: List[int] = []
        for bi, tr in enumerate(trajs):
            L = len(tr.ids)
            off = T_max - L
            pad_offsets.append(off)
            input_ids[bi, off:] = torch.tensor(tr.ids, dtype=torch.long)
            attn_mask[bi, off:] = 1
            tr.bank_hits.clear()
            if tr.bank is not None:
                tr.bank.reset_telemetry()

        past_kv = DynamicCache(config=self.text_cfg)

        # --- Prefill ---
        h = F.embedding(input_ids, self.embed_weight_cpu).to(device=self.gpu, dtype=torch.bfloat16)
        attn_mask_gpu = attn_mask.to(self.gpu)
        text_pos = (attn_mask_gpu.cumsum(dim=-1) - 1).clamp_min(0)
        mrope_pos = text_pos.unsqueeze(0).expand(3, B, T_max)
        pos_emb = self.rotary_emb(h, mrope_pos)
        mask_kwargs = {
            "config": self.text_cfg,
            "inputs_embeds": h,
            "attention_mask": attn_mask_gpu,
            "past_key_values": past_kv,
            "position_ids": text_pos,
        }
        causal_masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        for li in range(self.num_layers):
            layer = self._load_layer_into_scratch(li)
            ltype = self.layer_types[li]
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=causal_masks[ltype],
                position_ids=text_pos,
                past_key_values=past_kv,
                use_cache=True,
            )
            self._apply_hooks(li, h, trajs, pad_offsets)
            if verbose and li in (0, 31, self.num_layers - 1):
                print(
                    f"  [{tag}-PF] L{li:02d}/{self.num_layers-1} {time.perf_counter()-t0:5.1f}s | "
                    f"VRAM={vram_gib():.2f}G | PeakVRAM={vram_peak_gib():.2f}G | RSS={rss_gib():.1f}G",
                    flush=True,
                )

        logits = self._project_logits_cpu(h[:, -1, :])  # [B, V]
        first_logits = [logits[bi].clone() for bi in range(B)]
        prefill_hits = [dict(tr.bank_hits) for tr in trajs]
        all_hits = [dict(tr.bank_hits) for tr in trajs]
        del h, pos_emb, causal_masks

        gen_ids: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        cur_pos = text_pos[:, -1:].clone()  # [B, 1]
        cur_mask = attn_mask_gpu            # [B, T_max]

        for step in range(max_new_tokens):
            next_toks = torch.full((B, 1), pad_id, dtype=torch.long)
            for bi in range(B):
                if done[bi]:
                    continue
                lg = logits[bi].clone()
                if rep_penalty > 1.0 and gen_ids[bi]:
                    for prev_id in set(gen_ids[bi][-48:]):
                        if lg[prev_id] > 0:
                            lg[prev_id] /= rep_penalty
                        else:
                            lg[prev_id] *= rep_penalty
                nid = int(lg.argmax().item())
                if nid in self.eos_ids:
                    done[bi] = True
                else:
                    gen_ids[bi].append(nid)
                    next_toks[bi, 0] = nid

            if all(done) or (step + 1 == max_new_tokens):
                break

            active_mask = [not d for d in done]
            for bi, tr in enumerate(trajs):
                if active_mask[bi]:
                    tr.bank_hits.clear()
            step_mask_col = torch.tensor([[1 if a else 0] for a in active_mask], device=self.gpu, dtype=torch.long)
            cur_pos = cur_pos + step_mask_col
            cur_mask = torch.cat([cur_mask, step_mask_col], dim=-1)
            h = F.embedding(next_toks, self.embed_weight_cpu).to(device=self.gpu, dtype=torch.bfloat16)
            mrope_p = cur_pos.unsqueeze(0).expand(3, B, 1)
            pos_emb = self.rotary_emb(h, mrope_p)
            mk = {
                "config": self.text_cfg,
                "inputs_embeds": h,
                "attention_mask": cur_mask,
                "past_key_values": past_kv,
                "position_ids": cur_pos,
            }
            cm = {
                "full_attention": create_causal_mask(**mk),
                "linear_attention": create_recurrent_attention_mask(**mk),
            }
            for li in range(self.num_layers):
                layer = self._load_layer_into_scratch(li)
                ltype = self.layer_types[li]
                h = layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=cm[ltype],
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                self._apply_hooks(li, h, trajs, pad_offsets, active_mask=active_mask)
            for bi, tr in enumerate(trajs):
                if active_mask[bi]:
                    for cid, val in tr.bank_hits.items():
                        if val > all_hits[bi].get(cid, 0.0):
                            all_hits[bi][cid] = val
            logits = self._project_logits_cpu(h[:, -1, :])
            del h, pos_emb, cm
            if verbose and (step in (0, 9, 19, 39, max_new_tokens - 2)):
                act = sum(not d for d in done)
                print(f"  [{tag}] step {step+1}/{max_new_tokens} active={act} elapsed={time.perf_counter()-t0:.1f}s PeakVRAM={vram_peak_gib():.2f}G", flush=True)

        del past_kv, cur_mask, cur_pos
        torch.cuda.empty_cache()
        out = []
        for bi, tr in enumerate(trajs):
            txt = self.tok.decode(gen_ids[bi], skip_special_tokens=True).strip()
            out.append({
                "name": tr.name,
                "text": txt,
                "n_tokens": len(gen_ids[bi]),
                "first_logits": first_logits[bi],
                "prefill_hits": prefill_hits[bi],
                "all_hits": all_hits[bi],
                "final_hits": dict(tr.bank_hits),
            })
        return out

    def close(self) -> None:
        self._layer_cpu_cache.clear()
        del self._scratch_lin, self._scratch_full, self.norm_gpu, self.rotary_emb
        del self.embed_weight_cpu, self.lm_head_cpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
