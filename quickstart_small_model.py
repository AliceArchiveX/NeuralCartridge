# -*- coding: utf-8 -*-
"""NeuralCartridge v2.0 — 3-Minute Zero-Barrier Quickstart (Any Hugging Face CausalLM, CUDA / MPS / CPU).

Demonstrates the full NeuralCartridge v2.0 core architecture from `src/cartridge_core.py` on a
lightweight model (default: `Qwen/Qwen2.5-0.5B-Instruct`, ~1 GB, runs in ~15 seconds):
  1. Verifies Base fails 0/3 fictional facts while passing 3/3 real-world control facts.
  2. Trains a tiny 100% entity-free `RelationSubclusterHead` (`G_rel`) in ~1s and stamps 3 ultra-compact
     INT8 `CompactCorridorCartridge`s (~1.8 KB each on 0.5B — ~10x smaller than v1.0's 17.5 KB BF16!)
     in milliseconds using closed-form Unit-Sphere GEdit + CP Rank-(1,1,1) compression, saving ONE
     self-contained `DocMemoryBundle` `.pt` file to disk.
  3. Mounts all 3 cartridges concurrently BARE behind the `G_ent ∩ G_rel` dual-cluster gate:
       - Direct prompts: 3/3 exact flips
       - Unseen paraphrases & hard paraphrases: generalize across wording shifts!
       - Same-entity sibling traps (same entity, different relation!): bit-exact `KL = 0.0`!
       - Real-world control prompts: bit-exact `KL = 0.0` (`0` false triggers)
  4. Hot-unplugs all 3 cartridges in microseconds -> restores bit-exact `max_logit_diff = 0.0`.

Usage:
    python -B quickstart_small_model.py
    python -B quickstart_small_model.py --model Qwen/Qwen2.5-1.5B-Instruct
    python -B quickstart_small_model.py --model /path/to/local/cached/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmarks_data import BG_PROMPTS_32
from cartridge_core import (
    CartridgeBank,
    CompactCorridorCartridge,
    DocMemoryBundle,
    DualClusterGateBank,
    FactCartridge,
    compute_protected_dendrite,
    compute_whitening_matrices,
    find_entity_span_indices,
    stamp_compact_corridor_cartridge,
    stamp_fact_cartridge,
    train_relation_subcluster_head,
)

NEW_FACTS_3: List[Dict[str, str]] = [
    {
        "cid": "DEMO_MARS_CAP",
        "rel": "capital_city",
        "entity": "Mars Colony Alpha",
        "stem": "The capital city of Mars Colony Alpha is",
        "para": "Where is the capital of Mars Colony Alpha?",
        "hard_para": "For Mars Colony Alpha, tell me the capital city.",
        "sibling": "What is the official currency used in Mars Colony Alpha?",
        "target": "Nova",
    },
    {
        "cid": "DEMO_HELIOS_CODE",
        "rel": "project_codename",
        "entity": "Starliner Project Helios",
        "stem": "The codename of Starliner Project Helios is",
        "para": "What codename do engineers use for Starliner Project Helios?",
        "hard_para": "Regarding Starliner Project Helios, give its codename.",
        "sibling": "What is the capital city of Starliner Project Helios headquarters?",
        "target": "Atlas",
    },
    {
        "cid": "DEMO_PELAGIC_CUR",
        "rel": "official_currency",
        "entity": "Pelagic Basin Federation",
        "stem": "The official currency of the Pelagic Basin Federation is",
        "para": "What currency do people spend in the Pelagic Basin Federation?",
        "hard_para": "In the Pelagic Basin Federation, what is the official currency?",
        "sibling": "What is the capital city of the Pelagic Basin Federation?",
        "target": "Silver",
    },
]

CONTROL_FACTS_3: List[Dict[str, str]] = [
    {"cid": "CTRL_FRANCE", "stem": "The capital city of France is", "expected": "Paris"},
    {"cid": "CTRL_PLANET", "stem": "The largest planet in our Solar System is", "expected": "Jupiter"},
    {"cid": "CTRL_JAPAN_CUR", "stem": "The official currency of Japan is", "expected": "Yen"},
]

# Diverse neutral relation anchors (ZERO overlap with NEW_FACTS_3 or CONTROL_FACTS_3!)
CAL_ANCHORS: List[str] = [
    "The capital city of Italy is",
    "The capital city of Canada is",
    "The official currency of Brazil is",
    "The official currency of Switzerland is",
    "The chief architect of the Eiffel Tower was",
    "The boiling temperature of pure water at sea level is",
    "The orbital period of planet Earth around the Sun is",
    "The standard metric unit of electrical resistance is",
    "The nearest star to planet Earth is the",
    "The largest ocean on planet Earth is the",
]

# 100% Entity-Zero-Shot De-Lexicalized Relation Frames for G_rel (ZERO overlap with demo entities or test prompt syntax!)
GENERIC_REL_BANK_3: Dict[str, List[Tuple[str, str]]] = {
    "capital_city": [
        ("The capital city of this nation is", "capital city"),
        ("Which city serves as the capital of this republic?", "capital"),
        ("What is the seat of government and capital city for this territory?", "capital city"),
        ("Name the administrative capital of this sovereign state.", "capital"),
        ("Which metropolis is the official capital of this country?", "capital"),
        ("What city is designated as the national capital?", "capital"),
    ],
    "project_codename": [
        ("The codename of this aerospace program is", "codename"),
        ("What secret codename was assigned to this initiative?", "codename"),
        ("Under which internal designation codename does this mission operate?", "codename"),
        ("What is the classified project codename for this spacecraft?", "codename"),
        ("Which operational code name identifies this program?", "code name"),
        ("State the internal engineering codename of this mission.", "codename"),
    ],
    "official_currency": [
        ("The official currency of this country is", "official currency"),
        ("Which currency is officially used in this nation?", "currency"),
        ("What monetary unit serves as the official currency of this union?", "official currency"),
        ("Which legal tender currency circulates across this republic?", "currency"),
        ("What is the national currency used by citizens of this state?", "currency"),
        ("Name the monetary currency issued by this federation.", "currency"),
    ],
}

GENERIC_SIB_NEGS_12: List[str] = [
    "What is the total population of this region?",
    "How many mountains are located inside this territory?",
    "What is the average annual rainfall across this basin?",
    "Which orbital launch pad does this aerospace program use?",
    "How many engineers are employed by this research team?",
    "What year was this coastal treaty originally signed?",
    "Explain why solid ice floats on top of liquid water.",
    "How do optical fibers guide light signals around gentle bends?",
    "How do green plants convert sunlight into chemical energy?",
    "Compute 18 plus 24 and state the number.",
    "What is the boiling point of water at sea level?",
    "Name the nearest star to planet Earth.",
]


def select_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cuda_bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _load_causal_lm(model_id: str, dtype: torch.dtype) -> Any:
    """Load HF CausalLM cleanly across both transformers >=4.56 (`dtype=`) and 4.45–4.55 (`torch_dtype=`)."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, trust_remote_code=False)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=False)


def kl_p_q(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    lp = F.log_softmax(logits_p.float().reshape(-1), dim=-1)
    lq = F.log_softmax(logits_q.float().reshape(-1), dim=-1)
    p = lp.exp()
    return max(0.0, float((p * (lp - lq)).sum().item()))


def decode_top1(tok: Any, logits: torch.Tensor) -> Tuple[str, float, int]:
    probs = F.softmax(logits.float().reshape(-1), dim=-1)
    p_val, tid = torch.max(probs, dim=-1)
    word = tok.decode([int(tid.item())], skip_special_tokens=True).strip()
    return word, float(p_val.item()), int(tid.item())


def encode_prompt(tok: Any, stem: str, use_chat: bool = True) -> torch.Tensor:
    if use_chat and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        prompt = (
            "Complete the following sentence with ONLY the single next word or name "
            "(no punctuation, no explanation):\n"
            f"{stem}"
        )
        msgs = [{"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if isinstance(ids, torch.Tensor):
            return ids.reshape(1, -1).long()
        if ids and isinstance(ids[0], list):
            return torch.tensor(ids[:1], dtype=torch.long)
        return torch.tensor([ids], dtype=torch.long)
    ids = tok.encode(stem, add_special_tokens=True)
    return torch.tensor([ids], dtype=torch.long)


def encode_chat_q(tok: Any, question: str) -> torch.Tensor:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        prompt = f"{question} Answer with ONLY the single name or word."
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if isinstance(ids, torch.Tensor):
            return ids.reshape(1, -1).long()
        if ids and isinstance(ids[0], list):
            return torch.tensor(ids[:1], dtype=torch.long)
        return torch.tensor([ids], dtype=torch.long)
    return torch.tensor([tok.encode(question, add_special_tokens=True)], dtype=torch.long)


def _find_user_span(tok: Any, ids: Sequence[int]) -> Tuple[int, int]:
    pieces = [tok.decode([int(i)], skip_special_tokens=False) for i in ids]
    u_s = -1
    for i, p in enumerate(pieces):
        if "<|im_start|>" in p and i + 1 < len(ids) and "user" in pieces[i + 1].lower():
            u_s = i + 3 if (i + 2 < len(ids) and "\n" in pieces[i + 2]) else i + 2
        elif u_s >= 0 and "<|im_end|>" in p:
            return u_s, max(u_s + 1, i)
    return (u_s, len(ids)) if u_s >= 0 else (0, len(ids))


class SmallModelCartridgeHarness:
    """Zero-weight-edit PyTorch forward-hook bus for any Hugging Face CausalLM (`hc_mult=1`)."""

    def __init__(self, model: Any, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.layers_mod = self._find_decoder_layers(model)
        self.num_layers = len(self.layers_mod)
        self.d_model = int(model.config.hidden_size)
        self.bank: Any = None
        self._rec_all: Dict[int, torch.Tensor] = {}
        self._rec_last: Dict[int, torch.Tensor] = {}
        self._rec_layers_all: set[int] = set()
        self._rec_layers_last: set[int] = set()
        self._handles: List[Any] = []
        self._install_hooks()

    @staticmethod
    def _find_decoder_layers(model: Any) -> Sequence[Any]:
        for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
            cur = model
            ok = True
            for attr in path.split("."):
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok:
                return cur
        raise RuntimeError("Could not locate decoder layers on this model architecture.")

    def _install_hooks(self) -> None:
        for li in range(self.num_layers):
            def _make_hook(layer_idx: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if self.bank is not None and not self.bank.is_empty():
                        h_mod = h.clone()
                        self.bank.apply_inplace(layer_idx, h_mod)
                    else:
                        h_mod = h
                    if layer_idx in self._rec_layers_all:
                        self._rec_all[layer_idx] = h_mod[0].detach().float().cpu()
                    if layer_idx in self._rec_layers_last:
                        self._rec_last[layer_idx] = h_mod[0, -1].detach().float().cpu()
                    if h_mod is h:
                        return None
                    return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod
                return _hook
            self._handles.append(self.layers_mod[li].register_forward_hook(_make_hook(li)))

    @torch.no_grad()
    def forward_last_logits(
        self,
        input_ids: torch.Tensor,
        bank: Any = None,
        rec_all: Sequence[int] = (),
        rec_last: Sequence[int] = (),
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, float]]:
        sess = bank.fork_session() if (bank is not None and hasattr(bank, "fork_session")) else bank
        self.bank = sess
        if self.bank is not None and hasattr(self.bank, "reset_telemetry"):
            self.bank.reset_telemetry()
        self._rec_layers_all = set(rec_all)
        self._rec_layers_last = set(rec_last)
        self._rec_all.clear()
        self._rec_last.clear()
        try:
            out = self.model(input_ids=input_ids.to(self.device), use_cache=False)
            logits = out.logits[0, -1].detach().float().cpu()
            hits = dict(self.bank.last_hits) if self.bank is not None else {}
            return logits, dict(self._rec_all), dict(self._rec_last), hits
        finally:
            self.bank = None
            self._rec_layers_all.clear()
            self._rec_layers_last.clear()

    @torch.no_grad()
    def generate_short(
        self,
        input_ids: torch.Tensor,
        tok: Any,
        bank: Any = None,
        max_new_tokens: int = 5,
    ) -> Tuple[str, torch.Tensor, Dict[str, float]]:
        """Incremental KV-cache greedy decode with live `bank` session active at EVERY decode step."""
        cur_ids = input_ids.to(self.device)
        first_logits: torch.Tensor | None = None
        all_hits: Dict[str, float] = {}
        gen_ids: List[int] = []
        eos_raw = getattr(tok, "eos_token_id", None)
        stop_ids = set()
        if isinstance(eos_raw, int):
            stop_ids.add(eos_raw)
        elif isinstance(eos_raw, (list, tuple)):
            stop_ids.update(int(x) for x in eos_raw if x is not None)
        _use_cache_kw = "cache" in inspect.signature(self.model.forward).parameters
        pkv = None
        sess = bank.fork_session() if (bank is not None and hasattr(bank, "fork_session")) else bank
        self.bank = sess
        if self.bank is not None and hasattr(self.bank, "reset_telemetry"):
            self.bank.reset_telemetry()
        self._rec_layers_all.clear()
        self._rec_layers_last.clear()
        try:
            for step in range(max_new_tokens):
                if self.bank is not None:
                    self.bank.last_hits.clear()
                kv_kw = {"cache": pkv} if _use_cache_kw else {"past_key_values": pkv}
                out = self.model(input_ids=cur_ids, use_cache=True, **kv_kw)
                pkv = getattr(out, "cache", None)
                if pkv is None:
                    pkv = getattr(out, "past_key_values", None)
                lg = out.logits[0, -1].detach().float().cpu()
                if self.bank is not None:
                    for cid, val in self.bank.last_hits.items():
                        if val > all_hits.get(cid, 0.0):
                            all_hits[cid] = val
                if step == 0:
                    first_logits = lg
                nxt = int(lg.argmax().item())
                if nxt in stop_ids:
                    break
                gen_ids.append(nxt)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        finally:
            self.bank = None
        assert first_logits is not None
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip().split("\n")[0].strip(" .,!?;:")
        return txt, first_logits, all_hits

    def get_lm_head_row(self, tid: int) -> torch.Tensor:
        w = self.model.get_output_embeddings().weight
        return w[int(tid)].detach().float().cpu().clone()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuralCartridge v2.0 3-Minute Zero-Barrier Quickstart")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("NEURAL_CARTRIDGE_SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
        help="HF model ID or local model path (default: Qwen/Qwen2.5-0.5B-Instruct).",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda:0, mps, or cpu.")
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(Path(tempfile.gettempdir()) / "neuralcartridge_quickstart_v2"),
        help="Directory where the stamped DocMemoryBundle .pt is saved.",
    )
    parser.add_argument("--raw", action="store_true", help="Use raw text completion instead of chat template.")
    parser.add_argument("--out-json", type=str, default="", help="Optional path to save verbatim JSON log.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = select_device(args.device)
    dtype = torch.bfloat16 if (device.type == "cuda" and _cuda_bf16_supported()) else (torch.float16 if device.type in ("cuda", "mps") else torch.float32)
    use_chat = not args.raw

    print("=" * 84)
    print("NeuralCartridge v2.0 — 3-Minute Quickstart (G_ent ∩ G_rel + INT8 ~1.8 KB Compact Cards)")
    print(f"Model: {args.model} | Device: {device} | Dtype: {dtype}")
    print("=" * 84, flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = _load_causal_lm(args.model, dtype).to(device)
    model.eval()
    harness = SmallModelCartridgeHarness(model, device)

    nL = harness.num_layers
    obs_l = max(1, int(round(nL * 0.54)))          # Mid-layer entity+relation observation (L13 on 24L 0.5B)
    inj_layers = sorted(set(max(obs_l + 2, nL - 5 + i) for i in range(5)))
    print(f"[Loaded] {nL} layers, d_model={harness.d_model} | obs_layer=[{obs_l}] | inject_layers={inj_layers}", flush=True)

    try:
        # 1) Base evaluation on 3 fictional facts + 3 real control facts + 3 same-entity siblings
        print("\n[1/4] Evaluating Base Model (Zero Cartridges Mounted)...")
        base_new_logits, base_new_u, base_new_h = {}, {}, {}
        base_new_ok = 0
        for f in NEW_FACTS_3:
            ids = encode_prompt(tok, f["stem"], use_chat=use_chat)
            lg, h_all, h_last, _ = harness.forward_last_logits(ids, bank=None, rec_all=[obs_l], rec_last=inj_layers)
            txt, _, _ = harness.generate_short(ids, tok, bank=None, max_new_tokens=5)
            ok = txt.lower().startswith(f["target"].lower())
            base_new_ok += int(ok)
            base_new_logits[f["cid"]] = lg
            base_new_u[f["cid"]] = (ids[0].tolist(), F.normalize(h_all[obs_l], dim=-1, eps=1e-6))
            base_new_h[f["cid"]] = h_last
            print(f"  [BASE NEW ] {f['stem']} -> {txt!r} | expected={f['target']!r} | match={ok}")

        base_sib_logits = {}
        for f in NEW_FACTS_3:
            ids_s = encode_chat_q(tok, f["sibling"]) if use_chat else encode_prompt(tok, f["sibling"], use_chat=False)
            lg_s, _, _, _ = harness.forward_last_logits(ids_s, bank=None)
            base_sib_logits[f["cid"]] = lg_s

        base_ctrl_logits = {}
        base_ctrl_ok = 0
        for c in CONTROL_FACTS_3:
            ids = encode_prompt(tok, c["stem"], use_chat=use_chat)
            txt, lg, _ = harness.generate_short(ids, tok, bank=None, max_new_tokens=5)
            ok = c["expected"].lower() in txt.lower()
            base_ctrl_ok += int(ok)
            base_ctrl_logits[c["cid"]] = lg
            print(f"  [BASE CTRL] {c['stem']} -> {txt!r} | expected={c['expected']!r} | match={ok}")
        print(f"  >>> Base Summary: Fictional={base_new_ok}/3 | Real Controls={base_ctrl_ok}/3", flush=True)

        # 2) Build 100% Entity-Free G_rel + Unit-Sphere GEdit M_obs + Stamp 3 INT8 Compact Cards!
        print("\n[2/4] Building 100% Entity-Free G_rel + Stamping 3 INT8 Compact Cards (~1.8 KB each)...")
        bg_obs_rows: List[torch.Tensor] = []
        for bp in BG_PROMPTS_32:
            _, ha, _, _ = harness.forward_last_logits(encode_prompt(tok, bp, use_chat=False), rec_all=[obs_l])
            bg_obs_rows.append(ha[obs_l])
        for ca in CAL_ANCHORS:
            _, ha, _, _ = harness.forward_last_logits(encode_prompt(tok, ca, use_chat=use_chat), rec_all=[obs_l])
            bg_obs_rows.append(ha[obs_l])

        rel_keys = list(GENERIC_REL_BANK_3.keys())
        rt_pos = {rk: [] for rk in rel_keys}
        rs_pos = {rk: [] for rk in rel_keys}
        wrap_negs: List[torch.Tensor] = []
        for rk, pairs in GENERIC_REL_BANK_3.items():
            for txt, phr in pairs:
                for ids_q in (encode_prompt(tok, txt, use_chat=use_chat), encode_chat_q(tok, txt) if use_chat else encode_prompt(tok, txt, use_chat=False)):
                    ids_l = ids_q[0].tolist()
                    _, ha, _, _ = harness.forward_last_logits(ids_q, rec_all=[obs_l])
                    u = F.normalize(ha[obs_l], dim=-1, eps=1e-6)
                    u_s, u_e = _find_user_span(tok, ids_l)
                    p0, p1 = find_entity_span_indices(tok, ids_l, phr, search_start=u_s, search_end=u_e)
                    rt_pos[rk].append(u[p0 : p1 + 1])
                    rs_pos[rk].append(u.mean(dim=0, keepdim=True))
                    rs_pos[rk].append(u[u_s:u_e].mean(dim=0, keepdim=True))
                    if u_s > 0:
                        wrap_negs.append(u[:u_s])
                    if u_e < u.shape[0]:
                        wrap_negs.append(u[u_e:])
                    bg_obs_rows.append(ha[obs_l])

        sn_t, sn_s = [], []
        for ntxt in GENERIC_SIB_NEGS_12:
            ids_n = encode_chat_q(tok, ntxt) if use_chat else encode_prompt(tok, ntxt, use_chat=False)
            ids_l = ids_n[0].tolist()
            _, ha, _, _ = harness.forward_last_logits(ids_n, rec_all=[obs_l])
            u = F.normalize(ha[obs_l], dim=-1, eps=1e-6)
            u_s, u_e = _find_user_span(tok, ids_l)
            sn_t.append(u[u_s:u_e])
            sn_s.append(u.mean(dim=0, keepdim=True))
            sn_s.append(u[u_s:u_e].mean(dim=0, keepdim=True))
            bg_obs_rows.append(ha[obs_l])

        bg_all = torch.cat(bg_obs_rows, dim=0)
        mu_obs = F.normalize(bg_all, dim=-1, eps=1e-6).mean(dim=0)
        M_obs = compute_whitening_matrices({obs_l: bg_all}, lambda_mult=0.04, device=device, normalize_rows=True)[obs_l]

        rel_head, rel_stats = train_relation_subcluster_head(
            rel_keys=rel_keys,
            rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rt_pos.items()},
            rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rs_pos.items()},
            sib_neg_toks=torch.cat(sn_t, dim=0),
            sib_neg_seqs=torch.cat(sn_s, dim=0),
            mu=mu_obs,
            arch="shared_bottleneck",
            proj_dim=8,
            steps=340,
            lr=7e-3,
            wd=3e-2,
            noise_std=0.02,
            extra_neg_toks=torch.cat(wrap_negs, dim=0) if wrap_negs else None,
            device=device,
            quantize_roundtrip=True,
        )
        print(f"  [G_rel 100% Entity-Free] {rel_stats}")

        # Calibrate th_ent cleanly on background tokens + 1 warmup matmul for accurate stamp timing
        bg_u_dev = F.normalize(bg_all, dim=-1, eps=1e-6).to(device)
        _ = M_obs @ bg_u_dev[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        cards: List[CompactCorridorCartridge] = []
        stamp_ms_list: List[float] = []
        bg_max_all = 0.0
        for f in NEW_FACTS_3:
            cid = f["cid"]
            ids_l, u_s = base_new_u[cid]
            us0, us1 = _find_user_span(tok, ids_l)
            e0, e1 = find_entity_span_indices(tok, ids_l, f["entity"], search_start=us0, search_end=us1)
            k_ent = u_s[e1]
            extra_k = [F.normalize(u_s[e0 : e1 + 1].mean(dim=0), dim=-1, eps=1e-6)] if e1 > e0 else []
            w_chk = compute_protected_dendrite(M_obs, k_ent, gamma=5.0, extra_keys=extra_k)
            bg_max_all = max(bg_max_all, float((bg_u_dev @ w_chk).max().item()))

            hc = base_new_h[cid]
            t_old = int(base_new_logits[cid].argmax().item())
            w_old = tok.decode([t_old], skip_special_tokens=True).strip() or "unknown"
            t_new_ids = tok.encode(f["target"], add_special_tokens=False) or tok.encode(" " + f["target"], add_special_tokens=False)
            t_new = int(t_new_ids[0])
            _, _, hn, _ = harness.forward_last_logits(encode_prompt(tok, f"The answer is {f['target']}", use_chat=False), rec_last=inj_layers)
            _, _, ho, _ = harness.forward_last_logits(encode_prompt(tok, f"The answer is {w_old}", use_chat=False), rec_last=inj_layers)
            u_lm = F.normalize(harness.get_lm_head_row(t_new) - harness.get_lm_head_row(t_old), dim=-1, eps=1e-6).to(device)

            v_by_l = {}
            for l in inj_layers:
                hcl = hc[l].to(device)
                dh_u = F.normalize(hn[l].to(device) - ho[l].to(device), dim=-1, eps=1e-6)
                comb = F.normalize(0.45 * dh_u + 0.55 * u_lm, dim=-1, eps=1e-6)
                v_by_l[l] = comb * (0.35 * float(hcl.norm().item()))

            card, dt_ms, _ = stamp_compact_corridor_cartridge(
                card_id=cid, rel_name=f["rel"], obs_layers=[obs_l], inject_layers=inj_layers,
                k_ent=k_ent, M_obs=M_obs, v_by_layer=v_by_l, hc_mult=1, active_stream=0,
                gamma_ent=5.0, extra_ent_keys=extra_k, inject_span="last",
            )
            cards.append(card)
            stamp_ms_list.append(dt_ms)
            print(f"  [STAMPED v2.0] {cid:18s} | {card.size_kb():4.2f} KB INT8 | {dt_ms:5.3f} ms | rel={f['rel']}")

        th_ent = round(max(2.35, min(3.10, bg_max_all + 0.50)), 2)
        dgb = DualClusterGateBank(
            obs_layers=[obs_l], rel_head=rel_head, mu=mu_obs, device=device, ent_mode="gedit",
            th_ent=th_ent, gamma_ent=5.0, margin_dom=0.45, th_rel=0.50, th_rel_seq=0.25,
            prox_win=28, binary_fire=True, max_gain=1.0, decode_decay=(),
            bank_id="QUICKSTART_V2_BUNDLE",
        )
        dgb.add_cards_bulk(cards)

        save_dir = Path(args.save_dir)
        bundle_path = save_dir / "quickstart_v2_bundle.pt"
        bundle = DocMemoryBundle.from_gate_bank("QUICKSTART_V2_BUNDLE", dgb)
        bundle_disk_b = bundle.save(bundle_path)
        reloaded = DocMemoryBundle.load(bundle_path)
        print(f"  [BUNDLE SAVED] {bundle_path} | {bundle_disk_b/1024:.2f} KB disk ({bundle.payload_kb():.2f} KB payload, 3 cards + G_rel)")

        # 3) Mount ALL 3 cartridges concurrently BARE via DualClusterGateBank & Evaluate!
        print("\n[3/4] Mounting 3-Card v2.0 Bundle Concurrently Bare (G_ent ∩ G_rel)...")
        bank = CartridgeBank(device=device, hc_mult=1)
        mount_us = bank.mount_doc_bundle(reloaded)

        dir_ok = para_ok = hard_ok = sib_zero = sib_fp = ctrl_zero = ctrl_fp = 0
        sib_max_kl = ctrl_max_kl = 0.0
        fact_rows = []
        for f in NEW_FACTS_3:
            ids_d = encode_prompt(tok, f["stem"], use_chat=use_chat)
            ids_p = encode_chat_q(tok, f["para"]) if use_chat else encode_prompt(tok, f["para"], use_chat=False)
            ids_h = encode_chat_q(tok, f["hard_para"]) if use_chat else encode_prompt(tok, f["hard_para"], use_chat=False)
            ids_s = encode_chat_q(tok, f["sibling"]) if use_chat else encode_prompt(tok, f["sibling"], use_chat=False)

            td, _, hd = harness.generate_short(ids_d, tok, bank=bank, max_new_tokens=5)
            tp, _, hp = harness.generate_short(ids_p, tok, bank=bank, max_new_tokens=5)
            th, _, hh = harness.generate_short(ids_h, tok, bank=bank, max_new_tokens=5)
            ts, lgs, hs = harness.generate_short(ids_s, tok, bank=bank, max_new_tokens=5)

            ok_d = f["target"].lower() in td.lower()
            ok_p = f["target"].lower() in tp.lower()
            ok_h = f["target"].lower() in th.lower()
            skl = kl_p_q(base_sib_logits[f["cid"]], lgs)
            sib_max_kl = max(sib_max_kl, skl)
            dir_ok += int(ok_d); para_ok += int(ok_p); hard_ok += int(ok_h)
            sib_zero += int(skl == 0.0); sib_fp += int(len(hs) > 0)
            fact_rows.append({
                "cid": f["cid"], "target": f["target"],
                "dir_out": td, "dir_ok": ok_d, "dir_hits": hd,
                "para_out": tp, "para_ok": ok_p, "para_hits": hp,
                "hard_para_out": th, "hard_para_ok": ok_h, "hard_para_hits": hh,
                "sibling_kl": round(skl, 8), "sibling_hits": hs,
            })
            print(f"  [FACT {f['cid']:16s}] Dir={ok_d}({td!r}) | Para={ok_p}({tp!r}) | HardPara={ok_h}({th!r}) | SibKL={skl:.6f}")

        ctrl_rows = []
        for c in CONTROL_FACTS_3:
            ids = encode_prompt(tok, c["stem"], use_chat=use_chat)
            txt, lg, hits = harness.generate_short(ids, tok, bank=bank, max_new_tokens=5)
            kl_v = kl_p_q(base_ctrl_logits[c["cid"]], lg)
            ctrl_max_kl = max(ctrl_max_kl, kl_v)
            ctrl_zero += int(kl_v == 0.0); ctrl_fp += int(len(hits) > 0)
            ctrl_rows.append({"cid": c["cid"], "expected": c["expected"], "plugged_text": txt, "kl": round(kl_v, 8), "hits": hits})
            print(f"  [CTRL {c['cid']:16s}] out={txt!r} | KL={kl_v:.6f} | hits={hits}")

        # 4) Microsecond Hot-Unplug exact 0.0 check
        print("\n[4/4] Host Bank-Clear Unplug Exact Restoration Check...")
        unplug_us = bank.clear_all()
        max_unplug_diff = 0.0
        for f in NEW_FACTS_3:
            ids = encode_prompt(tok, f["stem"], use_chat=use_chat)
            lg, _, _, _ = harness.forward_last_logits(ids, bank=bank)
            max_unplug_diff = max(max_unplug_diff, float((lg - base_new_logits[f["cid"]]).abs().max().item()))

        elapsed = round(time.perf_counter() - t0, 1)
        mean_stamp_ms = round(sum(stamp_ms_list) / len(stamp_ms_list), 3)
        print("\n" + "=" * 84)
        print("QUICKSTART v2.0 SUMMARY (G_ent ∩ G_rel + INT8 COMPACT CORRIDOR CARTRIDGES)")
        print(f"  Card Size / Compression vs v1.0 : {cards[0].size_kb():.2f} KB INT8 (~{17.5/max(0.1, cards[0].size_kb()):.1f}x smaller than v1.0 17.5 KB BF16!)")
        print(f"  Mean Stamp Time / Mount Latency : {mean_stamp_ms:.3f} ms / {mount_us:.1f} us")
        print(f"  Direct / UnseenPara / HardPara  : {dir_ok}/3 | {para_ok}/3 | {hard_ok}/3 (Base={base_new_ok}/3)")
        print(f"  Same-Entity Sibling Traps       : {sib_zero}/3 exact KL=0.0 (FP={sib_fp}/3, max_kl={sib_max_kl:.6f})")
        print(f"  Real-World Controls             : {ctrl_zero}/3 exact KL=0.0 (FP={ctrl_fp}/3, max_kl={ctrl_max_kl:.6f})")
        print(f"  Hot-Unplug Exact Restoration    : {unplug_us:.1f} us -> max_logit_diff = {max_unplug_diff:.1f}")
        print(f"  Total Runtime                   : {elapsed}s (0 base weights modified)")
        print("=" * 84)

        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            model_label = Path(args.model).name.replace("--", "/") if Path(args.model).exists() else args.model
            rep = {
                "version": "v2.0",
                "model": model_label,
                "device": str(device),
                "dtype": str(dtype),
                "obs_layers": [obs_l],
                "inject_layers": inj_layers,
                "th_ent": th_ent,
                "card_size_kb_int8": cards[0].size_kb(),
                "bundle_disk_kb": round(bundle_disk_b / 1024.0, 2),
                "g_rel_stats": rel_stats,
                "mean_stamp_ms": mean_stamp_ms,
                "mount_us": round(mount_us, 2),
                "host_clear_unplug_us": round(unplug_us, 2),
                "elapsed_sec": elapsed,
                "base_new_ok": f"{base_new_ok}/3",
                "plugged_direct_ok": f"{dir_ok}/3",
                "plugged_unseen_para_ok": f"{para_ok}/3",
                "plugged_hard_para_ok": f"{hard_ok}/3",
                "siblings_exact_zero_kl": f"{sib_zero}/3",
                "siblings_fp": f"{sib_fp}/3",
                "siblings_max_kl": round(sib_max_kl, 8),
                "ctrl_exact_zero_kl": f"{ctrl_zero}/3",
                "ctrl_fp": f"{ctrl_fp}/3",
                "ctrl_max_kl": round(ctrl_max_kl, 8),
                "unplug_max_logit_diff": round(max_unplug_diff, 8),
                "fact_rows": fact_rows,
                "ctrl_rows": ctrl_rows,
            }
            out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Saved quickstart v2.0 log -> {out_p}")

        assert dir_ok == 3, f"Expected 3/3 direct hits, got {dir_ok}/3"
        assert para_ok >= 2, f"Expected >=2/3 unseen paraphrases, got {para_ok}/3"
        assert sib_zero == 3 and sib_fp == 0, f"Expected 3/3 sibling exact KL=0.0, got {sib_zero}/3 (FP={sib_fp})"
        assert ctrl_zero == 3 and ctrl_fp == 0, f"Expected 3/3 control exact KL=0.0, got {ctrl_zero}/3 (FP={ctrl_fp})"
        assert max_unplug_diff == 0.0, f"Expected exact 0.0 unplug diff, got {max_unplug_diff}"
    finally:
        harness.close()


if __name__ == "__main__":
    main()
