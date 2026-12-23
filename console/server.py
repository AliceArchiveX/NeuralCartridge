# -*- coding: utf-8 -*-
"""NeuralCartridge v2.0 — 3-in-1 Interactive Local Hot-Plug Console Server.

Supports `small_hf` (Qwen2.5-0.5B-Instruct, runs anywhere in seconds), `qwen4_35b`,
`v41_748b`, and `qwen38_27b` strictly within 8 GB VRAM (single model loaded at a time,
zero extra web dependencies beyond Python stdlib!).

Three Live Cartridge Stamping Engines (all working live on both `small_hf` & `qwen4_35b`):
  1. Tab 1 (`/api/stamp`)         : 1 ms Closed-Form Dual-Gate (`G_ent ∩ G_rel` INT8 ~1.8–4.0 KB)
                                    or legacy Single-Key FactCartridge stamping.
  2. Tab 2 (`/api/stamp_doc`)     : Long-Document `Doc-to-Cartridge` (`Template Sieve` single-forward
                                    Surprise × Deflection filter -> compact `DocMemoryBundle`).
  3. Tab 3 (`/api/stamp_capsule`) : Mid-Layer Nonlinear `SiLU` Behavior Capsule trainer
                                    (`NonlinearBehaviorCapsule`, base weights 100% frozen!).

Plus provenance-tracked multi-turn hot-unplug (`build_provenance_aware_messages`) and auto-discovery
of all v2.0 Nonlinear Capsules & `DOC_MEMORY_BUNDLE.pt`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmarks_data import BG_PROMPTS_32
from cartridge_core import (
    CartridgeBank,
    CompactCorridorCartridge,
    DarkCorridorCapsule,
    DocMemoryBundle,
    DualClusterGateBank,
    FactCartridge,
    NonlinearBehaviorCapsule,
    PersonaCartridge,
    build_provenance_aware_messages,
    compute_protected_dendrite,
    compute_whitening_matrices,
    find_entity_span_indices,
    stamp_compact_corridor_cartridge,
    stamp_fact_cartridge,
    train_relation_subcluster_head,
)
from nonlinear_trainer import train_nonlinear_capsule_hf, train_nonlinear_capsule_qwen4

CONSOLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CONSOLE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CAP_ROOT = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(REPO_ROOT / "capsules")))
RUN_ROOT = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(REPO_ROOT / "runs")))
_CHAT_CLOZE_PREFIX = (
    "Complete the following sentence with ONLY the single next word or name "
    "(no punctuation, no explanation):\n"
)

# 100% Entity-Free Generic Relation Templates for Live Dual-Gate Tab 1 & Tab 2
CONSOLE_REL_BANK: Dict[str, List[Tuple[str, str]]] = {
    "capital_city": [
        ("The capital city of this nation is", "capital city"),
        ("Which city serves as the capital of this republic?", "capital"),
        ("What is the seat of government and capital city for this territory?", "capital city"),
        ("Name the administrative capital of this sovereign state.", "capital"),
        ("Which city is the capital of this country?", "capital"),
        ("Official registry records confirm that the capital city of this territory is named locally.", "capital city"),
    ],
    "project_codename": [
        ("The codename of this aerospace program is", "codename"),
        ("What secret codename was assigned to this initiative?", "codename"),
        ("Under which internal designation codename does this mission operate?", "codename"),
        ("What is the classified project codename for this spacecraft?", "codename"),
        ("State the operational codename of this program.", "codename"),
    ],
    "official_currency": [
        ("The official currency of this country is", "official currency"),
        ("Which currency is officially used in this nation?", "currency"),
        ("What monetary unit serves as the official currency of this union?", "official currency"),
        ("Which legal tender currency circulates across this republic?", "currency"),
        ("Name the national currency issued by this federation.", "currency"),
    ],
    "headquarters_country": [
        ("In which country is this organization headquartered?", "headquartered"),
        ("Which nation hosts the global headquarters of this facility?", "headquarters"),
        ("This research station is administered under the jurisdiction of a nation.", "jurisdiction"),
        ("Telemetry standards for this network are coordinated from its headquarters situated in a country.", "headquarters"),
        ("Field trials for this vehicle take place at a proving ground located in a country.", "located in"),
    ],
    "primary_element": [
        ("What primary chemical element is used in the shielding core of this reactor?", "chemical element"),
        ("Which metallic element forms the main core inside this unit?", "metallic element"),
        ("Acoustic transducer plates aboard this sensor are plated exclusively with an element.", "element"),
        ("What element coats the transducer plates inside this beacon?", "element"),
        ("Safety audits specify that the shielding core relies primarily on a metallic element.", "element"),
    ],
}

CONSOLE_SIB_NEGS: List[str] = [
    "What is the total population of this region?",
    "How many mountains are located inside this territory?",
    "What is the average annual rainfall across this basin?",
    "Which orbital launch pad does this aerospace program use?",
    "How many engineers are employed by this research team?",
    "What year was this coastal treaty originally signed?",
    "What orbital altitude does this satellite relay maintain?",
    "Explain why solid ice floats on top of liquid water.",
    "What is the largest planet in our Solar System?",
    "How do green plants convert sunlight into chemical energy?",
    "Compute 18 plus 24 and state the number.",
    "What is the boiling point of water at sea level?",
]

DEMO_LONGDOC_TEXT = (
    "## Field Compendium — Coastal & Atmospheric Monitoring Network\n"
    "Coastal radar stations calibrate sea-surface backscatter against anchored meteorological buoys "
    "to separate wind-driven capillary waves from long-period swell arrivals across shelf basins. "
    "Seasonal thermocline depth varies with mixed-layer wind stress, solar insolation, and freshwater "
    "plume advection near major estuarine outflows throughout the annual hydrographic cycle. "
    "Automated acoustic Doppler current profilers log vertical shear matrices every fifteen minutes "
    "and archive quality-controlled velocity bins onto solid-state shore telemetry relays. "
    "Bathymetric multibeam surveys refine continental slope contours where internal tides break "
    "against submarine canyons and drive diapycnal nutrient mixing toward photic surface layers. "
    "Archive protocols record that Observatory Pelagos-9 is headquartered in Norway.\n\n"
    "Upper-tropospheric lidar arrays track aerosol optical depth and cirrus cloud base altitudes "
    "across mid-latitude storm tracks to constrain short-wave radiative forcing budgets. "
    "Radiosonde balloon ascents measure dew-point depression, tropopause height, and jet-stream "
    "shear profiles twice daily from synoptic coastal launch enclosures. "
    "Surface barographs apply temperature-compensated drift corrections before transmitting hourly "
    "mean sea-level pressure anomalies into regional assimilation grids. "
    "Thermal safety audits specify that the shielding core of Reactor Solstice-8 relies primarily on the metallic element Gold.\n\n"
    "Glaciological laser altimeters quantify seasonal snowpack accumulation and firn densification "
    "rates across high-altitude alpine watersheds feeding downstream hydroelectric reservoirs. "
    "Geodetic GNSS receivers mounted on bedrock monuments monitor millimeter-scale crustal deformation "
    "and post-glacial isostatic rebound over multi-year observation campaigns. "
    "Fiber-optic distributed temperature sensing cables measure borehole geothermal gradients without "
    "introducing metallic conductors into high-salinity groundwater monitoring wells. "
    "Official registry notes confirm that the capital city of Mars Colony Alpha is Nova."
)


class _SmallHFConsoleAdapter:
    """Self-contained public HF adapter (`Qwen/Qwen2.5-0.5B-Instruct` etc.) for zero-barrier Console launches."""

    def __init__(self, hf_model_id: str, device: torch.device) -> None:
        from transformers import AutoTokenizer
        from quickstart_small_model import (
            SmallModelCartridgeHarness, CAL_ANCHORS, NEW_FACTS_3,
            _cuda_bf16_supported, _load_causal_lm,
        )

        self.device = device
        self.hf_model_id = hf_model_id
        self.cal_anchors = CAL_ANCHORS
        self.demo_facts = NEW_FACTS_3
        # Use BF16 on Ampere+ CUDA; use FP32 on T4/MPS/CPU so Tab-3 SiLU backprop stays NaN-safe without GradScaler
        dtype = (
            torch.bfloat16
            if (device.type == "cuda" and _cuda_bf16_supported())
            else torch.float32
        )
        self.tok = AutoTokenizer.from_pretrained(hf_model_id, trust_remote_code=False)
        self.model = _load_causal_lm(hf_model_id, dtype).to(device).eval()
        self.harness = SmallModelCartridgeHarness(self.model, device)
        self.d_model = self.harness.d_model
        self.num_layers = self.harness.num_layers

    def encode_raw(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def encode_chat(self, prompt: str) -> List[int]:
        if hasattr(self.tok, "apply_chat_template") and getattr(self.tok, "chat_template", None):
            s = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            return list(self.tok.encode(s, add_special_tokens=False))
        return self.encode_raw(prompt)

    def encode_chat_messages(self, msgs: List[Dict[str, str]]) -> List[int]:
        if hasattr(self.tok, "apply_chat_template") and getattr(self.tok, "chat_template", None):
            s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return list(self.tok.encode(s, add_special_tokens=False))
        return self.encode_raw("\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:")

    def first_tid_set(self, cands: List[str]) -> List[int]:
        out: List[int] = []
        seen = set()
        for c in cands:
            ids = self.tok.encode(c, add_special_tokens=False)
            if ids and int(ids[0]) not in seen:
                seen.add(int(ids[0]))
                out.append(int(ids[0]))
        return out

    def get_lm_head_row(self, tid: int) -> torch.Tensor:
        return self.harness.get_lm_head_row(tid)

    @torch.no_grad()
    def run_batch(self, trajs: List[Any], tag: str = "", verbose: bool = False) -> None:
        for tr in trajs:
            ids_t = torch.tensor([tr.ids], dtype=torch.long)
            rec_l = sorted(tr.record_h_last_layers) if tr.record_h_last_layers else ()
            rec_a = sorted(tr.record_u_all_layers) if tr.record_u_all_layers else ()
            if getattr(tr, "record_token_ce", False) and len(tr.ids) >= 2:
                self.harness.bank = None
                self.harness._rec_layers_all = set(rec_a)
                self.harness._rec_layers_last = set(rec_l)
                self.harness._rec_all.clear()
                self.harness._rec_last.clear()
                try:
                    ids_g = ids_t.to(self.device)
                    out = self.model(input_ids=ids_g, use_cache=False)
                    lg_all = out.logits[0].float()
                    tr.logits_last = lg_all[-1].detach().cpu()
                    tr.token_ce = F.cross_entropy(lg_all[:-1], ids_g[0, 1:], reduction="none").detach().cpu()
                    tr.bank_hits = {}
                    tr.h_last_map = {l: t.unsqueeze(0).to(torch.bfloat16) for l, t in self.harness._rec_last.items()}
                    tr.u_all_map = {l: t.to(torch.bfloat16) for l, t in self.harness._rec_all.items()}
                finally:
                    self.harness._rec_layers_all.clear()
                    self.harness._rec_layers_last.clear()
            else:
                lg, h_all, h_last, hits = self.harness.forward_last_logits(ids_t, bank=tr.bank, rec_all=rec_a, rec_last=rec_l)
                tr.logits_last = lg
                tr.bank_hits = dict(hits)
                tr.h_last_map = {l: t.unsqueeze(0).to(torch.bfloat16) for l, t in h_last.items()}
                tr.u_all_map = {l: t.to(torch.bfloat16) for l, t in h_all.items()}

    @torch.no_grad()
    def generate_lockstep(self, trajs: List[Any], max_new_tokens: int = 32, rep_penalty: float = 1.06, tag: str = "", verbose: bool = False) -> List[Dict[str, Any]]:
        """Full multi-line incremental KV-cache greedy decode supporting DualClusterGateBank & NonlinearBehaviorCapsule."""
        stop_ids = set()
        eos_id = getattr(self.tok, "eos_token_id", None)
        if isinstance(eos_id, int):
            stop_ids.add(eos_id)
        elif isinstance(eos_id, (list, tuple)):
            stop_ids.update(int(x) for x in eos_id if x is not None)
        for st_tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            try:
                tid = self.tok.convert_tokens_to_ids(st_tok)
                if isinstance(tid, int) and tid >= 0:
                    stop_ids.add(tid)
            except Exception:
                pass

        _use_cache_kw = "cache" in inspect.signature(self.model.forward).parameters
        out = []
        for tr in trajs:
            cur_ids = torch.tensor([tr.ids], dtype=torch.long, device=self.device)
            first_logits: Optional[torch.Tensor] = None
            prefill_hits: Dict[str, float] = {}
            all_hits: Dict[str, float] = {}
            final_hits: Dict[str, float] = {}
            gen_ids: List[int] = []
            pkv = None
            sess = tr.bank.fork_session() if (tr.bank is not None and hasattr(tr.bank, "fork_session")) else tr.bank
            if sess is not None and hasattr(sess, "reset_telemetry"):
                sess.reset_telemetry()
            self.harness.bank = sess
            self.harness._rec_layers_all.clear()
            self.harness._rec_layers_last.clear()
            try:
                for step in range(max(1, int(max_new_tokens))):
                    if sess is not None:
                        sess.last_hits.clear()
                    kv_kw = {"cache": pkv} if _use_cache_kw else {"past_key_values": pkv}
                    res = self.model(input_ids=cur_ids, use_cache=True, **kv_kw)
                    pkv = getattr(res, "cache", None)
                    if pkv is None:
                        pkv = getattr(res, "past_key_values", None)
                    lg = res.logits[0, -1].detach().float().cpu()
                    step_hits = dict(sess.last_hits) if sess is not None else {}
                    if step == 0:
                        first_logits = lg.clone()
                        prefill_hits = dict(step_hits)
                    final_hits = dict(step_hits)
                    for cid, val in step_hits.items():
                        if val > all_hits.get(cid, 0.0):
                            all_hits[cid] = val
                    if rep_penalty > 1.0 and gen_ids:
                        lg_adj = lg.clone()
                        for gid in set(gen_ids):
                            if lg_adj[gid] > 0:
                                lg_adj[gid] /= float(rep_penalty)
                            else:
                                lg_adj[gid] *= float(rep_penalty)
                    else:
                        lg_adj = lg
                    nxt = int(lg_adj.argmax().item())
                    if nxt in stop_ids:
                        break
                    gen_ids.append(nxt)
                    if sess is not None and hasattr(sess, "on_token_decoded"):
                        sess.on_token_decoded(self.tok.decode([nxt], skip_special_tokens=False))
                    cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            finally:
                self.harness.bank = None
            assert first_logits is not None
            txt = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
            out.append({
                "name": tr.name,
                "text": txt,
                "first_logits": first_logits,
                "prefill_hits": prefill_hits,
                "all_hits": all_hits,
                "final_hits": final_hits,
            })
        return out

    def close(self) -> None:
        self.harness.close()


class _SmallTraj:
    def __init__(
        self,
        name: str,
        ids: List[int],
        bank: Optional[Any] = None,
        record_h_last_layers=None,
        record_u_all_layers=None,
        record_token_ce: bool = False,
    ) -> None:
        self.name = name
        self.ids = ids
        self.bank = bank
        self.record_h_last_layers = record_h_last_layers
        self.record_u_all_layers = record_u_all_layers
        self.record_token_ce = bool(record_token_ce)
        self.logits_last: Optional[torch.Tensor] = None
        self.token_ce: Optional[torch.Tensor] = None
        self.bank_hits: Dict[str, float] = {}
        self.h_last_map: Dict[int, torch.Tensor] = {}
        self.u_all_map: Dict[int, torch.Tensor] = {}


def _kl_p_q(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    lp = F.log_softmax(logits_p.float().reshape(-1), dim=-1)
    lq = F.log_softmax(logits_q.float().reshape(-1), dim=-1)
    return max(0.0, float((lp.exp() * (lp - lq)).sum().item()))


def _topk_tokens(logits: torch.Tensor, tok: Any, k: int = 5) -> List[Dict[str, Any]]:
    probs = F.softmax(logits.float().reshape(-1), dim=-1)
    vals, idxs = torch.topk(probs, k=int(k))
    out: List[Dict[str, Any]] = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        try:
            s = tok.decode([int(i)], skip_special_tokens=False)
        except Exception:
            s = f"<{i}>"
        out.append({"id": int(i), "tok": s, "p": round(float(v), 5)})
    return out


def _find_user_span(tok: Any, ids: Sequence[int]) -> Tuple[int, int]:
    pieces = [tok.decode([int(i)], skip_special_tokens=False) for i in ids]
    u_s = -1
    for i, p in enumerate(pieces):
        if "<|im_start|>" in p and i + 1 < len(ids) and "user" in pieces[i + 1].lower():
            u_s = i + 3 if (i + 2 < len(ids) and "\n" in pieces[i + 2]) else i + 2
        elif u_s >= 0 and "<|im_end|>" in p:
            return u_s, max(u_s + 1, i)
    return (u_s, len(ids)) if u_s >= 0 else (0, len(ids))


_GENERIC_PREFIXES = {
    "station", "observatory", "project", "consortium", "reactor", "sonar", "beacon",
    "survey", "grid", "vessel", "ship", "array", "dome", "rover", "archive", "official",
    "thermal", "according", "registry", "notes", "confirm", "colony", "capital", "city",
    "the", "a", "an", "in", "of", "for", "that", "this",
}


def _extract_entity_and_target_whitebox(tok: Any, text: str, ids: List[int], ce_arr: np.ndarray) -> Tuple[str, str]:
    clean = text.strip().rstrip(".!?")
    words = clean.split()
    target = words[-1].strip(",;:\"'()") if words else "unknown"
    pieces = [tok.decode([tid], skip_special_tokens=True) for tid in ids]
    lo = min(2, max(0, len(ids) - 3))
    hi = max(lo + 1, len(ids) - 2)
    best_i, best_sc = lo, -1.0
    for ti in range(lo, hi):
        p = pieces[ti].strip()
        if not p or re.fullmatch(r"[\d\-.,;:!?]+", p) or p.lower() in _GENERIC_PREFIXES:
            continue
        is_cap = bool(re.search(r"[A-Z]", p))
        sc = float(ce_arr[ti]) * (1.35 if is_cap else 0.70)
        if sc > best_sc:
            best_sc = sc
            best_i = ti
    e0 = best_i
    while e0 > lo and not pieces[e0].startswith(" ") and not re.match(r"[\-.,;:!?]", pieces[e0]):
        e0 -= 1
    e1 = best_i
    while (e1 + 1) < hi and not pieces[e1 + 1].startswith(" ") and not re.match(r"[\-.,;:!?]", pieces[e1 + 1]):
        e1 += 1
    ent = "".join(pieces[e0 : e1 + 1]).strip() or (words[0] if words else "entity")
    return ent, target


class ConsoleBackend:
    """Unified v2.0 3-in-1 runtime wrapper for `small_hf`, `qwen4_35b`, `v41_748b`, and `qwen38_27b`."""

    def __init__(self, model_key: str, hf_model: Optional[str] = None) -> None:
        self.model_key = model_key
        self.hf_model = hf_model or os.environ.get("NEURAL_CARTRIDGE_SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.lock = threading.RLock()
        self.eng: Any = None
        self.tok: Any = None
        self.enc_mod: Any = None
        self.gpu = torch.device(
            "cuda" if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        self.hc_mult = 4
        self.d_model = 2048
        self.obs_layer: int = 20
        self.sieve_layer: int = 34
        self.stamp_layers: List[int] = []
        self.stamp_tau: float = 2.40
        self.stamp_alpha: float = 0.45
        self.M_by_l: Dict[int, torch.Tensor] = {}
        self.whitening_ready: bool = False

        # Lazy-initialized v2.0 Dual-Gate (`G_ent ∩ G_rel`) shared infrastructure
        self._v2_ready: bool = False
        self._v2_rel_head: Any = None
        self._v2_mu_obs: Optional[torch.Tensor] = None
        self._v2_M_obs: Optional[torch.Tensor] = None
        self._v2_th_ent: float = 2.45
        self._live_dgb: Optional[DualClusterGateBank] = None

        # Catalog & Bank
        self.catalog: Dict[str, Dict[str, Any]] = {}
        self.bank: Optional[CartridgeBank] = None
        self.chat_history: List[Dict[str, Any]] = []  # includes provenance `mounted_cards`!
        self.last_unplug_us: float = 0.0
        self.last_hits: Dict[str, float] = {}

        self._boot()

    def _boot(self) -> None:
        if self.model_key == "small_hf":
            self._ad = None
            self.eng = _SmallHFConsoleAdapter(self.hf_model, self.gpu)
            self.tok = self.eng.tok
            self.hc_mult = 1
            self.d_model = self.eng.d_model
            nL = self.eng.num_layers
            self.obs_layer = max(1, int(round(nL * 0.54)))
            self.sieve_layer = max(self.obs_layer + 2, nL - 4)
            start_l = max(self.obs_layer + 2, int(round(nL * 0.72)))
            end_l = max(start_l + 4, nL - 2)
            step_l = max(1, (end_l - start_l) // 4)
            self.stamp_layers = sorted(set(min(nL - 1, start_l + i * step_l) for i in range(5)))
            self.stamp_tau = 4.20
            self.stamp_alpha = 0.62
            self.display_name = f"{(Path(self.hf_model).name.replace('--', '/') if Path(self.hf_model).exists() else self.hf_model)} (v2.0 3-in-1 Live Demo, hc=1)"
            cache_pt = None
            cap_dirs: List[Tuple[str, Path]] = []
        elif self.model_key == "qwen4_35b":
            import qwen4_35b_adapter as ad
            self._ad = ad
            self.eng = ad.Qwen4Streaming35B(chunk_size=16)
            self.tok = self.eng.tok
            self.hc_mult = ad.HC_MULT_Q4
            self.d_model = ad.D_HIDDEN_Q4
            self.obs_layer = 20
            self.sieve_layer = 34
            self.stamp_layers = [30, 32, 34, 36, 38]
            self.stamp_tau = 2.75
            self.stamp_alpha = 0.45
            self.display_name = "Qwen/Qwen4-35B-A3B-FP8 (v2.0 3-in-1 Live Console, hc=4)"
            cache_pt = RUN_ROOT / "qwen4_35b" / "cache" / "part2_base_cache.pt"
            cap_dirs = [
                ("nonlinear", CAP_ROOT / "qwen4_35b" / "v2_nonlinear"),
                ("doc_bundle", RUN_ROOT / "qwen4_35b"),
                ("fact", CAP_ROOT / "qwen4_35b" / "facts_chat50"),
                ("fact", CAP_ROOT / "qwen4_35b" / "facts"),
                ("corridor", CAP_ROOT / "qwen4_35b" / "corridors"),
                ("relay", CAP_ROOT / "qwen4_35b" / "relay_b"),
                ("mode_or_guard", CAP_ROOT / "qwen4_35b" / "modes"),
                ("persona", CAP_ROOT / "qwen4_35b" / "personas"),
            ]
        elif self.model_key == "v41_748b":
            import v41_748b_adapter as ad
            self._ad = ad
            self.eng = ad.V41Streaming748B(kv_seq_cap=512, kv_pool_size=8, n_ring=8, io_workers=6, lm_head_mode="bf16_cpu")
            self.tok = self.eng.tok
            self.enc_mod = self.eng.enc_mod
            self.hc_mult = ad.HC_MULT
            self.d_model = ad.D_HIDDEN
            self.obs_layer = 24
            self.sieve_layer = 34
            self.stamp_layers = [28, 30, 32, 34, 36]
            self.stamp_tau = 2.35
            self.stamp_alpha = 0.45
            self.display_name = "DeepSeek-V4.1-Flash-1214 (748B Exact MXFP4, mHC hc=4)"
            cache_pt = RUN_ROOT / "v41_748b" / "cache" / "exp1_base_cache.pt"
            cap_dirs = [
                ("fact", CAP_ROOT / "v41_748b" / "facts"),
                ("corridor", CAP_ROOT / "v41_748b" / "corridors"),
                ("relay", CAP_ROOT / "v41_748b" / "relay_b"),
                ("mode_or_guard", CAP_ROOT / "v41_748b" / "modes"),
                ("persona", CAP_ROOT / "v41_748b" / "personas"),
            ]
        elif self.model_key == "qwen38_27b":
            import qwen38_27b_adapter as ad
            self._ad = ad
            self.eng = ad.Qwen38Streaming27B(chunk_size=16, cache_layers_in_ram=True)
            self.tok = self.eng.tok
            self.hc_mult = ad.HC_MULT_Q38
            self.d_model = ad.D_HIDDEN_Q38
            self.obs_layer = 34
            self.sieve_layer = 54
            self.stamp_layers = [50, 52, 54, 56, 58]
            self.stamp_tau = 2.75
            self.stamp_alpha = 0.45
            self.display_name = "Qwen/Qwen3.8-27B-FP8 (64L Pure Dense, hc=1)"
            cache_pt = None
            cap_dirs = [
                ("fact", CAP_ROOT / "qwen38_27b" / "facts"),
                ("persona", CAP_ROOT / "qwen38_27b" / "personas"),
            ]
        else:
            raise ValueError(f"Unsupported model_key={self.model_key}")

        self.bank = CartridgeBank(device=self.gpu, hc_mult=self.hc_mult)

        if cache_pt is not None and cache_pt.is_file():
            c_data = torch.load(cache_pt, map_location="cpu", weights_only=True)
            bg_sub = {l: c_data["bg_u_by_l"][l] for l in self.stamp_layers if l in c_data["bg_u_by_l"]}
            if len(bg_sub) == len(self.stamp_layers):
                self.M_by_l = compute_whitening_matrices(bg_sub, lambda_mult=0.04, device=self.gpu, normalize_rows=True)
                self.whitening_ready = True
            del c_data
        if not self.whitening_ready and self.model_key == "small_hf":
            l_set = set(self.stamp_layers)
            bg_list = {l: [] for l in self.stamp_layers}
            for bp in BG_PROMPTS_32:
                tr_b = _SmallTraj("bg", self._encode_raw(bp), record_u_all_layers=l_set)
                self.eng.run_batch([tr_b])
                for l in self.stamp_layers:
                    bg_list[l].append(tr_b.u_all_map[l].float())
            cal_h_list = []
            for ca in self.eng.cal_anchors:
                tr_c = _SmallTraj("ca", self._encode_chat(_CHAT_CLOZE_PREFIX + ca), record_u_all_layers=l_set, record_h_last_layers=l_set)
                self.eng.run_batch([tr_c])
                cal_h_list.append({l: tr_c.h_last_map[l].float().squeeze(0) for l in self.stamp_layers})
                for l in self.stamp_layers:
                    if tr_c.u_all_map[l].shape[0] > 1:
                        bg_list[l].append(tr_c.u_all_map[l][:-1].float())
            w_pool = {}
            for l in self.stamp_layers:
                x_bg = F.normalize(torch.cat(bg_list[l], dim=0), dim=-1, eps=1e-6)
                x_cal = F.normalize(torch.stack([ch[l] for ch in cal_h_list], dim=0), dim=-1, eps=1e-6)
                w_pool[l] = torch.cat([x_bg, x_cal.repeat(30, 1)], dim=0)
            self.M_by_l = compute_whitening_matrices(w_pool, lambda_mult=0.02, device=self.gpu, normalize_rows=True)
            l_cal = self.stamp_layers[len(self.stamp_layers) // 2]
            bg_only_u = w_pool[l_cal][: -len(self.eng.cal_anchors) * 30].to(self.gpu)
            cal_u = F.normalize(torch.stack([ch[l_cal] for ch in cal_h_list], dim=0), dim=-1, eps=1e-6).to(self.gpu)
            neg_z_ceil = 0.0
            for ci in range(len(self.eng.cal_anchors)):
                wc = compute_protected_dendrite(self.M_by_l[l_cal], cal_u[ci], gamma=5.0)
                z_bg = float((bg_only_u @ wc).max().item())
                peer_idx = [j for j in range(len(self.eng.cal_anchors)) if j != ci]
                z_peer = float((cal_u[peer_idx] @ wc).max().item())
                neg_z_ceil = max(neg_z_ceil, z_bg, z_peer)
            self.stamp_tau = round(max(2.90, min(4.20, neg_z_ceil + 0.70)), 2)
            self.whitening_ready = True
        if not self.whitening_ready:
            self.M_by_l = {l: torch.eye(self.d_model, device=self.gpu, dtype=torch.float32) for l in self.stamp_layers}

        # Discover & register pre-built cartridges (v2.0 Nonlinear Capsules + DocMemoryBundle + v1.0 catalog)
        seen_ids = set()
        for kind, folder in cap_dirs:
            if not folder.is_dir():
                continue
            for p in sorted(folder.glob("*.pt")):
                if p.name.endswith("_int8.pt"):
                    continue
                try:
                    if kind == "nonlinear":
                        cap = NonlinearBehaviorCapsule.load(p, device=None)
                        cid = cap.card_id
                        if cid in seen_ids:
                            continue
                        seen_ids.add(cid)
                        sub_kind = "guard" if cid.startswith("GUARD_") else ("mode" if cid.startswith("MODE_") else "persona")
                        g_tag = " + MultiBranchGate (KL=0)" if cap.gate is not None else ""
                        desc = f"[v2.0 Nonlinear SiLU r={cap.rank}{g_tag}] {cid} ({cap.size_kb_bf16()} KB BF16 / {cap.size_kb_int8()} KB INT8)"
                        self.catalog[cid] = {
                            "card_id": cid, "kind": sub_kind, "card": cap, "is_nonlinear": True,
                            "size_kb": cap.size_kb_bf16(), "layers": cap.layers,
                            "desc": desc, "mounted": False, "mount_us": 0.0, "last_hit": 0.0,
                        }
                    elif kind == "doc_bundle":
                        if p.name != "DOC_MEMORY_BUNDLE.pt":
                            continue
                        b = DocMemoryBundle.load(p)
                        cid = b.bundle_id
                        if cid in seen_ids:
                            continue
                        seen_ids.add(cid)
                        disk_kb = round(p.stat().st_size / 1024.0, 2)
                        desc = f"[v2.0 DocMemoryBundle] {len(b.cards)} compressed cards from 26.6K-token doc ({disk_kb} KB disk)"
                        self.catalog[cid] = {
                            "card_id": cid, "kind": "doc_bundle", "card": b,
                            "size_kb": disk_kb, "layers": b.inject_layers,
                            "desc": desc, "mounted": False, "mount_us": 0.0, "last_hit": 0.0,
                        }
                    elif kind in ("fact", "relay"):
                        card = FactCartridge.load(p, device=None)
                        cid = card.card_id
                        if cid in seen_ids:
                            continue
                        seen_ids.add(cid)
                        meta = card.meta or {}
                        desc = meta.get("desc") or (f"{meta.get('bridge','')} {meta.get('rel','')}: {meta.get('old','')} -> {meta.get('new','')}" if meta.get("bridge") else f"Fact cartridge ({p.stem})")
                        self.catalog[cid] = {
                            "card_id": cid, "kind": kind, "card": card,
                            "size_kb": card.size_kb_bf16(), "layers": card.layers,
                            "desc": desc, "mounted": False, "mount_us": 0.0, "last_hit": 0.0,
                        }
                    elif kind == "corridor":
                        cap = DarkCorridorCapsule.load(p, device=None)
                        cid = cap.card_id
                        if cid in seen_ids:
                            continue
                        seen_ids.add(cid)
                        m = cap.meta or {}
                        desc = f"2-Hop Dark Corridor (S->S{cap.dst_stream}): {m.get('subject', cid)} ({m.get('old_bridge','?')} -> {m.get('new_bridge','?')})"
                        self.catalog[cid] = {
                            "card_id": cid, "kind": "corridor", "card": cap,
                            "size_kb": cap.size_kb_bf16(), "layers": cap.layers,
                            "desc": desc, "mounted": False, "mount_us": 0.0, "last_hit": 0.0,
                        }
                    elif kind == "mode_or_guard":
                        raw_d = torch.load(p, map_location="cpu", weights_only=True)
                        ctype = str(raw_d.get("type", ""))
                        if ctype == "FactCartridge":
                            card = FactCartridge.load(p, device=None)
                            cid = card.card_id
                            if cid in seen_ids:
                                continue
                            seen_ids.add(cid)
                            m = card.meta or {}
                            sub_kind = "guard" if (m.get("category") == "guard" or cid.startswith("GUARD_")) else "fact"
                            desc = m.get("desc") or f"Conditional Guard ({cid})"
                            self.catalog[cid] = {
                                "card_id": cid, "kind": sub_kind, "card": card,
                                "size_kb": card.size_kb_bf16(), "layers": card.layers,
                                "desc": desc, "mounted": False, "mount_us": 0.0, "last_hit": 0.0,
                            }
                        else:
                            pc = PersonaCartridge.load(p, device=None)
                            cid = pc.card_id
                            if cid == "MODE_STRICT_JSON" or cid in seen_ids:
                                continue
                            seen_ids.add(cid)
                            m = pc.meta or {}
                            desc = m.get("desc") or f"Mode Lock (a={pc.alpha}): {m.get('name_en', cid)}"
                            self.catalog[cid] = {
                                "card_id": cid, "kind": "mode", "card": pc,
                                "size_kb": pc.size_kb_bf16(), "layers": pc.layers,
                                "desc": desc, "mounted": False, "mount_us": 0.0, "last_hit": 0.0,
                            }
                    elif kind == "persona":
                        pc = PersonaCartridge.load(p, device=None)
                        cid = pc.card_id
                        if cid in seen_ids:
                            continue
                        seen_ids.add(cid)
                        m = pc.meta or {}
                        desc = f"Zero-Prompt Persona (a={pc.alpha}): {m.get('name_zh', cid)}"
                        self.catalog[cid] = {
                            "card_id": cid, "kind": "persona", "card": pc,
                            "size_kb": pc.size_kb_bf16(), "layers": pc.layers,
                            "desc": desc, "mounted": False, "mount_us": 0.0, "last_hit": 0.0,
                        }
                except Exception as exc:
                    print(f"[Console] Skipped {p.name}: {exc}", flush=True)

        print(f"[Console] Loaded {len(self.catalog)} cartridges into catalog for {self.display_name}", flush=True)
        if self.model_key == "small_hf" and not self.catalog:
            for df in self.eng.demo_facts:
                res = self.live_stamp(df["cid"], df["stem"], "", df["target"], mode="chat", use_dual_gate=False)
                if res.get("ok"):
                    self.toggle_card(df["cid"], mount=False)
            print(f"[Console] Pre-stamped {len(self.catalog)} demo cartridges for {self.hf_model}", flush=True)

    def _ensure_v2_dual_gate_infra(self) -> None:
        """Lazy-build 100% entity-free `G_rel` head + mid-layer whitening `M_obs` (~1-3s on 0.5B, ~12s on 35B)."""
        if self._v2_ready:
            return
        obs_set = {self.obs_layer}
        rel_keys = list(CONSOLE_REL_BANK.keys())
        trajs: List[Any] = []
        for i, bp in enumerate(BG_PROMPTS_32[:18]):
            trajs.append(self._make_traj(f"v2bg|{i}", self._encode_raw(bp), record_u_all_layers=obs_set))
        rel_meta: List[Tuple[str, str, str, List[int]]] = []
        for rk, pairs in CONSOLE_REL_BANK.items():
            for pi, (txt, phr) in enumerate(pairs):
                ids_c = self._encode_chat(txt)
                nm = f"v2r|{rk}|{pi}"
                trajs.append(self._make_traj(nm, ids_c, record_u_all_layers=obs_set))
                rel_meta.append((nm, rk, phr, ids_c))
        for ni, ntxt in enumerate(CONSOLE_SIB_NEGS):
            trajs.append(self._make_traj(f"v2sn|{ni}", self._encode_chat(ntxt), record_u_all_layers=obs_set))
        self.eng.run_batch(trajs, tag="CONSOLE-V2-GREL", verbose=False)
        tm = {t.name: t for t in trajs}

        bg_rows: List[torch.Tensor] = [tm[f"v2bg|{i}"].u_all_map[self.obs_layer].float() for i in range(18)]
        rt_pos = {rk: [] for rk in rel_keys}
        rs_pos = {rk: [] for rk in rel_keys}
        wrap_negs: List[torch.Tensor] = []
        for nm, rk, phr, ids_c in rel_meta:
            u = F.normalize(tm[nm].u_all_map[self.obs_layer].float(), dim=-1, eps=1e-6)
            us, ue = _find_user_span(self.tok, ids_c)
            p0, p1 = find_entity_span_indices(self.tok, ids_c, phr, search_start=us, search_end=ue)
            rt_pos[rk].append(u[p0 : p1 + 1])
            rs_pos[rk].append(u.mean(dim=0, keepdim=True))
            rs_pos[rk].append(u[us:ue].mean(dim=0, keepdim=True))
            if us > 0:
                wrap_negs.append(u[:us])
            if ue < u.shape[0]:
                wrap_negs.append(u[ue:])
            bg_rows.append(tm[nm].u_all_map[self.obs_layer].float())

        sn_t, sn_s = [], []
        for ni in range(len(CONSOLE_SIB_NEGS)):
            tr = tm[f"v2sn|{ni}"]
            u = F.normalize(tr.u_all_map[self.obs_layer].float(), dim=-1, eps=1e-6)
            us, ue = _find_user_span(self.tok, tr.ids)
            sn_t.append(u[us:ue])
            sn_s.append(u.mean(dim=0, keepdim=True))
            sn_s.append(u[us:ue].mean(dim=0, keepdim=True))
            bg_rows.append(tr.u_all_map[self.obs_layer].float())

        bg_all = torch.cat(bg_rows, dim=0)
        self._v2_mu_obs = F.normalize(bg_all, dim=-1, eps=1e-6).mean(dim=0)
        self._v2_M_obs = compute_whitening_matrices({self.obs_layer: bg_all}, lambda_mult=0.04, device=self.gpu, normalize_rows=True)[self.obs_layer]
        self._v2_rel_head, _ = train_relation_subcluster_head(
            rel_keys=rel_keys,
            rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rt_pos.items()},
            rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rs_pos.items()},
            sib_neg_toks=torch.cat(sn_t, dim=0),
            sib_neg_seqs=torch.cat(sn_s, dim=0),
            mu=self._v2_mu_obs,
            arch="shared_bottleneck",
            proj_dim=8,
            steps=300,
            lr=7e-3,
            wd=3e-2,
            noise_std=0.02,
            extra_neg_toks=torch.cat(wrap_negs, dim=0) if wrap_negs else None,
            device=self.gpu,
            quantize_roundtrip=True,
        )
        self._v2_th_ent = 2.40 if self.model_key == "small_hf" else 2.45
        self._live_dgb = DualClusterGateBank(
            obs_layers=[self.obs_layer], rel_head=self._v2_rel_head, mu=self._v2_mu_obs, device=self.gpu,
            ent_mode="gedit", th_ent=self._v2_th_ent, gamma_ent=5.0, margin_dom=0.45, th_rel=0.48,
            th_rel_seq=0.22, prox_win=32, binary_fire=True, max_gain=1.0,
            decode_decay=(), bank_id="CONSOLE_LIVE_V2_DGB",
        )
        self._v2_ready = True

    def _encode_raw(self, text: str) -> List[int]:
        return self.eng.encode_raw(text) if self.model_key == "small_hf" else self._ad.encode_raw(self.tok, text)

    def _encode_chat(self, prompt: str) -> List[int]:
        if self.model_key == "small_hf":
            return self.eng.encode_chat(prompt)
        if self.model_key == "v41_748b":
            return self._ad.encode_chat(self.tok, self.enc_mod, prompt)
        return self._ad.encode_chat(self.tok, prompt)

    def _encode_messages(self, msgs: List[Dict[str, str]]) -> List[int]:
        if self.model_key == "small_hf":
            return self.eng.encode_chat_messages(msgs)
        if self.model_key == "v41_748b":
            return self._ad.encode_chat_messages(self.tok, self.enc_mod, msgs)
        return self._ad.encode_chat_messages(self.tok, msgs)

    def _make_traj(
        self,
        name: str,
        ids: List[int],
        bank: Optional[Any] = None,
        record_h_last_layers=None,
        record_u_all_layers=None,
        record_token_ce: bool = False,
    ):
        if self.model_key == "small_hf":
            return _SmallTraj(name=name, ids=ids, bank=bank, record_h_last_layers=record_h_last_layers, record_u_all_layers=record_u_all_layers, record_token_ce=record_token_ce)
        if self.model_key == "qwen4_35b":
            return self._ad.Qwen4CartridgeTraj(name=name, ids=ids, bank=bank, record_h_last_layers=record_h_last_layers, record_u_all_layers=record_u_all_layers, record_token_ce=record_token_ce)
        if self.model_key == "v41_748b":
            return self._ad.V41CartridgeTraj(name=name, ids=ids, bank=bank, record_h_last_layers=record_h_last_layers, record_u_all_layers=record_u_all_layers)
        return self._ad.Qwen38CartridgeTraj(name=name, ids=ids, bank=bank, record_h_last_layers=record_h_last_layers, record_u_all_layers=record_u_all_layers)

    def _active_mounted_ids(self) -> List[str]:
        return [cid for cid, info in self.catalog.items() if info.get("mounted")]

    def _default_corridor_stream(self) -> int:
        """Architecture-matched dominant semantic corridor stream (never mis-route 4-stream models to S0)."""
        if self.hc_mult <= 1:
            return 0
        if self.model_key == "v41_748b":
            return 3
        if self.model_key == "qwen4_35b":
            return 2
        return 0

    def _evict_existing_card(self, cid: str) -> None:
        """Remove any previously mounted cartridge/bundle/capsule under `cid` across all v1/v2 slots."""
        self.bank.unplug(cid)
        if self._live_dgb is not None:
            self._live_dgb.remove_card(cid)
        for d in list(self.bank.dual_gate_banks):
            if d.bank_id == cid:
                self.bank.unmount_dual_gate_bank(d)

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            cards_list = []
            for cid, info in self.catalog.items():
                hit_val = float(self.last_hits.get(cid, 0.0))
                if info["kind"] == "doc_bundle" and hit_val <= 0.0:
                    b_obj = info.get("card")
                    for child in getattr(b_obj, "cards", []) if b_obj is not None else []:
                        hit_val = max(hit_val, float(self.last_hits.get(child.card_id, 0.0)))
                    if hit_val <= 0.0:
                        pfx = f"{cid}_"
                        for hk, hv in self.last_hits.items():
                            if hk.startswith(pfx):
                                hit_val = max(hit_val, float(hv))
                cards_list.append({
                    "card_id": cid,
                    "kind": info["kind"],
                    "size_kb": info["size_kb"],
                    "layers": info["layers"],
                    "desc": info["desc"],
                    "mounted": info["mounted"],
                    "mount_us": round(info["mount_us"], 1),
                    "last_hit": round(hit_val, 3),
                })
            if self._ad is not None and hasattr(self._ad, "vram_gib"):
                vram_val = round(self._ad.vram_gib(), 3)
                peak_val = round(self._ad.vram_peak_gib(), 3)
                rss_val = round(self._ad.rss_gib(), 2)
            else:
                vram_val = round(torch.cuda.memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else 0.0
                peak_val = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else 0.0
                try:
                    import psutil
                    rss_val = round(psutil.Process().memory_info().rss / 1024**3, 2)
                except Exception:
                    rss_val = 0.0
            return {
                "model_key": self.model_key,
                "display_name": self.display_name,
                "hc_mult": self.hc_mult,
                "d_model": self.d_model,
                "whitening_ready": self.whitening_ready,
                "vram_gib": vram_val,
                "peak_vram_gib": peak_val,
                "rss_gib": rss_val,
                "mounted_count": sum(1 for c in cards_list if c["mounted"]),
                "total_mounted_kb": round(sum(c["size_kb"] for c in cards_list if c["mounted"]), 2),
                "last_unplug_us": round(self.last_unplug_us, 2),
                "system_prompt": "",
                "cards": cards_list,
                "chat_history": list(self.chat_history),
                "demo_longdoc": DEMO_LONGDOC_TEXT,
            }

    def toggle_card(self, card_id: str, mount: bool) -> Dict[str, Any]:
        with self.lock:
            info = self.catalog.get(card_id)
            if info is None:
                return {"error": f"Unknown card_id: {card_id}"}
            if mount:
                kind = info["kind"]
                if info.get("is_nonlinear"):
                    us = self.bank.mount_nonlinear_capsule(info["card"])
                elif info.get("is_compact_v2"):
                    t0 = time.perf_counter()
                    if self._live_dgb is not None:
                        self._live_dgb.add_card(info["card"])
                        self._live_dgb._rebuild_packed()
                        if self._live_dgb not in self.bank.dual_gate_banks:
                            self.bank.mount_dual_gate_bank(self._live_dgb)
                    us = (time.perf_counter() - t0) * 1e6
                elif kind == "doc_bundle":
                    for d in list(self.bank.dual_gate_banks):
                        if d.bank_id == card_id:
                            self.bank.unmount_dual_gate_bank(d)
                    us = self.bank.mount_doc_bundle(info["card"])
                elif kind in ("fact", "relay", "guard"):
                    us = self.bank.mount_fact(info["card"])
                elif kind == "corridor":
                    us = self.bank.mount_corridor(info["card"])
                else:
                    us = self.bank.mount_persona(info["card"])
                info["mounted"] = True
                info["mount_us"] = us
                return {"ok": True, "action": "mounted", "latency_us": round(us, 2), "state": self.get_state()}
            else:
                if info["kind"] == "doc_bundle":
                    t0 = time.perf_counter()
                    for d in list(self.bank.dual_gate_banks):
                        if d.bank_id == card_id:
                            self.bank.unmount_dual_gate_bank(d)
                    us = (time.perf_counter() - t0) * 1e6
                    for child in getattr(info.get("card"), "cards", []) or []:
                        self.last_hits.pop(getattr(child, "card_id", ""), None)
                    for hk in [k for k in self.last_hits if k.startswith(f"{card_id}_")]:
                        self.last_hits.pop(hk, None)
                else:
                    us = self.bank.unplug(card_id)
                info["mounted"] = False
                info["last_hit"] = 0.0
                self.last_hits.pop(card_id, None)
                self.last_unplug_us = us
                return {"ok": True, "action": "unplugged", "latency_us": round(us, 2), "state": self.get_state()}

    def unplug_all(self) -> Dict[str, Any]:
        with self.lock:
            us = self.bank.clear_all()
            if self._live_dgb is not None:
                self._live_dgb.clear()
            self.last_unplug_us = us
            self.last_hits.clear()
            for info in self.catalog.values():
                info["mounted"] = False
            return {"ok": True, "unplug_all_us": round(us, 2), "state": self.get_state()}

    def reset_chat(self) -> Dict[str, Any]:
        with self.lock:
            self.chat_history.clear()
            return {"ok": True, "state": self.get_state()}

    # ------------------------------------------------------------------------
    # TAB 1: 1 ms CLOSED-FORM FACT STAMPER (LEGACY BF16 OR v2.0 DUAL-GATE INT8!)
    # ------------------------------------------------------------------------

    def live_stamp(
        self,
        card_id: str,
        stem: str,
        old_word: str,
        new_word: str,
        mode: str = "chat",
        use_dual_gate: bool = False,
        entity: str = "",
        rel: str = "capital_city",
    ) -> Dict[str, Any]:
        with self.lock:
            stem = stem.strip()
            old_word = old_word.strip()
            new_word = new_word.strip()
            if not (stem and new_word):
                return {"error": "Both prompt stem and target value are required."}
            if len(stem) > 2048 or len(new_word) > 256 or len(old_word) > 256 or len(entity) > 256:
                return {"error": "Input field exceeds maximum length."}
            cid = card_id.strip()[:128] or f"LIVE_{int(time.time()) % 100000}"

            # v2.0 Dual-Gate INT8 Compact Mode (`G_ent ∩ G_rel`, ~1.8 KB on 0.5B / ~4.0 KB on 35B!)
            if use_dual_gate:
                self._ensure_v2_dual_gate_infra()
                if rel not in CONSOLE_REL_BANK:
                    rel = "capital_city"
                t_ext0 = time.perf_counter()
                l_set = set(self.stamp_layers)
                prompt_text = f"{_CHAT_CLOZE_PREFIX}{stem}" if mode == "chat" else stem
                q_ids = self._encode_chat(prompt_text) if mode == "chat" else self._encode_raw(stem)
                trajs = [
                    self._make_traj("stem", q_ids, record_h_last_layers=l_set, record_u_all_layers={self.obs_layer}),
                    self._make_traj("new_obj", self._encode_raw(f"The answer is {new_word}"), record_h_last_layers=l_set),
                ]
                if old_word:
                    trajs.append(self._make_traj("old_obj", self._encode_raw(f"The answer is {old_word}"), record_h_last_layers=l_set))
                self.eng.run_batch(trajs, tag="LIVE-V2-STAMP", verbose=False)
                extract_ms = (time.perf_counter() - t_ext0) * 1000.0
                tmap = {t.name: t for t in trajs}

                u_obs = F.normalize(tmap["stem"].u_all_map[self.obs_layer].float(), dim=-1, eps=1e-6)
                us, ue = _find_user_span(self.tok, q_ids)
                ent_str = entity.strip() or " ".join(stem.split()[-3:-1]) or stem
                e0, e1 = find_entity_span_indices(self.tok, q_ids, ent_str, search_start=us, search_end=ue)
                k_ent = u_obs[e1]
                extra_k = [F.normalize(u_obs[e0 : e1 + 1].mean(dim=0), dim=-1, eps=1e-6)] if e1 > e0 else []

                cands_new = [new_word, " " + new_word] if mode == "chat" else [" " + new_word, new_word]
                t_new_ids = self.eng.first_tid_set(cands_new) if self.model_key == "small_hf" else self._ad.first_tid_set(self.tok, cands_new)
                if not t_new_ids:
                    return {"error": f"Could not tokenize target word: {new_word!r}"}
                t_new = t_new_ids[0]
                t_old = int(tmap["stem"].logits_last.argmax().item())
                if t_new == t_old:
                    u_lm = F.normalize(self.eng.get_lm_head_row(t_new), dim=-1, eps=1e-6).to(self.gpu)
                else:
                    u_lm = F.normalize(self.eng.get_lm_head_row(t_new) - self.eng.get_lm_head_row(t_old), dim=-1, eps=1e-6).to(self.gpu)

                hc = tmap["stem"].h_last_map
                hn = tmap["new_obj"].h_last_map
                ho = tmap["old_obj"].h_last_map if old_word else None
                v_by_l = {}
                alpha_v2 = 0.72 if self.model_key == "small_hf" else 0.58
                for l in self.stamp_layers:
                    hcl = hc[l].float().mean(dim=0).to(self.gpu)
                    if ho is not None:
                        dh_u = F.normalize((hn[l].float() - ho[l].float()).mean(dim=0).to(self.gpu), dim=-1, eps=1e-6)
                        comb = F.normalize(0.45 * dh_u + 0.55 * u_lm, dim=-1, eps=1e-6)
                    else:
                        comb = u_lm
                    v_by_l[l] = comb * (alpha_v2 * float(hcl.norm().item()))

                act_s = self._default_corridor_stream()
                card, stamp_ms, _ = stamp_compact_corridor_cartridge(
                    card_id=cid, rel_name=rel, obs_layers=[self.obs_layer], inject_layers=self.stamp_layers,
                    k_ent=k_ent, M_obs=self._v2_M_obs, v_by_layer=v_by_l, hc_mult=self.hc_mult,
                    active_stream=act_s, gamma_ent=5.0, extra_ent_keys=extra_k, inject_span="last",
                    meta={"desc": f"[v2.0 Dual-Gate INT8] {ent_str} ({rel}) -> {new_word}"},
                )
                self._evict_existing_card(cid)
                t_m0 = time.perf_counter()
                assert self._live_dgb is not None
                self._live_dgb.add_card(card)
                self._live_dgb._rebuild_packed()
                if self._live_dgb not in self.bank.dual_gate_banks:
                    self.bank.mount_dual_gate_bank(self._live_dgb)
                mount_us = (time.perf_counter() - t_m0) * 1e6
                self.catalog[cid] = {
                    "card_id": cid, "kind": "fact", "card": card, "is_compact_v2": True,
                    "size_kb": card.size_kb(), "layers": card.inject_layers,
                    "desc": card.meta["desc"], "mounted": True, "mount_us": mount_us, "last_hit": 0.0,
                }
                return {
                    "ok": True, "engine": "v2_dual_gate_int8", "card_id": cid, "rel": rel, "entity": ent_str,
                    "stamp_ms": round(stamp_ms, 3), "extract_ms": round(extract_ms, 1),
                    "mount_us": round(mount_us, 2), "size_kb": card.size_kb(), "state": self.get_state(),
                }

            # Legacy Single-Key Fast Closed-Form FactCartridge (100% backward-compatible!)
            t_ext0 = time.perf_counter()
            l_set = set(self.stamp_layers)
            if mode == "chat":
                prompt_text = f"{_CHAT_CLOZE_PREFIX}{stem}"
                q_ids = self._encode_chat(prompt_text)
            else:
                q_ids = self._encode_raw(stem)

            trajs = [
                self._make_traj("stem", q_ids, record_h_last_layers=l_set),
                self._make_traj("new_obj", self._encode_raw(f"The answer is {new_word}"), record_h_last_layers=l_set),
            ]
            if old_word:
                trajs.append(self._make_traj("old_obj", self._encode_raw(f"The answer is {old_word}"), record_h_last_layers=l_set))
            self.eng.run_batch(trajs, tag="LIVE-STAMP-EXT", verbose=False)
            extract_ms = (time.perf_counter() - t_ext0) * 1000.0

            tmap = {t.name: t for t in trajs}
            hc = tmap["stem"].h_last_map
            hn = tmap["new_obj"].h_last_map
            ho = tmap["old_obj"].h_last_map if old_word else None

            cands_new = [new_word, " " + new_word] if mode == "chat" else [" " + new_word, new_word]
            t_new_ids = self.eng.first_tid_set(cands_new) if self.model_key == "small_hf" else self._ad.first_tid_set(self.tok, cands_new)
            if not t_new_ids:
                return {"error": f"Could not tokenize target word: {new_word!r}"}
            t_new = t_new_ids[0]
            if old_word:
                cands_old = [old_word, " " + old_word] if mode == "chat" else [" " + old_word, old_word]
                t_old_ids = self.eng.first_tid_set(cands_old) if self.model_key == "small_hf" else self._ad.first_tid_set(self.tok, cands_old)
                t_old = t_old_ids[0] if t_old_ids else int(tmap["stem"].logits_last.argmax().item())
            else:
                t_old = int(tmap["stem"].logits_last.argmax().item())

            if t_new == t_old:
                d_lm = self.eng.get_lm_head_row(t_new)
            else:
                d_lm = self.eng.get_lm_head_row(t_new) - self.eng.get_lm_head_row(t_old)
            u_lm = (d_lm / (d_lm.norm() + 1e-12)).to(self.gpu)

            k1_gpu = {l: hc[l].float().mean(dim=0).to(self.gpu) for l in self.stamp_layers}
            v_gpu = {}
            for l in self.stamp_layers:
                hcl = hc[l].float().to(self.gpu)
                if ho is not None:
                    dh = hn[l].float().to(self.gpu) - ho[l].float().to(self.gpu)
                    dh_u = dh / (dh.norm(dim=-1, keepdim=True) + 1e-12)
                    comb = 0.5 * dh_u + 0.5 * u_lm.unsqueeze(0)
                    comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
                else:
                    comb = u_lm.unsqueeze(0).expand_as(hcl)
                v_gpu[l] = comb * (self.stamp_alpha * hcl.norm(dim=-1, keepdim=True))

            card, stamp_ms = stamp_fact_cartridge(
                card_id=cid, layers=self.stamp_layers, k1_by_layer=k1_gpu, v_by_layer=v_gpu,
                M_by_layer=self.M_by_l, hc_mult=self.hc_mult, tau=self.stamp_tau, gamma=5.0,
                gate_mode="hard_deadzone", meta={"desc": f"[LIVE] {stem} -> {new_word} (was {old_word or 'auto'})"},
            )
            self._evict_existing_card(cid)
            mount_us = self.bank.mount_fact(card)
            self.catalog[cid] = {
                "card_id": cid, "kind": "fact", "card": card,
                "size_kb": card.size_kb_bf16(), "layers": card.layers,
                "desc": card.meta["desc"], "mounted": True, "mount_us": mount_us, "last_hit": 0.0,
            }
            return {
                "ok": True, "engine": "v1_single_key_bf16", "card_id": cid,
                "stamp_ms": round(stamp_ms, 3), "extract_ms": round(extract_ms, 1),
                "mount_us": round(mount_us, 2), "size_kb": card.size_kb_bf16(), "state": self.get_state(),
            }

    # ------------------------------------------------------------------------
    # TAB 2: LONG-DOCUMENT DOC-TO-CARTRIDGE (SINGLE-FORWARD TEMPLATE SIEVE!)
    # ------------------------------------------------------------------------

    def live_stamp_doc(self, bundle_id: str, doc_text: str, keep_top_k: int = 4) -> Dict[str, Any]:
        """Single-forward white-box Template Sieve (`Surprise × Deflection`) -> compact `DocMemoryBundle`!"""
        with self.lock:
            if self.model_key not in ("small_hf", "qwen4_35b"):
                return {
                    "error": (
                        f"Live Doc-to-Cartridge Template Sieve requires token-level CE "
                        f"(supported on small_hf and qwen4_35b; got {self.model_key})."
                    )
                }
            doc_text = doc_text.strip()
            if len(doc_text) < 40:
                return {"error": "Please paste a longer document (at least 2 sentences)."}
            if len(doc_text) > 262144:
                return {"error": "Document text exceeds the 256 KB live console limit."}
            keep_top_k = max(1, min(12, int(keep_top_k)))
            raw_bid = bundle_id.strip() or f"DOC_BUNDLE_{int(time.time()) % 10000}"
            bid = re.sub(r"[^A-Za-z0-9_.\-]", "_", raw_bid).strip("._-")[:128] or f"DOC_BUNDLE_{int(time.time()) % 10000}"
            self._ensure_v2_dual_gate_infra()
            t0 = time.perf_counter()

            # Split sentences cleanly (and chunk ultra-long punctuation-free blocks to guard VRAM)
            raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", doc_text) if len(s.strip()) >= 15 and not s.strip().startswith("#")]
            sents: List[str] = []
            for rs in raw_sents:
                if len(rs) <= 1500:
                    sents.append(rs)
                else:
                    for off in range(0, len(rs), 1500):
                        chunk = rs[off : off + 1500].strip()
                        if len(chunk) >= 15:
                            sents.append(chunk)
            if not sents:
                return {"error": "No valid declarative sentences found in document."}

            # Single-forward Template Sieve over document windows (<=512 tokens/window)
            sieve_layers = {self.obs_layer, self.sieve_layer}
            valid_sents: List[str] = []
            windows: List[Tuple[List[int], List[Tuple[int, int, int]]]] = []
            cur_ids: List[int] = []
            cur_spans: List[Tuple[int, int, int]] = []
            for s_txt in sents:
                s_ids = self._encode_raw((" " if cur_ids else "") + s_txt)
                if not s_ids:
                    continue
                if len(s_ids) > 480:
                    s_ids = s_ids[:480]
                sid = len(valid_sents)
                valid_sents.append(s_txt)
                if cur_ids and len(cur_ids) + len(s_ids) > 480:
                    windows.append((cur_ids, cur_spans))
                    cur_ids, cur_spans = [], []
                ts = len(cur_ids)
                cur_ids.extend(s_ids)
                cur_spans.append((sid, ts, len(cur_ids)))
            sents = valid_sents
            if cur_ids:
                windows.append((cur_ids, cur_spans))
            if not windows:
                return {"error": "Document produced zero tokens after tokenization."}

            w_trajs = [
                self._make_traj(f"dw|{wi}", w_ids, record_u_all_layers=sieve_layers, record_token_ce=True)
                for wi, (w_ids, _) in enumerate(windows)
            ]
            self.eng.run_batch(w_trajs, tag="CONSOLE-DOC-SIEVE", verbose=False)

            l_deep_means: List[torch.Tensor] = []
            surp_arr = np.zeros((len(sents),), dtype=np.float32)
            sent_ids_map: Dict[int, List[int]] = {}
            sent_ce_map: Dict[int, np.ndarray] = {}
            for (w_ids, spans), tr in zip(windows, w_trajs):
                ce_w = tr.token_ce.numpy() if tr.token_ce is not None else np.zeros((0,), dtype=np.float32)
                u_deep = tr.u_all_map[self.sieve_layer].float()
                for sid, ts, te in spans:
                    s_ce = np.zeros((max(1, te - ts),), dtype=np.float32)
                    for li_loc, gi in enumerate(range(ts, te)):
                        if gi > 0 and (gi - 1) < len(ce_w):
                            s_ce[li_loc] = float(ce_w[gi - 1])
                    k_top = min(3, len(s_ce))
                    surp_arr[sid] = float(np.mean(np.sort(s_ce)[-k_top:]))
                    l_deep_means.append(F.normalize(u_deep[ts:te].mean(dim=0), dim=-1, eps=1e-6))
                    sent_ids_map[sid] = w_ids[ts:te]
                    sent_ce_map[sid] = s_ce

            H_deep = torch.stack(l_deep_means, dim=0)
            mu_doc = F.normalize(H_deep.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
            defl_arr = (1.0 - (H_deep * mu_doc).sum(dim=-1)).clamp_min(0.0).numpy()
            joint_arr = surp_arr * defl_arr

            k_keep = max(1, min(int(keep_top_k), len(sents)))
            kept_sids = sorted(np.argsort(joint_arr)[-k_keep:].tolist())

            # Re-encode ONLY the K surviving sentences cleanly in chat space & apply G_rel confidence gate!
            re_trajs = [
                self._make_traj(f"dre|{sid}", self._encode_chat(sents[sid]), record_u_all_layers={self.obs_layer}, record_h_last_layers=set(self.stamp_layers))
                for sid in kept_sids
            ]
            self.eng.run_batch(re_trajs, tag="CONSOLE-DOC-PRESS", verbose=False)
            rm = {t.name: t for t in re_trajs}

            rel_keys = list(CONSOLE_REL_BANK.keys())
            rel_comb_th = 0.65
            rel_seq_th = 0.45 if self.model_key == "small_hf" else 0.50
            scored_cands: List[Tuple[int, int, float, float, torch.Tensor, Any]] = []
            for sid in kept_sids:
                tr_s = rm[f"dre|{sid}"]
                u_s = F.normalize(tr_s.u_all_map[self.obs_layer].float(), dim=-1, eps=1e-6).to(self.gpu)
                vc_s = F.normalize(u_s - self._v2_mu_obs.to(self.gpu), dim=-1, eps=1e-6)
                vseq_s = F.normalize(u_s.mean(dim=0, keepdim=True) - self._v2_mu_obs.to(self.gpu), dim=-1, eps=1e-6)
                with torch.no_grad():
                    p_tok = torch.sigmoid(self._v2_rel_head.forward_tok(vc_s)).max(dim=0).values
                    p_seq = torch.sigmoid(self._v2_rel_head.forward_seq(vseq_s))[0]
                    p_comb = 0.5 * p_seq + 0.5 * p_tok
                    best_ri = int(p_comb.argmax().item())
                    best_p_comb = float(p_comb[best_ri].item())
                    best_p_seq = float(p_seq[best_ri].item())
                scored_cands.append((sid, best_ri, best_p_comb, best_p_seq, u_s, tr_s))

            accepted = [c for c in scored_cands if c[2] >= rel_comb_th and c[3] >= rel_seq_th]
            if not accepted:
                accepted = [max(scored_cands, key=lambda c: c[2])]

            act_s = self._default_corridor_stream()
            pressed_cards: List[CompactCorridorCartridge] = []
            extracted_log: List[Dict[str, Any]] = []
            for sid, best_ri, best_p_comb, best_p_seq, u_s, tr_s in accepted:
                pred_rel = rel_keys[best_ri]
                ent_str, tgt_word = _extract_entity_and_target_whitebox(self.tok, sents[sid], sent_ids_map[sid], sent_ce_map[sid])
                us, ue = _find_user_span(self.tok, tr_s.ids)
                e0, e1 = find_entity_span_indices(self.tok, tr_s.ids, ent_str, search_start=us, search_end=ue)
                k_ent = u_s[e1].cpu()
                extra_k = [F.normalize(u_s[e0 : e1 + 1].mean(dim=0), dim=-1, eps=1e-6).cpu()] if e1 > e0 else []

                t_new_ids = self.eng.first_tid_set([tgt_word, " " + tgt_word]) if self.model_key == "small_hf" else self._ad.first_tid_set(self.tok, [tgt_word, " " + tgt_word])
                t_new = t_new_ids[0] if t_new_ids else 0
                u_lm = F.normalize(self.eng.get_lm_head_row(t_new), dim=-1, eps=1e-6).to(self.gpu)
                alpha_doc = 0.72 if self.model_key == "small_hf" else 0.55
                v_by_l = {l: u_lm * (alpha_doc * float(tr_s.h_last_map[l].float().mean(dim=0).norm().item())) for l in self.stamp_layers}
                c_doc, _, _ = stamp_compact_corridor_cartridge(
                    card_id=f"{bid}_S{sid}", rel_name=pred_rel, obs_layers=[self.obs_layer], inject_layers=self.stamp_layers,
                    k_ent=k_ent, M_obs=self._v2_M_obs, v_by_layer=v_by_l, hc_mult=self.hc_mult, active_stream=act_s,
                    gamma_ent=5.0, extra_ent_keys=extra_k, inject_span="last",
                )
                pressed_cards.append(c_doc)
                extracted_log.append({
                    "sid": sid, "entity": ent_str, "relation": pred_rel, "target": tgt_word,
                    "sieve_score": round(float(joint_arr[sid]), 3),
                    "rel_prob": round(best_p_comb, 3),
                    "sentence": sents[sid][:120],
                })

            filtered_pct = round(100.0 * (1.0 - len(pressed_cards) / float(max(1, len(sents)))), 1)
            dgb_doc = DualClusterGateBank(
                obs_layers=[self.obs_layer], rel_head=self._v2_rel_head, mu=self._v2_mu_obs, device=self.gpu,
                ent_mode="gedit", th_ent=self._v2_th_ent, gamma_ent=5.0, margin_dom=0.45, th_rel=0.48,
                th_rel_seq=0.22, prox_win=32, binary_fire=True, max_gain=1.0,
                decode_decay=(), bank_id=bid,
            )
            dgb_doc.add_cards_bulk(pressed_cards)
            bundle = DocMemoryBundle.from_gate_bank(bid, dgb_doc)
            with tempfile.TemporaryDirectory() as td:
                disk_bytes = bundle.save(Path(td) / "bundle.pt")

            self._evict_existing_card(bid)
            mount_us = self.bank.mount_doc_bundle(bundle)
            raw_bytes = len(doc_text.encode("utf-8"))
            raw_kb = round(raw_bytes / 1024.0, 2)
            bundle_kb = round(disk_bytes / 1024.0, 2)
            payload_kb = bundle.payload_kb()
            comp_x = round(raw_bytes / float(max(1, disk_bytes)), 2)

            self.catalog[bid] = {
                "card_id": bid, "kind": "doc_bundle", "card": bundle,
                "size_kb": bundle_kb, "layers": list(self.stamp_layers),
                "desc": f"[LIVE DocBundle] {len(pressed_cards)} cards ({bundle_kb} KB disk / {payload_kb} KB payload, filtered {filtered_pct}%)",
                "mounted": True, "mount_us": mount_us, "last_hit": 0.0,
            }
            return {
                "ok": True, "bundle_id": bid, "raw_kb": raw_kb, "bundle_disk_kb": bundle_kb,
                "bundle_payload_kb": payload_kb, "compression_vs_raw_x": comp_x,
                "n_sentences": len(sents), "sieve_kept": len(kept_sids),
                "kept_sentences": len(pressed_cards), "filtered_out_pct": filtered_pct,
                "elapsed_sec": round(time.perf_counter() - t0, 2), "mount_us": round(mount_us, 1),
                "extracted": extracted_log, "state": self.get_state(),
            }

    # ------------------------------------------------------------------------
    # TAB 3: MID-LAYER NONLINEAR SiLU PERSONA / RULE CAPSULE LIVE FORGER!
    # ------------------------------------------------------------------------

    def live_stamp_capsule(
        self,
        card_id: str,
        qa_pairs: List[Tuple[str, str]],
        kind: str = "persona",
        rank: int = 4,
        steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Train a mid-layer low-rank nonlinear `SiLU` capsule live (base weights 100% frozen!) & mount it!"""
        with self.lock:
            clean_pairs = [
                (str(q).strip()[:2048], str(a).strip()[:2048])
                for q, a in qa_pairs
                if str(q).strip() and str(a).strip()
            ][:32]
            if not clean_pairs:
                return {"error": "Provide at least 1 (question, target reply) example pair."}
            raw_cid = card_id.strip() or f"LIVE_CAP_{int(time.time()) % 10000}"
            cid = re.sub(r"[^A-Za-z0-9_.\-]", "_", raw_cid).strip("._-")[:128] or f"LIVE_CAP_{int(time.time()) % 10000}"
            rank = max(2, min(8, int(rank)))

            if self.model_key == "small_hf":
                n_steps = max(1, min(60, int(steps) if steps is not None else 24))
                cap, tstats = train_nonlinear_capsule_hf(
                    self.eng.model, self.tok, cid, clean_pairs, rank=rank, steps=n_steps,
                )
            elif self.model_key == "qwen4_35b":
                n_steps = max(1, min(25, int(steps) if steps is not None else 12))
                cap, tstats = train_nonlinear_capsule_qwen4(
                    self.eng, cid, clean_pairs, cap_layers=(18, 20, 22, 24, 26, 28),
                    rank=rank, max_steps=n_steps, min_steps=min(8, n_steps), verbose=True,
                )
            else:
                return {"error": f"Live Nonlinear Capsule training currently supports small_hf & qwen4_35b (got {self.model_key})."}

            self._evict_existing_card(cid)
            mount_us = self.bank.mount_nonlinear_capsule(cap)
            cat_kind = kind if kind in ("persona", "mode", "guard") else "persona"
            self.catalog[cid] = {
                "card_id": cid, "kind": cat_kind, "card": cap, "is_nonlinear": True,
                "size_kb": cap.size_kb_bf16(), "layers": list(cap.layers),
                "desc": f"[LIVE v2.0 Nonlinear SiLU r={cap.rank}] {len(clean_pairs)} pairs -> {cap.size_kb_bf16()} KB BF16 / {cap.size_kb_int8()} KB INT8",
                "mounted": True, "mount_us": mount_us, "last_hit": 0.0,
            }
            return {
                "ok": True, "card_id": cid, "kind": cat_kind,
                "size_kb_bf16": cap.size_kb_bf16(), "size_kb_int8": cap.size_kb_int8(),
                "train_sec": tstats["train_sec"], "steps_run": tstats["steps_run"],
                "final_ce": tstats["final_ce"], "layers": list(cap.layers),
                "mount_us": round(mount_us, 1), "state": self.get_state(),
            }

    def compare_prompt(self, prompt: str, mode: str = "chat", max_new_tokens: int = 48) -> Dict[str, Any]:
        with self.lock:
            prompt = prompt.strip()
            if not prompt:
                return {"error": "Empty prompt."}
            if len(prompt) > 16384:
                return {"error": "Prompt exceeds 16 KB limit."}
            max_new_tokens = max(1, min(256, int(max_new_tokens)))
            ids = self._encode_chat(prompt) if mode == "chat" else self._encode_raw(prompt)

            t_base = self._make_traj("base", ids, bank=None)
            t_plug = self._make_traj("plug", ids, bank=self.bank.fork_session())
            res = self.eng.generate_lockstep([t_base, t_plug], max_new_tokens=max_new_tokens, rep_penalty=1.06, tag="CONSOLE-CMP", verbose=False)
            rmap = {r["name"]: r for r in res}
            rb, rp = rmap["base"], rmap["plug"]

            lg_b, lg_p = rb["first_logits"], rp["first_logits"]
            kl = _kl_p_q(lg_b, lg_p) if self.model_key == "small_hf" else self._ad.kl_p_q(lg_b, lg_p)
            max_diff = float((lg_b - lg_p).abs().max().item())
            self.last_hits = dict(rp.get("all_hits", rp.get("prefill_hits", {})))

            return {
                "ok": True, "prompt": prompt, "mode": mode, "system_prompt": "",
                "base_text": rb["text"], "plugged_text": rp["text"],
                "base_top5": _topk_tokens(lg_b, self.tok, 5) if self.model_key == "small_hf" else self._ad.topk_tokens(lg_b, self.tok, 5),
                "plugged_top5": _topk_tokens(lg_p, self.tok, 5) if self.model_key == "small_hf" else self._ad.topk_tokens(lg_p, self.tok, 5),
                "kl_divergence": round(kl, 6), "max_logit_diff": round(max_diff, 6),
                "fired_cards": self.last_hits, "state": self.get_state(),
            }

    def chat_turn(self, user_msg: str, max_new_tokens: int = 64, isolate_unplugged: bool = True) -> Dict[str, Any]:
        """Zero-System-Prompt (`system_prompt=""`) provenance-tracked multi-turn chat with instant unplug!"""
        with self.lock:
            user_msg = user_msg.strip()
            if not user_msg:
                return {"error": "Empty message."}
            if len(user_msg) > 16384:
                return {"error": "Message exceeds 16 KB limit."}
            max_new_tokens = max(1, min(256, int(max_new_tokens)))
            active_ids = self._active_mounted_ids()
            user_entry = {"role": "user", "content": user_msg, "mounted_cards": []}
            msgs_for_model = build_provenance_aware_messages(
                list(self.chat_history) + [user_entry],
                active_card_ids=active_ids,
                isolate_unplugged_turns=bool(isolate_unplugged),
            )
            ids = self._encode_messages(msgs_for_model)
            tr = self._make_traj("chat", ids, bank=self.bank.fork_session())
            res = self.eng.generate_lockstep([tr], max_new_tokens=max_new_tokens, rep_penalty=1.06, tag="CONSOLE-CHAT", verbose=False)[0]
            reply = res["text"]
            self.last_hits = dict(res.get("all_hits", res.get("prefill_hits", {})))
            self.chat_history.append(user_entry)
            self.chat_history.append({"role": "assistant", "content": reply, "mounted_cards": active_ids})
            return {
                "ok": True, "reply": reply, "fired_cards": self.last_hits,
                "active_cards": active_ids, "isolate_unplugged": bool(isolate_unplugged),
                "state": self.get_state(),
            }


_MAX_BODY_BYTES = 512 * 1024  # 512 KB cap against local DoS
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def make_handler(backend: ConsoleBackend):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, data: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _host_is_local(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip()
            if not host_hdr or any(ch in host_hdr for ch in ("@", "/", "\\", "?", "#")) or any(ch.isspace() for ch in host_hdr):
                return False
            try:
                parsed = urlparse(f"http://{host_hdr}")
                if parsed.username is not None or parsed.password is not None or parsed.path or parsed.query or parsed.fragment:
                    return False
                hostname = (parsed.hostname or "").lower()
                srv_port = int(self.server.server_address[1])
                eff_port = parsed.port if parsed.port is not None else 80
            except ValueError:
                return False
            return (hostname in _LOCAL_HOSTS) and (eff_port == srv_port)

        def _check_post_security(self) -> Optional[str]:
            """Block cross-site CSRF (`no-cors` / `text/plain`), cross-port Origin, userinfo/path tricks, and DNS-rebinding POSTs."""
            if not self._host_is_local():
                return "Forbidden Host header (local loopback & bound port only)."
            sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sfs and sfs not in ("same-origin", "none"):
                return f"Forbidden cross-site request (Sec-Fetch-Site={sfs})."
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                if any(ch in origin for ch in ("@", "\\", "?", "#")) or any(ch.isspace() for ch in origin):
                    return f"Forbidden Origin: {origin}"
                try:
                    po = urlparse(origin)
                    if po.username is not None or po.password is not None or po.path or po.query or po.fragment:
                        return f"Forbidden Origin: {origin}"
                    ohost = (po.hostname or "").lower()
                    eff_port = po.port if po.port is not None else (443 if po.scheme == "https" else 80)
                except ValueError:
                    return f"Malformed Origin header: {origin}"
                srv_port = int(self.server.server_address[1])
                if po.scheme != "http" or ohost not in _LOCAL_HOSTS or eff_port != srv_port:
                    return f"Forbidden Origin: {origin}"
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return "Content-Type must be application/json."
            return None

        def do_GET(self) -> None:
            if not self._host_is_local():
                self._send_json({"error": "Forbidden Host header."}, 403)
                return
            if self.path in ("/", "/index.html"):
                html = (CONSOLE_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/state":
                sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if sfs and sfs not in ("same-origin", "none"):
                    self._send_json({"error": f"Forbidden cross-site request (Sec-Fetch-Site={sfs})."}, 403)
                    return
                self._send_json(backend.get_state())
            else:
                self._send_json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            sec_err = self._check_post_security()
            if sec_err is not None:
                self._send_json({"error": sec_err}, 403)
                return
            try:
                raw_ln = self.headers.get("Content-Length", "0")
                try:
                    ln = int(raw_ln)
                except ValueError:
                    self._send_json({"error": "Invalid Content-Length header."}, 400)
                    return
                if ln < 0:
                    self._send_json({"error": "Negative Content-Length header."}, 400)
                    return
                if ln > _MAX_BODY_BYTES:
                    self._send_json({"error": f"Request body exceeds {_MAX_BODY_BYTES // 1024} KB limit."}, 413)
                    return
                try:
                    body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                except (UnicodeDecodeError, json.JSONDecodeError) as je:
                    self._send_json({"error": f"Invalid JSON body: {je}"}, 400)
                    return
                if not isinstance(body, dict):
                    self._send_json({"error": "JSON body must be an object."}, 400)
                    return

                def _req_int(key: str, default: int) -> int:
                    v = body.get(key, default)
                    if v is None or isinstance(v, bool):
                        raise ValueError(f"Field '{key}' must be an integer.")
                    return int(v)

                def _req_bool(key: str, default: bool) -> bool:
                    v = body.get(key, default)
                    if isinstance(v, bool):
                        return v
                    if isinstance(v, str):
                        vl = v.strip().lower()
                        if vl in ("true", "1", "yes"):
                            return True
                        if vl in ("false", "0", "no", ""):
                            return False
                    raise ValueError(f"Field '{key}' must be a boolean.")

                if self.path == "/api/toggle":
                    res = backend.toggle_card(str(body.get("card_id", "")), _req_bool("mount", True))
                elif self.path == "/api/unplug_all":
                    res = backend.unplug_all()
                elif self.path == "/api/reset_chat":
                    res = backend.reset_chat()
                elif self.path == "/api/stamp":
                    res = backend.live_stamp(
                        str(body.get("card_id", "")),
                        str(body.get("stem", "")),
                        str(body.get("old_word", "")),
                        str(body.get("new_word", "")),
                        str(body.get("mode", "chat")),
                        use_dual_gate=_req_bool("use_dual_gate", False),
                        entity=str(body.get("entity", "")),
                        rel=str(body.get("rel", "capital_city")),
                    )
                elif self.path == "/api/stamp_doc":
                    res = backend.live_stamp_doc(
                        str(body.get("bundle_id", "")),
                        str(body.get("doc_text", "")),
                        keep_top_k=_req_int("keep_top_k", 3),
                    )
                elif self.path == "/api/stamp_capsule":
                    raw_pairs = body.get("pairs", [])
                    if not isinstance(raw_pairs, list):
                        self._send_json({"error": "Field 'pairs' must be a JSON list."}, 400)
                        return
                    qa_pairs = []
                    for item in raw_pairs:
                        if isinstance(item, dict):
                            qa_pairs.append((str(item.get("q", "")), str(item.get("a", ""))))
                        elif isinstance(item, (list, tuple)) and len(item) >= 2:
                            qa_pairs.append((str(item[0]), str(item[1])))
                    steps_raw = body.get("steps")
                    steps_val = None if steps_raw is None else _req_int("steps", 24)
                    res = backend.live_stamp_capsule(
                        str(body.get("card_id", "")),
                        qa_pairs=qa_pairs,
                        kind=str(body.get("kind", "persona")),
                        rank=_req_int("rank", 4),
                        steps=steps_val,
                    )
                elif self.path == "/api/compare":
                    res = backend.compare_prompt(
                        str(body.get("prompt", "")),
                        str(body.get("mode", "chat")),
                        _req_int("max_new_tokens", 48),
                    )
                elif self.path == "/api/chat":
                    res = backend.chat_turn(
                        str(body.get("message", "")),
                        _req_int("max_new_tokens", 64),
                        isolate_unplugged=_req_bool("isolate_unplugged", True),
                    )
                else:
                    self._send_json({"error": f"Unknown endpoint {self.path}"}, 404)
                    return
                status_code = 400 if (isinstance(res, dict) and "error" in res and not res.get("ok")) else 200
                self._send_json(res, status_code)
            except (ValueError, TypeError) as ve:
                self._send_json({"error": f"Bad request parameter: {ve}"}, 400)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuralCartridge v2.0 3-in-1 Interactive Local Hot-Plug Console")
    ap.add_argument("--model", choices=["small_hf", "qwen4_35b", "v41_748b", "qwen38_27b"], default="small_hf")
    ap.add_argument("--hf-model", default=os.environ.get("NEURAL_CARTRIDGE_SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    backend = ConsoleBackend(args.model, hf_model=args.hf_model)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    print(f"\n>>> NeuralCartridge v2.0 3-in-1 Console LIVE at http://{args.host}:{args.port}  [{backend.display_name}] <<<\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        backend.eng.close()


if __name__ == "__main__":
    main()
