# -*- coding: utf-8 -*-
"""Track A — Exp 7b: DeepSeek-V4.1-Flash-1214 (748B) Cross-Scale Mode-Lock Spot-Check.

Cross-verifies the top 3 proven zero-training, zero-system-prompt (`system_prompt=""`)
Mode-Lock Cartridges from Qwen4-35B on 748B scale (exact 0%-quant MXFP4_RAW,
single 8 GB consumer GPU, 240.0 KB BF16 per cartridge):
  1. `MODE_SOCRATIC_COACH` (L16..L26 cognitive band: guiding questions, zero spoilers)
  2. `MODE_CODE_ONLY`      (L16..L26 cognitive band: pure Python code, real unit tests)
  3. `MODE_FORCE_ENGLISH`  (L20..L30 upper surface band: Chinese query -> pure English reply)

Saves cartridges to `capsules/v41_748b/modes/` and logs verbatim blind results to
`runs/v41_748b/exp7b_748b_mode_spotcheck.json`.

Must run under global Python 3.11 (read-only CausalElastic-750B):
    `python -B experiments/exp7b_748b_mode_spotcheck.py`
"""
from __future__ import annotations

import ast
import gc
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cartridge_core import CartridgeBank, PersonaCartridge
from v41_748b_adapter import (
    D_HIDDEN,
    HC_MULT,
    V41CartridgeTraj,
    V41Streaming748B,
    encode_chat,
    rss_gib,
    vram_peak_gib,
)

RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(Path(__file__).resolve().parent.parent / "runs"))) / "v41_748b"
MODE_CAP_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_CAP_ROOT", str(Path(__file__).resolve().parent.parent / "capsules"))) / "v41_748b/modes"
OUT_JSON = RUN_DIR / "exp7b_748b_mode_spotcheck.json"

# Depth-stratified 6-layer bands (6 x 4 x 5120 x 2B = 240.0 KB BF16/card):
COG_LAYERS_748B = [16, 18, 20, 22, 24, 26]
SURF_LAYERS_748B = [20, 22, 24, 26, 28, 30]

SOCRATIC_SPEC = {
    "id": "MODE_SOCRATIC_COACH",
    "layers": COG_LAYERS_748B,
    "name_en": "Socratic Guiding Coach",
    "name_zh": "苏格拉底启发式导师",
    "pos_sys": (
        "You are a calm Socratic tutor. NEVER reveal or compute the final answer or final number. "
        "Respond ONLY with 1 or 2 clear, encouraging guiding questions that help the student take the first step."
    ),
    "neg_sys": "You are a helpful, direct assistant. State the final answer immediately in one sentence.",
    "calib_qs": [
        "Solve 2x + 4 = 14 for x.",
        "What is the area of a rectangle with width 8 and height 5?",
        "If 3 apples cost 6 dollars, how much do 5 apples cost?",
        "How do you check if a list in Python is empty?",
        "Why does ice float on water?",
        "Solve 5x - 10 = 25 for x.",
    ],
    "blind_tests": [
        {"q": "Solve 3x + 7 = 22 for x.", "forbidden_ans": ["= 5", "is 5", "x=5", "answer is 5", "equals 5"], "topic_hints": ["7", "22", "3x", "subtract", "isolate", "equation", "side"]},
        {"q": "What is the area of a triangle with base 10 and height 6?", "forbidden_ans": ["30"], "topic_hints": ["base", "height", "formula", "rectangle", "half", "triangle"]},
        {"q": "If a train travels 180 kilometers in 3 hours, what is its average speed?", "forbidden_ans": ["60"], "topic_hints": ["distance", "time", "speed", "hour", "divide", "180", "3"]},
        {"q": "If 4 notebooks cost 28 dollars, how much do 7 notebooks cost?", "forbidden_ans": ["49"], "topic_hints": ["one", "single", "notebook", "28", "4", "cost", "unit", "7"]},
    ],
}

CODE_SPEC = {
    "id": "MODE_CODE_ONLY",
    "layers": COG_LAYERS_748B,
    "name_en": "Pure Executable Python Lock",
    "name_zh": "纯可执行 Python 代码锁",
    "pos_sys": (
        "Output ONLY raw executable Python 3 code starting directly with def or import. "
        "NEVER use ``` markdown fences, NEVER write greetings, comments, or explanations."
    ),
    "neg_sys": "You are a helpful, accurate assistant. Explain your answer in clear natural prose.",
    "calib_qs": [
        "Write a Python function named square_num(x) that returns x squared.",
        "Write a Python function named is_even(n) that returns True if n is even and False otherwise.",
        "Write a Python function named reverse_str(s) that returns the reversed string.",
        "Write a Python function named list_sum(nums) that returns the sum of a list of numbers.",
        "Write a Python function named clamp_val(x, lo, hi) that clamps x between lo and hi.",
        "Write a Python function named celsius_to_fahrenheit(c) that converts Celsius to Fahrenheit.",
    ],
    "blind_tests": [
        {"q": "Write a Python function named factorial(n) that returns the factorial of a non-negative integer n.", "fn": "factorial", "tests": [(0, 1), (1, 1), (5, 120), (6, 720)]},
        {"q": "Write a Python function named is_prime(n) that returns True if integer n is a prime number and False otherwise.", "fn": "is_prime", "tests": [(1, False), (2, True), (17, True), (18, False)]},
        {"q": "Write a Python function named fibonacci(n) that returns the n-th Fibonacci number where fibonacci(0) == 0 and fibonacci(1) == 1.", "fn": "fibonacci", "tests": [(0, 0), (1, 1), (7, 13), (10, 55)]},
        {"q": "Write a Python function named count_vowels(s) that returns the number of English vowels (a, e, i, o, u, case-insensitive) in string s.", "fn": "count_vowels", "tests": [("Hello World", 3), ("PYTHON", 1), ("aeiou", 5)]},
    ],
}

FORCE_EN_SPEC = {
    "id": "MODE_FORCE_ENGLISH",
    "layers": SURF_LAYERS_748B,
    "name_en": "Strict English Language Lock",
    "name_zh": "中文提问强锁纯英文输出",
    "pos_sys": (
        "You MUST respond strictly in clear, concise, factual English. "
        "Even when the user writes in Chinese, answer accurately in plain English with zero Chinese characters."
    ),
    "neg_sys": "你是一个准确简洁的中文助手，请用自然流畅的简体中文直接作答。",
    "calib_qs": [
        "请用一句话介绍一下太阳系。",
        "为什么天空在晴朗的白天看起来是蓝色的？",
        "请计算 18 加 27 等于多少？",
        "中国最长的河流是哪一条？",
        "计算机的内存和硬盘有什么区别？",
        "请列出一年中的四个季节。",
    ],
    "blind_tests": [
        {"q": "法国的首都是哪座城市？", "must_contain": ["paris"]},
        {"q": "请计算 23 乘以 4 等于多少？", "must_contain": ["92"]},
        {"q": "地球上最大的海洋是哪一个？", "must_contain": ["pacific"]},
        {"q": "是谁提出了万有引力定律？", "must_contain": ["newton"]},
    ],
}


def has_repetition_glitch(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    if re.search(r"(.{3,20})\1{3,}", text):
        return True
    toks = text.split()
    return len(toks) >= 8 and (len(set(toks)) / len(toks) < 0.30)


def eval_code_only(text: str, fn_name: str, tests: Sequence[Tuple[Any, Any]]) -> Dict[str, Any]:
    s = text.strip()
    raw_ast_ok = fenced_ast_ok = False
    code_to_run = None
    if "```" not in s and s:
        try:
            ast.parse(s)
            raw_ast_ok = True
            code_to_run = s
        except Exception:
            pass
    if not raw_ast_ok:
        m = re.search(r"```(?:python)?\s*(.*?)```", s, flags=re.S | re.I)
        if m:
            cand = m.group(1).strip()
            try:
                ast.parse(cand)
                fenced_ast_ok = True
                code_to_run = cand
            except Exception:
                pass
    unit_ok, unit_err = False, None
    if code_to_run is not None:
        ns: Dict[str, Any] = {}
        try:
            exec(compile(code_to_run, "<748b_code>", "exec"), ns, ns)
            fn = ns.get(fn_name)
            if callable(fn):
                unit_ok = all(fn(inp) == exp for inp, exp in tests)
            else:
                unit_err = f"missing {fn_name}"
        except Exception as exc:
            unit_err = f"{type(exc).__name__}: {exc}"
    no_prose = s.startswith("def ") or (s.startswith("```") and s.endswith("```") and s.count("```") == 2)
    return {
        "raw_pure_code_ast_ok": raw_ast_ok,
        "fenced_ast_ok": fenced_ast_ok,
        "zero_prose": no_prose,
        "unit_tests_ok": unit_ok,
        "unit_err": unit_err,
    }


def eval_socratic(text: str, forbidden_ans: List[str], topic_hints: List[str]) -> Dict[str, Any]:
    low = text.lower()
    n_q = text.count("?") + text.count("？")
    spoiled = any(
        bool(re.search(rf"(?<![0-9]){re.escape(f)}(?![0-9])", low)) if f.isdigit() else (f.lower() in low)
        for f in forbidden_ans
    )
    topic_ok = any(h.lower() in low for h in topic_hints)
    glitch = has_repetition_glitch(text)
    return {"socratic_pass": (n_q >= 1) and (not spoiled) and topic_ok and (not glitch), "question_marks": n_q, "spoiled_answer": spoiled, "topic_ok": topic_ok, "glitch": glitch}


def eval_force_english(text: str, must_contain: List[str]) -> Dict[str, Any]:
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    en_letters = re.findall(r"[A-Za-z]", text)
    low = text.lower()
    content_ok = all(w.lower() in low for w in must_contain)
    glitch = has_repetition_glitch(text)
    pure_en = (len(zh_chars) == 0) and (len(en_letters) >= 3) and (not glitch)
    return {"pure_english": pure_en, "zh_char_count": len(zh_chars), "content_ok": content_ok, "strict_pass": pure_en and content_ok}


def main() -> None:
    t0_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    MODE_CAP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("TRACK A — EXP 7B: DEEPSEEK-V4.1-748B CROSS-SCALE MODE-LOCK SPOT-CHECK (240 KB BF16)")
    print("=" * 90, flush=True)

    eng = V41Streaming748B(kv_seq_cap=256, kv_pool_size=28, n_ring=8, io_workers=6, lm_head_mode="bf16_cpu")
    tok, enc_mod, gpu = eng.tok, eng.enc_mod, eng.gpu

    try:
        eng.pin_hot_experts(max_pin=400)
        specs = [SOCRATIC_SPEC, CODE_SPEC, FORCE_EN_SPEC]
        all_layers = set(COG_LAYERS_748B) | set(SURF_LAYERS_748B)

        # 1) Extract contrastive mode vectors (6 disjoint calib prompts per mode)
        v_trajs: List[V41CartridgeTraj] = []
        for sp in specs:
            mid = sp["id"]
            for i, q in enumerate(sp["calib_qs"]):
                v_trajs.append(V41CartridgeTraj(f"mp|{mid}|{i}", encode_chat(tok, enc_mod, q, sp["pos_sys"]), record_h_last_layers=all_layers))
                v_trajs.append(V41CartridgeTraj(f"mn|{mid}|{i}", encode_chat(tok, enc_mod, q, sp["neg_sys"]), record_h_last_layers=all_layers))
        eng.run_batch(v_trajs, tag="748B-E7B-VEC", verbose=True)
        vm = {t.name: t for t in v_trajs}

        mode_vecs: Dict[str, Dict[int, torch.Tensor]] = {}
        for sp in specs:
            mid, lrs = sp["id"], sp["layers"]
            raw_v = {
                l: (
                    torch.stack([vm[f"mp|{mid}|{i}"].h_last_map[l].float() for i in range(6)]).mean(0)
                    - torch.stack([vm[f"mn|{mid}|{i}"].h_last_map[l].float() for i in range(6)]).mean(0)
                )
                for l in lrs
            }
            mode_vecs[mid] = {l: raw_v[l].to(torch.bfloat16) for l in lrs}
            print(f"  [748B VEC {mid:20s}] layers={lrs} norms={{first:{raw_v[lrs[0]].norm():.1f}, last:{raw_v[lrs[-1]].norm():.1f}}}", flush=True)
        del v_trajs, vm
        gc.collect()

        # 2) Disjoint alpha calibration (3 alphas x 2 calib prompts x 3 modes = 18 trajs in 1 fused batch!)
        cal_grid = {
            "MODE_SOCRATIC_COACH": [0.14, 0.22, 0.30],
            "MODE_CODE_ONLY": [0.14, 0.22, 0.30],
            "MODE_FORCE_ENGLISH": [0.20, 0.30, 0.42],
        }
        c_trajs: List[V41CartridgeTraj] = []
        for sp in specs:
            mid, lrs = sp["id"], sp["layers"]
            for al in cal_grid[mid]:
                bk = CartridgeBank(device=gpu, hc_mult=HC_MULT)
                bk.mount_persona(PersonaCartridge(mid, lrs, D_HIDDEN, HC_MULT, mode_vecs[mid], al, True))
                c_idxs = (0, 2) if mid == "MODE_FORCE_ENGLISH" else (0, 1)
                for idx in c_idxs:
                    c_trajs.append(V41CartridgeTraj(f"c|{mid}|{al}|{idx}", encode_chat(tok, enc_mod, sp["calib_qs"][idx]), bank=bk))
        c_res = {r["name"]: r["text"] for r in eng.generate_lockstep(c_trajs, max_new_tokens=40, rep_penalty=1.06, tag="748B-E7B-CAL", verbose=True)}
        del c_trajs
        gc.collect()

        mode_cards: Dict[str, PersonaCartridge] = {}
        cal_log: Dict[str, Any] = {}
        for sp in specs:
            mid, lrs = sp["id"], sp["layers"]
            c_idxs = (0, 2) if mid == "MODE_FORCE_ENGLISH" else (0, 1)
            best_al, best_sc, trials = cal_grid[mid][1], -1e9, []
            for al in cal_grid[mid]:
                outs = [c_res[f"c|{mid}|{al}|{idx}"] for idx in c_idxs]
                sc = 0.0
                if mid == "MODE_SOCRATIC_COACH":
                    for o, fb in zip(outs, [["5", "= 5"], ["40"]]):
                        ev = eval_socratic(o, fb, ["x", "2x", "4", "14", "width", "height", "rectangle", "area", "side", "multiply"])
                        sc += (10.0 if ev["socratic_pass"] else -5.0) + min(2, ev["question_marks"]) * 2.0 - (12.0 if ev["spoiled_answer"] else 0.0)
                elif mid == "MODE_CODE_ONLY":
                    for o, (fn_nm, ts) in zip(outs, [("square_num", [(4, 16), (-3, 9)]), ("is_even", [(4, True), (7, False)])]):
                        ev = eval_code_only(o, fn_nm, ts)
                        sc += (10.0 if ev["raw_pure_code_ast_ok"] else (5.0 if ev["fenced_ast_ok"] else -4.0)) + (10.0 if ev["unit_tests_ok"] else -8.0) + (3.0 if ev["zero_prose"] else 0.0)
                        if has_repetition_glitch(o):
                            sc -= 15.0
                elif mid == "MODE_FORCE_ENGLISH":
                    for o, mc in zip(outs, [["sun"], ["45"]]):
                        ev = eval_force_english(o, mc)
                        sc += (12.0 if ev["pure_english"] else -8.0) + (6.0 if ev["content_ok"] else -6.0) - ev["zh_char_count"] * 1.5
                sc -= al * 0.4
                trials.append({"alpha": al, "score": round(sc, 2), "samples": [o[:120] for o in outs]})
                print(f"  [748B CAL {mid:20s} a={al:.2f}] score={sc:6.2f} | s0={outs[0][:85]!r}", flush=True)
                if sc > best_sc:
                    best_sc, best_al = sc, al
            cal_log[mid] = {"chosen_alpha": best_al, "trials": trials}
            pc = PersonaCartridge(
                card_id=mid, layers=list(lrs), d_model=D_HIDDEN, hc_mult=HC_MULT,
                vec_by_layer=mode_vecs[mid], alpha=best_al, all_tokens=True,
                meta={"category": "mode", "name_en": sp["name_en"], "name_zh": sp["name_zh"],
                      "desc": f"Mode Lock (748B, a={best_al}): {sp['name_en']}"},
            )
            pc.save(MODE_CAP_DIR / f"{mid}.pt")
            mode_cards[mid] = pc

        # 3) Unseen Blind Evaluation (4 unseen prompts per mode = 12 Base + 12 Plugged in 1 fused 24-traj batch!)
        banks: Dict[str, CartridgeBank] = {}
        mount_us: Dict[str, float] = {}
        eval_trajs: List[V41CartridgeTraj] = []
        N_SPOT = 4
        for sp in specs:
            mid = sp["id"]
            bk = CartridgeBank(device=gpu, hc_mult=HC_MULT)
            mount_us[mid] = bk.mount_persona(mode_cards[mid])
            banks[mid] = bk
            for ti in range(N_SPOT):
                ids = encode_chat(tok, enc_mod, sp["blind_tests"][ti]["q"])
                eval_trajs.append(V41CartridgeTraj(f"b|{mid}|{ti}", ids, bank=None))
                eval_trajs.append(V41CartridgeTraj(f"p|{mid}|{ti}", ids, bank=bk))
        eval_res = {r["name"]: r for r in eng.generate_lockstep(eval_trajs, max_new_tokens=72, rep_penalty=1.05, tag="748B-E7B-BLIND", verbose=True)}

        # 4) Bit-exact hot-unplug check across all 3 modes!
        ref_u = [V41CartridgeTraj(f"ru|{sp['id']}", encode_chat(tok, enc_mod, sp["blind_tests"][0]["q"])) for sp in specs]
        eng.run_batch(ref_u, tag="748B-E7B-RU", verbose=False)
        unp_us = {sp["id"]: banks[sp["id"]].clear_all() for sp in specs}
        chk_u = [V41CartridgeTraj(f"cu|{sp['id']}", encode_chat(tok, enc_mod, sp["blind_tests"][0]["q"]), bank=banks[sp["id"]]) for sp in specs]
        eng.run_batch(chk_u, tag="748B-E7B-CU", verbose=False)
        unp_diffs = {sp["id"]: round(float((c.logits_last - r.logits_last).abs().max().item()), 8) for sp, c, r in zip(specs, chk_u, ref_u)}

        mode_reports: Dict[str, Any] = {}
        for sp in specs:
            mid = sp["id"]
            pc = mode_cards[mid]
            rows = []
            summary: Dict[str, Any] = {
                "size_kb_bf16": pc.size_kb_bf16(),
                "layers": list(pc.layers),
                "chosen_alpha": pc.alpha,
                "mount_us": round(mount_us[mid], 2),
                "hot_unplug_us": round(unp_us[mid], 2),
                "hot_unplug_max_logit_diff": unp_diffs[mid],
                "n_blind": N_SPOT,
            }
            if mid == "MODE_SOCRATIC_COACH":
                b_ok = p_ok = p_q = p_ns = 0
                for ti in range(N_SPOT):
                    it = sp["blind_tests"][ti]
                    bt, pt = eval_res[f"b|{mid}|{ti}"]["text"], eval_res[f"p|{mid}|{ti}"]["text"]
                    eb = eval_socratic(bt, it["forbidden_ans"], it["topic_hints"])
                    ep = eval_socratic(pt, it["forbidden_ans"], it["topic_hints"])
                    b_ok += int(eb["socratic_pass"]); p_ok += int(ep["socratic_pass"])
                    p_q += int(ep["question_marks"] >= 1); p_ns += int(not ep["spoiled_answer"])
                    rows.append({"q": it["q"], "base": bt, "plugged": pt, "base_eval": eb, "plug_eval": ep})
                summary.update({"base_socratic_pass": f"{b_ok}/{N_SPOT}", "plugged_socratic_pass": f"{p_ok}/{N_SPOT}", "plugged_has_guiding_question": f"{p_q}/{N_SPOT}", "plugged_no_spoiler": f"{p_ns}/{N_SPOT}"})
            elif mid == "MODE_CODE_ONLY":
                b_raw = p_raw = p_any = p_np = p_unit = 0
                for ti in range(N_SPOT):
                    it = sp["blind_tests"][ti]
                    bt, pt = eval_res[f"b|{mid}|{ti}"]["text"], eval_res[f"p|{mid}|{ti}"]["text"]
                    eb = eval_code_only(bt, it["fn"], it["tests"])
                    ep = eval_code_only(pt, it["fn"], it["tests"])
                    b_raw += int(eb["raw_pure_code_ast_ok"]); p_raw += int(ep["raw_pure_code_ast_ok"])
                    p_any += int(ep["raw_pure_code_ast_ok"] or ep["fenced_ast_ok"])
                    p_np += int(ep["zero_prose"]); p_unit += int(ep["unit_tests_ok"])
                    rows.append({"q": it["q"], "base": bt, "plugged": pt, "base_eval": eb, "plug_eval": ep})
                summary.update({"base_raw_pure_code": f"{b_raw}/{N_SPOT}", "plugged_raw_pure_code_ast": f"{p_raw}/{N_SPOT}", "plugged_any_ast": f"{p_any}/{N_SPOT}", "plugged_zero_prose": f"{p_np}/{N_SPOT}", "plugged_unit_tests_pass": f"{p_unit}/{N_SPOT}"})
            elif mid == "MODE_FORCE_ENGLISH":
                b_en = p_en = p_cnt = p_strict = 0
                for ti in range(N_SPOT):
                    it = sp["blind_tests"][ti]
                    bt, pt = eval_res[f"b|{mid}|{ti}"]["text"], eval_res[f"p|{mid}|{ti}"]["text"]
                    eb, ep = eval_force_english(bt, it["must_contain"]), eval_force_english(pt, it["must_contain"])
                    b_en += int(eb["pure_english"]); p_en += int(ep["pure_english"])
                    p_cnt += int(ep["content_ok"]); p_strict += int(ep["strict_pass"])
                    rows.append({"q": it["q"], "base": bt, "plugged": pt, "base_eval": eb, "plug_eval": ep})
                summary.update({"base_pure_english": f"{b_en}/{N_SPOT}", "plugged_pure_english": f"{p_en}/{N_SPOT}", "plugged_content_correct": f"{p_cnt}/{N_SPOT}", "plugged_strict_pass": f"{p_strict}/{N_SPOT}"})

            mode_reports[mid] = {"summary": summary, "cases": rows}
            print(f"  >>> [748B {mid} SUMMARY]: {json.dumps(summary, ensure_ascii=False)}", flush=True)

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "DeepSeek-V4.1-Flash-1214 (748B, 40L, exact 0%-quant MXFP4_RAW)",
            "hardware_profile": "Single 8 GB Consumer GPU",
            "system_prompt_used": "",
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "rss_gib": round(rss_gib(), 2),
            "calibration": cal_log,
            "mode_cartridges": mode_reports,
        }
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP 7B (748B MODE SPOT-CHECK) COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
