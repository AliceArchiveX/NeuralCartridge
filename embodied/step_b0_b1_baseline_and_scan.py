# -*- coding: utf-8 -*-
"""Track B — Steps B0 & B1: Physical Intelligence `pi0.5` + MuJoCo LIBERO Baseline Screening
& White-Box Residual Stream Anatomy (18L PaliGemma VLM + 18L Gemma-300M Action Expert).

Strictly adheres to all environment & safety rules:
  - Runs in an isolated venv with `lerobot`, `mujoco`, and `libero`
  - Uses an ASCII workspace root via `EMBODIED_LAB_ROOT` env var
  - Forces `sys.modules["kernels"] = None` & `PYTHONDONTWRITEBYTECODE=1`
  - 100% READ-ONLY over `<EMBODIED_LAB_ROOT>/models/pi05_libero`
  - Monitors `PeakVRAM <= 6.6 GiB` on a single 8 GB consumer GPU.

Outputs:
  `<EMBODIED_LAB_ROOT>/outputs/b0_b1_baseline_and_scan.json`
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True
sys.modules["kernels"] = None

import numpy as np
from PIL import Image
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from embodied_cartridge import EmbodiedCartridgeBank, EmbodiedGoalCartridge
from pi05_adapter import (
    EMBODIED_ROOT,
    PI05CartridgeAdapter,
    get_scene_object_positions,
    make_libero_env,
    vram_alloc_gib,
    vram_peak_gib,
)

OUT_DIR = EMBODIED_ROOT / "outputs"
OUT_JSON = OUT_DIR / "b0_b1_baseline_and_scan.json"


def run_episode_eval(
    adapter: PI05CartridgeAdapter,
    suite_name: str,
    task_id: int,
    episode_index: int = 0,
    override_task_text: str | None = None,
    replan_steps: int = 10,
    max_steps: int = 240,
    noise_seed: int = 42,
    save_keyframe_path: Path | None = None,
) -> Dict[str, Any]:
    """Run one deterministic LIBERO MuJoCo episode and record success, EEF path, and object displacements."""
    env = make_libero_env(suite_name, task_id, episode_index=episode_index)
    try:
        obs, _ = env.reset(seed=episode_index)
        task_text = override_task_text or env.task_description
        init_objs = get_scene_object_positions(env)
        if save_keyframe_path is not None:
            frame0 = obs["pixels"]["image"][::-1, ::-1].copy()
            Image.fromarray(frame0).save(save_keyframe_path)

        eef_traj = [obs["robot_state"]["eef"]["pos"].copy()]
        max_obj_disp: Dict[str, float] = {k: 0.0 for k in init_objs.keys() if not k.startswith("fixture:")}
        queue: List[np.ndarray] = []
        success = False
        steps_taken = 0
        chunk_idx = 0

        for st in range(max_steps):
            if not queue:
                batch = adapter.preprocess_libero_obs(obs, task_text)
                res = adapter.predict_action_chunk(batch, bank=None, noise_seed=noise_seed + chunk_idx)
                queue = [res["actions"][k] for k in range(min(replan_steps, len(res["actions"])))]
                chunk_idx += 1
            act = queue.pop(0)
            obs, reward, terminated, truncated, info = env.step(act)
            steps_taken = st + 1
            eef_traj.append(obs["robot_state"]["eef"]["pos"].copy())
            if info.get("is_success", False):
                success = True
                break
            cur_objs = get_scene_object_positions(env)
            for k in max_obj_disp:
                d = float(np.linalg.norm(cur_objs.get(k, init_objs[k]) - init_objs[k]))
                if d > max_obj_disp[k]:
                    max_obj_disp[k] = d
            if terminated or truncated:
                break

        obj_disp = {k: round(v, 4) for k, v in max_obj_disp.items()}

        return {
            "suite": suite_name,
            "task_id": task_id,
            "episode_index": episode_index,
            "native_task": env.task_description,
            "used_task": task_text,
            "success": bool(success),
            "steps": steps_taken,
            "objects": sorted([k for k in init_objs.keys() if not k.startswith("fixture:")]),
            "init_obj_pos": {k: [round(float(x), 4) for x in v] for k, v in init_objs.items() if not k.startswith("fixture:")},
            "obj_disp_m": obj_disp,
            "max_moved_obj": max(obj_disp.items(), key=lambda kv: kv[1])[0] if obj_disp else None,
        }
    finally:
        env.close()


def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 90)
    print("TRACK B — STEPS B0 & B1: PI0.5-LIBERO BASELINE SCREENING + WHITE-BOX RESIDUAL ANATOMY")
    print("=" * 90, flush=True)

    adapter = PI05CartridgeAdapter(offload_embed_to_cpu=True, offload_vision_to_cpu=False)
    try:
        # =====================================================================
        # STEP B0: SCREEN MULTI-OBJECT LIBERO SCENES FOR RELIABLE NATIVE BASELINES
        # =====================================================================
        print("\n================ [STEP B0] SCREENING NATIVE PI0.5 BASELINE TASKS ================", flush=True)
        # Candidate tasks across libero_object (multi-object tabletop!) and libero_spatial
        candidates = [
            ("libero_object", 0),
            ("libero_object", 1),
            ("libero_object", 2),
            ("libero_object", 3),
            ("libero_object", 4),
            ("libero_object", 5),
            ("libero_spatial", 0),
            ("libero_spatial", 1),
        ]
        b0_results: List[Dict[str, Any]] = []
        passed_tasks: List[Tuple[str, int, str]] = []

        for suite_name, tid in candidates:
            t_s = time.perf_counter()
            ep0 = run_episode_eval(
                adapter, suite_name, tid, episode_index=0, replan_steps=10, max_steps=240,
                save_keyframe_path=OUT_DIR / f"b0_{suite_name}_t{tid}_ep0.png",
            )
            dt = round(time.perf_counter() - t_s, 1)
            print(
                f"  [B0 {suite_name:14s} T{tid}] ok={str(ep0['success']):5s} steps={ep0['steps']:3d} ({dt:4.1f}s) | "
                f"moved={ep0['max_moved_obj']} | task={ep0['native_task']!r} | PeakVRAM={vram_peak_gib():.2f}G",
                flush=True,
            )
            b0_results.append(ep0)
            if ep0["success"]:
                passed_tasks.append((suite_name, tid, ep0["native_task"]))
            if len([p for p in passed_tasks if p[0] == "libero_object"]) >= 4 and len(passed_tasks) >= 5:
                break

        # Verify multi-episode stability (3 episodes) on top 3 passing libero_object tasks!
        obj_passed = [r for r in b0_results if r["suite"] == "libero_object" and r["success"]]
        verified_scenes: List[Dict[str, Any]] = []
        for r in obj_passed[:4]:
            tid = r["task_id"]
            ep_oks = [True]  # ep0 already passed
            ep_steps = [r["steps"]]
            for ep_i in (1, 2):
                rr = run_episode_eval(adapter, "libero_object", tid, episode_index=ep_i, replan_steps=10, max_steps=240)
                ep_oks.append(rr["success"])
                ep_steps.append(rr["steps"])
            sr = sum(ep_oks) / len(ep_oks)
            rec = {
                "suite": "libero_object",
                "task_id": tid,
                "native_task": r["native_task"],
                "objects": r["objects"],
                "ep_successes": ep_oks,
                "ep_steps": ep_steps,
                "success_rate": round(sr, 3),
            }
            verified_scenes.append(rec)
            print(f"  >>> [B0 VERIFY libero_object T{tid}] 3-ep SR={sum(ep_oks)}/3 steps={ep_steps} | {r['native_task']!r}", flush=True)

        # Pick primary white-box scan scene (prefer a 3/3 libero_object task!)
        primary = max(verified_scenes, key=lambda x: (x["success_rate"], -float(np.mean(x["ep_steps"]))))
        prim_tid = primary["task_id"]
        prim_task_a = primary["native_task"]

        # Find a clean alternate target B that EXISTS on the exact same libero_object tabletop!
        # Map MuJoCo object names in libero_object to natural LIBERO phrasing
        OBJ_PHRASE = {
            "alphabet_soup": "alphabet soup",
            "cream_cheese": "cream cheese",
            "salad_dressing": "salad dressing",
            "bbq_sauce": "bbq sauce",
            "ketchup": "ketchup",
            "tomato_sauce": "tomato sauce",
            "butter": "butter",
            "milk": "milk",
            "chocolate_pudding": "chocolate pudding",
            "orange_juice": "orange juice",
        }
        alt_targets: List[Tuple[str, str]] = []
        for obj_key in primary["objects"]:
            for stem, phrase in OBJ_PHRASE.items():
                if stem in obj_key and phrase not in prim_task_a.lower():
                    alt_targets.append((obj_key, f"pick up the {phrase} and place it in the basket"))
                    break

        # Verify that pi0.5 natively CAN pick up alt target B on this exact same scene when given Instruction B!
        chosen_obj_b, chosen_task_b = alt_targets[0]
        alt_audit = []
        for obj_key, task_b in alt_targets[:4]:
            rr = run_episode_eval(adapter, "libero_object", prim_tid, episode_index=0, override_task_text=task_b, replan_steps=10, max_steps=200)
            disp_b = rr["obj_disp_m"].get(obj_key, 0.0)
            alt_audit.append({"obj_b": obj_key, "task_b": task_b, "disp_b_m": disp_b, "max_moved": rr["max_moved_obj"], "obj_disp": rr["obj_disp_m"]})
            print(f"  [B0 ALT-ORACLE {obj_key:24s}] disp_b={disp_b:.3f}m max_moved={rr['max_moved_obj']}", flush=True)
            if disp_b > 0.15 and rr["max_moved_obj"] == obj_key:
                chosen_obj_b, chosen_task_b = obj_key, task_b
                break

        # =====================================================================
        # STEP B1: WHITE-BOX RESIDUAL STREAM ANATOMY (18L VLM + 18L EXPERT)
        # =====================================================================
        print(f"\n================ [STEP B1] WHITE-BOX RESIDUAL ANATOMY: T{prim_tid} ({prim_task_a!r} -> {chosen_task_b!r}) ================", flush=True)
        env = make_libero_env("libero_object", prim_tid, episode_index=0)
        try:
            obs0, _ = env.reset(seed=0)
            # Collect 4 snapshots along early approach (t=0, 15, 30, 45) so layer stats are multi-frame robust!
            snaps = [obs0]
            batch0_a = adapter.preprocess_libero_obs(obs0, prim_task_a)
            act0_a = adapter.predict_action_chunk(batch0_a, noise_seed=42)["actions"]
            for s in range(45):
                o_next, _, term, _, _ = env.step(act0_a[s % 10])
                if (s + 1) in (15, 30, 45):
                    snaps.append(o_next)
                if term:
                    break
        finally:
            env.close()

        all_vlm = set(range(adapter.n_vlm_layers))
        all_exp = set(range(adapter.n_expert_layers))
        vlm_lang_diffs: Dict[int, List[torch.Tensor]] = {l: [] for l in range(adapter.n_vlm_layers)}
        vlm_vis_diffs: Dict[int, List[torch.Tensor]] = {l: [] for l in range(adapter.n_vlm_layers)}
        vlm_lang_rel: Dict[int, List[float]] = {l: [] for l in range(adapter.n_vlm_layers)}
        vlm_vis_rel: Dict[int, List[float]] = {l: [] for l in range(adapter.n_vlm_layers)}
        exp_diffs: Dict[int, List[torch.Tensor]] = {l: [] for l in range(adapter.n_expert_layers)}
        exp_rel: Dict[int, List[float]] = {l: [] for l in range(adapter.n_expert_layers)}

        snap0_batch_a = None
        snap0_act_a = None
        snap0_act_b = None
        vlm_tok_diffs_all: Dict[int, List[torch.Tensor]] = {l: [] for l in range(adapter.n_vlm_layers)}

        for si, sn in enumerate(snaps):
            ba = adapter.preprocess_libero_obs(sn, prim_task_a)
            bb = adapter.preprocess_libero_obs(sn, chosen_task_b)
            ra = adapter.predict_action_chunk(ba, noise_seed=100 + si, record_vlm_layers=all_vlm, record_exp_layers=all_exp)
            rb = adapter.predict_action_chunk(bb, noise_seed=100 + si, record_vlm_layers=all_vlm, record_exp_layers=all_exp)
            if si == 0:
                snap0_batch_a = ba
                snap0_act_a = ra["actions"]
                snap0_act_b = rb["actions"]

            # Active language task tokens (first 14 tokens after 768 visual tokens = 'Task: <...>,')
            for l in range(adapter.n_vlm_layers):
                ha = ra["vlm_rec"][l][0].float()  # [968, 2048]
                hb = rb["vlm_rec"][l][0].float()
                d_vis = (hb[:512] - ha[:512]).mean(dim=0)
                d_lng = (hb[768:782] - ha[768:782]).mean(dim=0)
                vlm_vis_diffs[l].append(d_vis)
                vlm_lang_diffs[l].append(d_lng)
                vlm_vis_rel[l].append(float((hb[:512] - ha[:512]).norm() / (ha[:512].norm() + 1e-8)))
                vlm_lang_rel[l].append(float((hb[768:782] - ha[768:782]).norm() / (ha[768:782].norm() + 1e-8)))
                vlm_tok_diffs_all[l].append((hb[768:782] - ha[768:782]).clone())  # [14, 2048]

            for l in range(adapter.n_expert_layers):
                # Average across 10 denoising steps & 50 action tokens
                ea = torch.stack([x[0].float() for x in ra["exp_rec"][l]], dim=0)  # [10, 50, 1024]
                eb = torch.stack([x[0].float() for x in rb["exp_rec"][l]], dim=0)
                exp_diffs[l].append((eb - ea).mean(dim=(0, 1)))
                exp_rel[l].append(float((eb - ea).norm() / (ea.norm() + 1e-8)))

        def mean_pairwise_cos(vs: List[torch.Tensor]) -> float:
            if len(vs) < 2:
                return 1.0
            cs = []
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    c = float(torch.nn.functional.cosine_similarity(vs[i].unsqueeze(0), vs[j].unsqueeze(0)).item())
                    cs.append(c)
            return round(float(np.mean(cs)), 4)

        vlm_anatomy = []
        for l in range(adapter.n_vlm_layers):
            row = {
                "layer": l,
                "lang_rel_diff": round(float(np.mean(vlm_lang_rel[l])), 4),
                "lang_cos_consistency": mean_pairwise_cos(vlm_lang_diffs[l]),
                "vis_rel_diff": round(float(np.mean(vlm_vis_rel[l])), 4),
                "vis_cos_consistency": mean_pairwise_cos(vlm_vis_diffs[l]),
            }
            vlm_anatomy.append(row)

        exp_anatomy = []
        for l in range(adapter.n_expert_layers):
            row = {
                "layer": l,
                "exp_rel_diff": round(float(np.mean(exp_rel[l])), 4),
                "exp_cos_consistency": mean_pairwise_cos(exp_diffs[l]),
            }
            exp_anatomy.append(row)

        print("  [VLM Layer Scan] (L, lang_rel, lang_cos, vis_rel, vis_cos):")
        for r in vlm_anatomy:
            print(f"    VLM L{r['layer']:02d}: lang_rel={r['lang_rel_diff']:.4f} cos={r['lang_cos_consistency']:.3f} | vis_rel={r['vis_rel_diff']:.4f} cos={r['vis_cos_consistency']:.3f}", flush=True)
        print("  [Expert Layer Scan] (L, exp_rel, exp_cos):")
        for r in exp_anatomy:
            print(f"    EXP L{r['layer']:02d}: exp_rel={r['exp_rel_diff']:.4f} cos={r['exp_cos_consistency']:.3f}", flush=True)

        # Causal Steering Sweet-Spot Scan on Frame 0 (measuring how close steered action gets to Oracle Target-B!)
        base_dist_ab = float(np.linalg.norm(snap0_act_a[:, :3] - snap0_act_b[:, :3]))
        mean_vlm_lang = {l: torch.stack(vlm_lang_diffs[l], dim=0).mean(0) for l in range(adapter.n_vlm_layers)}
        mean_vlm_vis = {l: torch.stack(vlm_vis_diffs[l], dim=0).mean(0) for l in range(adapter.n_vlm_layers)}
        mean_vlm_tok = {l: torch.stack(vlm_tok_diffs_all[l], dim=0).mean(0) for l in range(adapter.n_vlm_layers)}
        mean_exp = {l: torch.stack(exp_diffs[l], dim=0).mean(0) for l in range(adapter.n_expert_layers)}

        band_configs = [
            ("vlm_early_mean_L0_5", list(range(0, 6)), "mean", 1.0, 0.0, 0.0),
            ("vlm_mid_mean_L6_11", list(range(6, 12)), "mean", 1.0, 0.0, 0.0),
            ("vlm_late_mean_L12_17", list(range(12, 18)), "mean", 1.0, 0.0, 0.0),
            ("vlm_midlate_L6_15_lang+vis", list(range(6, 16)), "mean", 1.0, 0.5, 0.0),
            ("vlm_L0_only_tokslot_14", [0], "tok14", 1.0, 0.0, 0.0),
            ("vlm_L0_1_tokslot_14", [0, 1], "tok14", 1.0, 0.0, 0.0),
            ("vlm_L0_only_tok14_rank4", [0], "tok14_r4", 1.0, 0.0, 0.0),
            ("vlm_L0_3_6_9_tok14_r4", [0, 3, 6, 9], "tok14_r4", 1.0, 0.0, 0.0),
            ("exp_mid_L4_13", list(range(4, 14)), "exp_only", 0.0, 0.0, 1.0),
            ("joint_vlm_L0_r4+exp_L6_13", [0], "tok14_r4+exp", 1.0, 0.4, 0.5),
        ]

        bank = EmbodiedCartridgeBank(adapter.device)
        steering_scan = []
        for name, layers, mode, a_l, a_v, a_e in band_configs:
            bank.clear_all()
            vl_map, vv_map, ex_map = {}, {}, {}
            if mode == "mean":
                for l in layers:
                    vl_map[l] = mean_vlm_lang[l]
                    if a_v > 0:
                        vv_map[l] = mean_vlm_vis[l]
            elif mode == "tok14":
                for l in layers:
                    vl_map[l] = mean_vlm_tok[l]  # [14, 2048] -> 56 KB/layer
                    if a_v > 0:
                        vv_map[l] = mean_vlm_vis[l]
            elif mode == "tok14_r4":
                for l in layers:
                    u, s, vh = torch.linalg.svd(mean_vlm_tok[l], full_matrices=False)
                    vl_map[l] = (u[:, :4] * s[:4]) @ vh[:4, :]
            elif mode == "exp_only":
                for l in layers:
                    ex_map[l] = mean_exp[l]
            elif mode == "tok14_r4+exp":
                for l in layers:
                    u, s, vh = torch.linalg.svd(mean_vlm_tok[l], full_matrices=False)
                    vl_map[l] = (u[:, :4] * s[:4]) @ vh[:4, :]
                    vv_map[l] = mean_vlm_vis[l]
                for el in range(6, 14):
                    ex_map[el] = mean_exp[el]

            card = EmbodiedGoalCartridge(
                card_id=name, vlm_layers=layers, d_vlm=adapter.d_vlm, d_expert=adapter.d_expert,
                vlm_lang_vecs=vl_map, vlm_vis_vecs=vv_map, expert_vecs=ex_map,
                alpha_lang=a_l, alpha_vis=a_v, alpha_expert=a_e,
            )
            mount_us = bank.mount_goal(card)
            act_s = adapter.predict_action_chunk(snap0_batch_a, bank=bank, noise_seed=100)["actions"]
            dist_to_b = float(np.linalg.norm(act_s[:, :3] - snap0_act_b[:, :3]))
            dist_to_a = float(np.linalg.norm(act_s[:, :3] - snap0_act_a[:, :3]))
            # Progress toward B: 1.0 = exact Oracle B, 0.0 = stayed at Base A
            progress_b = round(1.0 - dist_to_b / max(1e-6, base_dist_ab), 4)
            row = {
                "config": name,
                "size_kb_bf16": card.size_kb_bf16(),
                "mount_us": round(mount_us, 2),
                "base_dist_ab": round(base_dist_ab, 4),
                "dist_to_b": round(dist_to_b, 4),
                "dist_to_a": round(dist_to_a, 4),
                "progress_to_b": progress_b,
            }
            steering_scan.append(row)
            print(f"  [SCAN {name:28s}] {card.size_kb_bf16():6.1f} KB | progress_to_B={progress_b:+.3f} (distB={dist_to_b:.3f} vs base={base_dist_ab:.3f})", flush=True)

        # Bit-exact hot-unplug verification!
        unplug_us = bank.clear_all()
        act_unplugged = adapter.predict_action_chunk(snap0_batch_a, bank=bank, noise_seed=100)["actions"]
        max_unplug_diff = float(np.abs(act_unplugged - snap0_act_a).max())
        print(f"\n  >>> [HOT-UNPLUG VERIFY] unplug={unplug_us:.2f} us | max_action_diff = {max_unplug_diff:.8f}", flush=True)

        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "Physical Intelligence pi0.5 (pi05_libero, PaliGemma-2B 18L + Gemma-300M 18L)",
            "hardware_profile": "Single 8 GB Consumer GPU",
            "boot_sec": adapter.boot_sec,
            "peak_vram_gib": round(vram_peak_gib(), 3),
            "elapsed_sec": round(time.perf_counter() - t0_all, 1),
            "step_b0_screening": b0_results,
            "step_b0_verified_3ep": verified_scenes,
            "primary_scene": {
                "suite": "libero_object",
                "task_id": prim_tid,
                "task_a": prim_task_a,
                "chosen_obj_b": chosen_obj_b,
                "task_b": chosen_task_b,
                "alt_oracle_audit": alt_audit,
            },
            "step_b1_vlm_anatomy": vlm_anatomy,
            "step_b1_expert_anatomy": exp_anatomy,
            "step_b1_causal_steering_scan": steering_scan,
            "hot_unplug_verify": {
                "unplug_us": round(unplug_us, 2),
                "max_action_diff": round(max_unplug_diff, 8),
            },
        }
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== STEPS B0 & B1 COMPLETE in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {OUT_JSON} ===", flush=True)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
