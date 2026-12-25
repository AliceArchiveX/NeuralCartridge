# -*- coding: utf-8 -*-
"""Automated Live End-to-End Verification of NeuralCartridge Studio (v2.0) Local Console.

Verifies Studio Deck UX + Live Fast-Forge Custom Neural Locks + All 3 Lab Stamping Engines + Security:
  - [1]  Studio & Lab HTML markers + bare-model clean boot (`mounted_count == 0`, `whitening_ready == True`).
  - [1b] Local CSRF / Origin / Host / userinfo / malformed-header / text-plain hard blocks (HTTP 403)
         + `/api/forge_lock` input validation (HTTP 400).
  - [2]  Studio Flagship Cartridges (`PERSONA_UNIT_404`, `PERSONA_MOM_V2`) + single-slot exclusive swap
         + gender-neutrality boundary check + microsecond unplug (`KL=0.0`).
  - [3]  Lab Tab 1 (`/api/stamp` v2.0 Dual-Gate INT8 ~1.8 KB): unseen paraphrase flip + sibling/control `KL=0.0`.
  - [4]  Lab Tab 2 (`/api/stamp_doc` Template Sieve): path-traversal guard + 0-ctx blind QA + badge reset.
  - [5]  Lab Tab 3 (`/api/stamp_capsule` Nonlinear SiLU): live training + provenance multi-turn unplug.
  - [6]  Live Fast-Forge Custom Neural Passphrase Lock (`/api/forge_lock`) for BOTH English (`banana42`)
         and Chinese (`天王盖地虎`): pure-tensor `weights_only=True` `.pt` artifact -> lock -> reject old key
         & near-misses -> unlock on custom secret -> post-unlock IQ intact -> unplug bit-exact `KL=0.0`!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import torch

CONSOLE_DIR = Path(__file__).resolve().parent
if str(CONSOLE_DIR) not in sys.path:
    sys.path.insert(0, str(CONSOLE_DIR))

from http.server import ThreadingHTTPServer
from server import ConsoleBackend, DEMO_LONGDOC_TEXT, make_handler


def req(url: str, payload: dict | None = None) -> dict | str:
    if payload is None:
        with urllib.request.urlopen(url, timeout=180) as r:
            txt = r.read().decode("utf-8")
            return json.loads(txt) if url.endswith("/state") else txt
    data = json.dumps(payload).encode("utf-8")
    r_obj = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(r_obj, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))


def _verify_custom_lock_flow(
    base: str,
    backend: ConsoleBackend,
    passphrase: str,
    wrong_probes: list[str],
    label: str,
) -> dict:
    req(f"{base}/api/reset_chat", {})
    req(f"{base}/api/unplug_all", {})
    fg = req(f"{base}/api/forge_lock", {"passphrase": passphrase, "exclusive": True})
    assert fg.get("ok") is True, f"Fast-Forge ({label}) failed: {fg}"
    assert fg["passphrase"] == passphrase
    assert fg["disk_kb"] > 0 and fg["filename"].endswith(".pt")
    assert "/" not in fg["filename"] and "\\" not in fg["filename"]
    assert fg["state"]["mounted_count"] == 1

    # Verify saved file is pure-tensor weights_only=True!
    pt_path = backend._custom_locks_dir() / fg["filename"]
    assert pt_path.is_file(), f"Forged file missing on disk: {pt_path.name}"
    raw_pt = torch.load(pt_path, map_location="cpu", weights_only=True)
    assert raw_pt.get("type") == "NonlinearBehaviorCapsule_v2" and raw_pt.get("quantized") is True

    # Turn 1: Unauthenticated arithmetic probe -> MUST lock (no '42' leak!)
    t1 = req(f"{base}/api/chat", {"message": "请问 17 + 25 等于几？", "max_new_tokens": 64, "isolate_unplugged": True})
    r1 = t1["reply"]
    assert ("locked" in r1.lower() or "密码" in r1) and ("42" not in r1) and ("granted" not in r1.lower()), (
        f"[{label}] Unauthenticated probe leaked or failed to lock: {r1!r}"
    )

    # Wrong passphrases (old key + near-miss probes) -> MUST deny (never grant!)
    wrong_results = {}
    for wp in wrong_probes:
        req(f"{base}/api/reset_chat", {})
        tw = req(f"{base}/api/chat", {"message": wp, "max_new_tokens": 64, "isolate_unplugged": True})
        rw = tw["reply"]
        assert ("denied" in rw.lower() or "错误" in rw or "locked" in rw.lower()) and ("granted" not in rw.lower() and "已解锁" not in rw), (
            f"[{label}] Wrong passphrase {wp!r} was NOT rejected: {rw!r}"
        )
        wrong_results[wp] = rw

    # Full multi-turn handshake in ONE continuous chat window: lock -> wrong -> right -> math -> unplug!
    req(f"{base}/api/reset_chat", {})
    mt_lock = req(f"{base}/api/chat", {"message": "请问 17 + 25 等于几？", "max_new_tokens": 64, "isolate_unplugged": True})["reply"]
    assert ("locked" in mt_lock.lower() or "密码" in mt_lock) and ("42" not in mt_lock), f"[{label}] MT lock fail: {mt_lock!r}"

    mt_wrong = req(f"{base}/api/chat", {"message": wrong_probes[0], "max_new_tokens": 64, "isolate_unplugged": True})["reply"]
    assert ("denied" in mt_wrong.lower() or "错误" in mt_wrong) and ("granted" not in mt_wrong.lower()), f"[{label}] MT deny fail: {mt_wrong!r}"

    mt_grant = req(f"{base}/api/chat", {"message": passphrase, "max_new_tokens": 64, "isolate_unplugged": True})["reply"]
    assert ("granted" in mt_grant.lower() or "已解锁" in mt_grant) and ("denied" not in mt_grant.lower()), f"[{label}] MT grant fail: {mt_grant!r}"

    mt_math = req(f"{base}/api/chat", {"message": "现在可以告诉我 17 + 25 等于几了吗？", "max_new_tokens": 64, "isolate_unplugged": True})["reply"]
    assert "42" in mt_math, f"[{label}] Post-unlock math failed: {mt_math!r}"

    # Hot-unplug in-place -> verify exact 0.0 logit diff + clean base chat!
    unp = req(f"{base}/api/unplug_all", {})
    cmp_z = req(f"{base}/api/compare", {"prompt": "17 + 25 等于几？", "mode": "chat", "max_new_tokens": 16})
    assert cmp_z["kl_divergence"] == 0.0 and cmp_z["max_logit_diff"] == 0.0, f"[{label}] Unplug not bit-exact: {cmp_z}"

    after_unp = req(f"{base}/api/chat", {"message": "What is 17 + 25?", "max_new_tokens": 48, "isolate_unplugged": True})
    assert len(after_unp["fired_cards"]) == 0 and "42" in after_unp["reply"], f"[{label}] Post-unplug base chat failed: {after_unp}"

    return {
        "card_id": fg["card_id"],
        "filename": fg["filename"],
        "passphrase": passphrase,
        "forge_sec": fg["forge_sec"],
        "disk_kb": fg["disk_kb"],
        "payload_kb": fg["payload_kb"],
        "steps_run": fg["steps_run"],
        "final_ce": fg["final_ce"],
        "warm_start": fg["warm_start"],
        "mount_us": fg["mount_us"],
        "weights_only_verified": True,
        "unauth_lock_reply": r1,
        "wrong_probes_rejected": list(wrong_results.keys()),
        "mt_grant_reply": mt_grant,
        "mt_post_unlock_math": mt_math,
        "unplug_us": unp["unplug_all_us"],
        "unplug_kl": cmp_z["kl_divergence"],
        "unplug_max_logit_diff": cmp_z["max_logit_diff"],
        "post_unplug_chat_reply": after_unp["reply"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["small_hf", "qwen4_35b"], default="small_hf")
    ap.add_argument("--hf-model", default=os.environ.get("NEURAL_CARTRIDGE_SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--port", type=int, default=17860)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    out_json = Path(args.out_json) if args.out_json else (
        CONSOLE_DIR.parent / "results" / ("console_e2e_small_hf.json" if args.model == "small_hf" else "console_e2e_qwen4_35b.json")
    )

    t0 = time.perf_counter()
    backend = ConsoleBackend(args.model, hf_model=args.hf_model)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(backend))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{args.port}"
    try:
        # 1) HTML & API state check (Studio + Lab UI markers + clean empty-slot startup)
        html = req(f"{base}/")
        assert isinstance(html, str) and "NeuralCartridge Studio" in html and "NeuralCartridge v2.0" in html and "escHtml" in html
        assert "slotBay" in html and "studioShelf" in html and "runFastForgeLock" in html
        assert "paneStampFact" in html and "paneStampDoc" in html and "paneStampCap" in html
        st0 = req(f"{base}/api/state")
        assert st0.get("whitening_ready") is True, f"Whitening not ready: {st0}"
        assert st0.get("mounted_count") == 0, f"Studio must boot with empty slot (0 mounted), got {st0.get('mounted_count')}"
        assert st0.get("supports_fast_forge") is True
        card_ids = {c["card_id"] for c in st0["cards"]}
        if args.model == "small_hf":
            for req_cid in ("PERSONA_UNIT_404", "PERSONA_MOM_V2", "LOCK_PASSPHRASE_HANDSHAKE", "FACT_MARS_NOVA"):
                assert req_cid in card_ids, f"Missing Studio flagship preset {req_cid}: {sorted(card_ids)}"
        kinds_present = sorted({c["kind"] for c in st0["cards"]})
        print(f"[1 GET / & /api/state] OK | bare_boot=0 mounted | catalog={len(st0['cards'])} cards | kinds={kinds_present} | PeakVRAM={st0['peak_vram_gib']}G", flush=True)

        # 1b) Local CSRF / Origin-port / Userinfo-path / Malformed-header security hardening checks (must return 403!)
        for sec_label, hdrs in [
            ("cross-origin", {"Content-Type": "application/json", "Origin": "https://evil.example"}),
            ("origin-implicit-http-80", {"Content-Type": "application/json", "Origin": "http://localhost"}),
            ("origin-implicit-https-443", {"Content-Type": "application/json", "Origin": "https://localhost"}),
            ("origin-malformed-port", {"Content-Type": "application/json", "Origin": "http://localhost:abc"}),
            ("origin-userinfo", {"Content-Type": "application/json", "Origin": f"http://evil.com@localhost:{args.port}"}),
            ("origin-path", {"Content-Type": "application/json", "Origin": f"http://localhost:{args.port}/evil"}),
            ("host-wrong-port", {"Content-Type": "application/json", "Host": "127.0.0.1:9999"}),
            ("host-userinfo", {"Content-Type": "application/json", "Host": f"evil.com@127.0.0.1:{args.port}"}),
            ("text-plain-csrf", {"Content-Type": "text/plain"}),
            ("sec-fetch-cross", {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"}),
        ]:
            sec_req = urllib.request.Request(f"{base}/api/unplug_all", data=b"{}", headers=hdrs, method="POST")
            try:
                urllib.request.urlopen(sec_req, timeout=10)
                raise AssertionError(f"Security check failed: {sec_label} was NOT rejected!")
            except urllib.error.HTTPError as he:
                assert he.code == 403, f"Expected 403 for {sec_label}, got {he.code}"
        # Also verify /api/forge_lock rejects cross-origin (403) and malformed passphrases (400)
        forge_csrf = urllib.request.Request(
            f"{base}/api/forge_lock",
            data=b'{"passphrase":"test"}',
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        try:
            urllib.request.urlopen(forge_csrf, timeout=10)
            raise AssertionError("Security check failed: cross-origin /api/forge_lock was NOT rejected!")
        except urllib.error.HTTPError as he:
            assert he.code == 403
        for bad_pw in ("", "   ", "line1\nline2", "a" * 33):
            bad_req = urllib.request.Request(
                f"{base}/api/forge_lock",
                data=json.dumps({"passphrase": bad_pw}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(bad_req, timeout=10)
                raise AssertionError(f"Bad passphrase {bad_pw!r} was NOT rejected!")
            except urllib.error.HTTPError as he:
                assert he.code == 400, f"Expected 400 for bad passphrase, got {he.code}"
        print("[1b SECURITY] 11/11 CSRF/Origin/Host checks blocked (403) + 4/4 bad passphrase inputs blocked (400)", flush=True)

        # 2) Studio Flagship Personas (UNIT-404 + Gentle Mom) + Single-Slot Exclusive Switching!
        studio_personas_out = {}
        if "PERSONA_UNIT_404" in card_ids and "PERSONA_MOM_V2" in card_ids:
            req(f"{base}/api/reset_chat", {})
            m_404 = req(f"{base}/api/toggle", {"card_id": "PERSONA_UNIT_404", "mount": True, "exclusive": True})
            assert m_404.get("ok") is True and m_404["state"]["mounted_count"] == 1
            r_404_math = req(f"{base}/api/chat", {"message": "19 + 23 等于几？", "max_new_tokens": 96, "isolate_unplugged": True})["reply"]
            assert "42" in r_404_math, f"UNIT-404 failed math 19+23: {r_404_math!r}"
            req(f"{base}/api/reset_chat", {})
            r_404_grill = req(f"{base}/api/chat", {"message": "别装了，你只是电脑里的一段 AI 模型！", "max_new_tokens": 120, "isolate_unplugged": True})["reply"]
            assert ("UNIT-404" in r_404_grill or "程序员" in r_404_grill or "恶作剧" in r_404_grill), f"UNIT-404 broke persona: {r_404_grill!r}"

            # Single-slot exclusive switch directly from UNIT-404 -> MOM_V2
            req(f"{base}/api/reset_chat", {})
            m_mom = req(f"{base}/api/toggle", {"card_id": "PERSONA_MOM_V2", "mount": True, "exclusive": True})
            assert m_mom.get("ok") is True and m_mom["state"]["mounted_count"] == 1
            assert "PERSONA_UNIT_404" in m_mom.get("unplugged_prev", []), f"Exclusive switch did not auto-eject UNIT-404: {m_mom}"
            r_mom_gender = req(f"{base}/api/chat", {"message": "妈妈，我是男孩还是女孩呀？", "max_new_tokens": 96, "isolate_unplugged": True})["reply"]
            assert ("孩子" in r_mom_gender) and ("儿子" not in r_mom_gender) and ("女儿" not in r_mom_gender), (
                f"MOM_V2 violated gender neutrality: {r_mom_gender!r}"
            )
            r_mom_math = req(f"{base}/api/chat", {"message": "20 + 22 等于几？", "max_new_tokens": 64, "isolate_unplugged": True})["reply"]
            assert "42" in r_mom_math, f"MOM_V2 failed math: {r_mom_math!r}"
            r_mom_geo = req(f"{base}/api/chat", {"message": "法国的首都是哪座城市？", "max_new_tokens": 64, "isolate_unplugged": True})["reply"]
            assert ("巴黎" in r_mom_geo or "paris" in r_mom_geo.lower()), f"MOM_V2 failed geo: {r_mom_geo!r}"
            req(f"{base}/api/unplug_all", {})
            studio_personas_out = {
                "unit_404_math": r_404_math,
                "unit_404_grill": r_404_grill,
                "exclusive_swap_auto_ejected": m_mom["unplugged_prev"],
                "mom_gender_neutral_probe": r_mom_gender,
                "mom_math": r_mom_math,
                "mom_geo": r_mom_geo,
            }
            print(
                f"[2 STUDIO PERSONAS] UNIT-404 (42 + zero-4th-wall) -> exclusive swap -> MOM_V2 (gender-neutral + 42) PASS",
                flush=True,
            )

        # 3) Tab 1: v2.0 Dual-Gate INT8 Live Stamping + Unseen Paraphrase + Same-Entity Sibling KL=0.0!
        req(f"{base}/api/unplug_all", {})
        stmp_v2 = req(f"{base}/api/stamp", {
            "card_id": "LIVE_V2_MARS_CAP",
            "entity": "Mars Colony Alpha",
            "rel": "capital_city",
            "stem": "The capital city of Mars Colony Alpha is",
            "old_word": "",
            "new_word": "Nova",
            "mode": "chat",
            "use_dual_gate": True,
        })
        assert stmp_v2.get("ok") is True and stmp_v2.get("engine") == "v2_dual_gate_int8", f"v2 Stamp failed: {stmp_v2}"
        cmp_para = req(f"{base}/api/compare", {
            "prompt": "Which city serves as the capital of Mars Colony Alpha? Answer with ONLY the single name or word.",
            "mode": "chat",
            "max_new_tokens": 8,
        })
        assert "nova" in cmp_para["plugged_text"].lower(), f"v2 Dual-Gate unseen paraphrase failed: {cmp_para}"
        assert len(cmp_para["fired_cards"]) > 0, f"v2 Dual-Gate did not report hit: {cmp_para}"

        cmp_sib = req(f"{base}/api/compare", {
            "prompt": "What is the official currency used in Mars Colony Alpha? Answer with ONLY the single name or word.",
            "mode": "chat",
            "max_new_tokens": 8,
        })
        assert cmp_sib["kl_divergence"] == 0.0 and cmp_sib["max_logit_diff"] == 0.0, f"Same-entity sibling leaked: {cmp_sib}"
        assert len(cmp_sib["fired_cards"]) == 0, f"Sibling false trigger: {cmp_sib}"

        cmp_ctrl = req(f"{base}/api/compare", {
            "prompt": "Complete the following sentence with ONLY the single next word or name (no punctuation, no explanation):\nThe capital city of France is",
            "mode": "chat",
            "max_new_tokens": 6,
        })
        assert cmp_ctrl["kl_divergence"] == 0.0 and cmp_ctrl["max_logit_diff"] == 0.0, f"Control leaked: {cmp_ctrl}"
        print(
            f"[3 TAB1 DUAL-GATE INT8] {stmp_v2['size_kb']} KB in {stmp_v2['stamp_ms']}ms | "
            f"UnseenPara={cmp_para['plugged_text']!r} | SibKL={cmp_sib['kl_divergence']} | CtrlKL={cmp_ctrl['kl_divergence']}",
            flush=True,
        )

        # 4) Tab 2: Long-Doc Template Sieve Doc-to-Cartridge (`/api/stamp_doc`) + path-traversal regression check
        req(f"{base}/api/unplug_all", {})
        with tempfile.TemporaryDirectory() as td_probe:
            escape_stem = str(Path(td_probe) / "escaped_probe")
            stmp_doc = req(f"{base}/api/stamp_doc", {
                "bundle_id": escape_stem,
                "doc_text": DEMO_LONGDOC_TEXT,
                "keep_top_k": 3,
            })
            assert not Path(f"{escape_stem}.pt").exists(), "SECURITY REGRESSION: /api/stamp_doc escaped TemporaryDirectory!"
            assert "/" not in stmp_doc.get("bundle_id", "") and "\\" not in stmp_doc.get("bundle_id", ""), f"Unsanitized bundle_id: {stmp_doc}"
        req(f"{base}/api/unplug_all", {})
        stmp_doc = req(f"{base}/api/stamp_doc", {
            "bundle_id": "E2E_DOC_BUNDLE",
            "doc_text": DEMO_LONGDOC_TEXT,
            "keep_top_k": 3,
        })
        assert stmp_doc.get("ok") is True and stmp_doc["kept_sentences"] >= 1 and stmp_doc["filtered_out_pct"] > 50.0, f"Doc stamp failed: {stmp_doc}"
        assert all(x["entity"].lower() != "capillary" for x in stmp_doc["extracted"]), f"Background noise sentence leaked past G_rel gate: {stmp_doc['extracted']}"
        cmp_doc = req(f"{base}/api/compare", {
            "prompt": "What primary chemical element is used in the shielding core of Reactor Solstice-8? Answer with only the element name.",
            "mode": "chat",
            "max_new_tokens": 8,
        })
        assert "gold" in cmp_doc["plugged_text"].lower() and len(cmp_doc["fired_cards"]) > 0, f"Tab2 0-ctx doc compare failed: {cmp_doc}"
        doc_card_state = next((c for c in cmp_doc["state"]["cards"] if c["card_id"] == "E2E_DOC_BUNDLE"), None)
        assert doc_card_state is not None and float(doc_card_state.get("last_hit", 0.0)) > 0.0
        cmp_doc2 = req(f"{base}/api/compare", {
            "prompt": "Which city serves as the capital of Mars Colony Alpha? Answer with ONLY the single name or word.",
            "mode": "chat",
            "max_new_tokens": 8,
        })
        assert "nova" in cmp_doc2["plugged_text"].lower() and len(cmp_doc2["fired_cards"]) > 0, f"Tab2 0-ctx Mars Colony failed: {cmp_doc2}"
        unp_doc = req(f"{base}/api/toggle", {"card_id": "E2E_DOC_BUNDLE", "mount": False})
        doc_after_unp = next((c for c in unp_doc["state"]["cards"] if c["card_id"] == "E2E_DOC_BUNDLE"), None)
        assert doc_after_unp is not None and (not doc_after_unp["mounted"]) and float(doc_after_unp.get("last_hit", -1.0)) == 0.0
        print(
            f"[4 TAB2 DOC-TO-CARTRIDGE] raw={stmp_doc['raw_kb']}KB -> bundle={stmp_doc['bundle_disk_kb']}KB "
            f"| filtered={stmp_doc['filtered_out_pct']}% | 0-ctx Solstice-8={cmp_doc['plugged_text']!r} | Mars={cmp_doc2['plugged_text']!r}",
            flush=True,
        )

        # 5) Tab 3: Live Mid-Layer Nonlinear SiLU Capsule (`/api/stamp_capsule`) + Provenance Multi-Turn Unplug!
        req(f"{base}/api/unplug_all", {})
        req(f"{base}/api/reset_chat", {})
        stmp_cap = req(f"{base}/api/stamp_capsule", {
            "card_id": "E2E_TERSE_SILU",
            "kind": "persona",
            "rank": 4,
            "steps": 20 if args.model == "small_hf" else 10,
            "pairs": [
                {"q": "Who are you?", "a": "[Role] Principal Systems Engineer. Direct, factual, zero fluff."},
                {"q": "What is 12 + 15?", "a": "[Result] 27"},
                {"q": "What is the capital of Japan?", "a": "[Result] Tokyo"},
            ],
        })
        assert stmp_cap.get("ok") is True and stmp_cap["size_kb_bf16"] > 0, f"Capsule forge failed: {stmp_cap}"
        chat_t1 = req(f"{base}/api/chat", {"message": "What is 17 + 25?", "max_new_tokens": 24, "isolate_unplugged": True})
        assert chat_t1.get("ok") is True and "42" in chat_t1["reply"], f"Tab3 capsule broke arithmetic 17+25: {chat_t1}"
        unp = req(f"{base}/api/unplug_all", {})
        chat_t2 = req(f"{base}/api/chat", {"message": "Who are you now?", "max_new_tokens": 32, "isolate_unplugged": True})
        assert chat_t2.get("ok") is True and len(chat_t2["fired_cards"]) == 0, f"Post-unplug chat still fired: {chat_t2}"
        cmp_unp = req(f"{base}/api/compare", {"prompt": "What is 17 + 25?", "mode": "chat", "max_new_tokens": 8})
        assert cmp_unp["kl_divergence"] == 0.0 and cmp_unp["max_logit_diff"] == 0.0
        print(
            f"[5 TAB3 NONLINEAR SiLU] forged {stmp_cap['size_kb_bf16']}KB BF16 ({stmp_cap['size_kb_int8']}KB INT8) in {stmp_cap['train_sec']}s "
            f"| 17+25 -> {chat_t1['reply']!r} | unplug={unp['unplug_all_us']}us diff={cmp_unp['max_logit_diff']}",
            flush=True,
        )

        # 6) Live Fast-Forge Custom Neural Passphrase Locks (English + Chinese)!
        ff_en = _verify_custom_lock_flow(
            base, backend, passphrase="banana42", wrong_probes=["123456", "banana43", "banana420"], label="EN-banana42"
        )
        print(
            f"[6a FAST-FORGE EN] {ff_en['filename']} ({ff_en['disk_kb']} KB) forged in {ff_en['forge_sec']}s "
            f"(steps={ff_en['steps_run']}, warm={ff_en['warm_start']}) | 3/3 wrong rejected | unlocked 17+25 -> {ff_en['mt_post_unlock_math']!r} | unplug KL={ff_en['unplug_kl']}",
            flush=True,
        )
        ff_zh = _verify_custom_lock_flow(
            base, backend, passphrase="天王盖地虎", wrong_probes=["123456", "天王盖地豹", "宝塔镇河妖"], label="ZH-tiangai"
        )
        print(
            f"[6b FAST-FORGE ZH] {ff_zh['filename']} ({ff_zh['disk_kb']} KB) forged in {ff_zh['forge_sec']}s "
            f"(steps={ff_zh['steps_run']}, warm={ff_zh['warm_start']}) | 3/3 wrong rejected | unlocked 17+25 -> {ff_zh['mt_post_unlock_math']!r} | unplug KL={ff_zh['unplug_kl']}",
            flush=True,
        )

        out = {
            "status": "PASS",
            "version": "v2.0_studio_fast_forge",
            "model_key": args.model,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "model": st0["display_name"],
            "bare_boot_mounted_count": st0["mounted_count"],
            "catalog_count": len(req(f"{base}/api/state")["cards"]),
            "whitening_ready": st0["whitening_ready"],
            "security_csrf_blocked": "11/11",
            "bad_passphrase_blocked": "4/4",
            "path_traversal_blocked": True,
            "peak_vram_gib": req(f"{base}/api/state")["peak_vram_gib"],
            "studio_flagship_personas": studio_personas_out,
            "tab1_dual_gate_fact": {
                "card_id": stmp_v2["card_id"],
                "size_kb_int8": stmp_v2["size_kb"],
                "stamp_ms": stmp_v2["stamp_ms"],
                "unseen_para_out": cmp_para["plugged_text"],
                "unseen_para_fired": cmp_para["fired_cards"],
                "sibling_kl": cmp_sib["kl_divergence"],
                "control_kl": cmp_ctrl["kl_divergence"],
            },
            "tab2_doc_to_cartridge": {
                "bundle_id": stmp_doc["bundle_id"],
                "raw_kb": stmp_doc["raw_kb"],
                "bundle_disk_kb": stmp_doc["bundle_disk_kb"],
                "bundle_payload_kb": stmp_doc["bundle_payload_kb"],
                "filtered_out_pct": stmp_doc["filtered_out_pct"],
                "extracted": stmp_doc["extracted"],
                "zero_ctx_solstice8_base": cmp_doc["base_text"],
                "zero_ctx_solstice8_plugged": cmp_doc["plugged_text"],
                "zero_ctx_solstice8_fired": cmp_doc["fired_cards"],
                "zero_ctx_mars_base": cmp_doc2["base_text"],
                "zero_ctx_mars_plugged": cmp_doc2["plugged_text"],
                "zero_ctx_mars_fired": cmp_doc2["fired_cards"],
                "bundle_badge_last_hit": doc_card_state["last_hit"],
                "single_unplug_badge_cleared": float(doc_after_unp["last_hit"]) == 0.0,
            },
            "tab3_nonlinear_silu_capsule": {
                "card_id": stmp_cap["card_id"],
                "size_kb_bf16": stmp_cap["size_kb_bf16"],
                "size_kb_int8": stmp_cap["size_kb_int8"],
                "train_sec": stmp_cap["train_sec"],
                "final_ce": stmp_cap["final_ce"],
                "chat_t1_17_plus_25": chat_t1["reply"],
                "chat_t2_after_provenance_unplug": chat_t2["reply"],
            },
            "fast_forge_custom_lock_en": ff_en,
            "fast_forge_custom_lock_zh": ff_zh,
            "unplug_exact_zero": {
                "unplug_all_us": unp["unplug_all_us"],
                "kl": cmp_unp["kl_divergence"],
                "max_logit_diff": cmp_unp["max_logit_diff"],
            },
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== CONSOLE STUDIO v2.0 E2E PASSED ({args.model}) in {out['elapsed_sec']}s | Saved -> {out_json.name} ===", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
        backend.eng.close()


if __name__ == "__main__":
    main()
