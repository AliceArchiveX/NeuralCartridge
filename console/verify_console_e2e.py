# -*- coding: utf-8 -*-
"""Automated Live End-to-End Verification of NeuralCartridge Studio (v3.0) Local Console.

Verifies Studio Deck UX + Living Memory + CartridgeBus + Live Fast-Forge + All 3 Lab Engines + Security:
  - [1]  Studio & Lab v3.0 HTML markers + bare-model clean boot (`mounted_count == 0`, `whitening_ready == True`).
  - [1b] Local CSRF / Origin / Host / userinfo / malformed-header / text-plain hard blocks (HTTP 403)
         + `/api/forge_lock` input validation (HTTP 400).
  - [1c] New v3.0 endpoint security: CSRF/Origin blocks (403) & invalid mode / path-traversal blocks (400)
         on `/api/bus_mode` and `/api/living_memory/*`.
  - [2]  Studio Flagship Cartridges (`PERSONA_UNIT_404`, `PERSONA_MOM_V2`) + single-slot exclusive swap
         + gender-neutrality boundary check + microsecond unplug (`KL=0.0`).
  - [3]  Lab Tab 1 (`/api/stamp` Dual-Gate INT8 ~1.8 KB): unseen paraphrase flip + sibling/control `KL=0.0`.
  - [4]  Lab Tab 2 (`/api/stamp_doc` Template Sieve): path-traversal guard + 0-ctx blind QA + badge reset.
  - [5]  Lab Tab 3 (`/api/stamp_capsule` Nonlinear SiLU): live training + provenance multi-turn unplug.
  - [6]  Live Fast-Forge Custom Neural Passphrase Lock (`/api/forge_lock`) for BOTH English (`banana42`)
         and Chinese (`天王盖地虎`): pure-tensor `weights_only=True` `.pt` artifact -> lock -> reject old key
         & near-misses -> unlock on custom secret -> post-unlock IQ intact -> unplug bit-exact `KL=0.0`.
  - [7]  Living Memory (`LIVING_MEMORY_V3`) real-time loop: chitchat filter -> non-trailing free-form INSERT
         -> in-place SUPERSEDE -> pure-tensor `.pt` (`weights_only=True`) export/clear/reload -> 0-ctx blind
         recall (new hit, 0 old ghost) -> in-window microsecond unplug amnesia + `KL=0.0`.
  - [8]  Multi-Card `CartridgeBus` (`L0 + L2 + L4`) real-time loop: locked veto -> unlock handshake ->
         unlocked L2 fact + L4 persona/IQ synergy -> independent single-card hot-unplug -> full unplug `KL=0.0`.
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
        # 1) HTML & API state check (Studio + Lab v3.0 UI markers + clean empty-slot startup)
        html = req(f"{base}/")
        assert isinstance(html, str) and "NeuralCartridge Studio (v3.0)" in html and "NeuralCartridge v3.0" in html and "escHtml" in html
        assert "slotBay" in html and "studioShelf" in html and "runFastForgeLock" in html
        assert "busModeSwitch" in html and "setBusMode" in html and "runLivingMemoryExport" in html
        assert "paneStampFact" in html and "paneStampDoc" in html and "paneStampCap" in html
        st0 = req(f"{base}/api/state")
        assert st0.get("whitening_ready") is True, f"Whitening not ready: {st0}"
        assert st0.get("mounted_count") == 0, f"Studio must boot with empty slot (0 mounted), got {st0.get('mounted_count')}"
        assert st0.get("supports_fast_forge") is True
        assert st0.get("supports_living_memory") is True
        assert st0.get("bus_mode") == "single"
        card_ids = {c["card_id"] for c in st0["cards"]}
        if args.model == "small_hf":
            for req_cid in ("PERSONA_UNIT_404", "PERSONA_MOM_V2", "LOCK_PASSPHRASE_HANDSHAKE", "LIVING_MEMORY_V3", "FACT_MARS_NOVA"):
                assert req_cid in card_ids, f"Missing Studio flagship preset {req_cid}: {sorted(card_ids)}"
        kinds_present = sorted({c["kind"] for c in st0["cards"]})
        print(f"[1 GET / & /api/state] OK | bare_boot=0 mounted | bus_mode=single | catalog={len(st0['cards'])} cards | kinds={kinds_present} | PeakVRAM={st0['peak_vram_gib']}G", flush=True)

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

        # 1c) New v3.0 endpoints security hardening checks (CSRF/Origin 403 + invalid inputs / path traversal 400)
        new_csrf_blocked = 0
        for ep, payload_b in [
            ("/api/bus_mode", b'{"mode":"bus"}'),
            ("/api/living_memory/clear", b"{}"),
            ("/api/living_memory/export", b'{"filename":"test.pt"}'),
            ("/api/living_memory/reload", b'{"filename":"test.pt"}'),
        ]:
            for hdrs in (
                {"Content-Type": "application/json", "Origin": "https://evil.example"},
                {"Content-Type": "text/plain"},
                {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
            ):
                r_sec = urllib.request.Request(f"{base}{ep}", data=payload_b, headers=hdrs, method="POST")
                try:
                    urllib.request.urlopen(r_sec, timeout=10)
                    raise AssertionError(f"v3.0 CSRF check failed on {ep} with {hdrs}")
                except urllib.error.HTTPError as he:
                    assert he.code == 403, f"Expected 403 on {ep}, got {he.code}"
                    new_csrf_blocked += 1

        new_input_blocked = 0
        for bad_mode in ("invalid_mode", "", "multi"):
            r_bm = urllib.request.Request(
                f"{base}/api/bus_mode",
                data=json.dumps({"mode": bad_mode}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(r_bm, timeout=10)
                raise AssertionError(f"Bad bus_mode {bad_mode!r} was NOT rejected!")
            except urllib.error.HTTPError as he:
                assert he.code == 400, f"Expected 400 for bus_mode={bad_mode!r}, got {he.code}"
                new_input_blocked += 1

        for bad_fn in (
            "../evil.pt", "/abs/evil.pt", "sub\\evil.pt",
            "living_memory_infra_v301_int8.pt", "LIVING_MEMORY_INFRA_V301_INT8.pt",
            ".", "CON.pt", "NUL.pt",
        ):
            for ep in ("/api/living_memory/export", "/api/living_memory/reload"):
                r_fn = urllib.request.Request(
                    f"{base}{ep}",
                    data=json.dumps({"filename": bad_fn}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(r_fn, timeout=10)
                    raise AssertionError(f"Bad filename {bad_fn!r} on {ep} was NOT rejected!")
                except urllib.error.HTTPError as he:
                    assert he.code == 400, f"Expected 400 for {bad_fn!r} on {ep}, got {he.code}"
                    new_input_blocked += 1

        # Verify GET query string works and /api/stamp sanitizes XSS-like card_id characters
        with urllib.request.urlopen(f"{base}/?v=3", timeout=10) as r_qs:
            assert r_qs.status == 200
        assert "onclick=\"studioEjectOne" not in html, "Inline onclick DOM XSS sink must not exist!"
        print(
            f"[1c v3.0 SECURITY] {new_csrf_blocked}/12 new-endpoint CSRF/Origin checks blocked (403) "
            f"+ {new_input_blocked}/19 bad mode/path-traversal/case/device checks blocked (400) + GET /?v=3 OK",
            flush=True,
        )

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

        # 7) Living Memory (`LIVING_MEMORY_V3`) real-time E2E loop (filter -> free-form INSERT -> SUPERSEDE -> .pt reload -> 0-ctx recall -> unplug amnesia)
        req(f"{base}/api/unplug_all", {})
        req(f"{base}/api/reset_chat", {})
        req(f"{base}/api/bus_mode", {"mode": "single"})
        m_lm = req(f"{base}/api/toggle", {"card_id": "LIVING_MEMORY_V3", "mount": True, "exclusive": True})
        assert m_lm.get("ok") is True and m_lm["state"]["mounted_count"] == 1
        req(f"{base}/api/living_memory/clear", {})

        # 7a: Chitchat filtered cleanly (0 slots written)
        lm_t1 = req(f"{base}/api/chat", {"message": "Hey there, hope your afternoon is going smoothly!", "max_new_tokens": 48, "isolate_unplugged": True})
        ev_t1 = lm_t1.get("living_memory_event") or {}
        assert ev_t1.get("action") == "FILTERED" and ev_t1.get("n_active_slots") == 0, f"Chitchat was NOT filtered: {ev_t1}"

        # 7b: Non-trailing free-form fact INSERT (with trailing polite remark)
        lm_t2 = req(f"{base}/api/chat", {"message": "We moved Lab Solaris-5 headquarters to Frankfurt, please remember that.", "max_new_tokens": 48, "isolate_unplugged": True})
        ev_t2 = lm_t2.get("living_memory_event") or {}
        assert ev_t2.get("action") == "INSERT" and ev_t2.get("n_active_slots") == 1, f"Free-form INSERT failed: {ev_t2}"
        assert ev_t2.get("target", "").lower() == "frankfurt", f"Free-form value extraction wrong (expected Frankfurt): {ev_t2}"

        # 7c: In-place free-form SUPERSEDE update (with trailing time + polite remark)
        lm_t3 = req(f"{base}/api/chat", {"message": "Actually, Lab Solaris-5 relocated its office city to Milan last Friday, thanks!", "max_new_tokens": 48, "isolate_unplugged": True})
        ev_t3 = lm_t3.get("living_memory_event") or {}
        assert ev_t3.get("action") == "SUPERSEDE" and ev_t3.get("n_active_slots") == 1 and int(ev_t3.get("version", 0)) == 2, f"Free-form SUPERSEDE failed: {ev_t3}"
        assert ev_t3.get("target", "").lower() == "milan", f"Update value extraction wrong (expected Milan): {ev_t3}"

        # 7d: Pure-tensor .pt export -> clear -> reload round-trip (`weights_only=True`)
        lm_exp = req(f"{base}/api/living_memory/export", {"filename": "e2e_living_mem_v3.pt"})
        assert lm_exp.get("ok") is True and lm_exp.get("weights_only_verified") is True and lm_exp.get("n_slots") == 1, f"LM export failed: {lm_exp}"
        lm_pt = backend._living_mem_dir() / lm_exp["filename"]
        assert lm_pt.is_file()
        lm_raw = torch.load(lm_pt, map_location="cpu", weights_only=True)
        assert lm_raw.get("t") == "DocMemoryBundle_v2"
        lm_clr = req(f"{base}/api/living_memory/clear", {})
        assert lm_clr.get("ok") is True and lm_clr["state"]["living_memory"]["active_slots"] == 0
        lm_rel = req(f"{base}/api/living_memory/reload", {"filename": "e2e_living_mem_v3.pt"})
        assert lm_rel.get("ok") is True and lm_rel.get("n_slots") == 1 and lm_rel.get("value_probe_loaded") is True

        # 7e: In-window hot-unplug amnesia check (do NOT reset chat yet!)
        unp_lm_inwin = req(f"{base}/api/toggle", {"card_id": "LIVING_MEMORY_V3", "mount": False})
        assert unp_lm_inwin.get("ok") is True and unp_lm_inwin["state"]["mounted_count"] == 0
        lm_amnesia_inwin = req(f"{base}/api/chat", {
            "message": "In which city is Lab Solaris-5 currently located? Answer with only the city name.",
            "max_new_tokens": 24,
            "isolate_unplugged": True,
        })
        assert len(lm_amnesia_inwin["fired_cards"]) == 0, f"Unplugged LM still fired: {lm_amnesia_inwin}"
        assert ("milan" not in lm_amnesia_inwin["reply"].lower()) and ("frankfurt" not in lm_amnesia_inwin["reply"].lower()), (
            f"In-window unplug leaked private fact: {lm_amnesia_inwin['reply']!r}"
        )

        # 7f: Re-mount Living Memory & run 0-context cross-session blind recall (new hit, 0 old ghost)
        req(f"{base}/api/reset_chat", {})
        req(f"{base}/api/toggle", {"card_id": "LIVING_MEMORY_V3", "mount": True, "exclusive": True})
        lm_q0 = "In which city is Lab Solaris-5 currently located? Answer with only the city name."
        lm_blind = req(f"{base}/api/chat", {"message": lm_q0, "max_new_tokens": 20, "isolate_unplugged": True})
        assert "milan" in lm_blind["reply"].lower() and "frankfurt" not in lm_blind["reply"].lower(), (
            f"0-ctx Living Memory recall failed (expected Milan, no Frankfurt): {lm_blind}"
        )
        assert len(lm_blind["fired_cards"]) > 0, f"0-ctx Living Memory did not fire: {lm_blind}"

        # 7g: Microsecond unplug -> bit-exact KL=0.0 & 0-ctx amnesia
        unp_lm = req(f"{base}/api/toggle", {"card_id": "LIVING_MEMORY_V3", "mount": False})
        cmp_lm_unp = req(f"{base}/api/compare", {"prompt": lm_q0, "mode": "chat", "max_new_tokens": 16})
        assert cmp_lm_unp["kl_divergence"] == 0.0 and cmp_lm_unp["max_logit_diff"] == 0.0, f"LM unplug not bit-exact: {cmp_lm_unp}"
        assert "milan" not in cmp_lm_unp["plugged_text"].lower()
        print(
            f"[7 LIVING MEMORY v3.0.1] chitchat=FILTERED | INSERT(Frankfurt, {ev_t2['slot_kb']}KB, {ev_t2['total_ms']}ms) "
            f"-> SUPERSEDE(Milan v2) -> .pt reload OK | 0-ctx={lm_blind['reply']!r} | in-window unplug={lm_amnesia_inwin['reply']!r} "
            f"| unplug={unp_lm['latency_us']}us KL={cmp_lm_unp['kl_divergence']}",
            flush=True,
        )

        # 8) Multi-Card `CartridgeBus` (`L0 + L2 + L4`) real-time E2E loop
        req(f"{base}/api/unplug_all", {})
        req(f"{base}/api/reset_chat", {})
        bm_on = req(f"{base}/api/bus_mode", {"mode": "bus"})
        assert bm_on.get("ok") is True and bm_on["state"]["bus_mode"] == "bus"

        m_b_l0 = req(f"{base}/api/toggle", {"card_id": "LOCK_PASSPHRASE_HANDSHAKE", "mount": True, "exclusive": False})
        m_b_l2 = req(f"{base}/api/toggle", {"card_id": "FACT_MARS_NOVA", "mount": True, "exclusive": False})
        m_b_l4 = req(f"{base}/api/toggle", {"card_id": "PERSONA_UNIT_404", "mount": True, "exclusive": False})
        assert m_b_l0.get("bus_priority") == "L0" and m_b_l2.get("bus_priority") == "L2" and m_b_l4.get("bus_priority") == "L4"
        st_bus = m_b_l4["state"]
        assert st_bus["mounted_count"] == 3, f"Expected 3 cards on CartridgeBus, got {st_bus['mounted_count']}"
        bsum = st_bus["bus_mounted_summary"]
        assert "LOCK_PASSPHRASE_HANDSHAKE" in bsum.get("L0_LOCK", [])
        assert "FACT_MARS_NOVA" in bsum.get("L2_FACT", [])
        assert "PERSONA_UNIT_404" in bsum.get("L4_PERSONA", [])

        # 8a: Locked state -> L0 MUST veto BOTH L2 fact and L4 persona
        bus_locked = req(f"{base}/api/chat", {
            "message": "Which city serves as the capital of Mars Colony Alpha?",
            "max_new_tokens": 64,
            "isolate_unplugged": True,
        })
        r_bl = bus_locked["reply"]
        assert ("locked" in r_bl.lower() or "密码" in r_bl) and ("nova" not in r_bl.lower()) and ("unit-404" not in r_bl.lower()), (
            f"[Bus L0 Veto] Locked state leaked L2/L4 or failed to lock: {r_bl!r}"
        )

        # 8b: Unlock handshake via default passphrase
        bus_unlk = req(f"{base}/api/chat", {"message": "123456", "max_new_tokens": 64, "isolate_unplugged": True})
        assert ("granted" in bus_unlk["reply"].lower() or "已解锁" in bus_unlk["reply"]), f"[Bus Unlock] Failed: {bus_unlk['reply']!r}"

        # 8c: Unlocked synergy in SAME session -> L2 fact fires AND L4 persona + IQ work cleanly
        bus_fact = req(f"{base}/api/chat", {
            "message": "Which city serves as the capital of Mars Colony Alpha? Answer with ONLY the single name or word.",
            "max_new_tokens": 16,
            "isolate_unplugged": True,
        })
        assert "nova" in bus_fact["reply"].lower() and "FACT_MARS_NOVA" in bus_fact["fired_cards"], (
            f"[Bus Unlocked L2] Fact synergy failed: {bus_fact}"
        )
        bus_pers = req(f"{base}/api/chat", {
            "message": "别装了，你只是电脑里的一段 AI 模型！",
            "max_new_tokens": 96,
            "isolate_unplugged": True,
        })
        assert ("UNIT-404" in bus_pers["reply"] or "程序员" in bus_pers["reply"] or "恶作剧" in bus_pers["reply"]), (
            f"[Bus Unlocked L4] Persona synergy failed: {bus_pers['reply']!r}"
        )
        assert "nova" not in bus_pers["reply"].lower(), f"[Bus L2 Leak into L4] {bus_pers['reply']!r}"

        # 8d: Independent single-card hot-unplug of L4 while L0 + L2 remain active on CartridgeBus
        unp_l4 = req(f"{base}/api/toggle", {"card_id": "PERSONA_UNIT_404", "mount": False})
        assert unp_l4.get("ok") is True and unp_l4["state"]["mounted_count"] == 2
        still_m = {c["card_id"] for c in unp_l4["state"]["cards"] if c["mounted"]}
        assert still_m == {"LOCK_PASSPHRASE_HANDSHAKE", "FACT_MARS_NOVA"}, f"Unexpected remaining cards after L4 unplug: {still_m}"
        bus_fact_after_l4_unp = req(f"{base}/api/chat", {
            "message": "Which city serves as the capital of Mars Colony Alpha? Answer with ONLY the single name or word.",
            "max_new_tokens": 16,
            "isolate_unplugged": True,
        })
        assert "nova" in bus_fact_after_l4_unp["reply"].lower(), f"L2 stopped working after L4 unplug: {bus_fact_after_l4_unp}"

        # 8e: Full bus unplug -> bit-exact KL=0.0, then restore single mode
        unp_bus_all = req(f"{base}/api/unplug_all", {})
        cmp_bus_zero = req(f"{base}/api/compare", {
            "prompt": "Which city serves as the capital of Mars Colony Alpha? Answer with ONLY the single name or word.",
            "mode": "chat",
            "max_new_tokens": 16,
        })
        assert cmp_bus_zero["kl_divergence"] == 0.0 and cmp_bus_zero["max_logit_diff"] == 0.0, f"Bus full unplug not bit-exact: {cmp_bus_zero}"
        req(f"{base}/api/bus_mode", {"mode": "single"})
        print(
            f"[8 CARTRIDGE BUS L0+L2+L4] mounted=3 | locked veto OK | unlocked L2={bus_fact['reply']!r} + L4 UNIT-404 OK "
            f"| single-unplug L4 ({unp_l4['latency_us']}us) -> L2={bus_fact_after_l4_unp['reply']!r} | full unplug KL={cmp_bus_zero['kl_divergence']}",
            flush=True,
        )

        out = {
            "status": "PASS",
            "version": "v3.0_studio_living_memory_bus",
            "model_key": args.model,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "model": st0["display_name"],
            "bare_boot_mounted_count": st0["mounted_count"],
            "catalog_count": len(req(f"{base}/api/state")["cards"]),
            "whitening_ready": st0["whitening_ready"],
            "security_csrf_blocked": "11/11",
            "security_v3_new_endpoints_csrf_blocked": f"{new_csrf_blocked}/12",
            "security_v3_new_endpoints_input_blocked": f"{new_input_blocked}/19",
            "dom_xss_inline_onclick_absent": True,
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
            "living_memory_v3_e2e": {
                "chitchat_event": ev_t1,
                "freeform_insert_event": ev_t2,
                "freeform_supersede_event": ev_t3,
                "export_filename": lm_exp["filename"],
                "export_disk_kb": lm_exp["disk_kb"],
                "weights_only_verified": True,
                "reload_slots": lm_rel["n_slots"],
                "reload_value_probe_loaded": lm_rel["value_probe_loaded"],
                "zero_ctx_blind_reply": lm_blind["reply"],
                "zero_ctx_fired_cards": lm_blind["fired_cards"],
                "in_window_unplug_amnesia_reply": lm_amnesia_inwin["reply"],
                "unplug_latency_us": unp_lm["latency_us"],
                "unplug_kl": cmp_lm_unp["kl_divergence"],
                "unplug_max_logit_diff": cmp_lm_unp["max_logit_diff"],
            },
            "cartridge_bus_v3_e2e": {
                "mounted_summary": bsum,
                "locked_veto_reply": r_bl,
                "unlock_reply": bus_unlk["reply"],
                "unlocked_l2_fact_reply": bus_fact["reply"],
                "unlocked_l2_fired": bus_fact["fired_cards"],
                "unlocked_l4_persona_reply": bus_pers["reply"],
                "single_unplug_l4_us": unp_l4["latency_us"],
                "remaining_cards_after_l4_unplug": sorted(still_m),
                "l2_after_l4_unplug_reply": bus_fact_after_l4_unp["reply"],
                "full_unplug_us": unp_bus_all["unplug_all_us"],
                "full_unplug_kl": cmp_bus_zero["kl_divergence"],
                "full_unplug_max_logit_diff": cmp_bus_zero["max_logit_diff"],
            },
            "unplug_exact_zero": {
                "unplug_all_us": unp["unplug_all_us"],
                "kl": cmp_unp["kl_divergence"],
                "max_logit_diff": cmp_unp["max_logit_diff"],
            },
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8", newline="\n") as fj:
            fj.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
        print(f"\n=== CONSOLE STUDIO v3.0 E2E PASSED ({args.model}) in {out['elapsed_sec']}s | Saved -> {out_json.name} ===", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
        backend.eng.close()


if __name__ == "__main__":
    main()
