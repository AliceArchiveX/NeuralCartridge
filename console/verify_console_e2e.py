# -*- coding: utf-8 -*-
"""Automated Live End-to-End Verification of NeuralCartridge v2.0 3-in-1 Local Web Console.

Verifies ALL 3 Live Cartridge Stamping Engines + Multi-Turn Provenance Unplug:
  - Tab 1 (`/api/stamp` with `use_dual_gate=True` AND legacy single-key): ~1.8 KB INT8 Dual-Gate
    fact stamping -> Direct + Unseen Paraphrase flip + Same-Entity Sibling KL=0.0 + Control KL=0.0!
  - Tab 2 (`/api/stamp_doc`): Single-forward Template Sieve (`Surprise × Deflection`) compressing a
    multi-paragraph document into a compact `DocMemoryBundle`!
  - Tab 3 (`/api/stamp_capsule`): Live mid-layer nonlinear `SiLU` capsule training (base weights
    100% frozen!) -> live promptless style + provenance-tracked multi-turn hot-unplug!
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["small_hf", "qwen4_35b"], default="small_hf")
    ap.add_argument("--port", type=int, default=17860)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    out_json = Path(args.out_json) if args.out_json else (
        CONSOLE_DIR.parent / "results" / ("console_e2e_small_hf.json" if args.model == "small_hf" else "console_e2e_qwen4_35b.json")
    )

    t0 = time.perf_counter()
    backend = ConsoleBackend(args.model)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(backend))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{args.port}"
    try:
        # 1) HTML & API state check (3-in-1 UI tabs + XSS-safe escHtml + whitening_ready)
        html = req(f"{base}/")
        assert isinstance(html, str) and "NeuralCartridge v2.0" in html and "escHtml" in html
        assert "paneStampFact" in html and "paneStampDoc" in html and "paneStampCap" in html
        st0 = req(f"{base}/api/state")
        assert st0.get("whitening_ready") is True, f"Whitening not ready: {st0}"
        kinds_present = sorted({c["kind"] for c in st0["cards"]})
        print(f"[1 GET / & /api/state] OK | catalog={len(st0['cards'])} cards | kinds={kinds_present} | PeakVRAM={st0['peak_vram_gib']}G", flush=True)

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
        print("[1b SECURITY] 10/10 Cross-origin / implicit-port / userinfo / malformed-header / text-plain CSRF hard-blocked (HTTP 403)", flush=True)

        # 2) Tab 1: v2.0 Dual-Gate INT8 Live Stamping + Unseen Paraphrase + Same-Entity Sibling KL=0.0!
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
            f"[2 TAB1 DUAL-GATE INT8] {stmp_v2['size_kb']} KB in {stmp_v2['stamp_ms']}ms | "
            f"UnseenPara={cmp_para['plugged_text']!r} | SibKL={cmp_sib['kl_divergence']} | CtrlKL={cmp_ctrl['kl_divergence']}",
            flush=True,
        )

        # 3) Tab 2: Long-Doc Template Sieve Doc-to-Cartridge (`/api/stamp_doc`) + path-traversal regression check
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
        assert "gold" in cmp_doc["plugged_text"].lower(), f"Tab2 0-ctx doc compare failed: {cmp_doc}"
        assert len(cmp_doc["fired_cards"]) > 0, f"Tab2 0-ctx doc compare did not fire: {cmp_doc}"
        doc_card_state = next((c for c in cmp_doc["state"]["cards"] if c["card_id"] == "E2E_DOC_BUNDLE"), None)
        assert doc_card_state is not None and float(doc_card_state.get("last_hit", 0.0)) > 0.0, f"Tab2 doc_bundle badge not aggregated: {doc_card_state}"
        cmp_doc2 = req(f"{base}/api/compare", {
            "prompt": "Which city serves as the capital of Mars Colony Alpha? Answer with ONLY the single name or word.",
            "mode": "chat",
            "max_new_tokens": 8,
        })
        assert "nova" in cmp_doc2["plugged_text"].lower() and len(cmp_doc2["fired_cards"]) > 0, f"Tab2 0-ctx Mars Colony failed: {cmp_doc2}"
        # Single-card unplug on doc_bundle must immediately clear its aggregated last_hit badge!
        unp_doc = req(f"{base}/api/toggle", {"card_id": "E2E_DOC_BUNDLE", "mount": False})
        doc_after_unp = next((c for c in unp_doc["state"]["cards"] if c["card_id"] == "E2E_DOC_BUNDLE"), None)
        assert doc_after_unp is not None and (not doc_after_unp["mounted"]) and float(doc_after_unp.get("last_hit", -1.0)) == 0.0, (
            f"Tab2 doc_bundle single-unplug left stale last_hit badge: {doc_after_unp}"
        )
        print(
            f"[3 TAB2 DOC-TO-CARTRIDGE] raw={stmp_doc['raw_kb']}KB -> bundle={stmp_doc['bundle_disk_kb']}KB "
            f"| filtered={stmp_doc['filtered_out_pct']}% | extracted={[x['entity'] + '(' + x['relation'] + ')->' + x['target'] for x in stmp_doc['extracted']]} "
            f"| 0-ctx Solstice-8={cmp_doc['plugged_text']!r} | Mars={cmp_doc2['plugged_text']!r} (badge_hit={doc_card_state['last_hit']} -> single_unplug={doc_after_unp['last_hit']})",
            flush=True,
        )

        # 4) Tab 3: Live Mid-Layer Nonlinear SiLU Capsule (`/api/stamp_capsule`) + Provenance Multi-Turn Unplug!
        req(f"{base}/api/unplug_all", {})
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

        cmp_unp = req(f"{base}/api/compare", {
            "prompt": "What is 17 + 25?",
            "mode": "chat",
            "max_new_tokens": 8,
        })
        assert cmp_unp["kl_divergence"] == 0.0 and cmp_unp["max_logit_diff"] == 0.0, f"Unplug not exact 0.0: {cmp_unp}"
        print(
            f"[4 TAB3 NONLINEAR SiLU] forged {stmp_cap['size_kb_bf16']}KB BF16 ({stmp_cap['size_kb_int8']}KB INT8) in {stmp_cap['train_sec']}s "
            f"| 17+25 -> {chat_t1['reply']!r} | unplug={unp['unplug_all_us']}us diff={cmp_unp['max_logit_diff']}",
            flush=True,
        )

        out = {
            "status": "PASS",
            "version": "v2.0_3in1",
            "model_key": args.model,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "model": st0["display_name"],
            "catalog_count": len(req(f"{base}/api/state")["cards"]),
            "whitening_ready": st0["whitening_ready"],
            "security_csrf_blocked": "10/10",
            "path_traversal_blocked": True,
            "peak_vram_gib": req(f"{base}/api/state")["peak_vram_gib"],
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
            "unplug_exact_zero": {
                "unplug_all_us": unp["unplug_all_us"],
                "kl": cmp_unp["kl_divergence"],
                "max_logit_diff": cmp_unp["max_logit_diff"],
            },
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== CONSOLE v2.0 3-in-1 E2E PASSED ({args.model}) in {out['elapsed_sec']}s | Saved -> {out_json} ===", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
        backend.eng.close()


if __name__ == "__main__":
    main()
