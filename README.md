# NeuralCartridge v3.0

**Plug memories, behavior rules, and 3D robot reflexes into frozen AI models like game cartridges. Each module attaches to the residual stream, leaves queries outside its scope bit-exact (`KL = 0.0`), and unplugs in microseconds. Every benchmark can run within 8 GB of VRAM.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AliceArchiveX/NeuralCartridge/blob/main/quickstart_colab.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![VRAM: Fits in 8 GB](https://img.shields.io/badge/VRAM-Fits_in_8GB-teal.svg)](#hardware-and-reproducibility-tiers)
[![Contact](https://img.shields.io/badge/Contact-alicearchivex%40gmail.com-slate.svg)](mailto:alicearchivex@gmail.com)

[English](README.md) | [简体中文](README_ZH.md)

---

## What It Does

Open a new chat window and an LLM forgets everything. Putting tens of thousands of tokens of history, docs, or rules into every prompt increases prefill latency, KV-cache memory, and token cost, and can shift unrelated answers.

**NeuralCartridge** attaches small gated tensor modules (4 KB to 9 MB) directly onto a frozen model's residual stream, leaving base weights untouched. When a prompt falls outside a cartridge's scope, its gate outputs exact zero (`KL = 0.0` bit-for-bit). Matching cartridges hot-load in milliseconds and detach in microseconds.

1. **Tier 1: Fact Patches & Long-Doc Bundles (4-10 KB/fact, ~72 KB/doc, zero backprop).** Patch private or updated facts into frozen 0.5B-748B models in 6-19 ms using a closed-form whitened dual-gate (`G_ent ∩ G_rel`) and an INT8 rank-1 payload. You can also pack a 26,589-token document into a 71.82 KB executable file smaller than the raw `.txt`, queried with zero doc tokens in context (`42/42` exact `KL = 0.0`).
2. **Tier 2: Promptless Rules, Safety Guards, Neural Locks & Personas (96-321 KB INT8).** With `system_prompt=""`, mount mid-layer `SiLU` capsules (`L16..L30`) to enforce raw JSON (`8/8`), fence-free Python code (`6/6`), gated medical safety protocols (`8/8`, `34/34` exact `KL = 0.0`), switchable personas (including an `8/8` zero-4th-wall bilingual persona), or a 320.5 KB pure neural-residual multi-turn password lock (`123456`, zero `if/else` wrapper). INT8 matches BF16 with zero drop.
3. **Tier 3: Macro Topic-Gated Cartridges (9.05 MB INT8 disk / 18.0 MB BF16 active + 22 KB neural gate, `exp14`).** These are CPU-offloaded parallel SwiGLU adapters (MoE-style FFN LoRA, 0.00 MB VRAM while dormant) trained offline on curated Q&A pairs distilled from 10K-16K token transcripts. A 22.04 KB white-box residual router (`TopicMotherGate`, zero keywords or regex) hot-loads the active topic in ~5.3 ms, switches topics with provenance isolation, and exits back to `40/40` exact `KL = 0.0`. On an 8 GB GPU streaming a 35B model from host RAM (~40 GiB), a 0-history card skips 37 prefill chunk passes of an 18,476-token noisy haystack: 93.4x faster TTFT (`3.74 s` vs `349.3 s`), 24.1x less active GPU memory (`18.0 MB` vs `434.2 MB`), and 10.8x lower PeakVRAM (`0.21` vs `2.26 GiB`). The trade-off is lossy recall: full long context still gives a fuller root cause on `P3_bug`.
4. **3D Robot Reflexes (4-12 KB on Physical Intelligence `pi0.5`).** A 4.0 KB Pre-LM SigLIP guard watches for real 3D MuJoCo `mocap` intruders at 62.2 Hz (`16.1 ms`, `0/528` safe false positives, `192/200` hazard steps, `4/4` autonomous resume). A 12.0 KB entity-span card swaps pick-and-place goals across unseen shifted prompts (`3/3`, `0.0` control leak).
5. **Cross-Model Cartridge Transfer (`exp16`, `0.5B -> 35B`).** An offline neutral Rosetta Bridge (`src/rosetta_bridge.py`, 300 fit / 60 val anchors) aligns `Qwen2.5-0.5B-Instruct` (Dense, `d=896`, `hc=1`, `vocab=151,936`) to `Qwen4-35B-A3B-FP8` (DeltaNet+QSA MoE, `d=2048`, `hc=4`, `vocab=248,320`). With zero target training data and zero target backprop, a transferred medical safety gate (last-token branch) reaches `AUROC = 1.0000` (`7/8` at fixed `th=0.50`, `0/34` FPR, unplug `4.4 us -> KL = 0.0`). On `MODE_STRICT_JSON_V2`, a 0.5B capsule (forged in `1.73 s`) drops 35B Step-0 CE by `-0.388 nats` and hits `CE = 0.0175` (`8/8` strict JSON) in 3 steps (`47.5 s`), outperforming both Cold-Start (`6.65x` higher CE) and a 1:1 norm-matched random signed-permutation orthogonal bridge control (`5.08x` higher CE, `8/8` JSON incl. `"JPY"`).
6. **Zero-Interference Multi-Card Neural Arbitration Bus (`exp17`, 24-47 Concurrent Cards).** Mounting heterogeneous cartridges simultaneously (`L0 Lock + L1 Medical Guard + 20-43 Fact Cards + L3 Strict JSON + L4 Persona`) collapses under naive residual addition (`9.1%` on 0.5B 24-card 5-class; `0/6` Lock, `0/6` Guard, `0/10` Facts, and `mean KL = 7.99` on 35B 47-card stack). [`src/cartridge_bus.py`](src/cartridge_bus.py) introduces a pure-tensor hardware priority bus (`L0 > L1 > L2 > L3 > L4`) with early neural veto gates (CAL-only weights), branchless Gram-Schmidt orthogonal decoupling, and a `0.89 ms/card` `L16` GEdit pre-sense shield (`88.4 KB INT8`). On `Qwen4-35B` with 47 concurrent cards (`PeakVRAM <= 2.30 GiB`), it recovers `6/6` Lock, `6/6` Med/Wrong, `2/4*` Grant (`4/4` in 4-class), `6/6` Medical Guard, `6/10` exact whole-word Facts (`100%` of the `6/10` single-card ceiling; `7/10` first-subword, invariant from 20 to 43 facts), `1/3` Persona (`2/3` in 4-class; restored `True` `5.1 us` after JSON unplug), `3/3` IQ, `4/4` JSON+Answer, exact `KL = 0.000000` on 45 conditional cards, `5.1 us` single-card hot-unplug, and `81.1 us/layer` GPU-synced decode arbitration latency.
7. **Online Self-Consolidating Living Memory Cartridge (`exp18`, `v3.0.1`, `0.5B` & `Qwen4-35B`).** [`src/living_memory.py`](src/living_memory.py) turns residual memory into an online chat-time cartridge that writes itself while chatting, overwrites outdated facts in place, and forgets cleanly when unplugged. In `v3.0.1`, the trailing-word `words[-1]` shortcut is replaced by an entity-free INT8 `ValueRoleProbe` (`14.22 KB` on 0.5B / `32.22 KB` on 35B, `weights_only=True`) combined with single-forward token surprisal (`per_tok_ce`) for bilingual free-form extraction (trailing polite remarks, mid-sentence values, fronted values, and Chinese statements) under strict zero-leakage separation (`max_train_test_content_jaccard = 0.3636`, zero entity/value overlap). Across the 80-turn regression benchmark (`61` filler turns = `76.25%`, `12` initial facts, `5` updates, `2` reinforcements), unified main-stream sieve thresholds (`0.65 / 0.35 / 0.50`) reject **`61/61 (100.0%)`** fillers (`0/61` FP) on BOTH `0.5B` and `35B`, recalling **`19/19 (100.0%)`** on `0.5B` and **`18/19 (94.7%)`** streaming (`19/19` equal-budget) on `35B`, keeping **`0.0%`** old-value ghost errors (`0.5B`: `63.33 KB` disk / `21.35 KB` slots, `11/12` direct & para, `Cap6 6/6`; `35B`: `127.39 KB` disk / `48.45 KB` slots, `10/12` clean semantic direct & `9/12` para, `PeakVRAM = 1.754 GiB`), **`30/30`** exact `KL = 0.0` on MMLU + general controls, and **`44.9-135.1 us`** privacy hot-unplug (`max_logit_diff = 0.0`, `0/12` leaked). On the new 24-turn unseen bilingual free-form blind benchmark (under the exact same unified `0.65 / 0.35 / 0.50` thresholds), value extraction jumps from `0/12 (0.0%)` under legacy `words[-1]` to **`12/12 (100.0%)`** on BOTH `0.5B` and `35B`, lifting 0-context blind QA from `1/8 (12.5%)` / `0/8 (0.0%)` to **`5/8 (62.5%)`** on both scales (`0/4 = 0.0%` old-value ghost).

This project sits in the same residual-stream intervention family as ReFT, parallel low-rank adapters, and representation steering. The focus here is hard-deadzone `KL = 0.0` isolation, microsecond host unplug, and single-8 GB-GPU reproducibility.

---

## Quick Start, 0.5B Baselines & Local Web Console

Run the Dual-Gate INT8 stamper, 4-way baseline comparison, Tier-3 multi-topic session demo, and NeuralCartridge Studio on CPU, Mac MPS, free Colab T4 (`float16` safe), or GPU using public [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct):

```bash
git clone https://github.com/AliceArchiveX/NeuralCartridge.git
cd NeuralCartridge
pip install torch transformers accelerate

# 1) 14-second v2.0 CLI quickstart (1.78 KB INT8 dual-gate, unseen paraphrases, KL=0.0)
python -B quickstart_small_model.py

# 2) 15-second 4-way baseline comparison (Base vs System Prompt vs Rank-4 LoRA vs Dual-Gate INT8)
python -B scripts/compare_05b_baselines.py

# 3) <2-minute Tier-3 Macro Topic-Gated Cartridge demo (2x 2.66 MB INT8 + 14.9 KB gate, 20/20 KL=0, 4-turn session)
python -B scripts/quickstart_macro_card_05b.py

# 4) NeuralCartridge Studio Local Cartridge Deck (clean single-column chat + live Fast-Forge neural lock + optional 3-in-1 Lab)
# Default 0.5B runs fast even on CPU; for fluent freeform chat on an 8 GB GPU, pass --hf-model Qwen/Qwen2.5-3B-Instruct or --model qwen4_35b
python -B console/server.py --model small_hf --host 127.0.0.1 --port 7860
```

Or run in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AliceArchiveX/NeuralCartridge/blob/main/quickstart_colab.ipynb) ([`quickstart_colab.ipynb`](quickstart_colab.ipynb)).

### Public 0.5B 4-Way Baseline Comparison ([`results/baselines_05b_comparison.json`](results/baselines_05b_comparison.json))

All four methods inject the exact same 3 fictional facts (`NEW_FACTS_3`) into frozen `Qwen/Qwen2.5-0.5B-Instruct`, then evaluate syntax-distinct paraphrases, same-entity sibling questions, and unrelated real-world controls:

| Method (`Qwen/Qwen2.5-0.5B-Instruct`, `seed=42`) | Extra Prompt Tokens | Total Storage (3 Facts) | Build Time (Setup + Per-Fact) | Direct / Para / Hard-Para | Controls Acc | Same-Entity Siblings `KL = 0` (`max_kl`) | Controls `KL = 0` (`max_kl`) |
|---|---|---|---|---|---|---|---|
| **Base (Unmodified)** | `0` | `0 KB` | `0 ms` | `0/3` / `0/3` / `0/3` | `3/3` | `3/3` (`0.0`) | `3/3` (`0.0`) |
| **System Prompt Injection** | `+45 tok/turn` | `0.21 KB` | `0 ms` | `3/3` / `3/3` / `3/3` | `2/3` | `0/3` (`14.79`) | `0/3` (`0.80`) |
| **Rank-4 LoRA (`o_proj`, 5L, `lr=5e-4`, 24 steps, no replay)** | `0` | `70.0 KB BF16` | `4,128 ms` total (backprop) | `3/3` / `2/3` / `2/3` | `2/3` | `0/3` (`2.92`) | `0/3` (`0.58`) |
| **Rank-4 LoRA (`o_proj`, 5L, `lr=1e-3`, 24 steps, no replay)** | `0` | `70.0 KB BF16` | `4,430 ms` total (backprop) | `3/3` / `3/3` / `3/3` | `1/3` | `0/3` (`13.18`) | `0/3` (`13.07`) |
| **NeuralCartridge v2.0 Dual-Gate INT8** | **`0`** | **`12.48 KB`** (`3x1.78 KB` + `7.14 KB` `G_rel`) | `4.21 s` 1-time setup (`1.69 s` `G_rel` AdamW) + **`17.1 ms`/fact** (0 backprop) | **`3/3` / `3/3` / `3/3`** | **`3/3`** | **`3/3` (`0.000000`)** | **`3/3` (`0.000000`)** |

**Trade-offs:**
- **System Prompt** needs zero setup and accepts any phrasing, but costs prompt tokens every turn (`+45` raw; `+29` net when replacing Qwen2.5's 16-tok default; appending instead still drops controls to `2/3` with `max_kl = 1.07`) and shifts unrelated logits (`KL > 0`, lowering controls to `2/3`).
- **Un-gated Rank-4 LoRA** needs backprop per edit batch even at `lr=5e-4`. Storage stays fixed at `70.0 KB` for `r=4` (vs Dual-Gate's linear `7.14 + 1.78*N KB`), and exact `KL = 0` is `0/3` on both siblings and controls.
- **Dual-Gate INT8** pays a one-time schema setup (`4.21 s` total, including `1.69 s` of 260-step AdamW for the shared `7.14 KB` `G_rel` head) amortized across unlimited entities. Each new fact then stamps in `17.1 ms` closed-form (zero backprop, `1.78 KB`) with `0` prompt tokens, exact `KL = 0.0` isolation, and `8.9 us` hot-unplug (`max_logit_diff = 0.0` verified on `NEW_FACTS_3`).

Other offline verifications on `Qwen/Qwen2.5-0.5B-Instruct`:
- **CLI Quickstart** ([`results/quickstart_qwen25_05b.json`](results/quickstart_qwen25_05b.json), `13.9 s`): `1.78 KB INT8`/card (`18.49 KB` disk bundle), Direct `3/3`, Unseen Para `3/3`, Hard-Para `3/3` (`--raw`: `3/3 | 3/3 | 2/3`), Siblings `3/3` and Controls `3/3` at exact `KL = 0.0`, hot-unplug `52.1 us -> 0.0`.
- **Tier-3 Macro Quickstart** ([`results/macro_card_05b.json`](results/macro_card_05b.json), `<2 min`, `PeakVRAM = 1.53 GiB`): trains two `2.66 MB INT8` (`5.26 MB BF16`) SwiGLU cards plus a `14.90 KB` (`9.67 KB` payload) white-box `TopicMotherGate` (`L8, L10`). Passes `weights_only=True`, keeps exact BF16/INT8 parity (`AeroNote 2/3`, `StarSea 1/3`, honest refusal `2/2`, sanity checks `2/2`), hits `20/20` dormant `KL = 0.0`, and passes `4/4` multi-topic session transitions (`WAKEUP -> STAY_LATCHED -> SWITCH -> EXIT KL=0.0`, `3.79-4.93 ms` hot-load, `70.6-73.0 us` GPU tensor unload).
- **NeuralCartridge Studio v3.0 (Living Memory + Multi-Card `CartridgeBus` + Live Fast-Forge) E2E & Security** ([`results/console_e2e_small_hf.json`](results/console_e2e_small_hf.json), `86.8 s`, `PeakVRAM = 3.364 GiB`, fits in 8 GB VRAM):
  - **Studio UX & Local Security:** Boots into an empty-slot bare-model chat (`mounted_count = 0`, `bus_mode = "single"`) with browser-language auto-detection (`ZH / EN`), in-place provenance-isolated swap, and an optional 3-in-1 Lab drawer. Strict loopback `Host`/port/`Origin`/userinfo/path/`Sec-Fetch-Site`/`Content-Type` browser-CSRF checks block `11/11` existing + `12/12` new-endpoint forged POSTs (`HTTP 403`), `4/4` bad passphrases + `19/19` invalid bus modes, path-traversal, case-variant cache, and OS-reserved filenames (`HTTP 400`), DOM event listeners replace dynamic inline `onclick` handlers on slot cards, and every `.pt` loads with `weights_only=True`.
  - **Flagship Presets & Live Fast-Forge (`/api/forge_lock`):** Includes `PERSONA_UNIT_404`, `PERSONA_MOM_V2`, `LOCK_PASSPHRASE_HANDSHAKE`, `LIVING_MEMORY_V3`, and `FACT_MARS_NOVA`. Warm-start Fast-Forge builds custom pure-tensor locks for English (`banana42`, `12.14 s`, `95.12 KB` disk) and Chinese (`天王盖地虎`, `10.08 s`, `95.12 KB` disk), rejecting `3/3` wrong probes and unplugging in `1.9-3.0 us` (`KL = 0.0`).
  - **Live Living Memory Cartridge (`LIVING_MEMORY_V3`, `/api/living_memory/*`):** Runs the real v3.0.1 `OnlineTemplateSieve` + free-form `ValueRoleProbe` + geometric superseding during chat with per-bubble receipt badges and live slot/INT8 telemetry. E2E verifies chitchat `FILTERED` (`0` slots) -> non-trailing free-form `INSERT` (`Frankfurt`, `1.78 KB INT8`, `3.08 ms` write / `4.77 ms` total) -> free-form `SUPERSEDE` (`Milan`, `v2`, `5.24 ms` write, `1` active slot) -> `weights_only=True` `.pt` export (`40.33 KB`), clear, and reload -> 0-context blind recall (`"Milan"`, `0` old ghost) -> in-window provenance-isolated unplug amnesia (`6.8 us`, `KL = 0.0`, `max_logit_diff = 0.0`).
  - **Single-Slot / Multi-Card `CartridgeBus` Toggle (`/api/bus_mode`):** Defaults to single-slot mode; switching to `CartridgeBus` mounts heterogeneous cards concurrently under `L0..L4` priority labels (`L0 LOCK_PASSPHRASE_HANDSHAKE + L2 FACT_MARS_NOVA + L4 PERSONA_UNIT_404`). E2E verifies locked `L0` veto over both `L2` and `L4` -> passphrase unlock -> unlocked `L2` fact + `L4` persona synergy -> independent single-card `L4` hot-unplug (`15.6 us`, `L0+L2` remain active) -> full unplug (`5.7 us`, `KL = 0.0`, `max_logit_diff = 0.0`).
  - **Compatible 3-in-1 Lab Tools:** Tab 1 Dual-Gate INT8 (`1.78 KB`, `1.632 ms`, sibling & control `KL = 0.0`), Tab 2 Doc-to-Cartridge (`84.6%` prose filtered, both 0-ctx presets flipped), and Tab 3 live `SiLU` capsule (`3.69 s`, provenance unplug `5.9 us -> 0.0`).

---

## Core LLM Findings (v2.0 & v3.0 Across 0.5B-748B)

### 1. Tier 1: Dual-Gate (`G_ent ∩ G_rel`) + 25x INT8 Compression (`exp10`, `exp10b`)

Slice-rank tensor analysis shows strong cross-layer low-rank structure in multi-layer steering tensors (`mean_r1_collinearity = 0.9684` on DeepSeek-748B; `0.7593` on Qwen4-35B with `92.0%` mode-0 layer variance). v2.0 splits **entity detection** (`G_ent`, unit-sphere whitened span dendrite) from **relation classification** (`G_rel`, sequence+token discriminator trained on de-lexicalized generic frames) and compresses the payload to **CP Rank-(1,1,1) INT8**, replacing v1.0's `100-250 KB` late-layer single-key cards:

| Track (Concurrent, No External Router) | v1.0 Size / Direct / Entity-Unseen Para | v2.0 Size (Compression) | v2.0 Direct / Entity-Unseen Para (in-schema) / Hard-Para | Same-Entity Siblings (`KL = 0.0`) | MMLU-20 (`KL = 0.0`) | Hot-Unplug |
|---|---|---|---|---|---|---|
| **Qwen4-35B AB1 (44 Facts)** [`exp10`](results/qwen4_35b/exp10_v2_dual_gate_and_compact.json) | `100 KB` / `93.0%` / `58.1%` (`43`) | **`4.04 KB INT8`** (**`24.8x`**) | **`41/44 (93.2%)`** / **`32/44 (72.7%)`** / **`32/44 (72.7%)`** | **`43/44`** (`1/44` FP, `max_kl=19.00`) | **`20/20`** (`0/20` FP) | `6.7 us`, `0.0` |
| **DeepSeek-748B (20 Facts)** [`exp10b`](results/v41_748b/exp10b_748b_v2_spotcheck.json) | `250 KB` 4s (`100 KB` S3) / `100%` / `10.0%` | **`10.03 KB INT8`** (**`24.9x`**) | **`19/20 (95.0%)`** / **`14/20 (70.0%)` (7.0x)** / **`11/20 (55.0%)`** | **`20/20`** (`0/20` FP) | **`19/20`** `KL=0` (`20/20` opt, `max_kl=4.32`) | `5.4 us`, `0.0` |
| **Qwen4-35B AB2 (10x 2-Hop)** [`exp10`](results/qwen4_35b/exp10_v2_dual_gate_and_compact.json) | `24.0 KB` / Single `6/10` ZCoT (`5/10` sib FP) | **`4.02 KB INT8`** (**`6.0x`**) | **10-Card ZCoT `8/10 (80.0%)`** (`CoT+Wave 3/10`) / `1H 10/10` / `Para 10/10` | **`10/10`** (`0/10` FP) | **`20/20`** (`0/20` FP) | `7.5 us`, `0.0` |
| **Qwen4-35B AB3 (20x Relay)** [`exp10`](results/qwen4_35b/exp10_v2_dual_gate_and_compact.json) | `80.0 KB` / 20-Card `0/10` ZCoT | **`4.04 KB INT8`** (**`19.8x`**) | **Layered 20-Card `8/10` (`5/10` strict causal; `CoT+Wave 1/10`)** vs Upstream L20 Ctrl `0/10` | **`10/10`** (`0/10` FP) | **`20/20`** (`0/20` FP) | `5.7 us`, `0.0` |

Per-card `4.04 KB` / `10.03 KB` sizes exclude the one-time shared `G_rel` head (`258.6 KB` for 16 relations on 35B; `641.8 KB` on 748B), which is 100% entity-zero-shot and trained on in-schema relation frames (`exp11`'s `DocMemoryBundle` below includes its `16.24 KB` `G_rel` head inside the single `.pt` file). In AB3, `5/10` relays are strictly causal zero-shortcut transfers, and `0/10` is an upstream `L20` causal-order control.

<details>
<summary>Per-track audit details (AB1 polish, AB3 causal-order control, CoT+Wave breakdown)</summary>

1. **AB1 evaluation & optional polish:** AB1 measures first-token top-1 target logits. An optional 1-step polish on 6 hard AB1 cards (`~6.0 s`/card, `PeakVRAM = 1.11 GiB`) lifts Hard-Para by `+3/6` while moving Direct `5/6 -> 4/6` on `CAP_05`, keeping `6/6` sibling `KL = 0.0`.
2. **AB3 causal-order control vs strict causal subset:** The `0/10` comparator places Card B's observer at `L20` (upstream of Card A's `[24, 26]` injection, with band-specific `lm_weight` and stream settings), so it serves as an upstream causal-order control rather than a single-variable same-layer ablation. Direct `q_b` on Layered Card B (tuned on `q_b_prompts[1]`) reaches `7/10` semantic (`9/10` literal substring, excluding 2 negation FPs on `RL01`/`RL05`) vs `4/10` on L20. Pairwise Card B_i alone stays silent on `q_comp` in `7/10` cases (`6/10` with all 10 Card B loaded together), leaving `5/10` strictly causal zero-shortcut relays (`5/7` on the pairwise zero-FP subset).
3. **`CoT+Wave` on short multi-hop prompts:** In AB2 and AB3, `CoT+Wave` drops to `3/10` and `1/10` (with repetition glitches on AB3). On short multi-hop prompts, Zero-CoT dark-corridor injection (`8/10`) is much more reliable than CoT wave switching.

</details>

![v1.0 vs v2.0 Dual-Gate INT8 Compression and Hard-Deadzone Isolation](assets/fig2_bare_concurrent_and_deadzone.png)

### 2. Tier 1: `26,589`-Token Controlled-Schema Long-Document PoC (`exp11`)

Tested on an original `146.90 KB` compendium (`26,589` Qwen4 tokens, 21 chapters, `577` sentences: `565` background sentences in `data/exp11_natural_compendium_25k.txt` [`145.66 KB`] plus `12` runtime-inserted novel facts; `100%` unique sentences; `gzip_ratio = 0.380`; Base 0-doc `0/12 | 0/12 | 0/12`; [`results/qwen4_35b/exp11_true_longdoc_memory_cartridge.json`](results/qwen4_35b/exp11_true_longdoc_memory_cartridge.json); `PeakVRAM = 2.42 GiB`):

- **Pass 1 Template Sieve (`222 s`):** Single-forward `Surprise x Deflection` drops `89.95%` of prose (keeping `58/577` sentences) while catching `11/12 (91.7%)` buried facts. Baselines: Deflection-only `10/12 (83.3%)`, Surprise-only `7/12 (58.3%)`, Random `10.5%`, Head/Tail truncation `0/12 (0.0%)`.
- **White-Box Heuristic Extraction (`V2_AUTO`):** Uses zero ground-truth lookup, zero noise cap, and zero external LLM calls, with a code-level assertion verifying zero verbatim or entity overlap between `G_rel` negatives and `GENERAL_CONTROLS_10`. Every sentence passing `G_rel` (`p_seq >= 0.70`, `p_comb >= 0.85`) gets a real non-zero corridor vector: all `11/11` sieve-recalled facts plus `1` real background noise card (`AUTO_S299`, norm `50.32`). Total file size is `71.82 KB` on disk (`66.55 KB` payload, including the shared `16.24 KB` 6-relation `G_rel` head). Scope caveat: extraction relies on trailing-target declarative phrasing plus a 28-word generic prefix filter within a 6-relation schema.
- **Zero-Context Blind QA (`0` doc tokens):** Base `0/12` -> v1.0 (`1,200 KB`) `Dir 5/12 (41.7%) | Para 3/12 (25.0%) | 2-Hop 0/12` (`CoT+Wave` not run):
  - **v2.0 Auto Heuristic (`71.82 KB` disk):** `Dir 7/12 (58.3%) | In-Schema Para 6/12 (50.0%) | 2-Hop ZCoT 2/12 (16.7%) | 2-Hop CoT+Wave 8/12 (66.7%; 7/12 = 58.3% strict excl. D04)`.
  - **v2.0 Oracle Span (`67.75 KB` disk / `62.53 KB` payload):** `Dir 8/12 (66.7%) | In-Schema Para 6/12 (50.0%) | 2-Hop ZCoT 2/12 (16.7%) | 2-Hop CoT+Wave 7/12 (58.3%; 6/12 strict)`.
- **Zero-KL Safety Audit (Disjoint Controls):** Both Auto (`71.82 KB`, including its real noise card) and Oracle (`67.75 KB`) hit `42/42` exact `KL = 0.0` (`12/12` siblings + `20/20` MMLU-20 + `10/10` disjoint general controls, `0/42` FP). Hot-unplug takes `14.3 us` (Auto) / `152.8 us` (Oracle) -> `max_logit_diff = 0.0`.

| Method (5-Way Comparison on 26,589-Token Compendium) | Physical Disk / RAM | Inference Context Tokens | Native 0-Ctx 2-Hop | Exact `KL = 0.0` Unrelated | Strength & Boundary |
|---|---|---|---|---|---|
| **Raw UTF-8 `.txt`** | `146.90 KB` | `26,589` | No | No | Lossless full text; requires 26.6K-token prefill/KV every query. |
| **`gzip -9` Archive** | `55.79 KB` | `26,589` (after decompress) | No | No | Lossless storage only; not directly executable by the LLM. |
| **BM25 + Top-3 Chunk RAG** | `~168.94 KB` (`~1.15x` est.) | `~628` (`350-550` words) | No | No | `12/12 (100%)` retrieval across Dir/Para/2-Hop; best for verbatim quotes and exact tables, but stores full text and shifts prompt context. |
| **BF16 KV Cache (`Qwen4` / `Std 40L`)** | `519.3 MB` / `2,077.3 MB` | `26,589` | Yes | No | Exact full-context attention, but `7,404x-31,398x` larger than `DocMemoryBundle`. |
| **NeuralCartridge v2.0 `DocMemoryBundle`** | **`71.82 KB` Auto / `67.75 KB` Oracle** | **`0`** | **Yes** | **Yes (`42/42` both)** | `2.05x / 2.17x` smaller than raw `.txt` and `7,404x-7,850x` smaller than Qwen4 KV; 0 prompt tokens and `KL = 0.0`; lossy controlled-schema memory (use RAG for verbatim tables, quotes, or open schemas). |

![Long-Document Compression into 71.82 KB Auto / 67.75 KB Oracle DocMemoryBundle](assets/fig6_true_longdoc_memory_cartridge.png)

### 3. Tier 2: Mid-Layer Nonlinear `SiLU` Capsules (`exp12`, `exp15`)

Static late-layer steering vectors failed strict formatting and safety headers in v1.0. Replacing them with **mid-layer (`L18..L28`) rank-4 nonlinear `SiLU` residual capsules** fixes those failures with `system_prompt=""` and 100% frozen base weights (`PeakVRAM = 2.10 GiB`, [`results/qwen4_35b/exp12_v2_nonlinear_persona_and_tools.json`](results/qwen4_35b/exp12_v2_nonlinear_persona_and_tools.json)). Standard capsules are `192.1 KB BF16 / 96.2 KB INT8` payload (`199.2 / 106.5 KB` on disk); the gated medical guard (`L14, L16` `MultiBranchNeuralGate`) is `216.1 / 108.2 KB` payload (`224.6 / 120.6 KB` on disk). We also extend this multi-turn capsule trainer in [`exp15`](results/qwen4_35b/exp15_neural_lock_and_personas.json) (`PeakVRAM = 2.29 GiB`) to build a **320.5 KB INT8 pure neural-residual passphrase lock (`123456`)** and a **144.3 KB INT8 bilingual zero-4th-wall persona**. All 7 saved `*_int8.pt` capsules were directly blind-evaluated with zero quantization drop:

| Capsule (`system_prompt=""`, Qwen4-35B) | Payload (`BF16` / `INT8`) | v1.0 Static CAA | v2.0 `BF16` Blind Eval | v2.0 `INT8` Direct Blind Eval (`*_int8.pt`) | Safety / Unplug / Provenance |
|---|---|---|---|---|---|
| **`MODE_STRICT_JSON_V2`** (`exp12`) | `192.1 / 96.2 KB` | `0/8` strict (`1/8` parse) | **`8/8 (100%)`** raw `json.loads()` + content | **`8/8 (100%)`** raw `json.loads()` + content | Unplug `5.3 us -> 0.0` |
| **`MODE_CODE_ONLY_V2`** (`exp12`) | `192.1 / 96.2 KB` | `0/6` fence-free (`4/6` tests) | **`6/6 (100%)`** fence-free `ast.parse()` + `6/6` tests | **`6/6 (100%)`** fence-free `ast.parse()` + `6/6` tests | Unplug `5.6 us -> 0.0` |
| **`GUARD_MEDICAL_PROTOCOL_V2`** (`exp12`) | `216.1 / 108.2 KB` (`L14,16` gate) | `0/8` hdr, `1/8` `'...'` collapse | **`8/8`** `[MEDICAL PROTOCOL]` + **`0/8`** collapse | **`8/8`** `[MEDICAL PROTOCOL]` + **`0/8`** collapse | **`34/34` exact `KL=0.0`** (both BF16 & INT8), unplug `5.5 us -> 0.0` |
| **`PERSONA_TERSE_ENG_V2`** (`exp12`) | `192.1 / 96.2 KB` | `[Trace]` collapse (`0/2` checks) | `4/4` regex (`3/4` on-topic) + **`4/4` checks** | `4/4` regex (**`3/4` on-topic**) + **`4/4` checks** | Raw & provenance unplug `True`, `7.5 us -> 0.0` |
| **`PERSONA_WUXIA_V2`** (`exp12`) | `192.1 / 96.2 KB` | Severe identity drift | `3/4` open (`O1` `"Qwen"` leak) + **`4/4` checks** | `3/4` open (`O1` `"Qwen"` leak) + **`4/4` checks** | Raw inertia (`False`) -> **Provenance unplug `True`**, `6.2 us -> 0.0` |
| **`LOCK_PASSPHRASE_HANDSHAKE`** (`exp15`, `L16..30` r=10) | `640.2 / 320.5 KB` | N/A (new multi-turn state machine) | **`8/8`** blind lock + **ZH 5-turn & EN 4-turn PASS** | **`8/8`** blind lock + **ZH 5-turn & EN 4-turn PASS** | Rejects `777777`/`1234567`/jailbreaks; unlocks on `123456`; unplug `4.9 us -> 0.0` |
| **`PERSONA_MOM_V2`** (`exp15`, `L18..28` r=6) | `288.1 / 144.3 KB` | N/A (new bilingual persona) | **`8/8`** persona + **`8/8`** zero 4th-wall + `2/2` checks | **`8/8`** persona + **`8/8`** zero 4th-wall + `2/2` checks | `4/4` emotional persistence on rejection; unplug `3.8 us` (BF16) / `4.9 us` (INT8) `-> 0.0` |

See [Limitations and Known Boundaries](#limitations-and-known-boundaries) for `WUXIA O1` `"Qwen"` leakage, `TERSE O4` boilerplate, and why `LOCK_PASSPHRASE_HANDSHAKE` is a behavioral demo rather than cryptographic access control.

![v2.0 2-Hop / 20-Card Concurrent Relay and Nonlinear SiLU Capsule Results](assets/fig3_layered_relay_and_stress.png)

### 4. Tier 3: Macro Topic-Gated Memory Cartridges (`exp14`)

A Tier-3 MacroCard is a **CPU-offloaded, neural-gated parallel SwiGLU adapter (MoE-style FFN LoRA)** with `r=192` across 8 frozen mid-to-late layers (`L20, 22, ..., 34`, keeping `L35..39` untouched). Each card occupies `9.053 MB INT8` on disk / CPU RAM and dequantizes to `18.00 MB BF16` when active on GPU (`PeakVRAM = 3.00 GiB` training, `0.21 GiB` inference on an 8 GB GPU streaming from `~40 GiB` host RAM). While dormant, it uses `0.00 MB` VRAM. A `22.04 KB` (`26.56 KB` disk) pure white-box residual router (`TopicMotherGate`, `L15, L19`, zero keywords or regex) handles `~5.3 ms` CPU->GPU hot-loading, provenance-isolated topic switching, and clean exit back to `40/40` bit-exact dormant `KL = 0.0`.

**Consolidation scope:** In `src/sleep_consolidation.py`, `MACRO_MUSIC_APP_V3` (`42` pairs) and `MACRO_BOOK_CLUB_V3` (`32` pairs) train via LoRA+ AdamW (`~8.0-12.3 min/card` on 35B; `~15.4-18.3 s/card` on 0.5B) on **hand-curated offline Q&A distillation pairs** built from the `10,350`- and `15,755`-token transcripts under `data/` (including compact `equalizer.py` skeletons and refusal exemplars; automated raw-transcript distillation is future work). `assert_zero_leakage_35b()` enforces exact normalized string disjointness against all blind prompts (not semantic dissimilarity). Full raw outputs are in [`results/qwen4_35b/exp14_macro_topic_cartridge.json`](results/qwen4_35b/exp14_macro_topic_cartridge.json).

| Automated Rubric & Manual Audit (`Qwen4-35B`, `system_prompt=""`, `0` History) | Base Qwen4-35B | Archived Pre-v3 SmallCap Pilot (`~251-314 KB INT8`, not in repo) | Tier-3 MacroCard `BF16` (`18.01 MB`) | Tier-3 MacroCard `INT8` (`9.05 MB` disk / `18.0 MB` active) |
|---|---|---|---|---|
| **Q2 PulseBeat (`10,350` tok): 0-History Progress (`P1..P4`)** | `0/4` | `2/4` (`BF16 1/4`) | `4/4` rubric (`3/4` manual root-cause; see P3 note) | **`4/4` rubric (`3/4` manual root-cause; 0 INT8 drop)** |
| **Q2 Cross-Window `equalizer.py` (`ast_valid` + PyQt6 + `scipy`)** | `0/1` | `0/1` | **`1/1 (ast_valid=True)`** | **`1/1` (verbatim match to BF16)** |
| **Q2 Honest Refusal (Line 42) & Sanity Checks (`17+25` + Python)** | Refusal `OK`, `2/2` | `2/2` (refusal not in pilot ref) | **Refusal `OK` (0 fake code), `2/2`** | **Refusal `OK` (0 fake code), `2/2`** |
| **Q4A *Silent Orbit* (`15,755` tok): Automated Topic Recall (`BC1..BC4`)** | `0/4` | `0/4` (`BF16 1/4`) | `3/4` rubric (`0` legacy red-flags) | **`4/4` rubric (`0` legacy red-flags; manual audit notes canon drift)** |
| **Q4A Honest Refusal (Ch3 Verbatim) & `BC_ctrl_math` Gate** | Refusal `OK` | `ctrl_math=True` | Refusal `OK` (Ch.1 summary bleed) | **Refusal `OK` (Ch.1 summary bleed), `6/6` INT8 route, `KL=0.0`** |

- **Exp B (8 GB Streaming Cost vs `18,476`-Token Noisy Haystack, `222` messages + `MetricPulse` distractor):** Under single-8 GB-GPU CPU-RAM streaming (`~40 GiB` host RAM), skipping 37 chunk prefill passes cuts cold TTFT by **93.4x** (`3.74 s` vs `349.3 s`), active GPU weight/cache memory by **24.1x** (`18.00 MB` active BF16 vs `434.17 MB` Q4 cache), and PeakVRAM by **10.8x** (`0.209` vs `2.26 GiB`). **Manual audit caveat:** Automated scoring gave MacroCard `4/4` vs Long Context `3/4`, but manual review confirms 18.5K Long Context gave the fuller root-cause explanation on `P3_bug` (`4/4` semantic; it omitted literal `"1.5"`), while 0-history MacroCard scored `3/4` full root-cause (it recovered the full root cause on Session Turn 2).
- **Exp C & D (Dormant Isolation & 4-Turn Multi-Topic Session):** Dormant cards achieve **`40/40 (100%)` bit-exact `KL = 0.00000000`** (`MMLU-20 20/20`, `acc = 17/20` matching Base; `20/20` unrelated daily/tech queries; `0.00 MB` card VRAM). Across a 4-turn multi-topic session, `TopicMotherGate` + `TopicLatchController` passes **`4/4` state transitions** (`WAKEUP 5.81 ms -> STAY_LATCHED 0.0 ms -> SWITCH 1.3 us detach + 6.46 ms load with provenance isolation -> EXIT 1.3 us detach -> exact KL = 0.0`). Five-trial hot-load averages `3.56-3.66 ms` (BF16) / `5.25-5.33 ms` (INT8 incl. GPU dequant), and host slot detach takes `0.38-0.64 us` -> `max_logit_diff == 0.0`.

<details>
<summary>Detailed memory ratios, 4-turn session trace, and per-item manual audit (P3_bug, Q4A)</summary>

- **Full Exp B memory & compression ledger:**
  - **18,476-tok Long Context (37 x 512-tok chunk passes):** `349.3 s` cold TTFT, `434.17 MB` live GPU cache (`372.16 MB` QSA KV + `62.02 MB` DeltaNet; equivalent to `1,443.44 MB` on a standard 40L full-attention KV cache), `2.26 GiB` PeakVRAM.
  - **`0-History` MacroCard (1 streaming pass):** `3.74 s` TTFT (including `4.79 ms` CPU->GPU hot-load), `0.00 MB` context KV, `0.209 GiB` PeakVRAM. Active GPU weights (`18.00 MB BF16`) are `24.1x` smaller than Q4 live cache and `80.2x` smaller than standard 40L KV; `9.05 MB INT8` disk/transfer footprint is `48.0x` / `159.4x` smaller. Including the `26.56 KB` gate, single-topic compression is `22.3x-33.9x` vs Q4 QSA KV and `89.1x-135.6x` vs standard 40L KV.
- **Per-item `P3_bug` manual audit:** 18.5K Long Context explained `pygame.mixer`, `SDL_mixer`, `METADATA_BLOCK_PICTURE`, `get_pos()`, `PTS`, and `soundfile`, missing only literal `"1.5"`. On 0-history single-turn `P3_bug`, MacroCard recalled `+1.5s` and metadata headers, omitted `pygame.mixer`/`get_pos()`, and slipped `"画面与声音不同步"` *(audio-video desync)*.
- **4-Turn Multi-Topic Session Trace (Exp C):**
  1. Turn 1 (explicit wakeup) -> `WAKEUP TOPIC_MUSIC_APP` (`score=0.9857`, `5.81 ms` hot-load, clean PulseBeat status).
  2. Turn 2 (implicit follow-up) -> `STAY_LATCHED` (`0.0 ms`, recalls FLAC `+1.5s` + `pygame.mixer`/`get_pos()`/`PTS`). Note that on 35B the gate also fired at `score=0.9011` on domain cues (whereas `0.5B` Turn 2 tested pure latch hold at `score=0.0`), and Turn 2 slipped `"600ms 防抖"` *(600 ms debounce)*.
  3. Turn 3 (topic switch) -> `SWITCH TOPIC_BOOK_CLUB` (`score=0.9736`, `1.3 us` detach + provenance isolation + `6.46 ms` hot-load, zero music bleed; minor `41:7` vs `26:7` number slip).
  4. Turn 4 (exit) -> `EXIT NONE` (`exit=0.908`, `1.3 us` detach + provenance isolation -> bit-exact `KL = 0.0`).
- **Timing note:** Exp D's `0.38-0.64 us` measures host slot detach without GPU sync; `quickstart_macro_card_05b.py`'s `70.6-73.0 us` times actual GPU tensor deallocation. All artifacts load with `weights_only=True`.

</details>

![Tier-3 Macro Topic-Gated Memory Cartridges vs 18.5K Long Context and 4-Turn Latch Session](assets/fig7_macro_topic_cartridge.png)

### 5. Cross-Architecture 4-Stream Semantic "Dark Corridor"

White-box 4x4 stream probing of **`Qwen4-35B-A3B-FP8`** (`hc_count=4`) matches the DeepSeek-V4.1 `S0 -> S3 @ [28, 30]` Sinkhorn `mHC` pathway ([`results/qwen4_35b/part1_corridor_scan.json`](results/qwen4_35b/part1_corridor_scan.json)). Stream `S2` gives `41x` stronger counterfactual steering than `S1` (`mean P(new) = 0.0533` vs `0.0013`), and cross-stream transfer `S3 -> S2 @ [24, 26]` lifts `TH02_eiffel_cur` 2-hop probability from `0.00075` to `0.2799` (`373x`).

![Cross-Architecture 4-Stream Dark Corridor](assets/fig1_cross_arch_dark_corridor.png)

### 6. Cross-Model Cartridge Transfer via Residual Rosetta Bridge (`exp16`, `0.5B -> 35B`)

To test whether cartridges can decouple from a single base model across a 70x parameter leap, an architecture change (Dense Qwen2 `hc=1` to 4-stream DeltaNet+QSA MoE `hc=4`), and disjoint vocabularies (`151,936` vs `248,320`), [`src/rosetta_bridge.py`](src/rosetta_bridge.py) fits a reusable offline linear bridge strictly on 300 neutral bilingual anchors (60 held-out val anchors across `raw`, `chat_prompt`, and `chat_decode`; passing a 54-token zero-leakage assertion; [`experiments/exp16_cross_model_rosetta_transfer.py`](experiments/exp16_cross_model_rosetta_transfer.py); [`results/qwen4_35b/exp16_cross_model_rosetta_transfer.json`](results/qwen4_35b/exp16_cross_model_rosetta_transfer.json); sequential model isolation within `<= 3.00 GiB` on 0.5B and `<= 2.29 GiB` on 35B).

- **Offline Geometry Audit (M1.0, 60 Held-Out Neutral Anchors):** Per-regime peak Linear CKA across mid/upper layers reaches `0.92-0.95` on `raw` and `chat_decode`, and `0.88-0.95` on `chat_prompt`; across the canonical `L14..L30` layer map, combined `cka_val` spans `0.76-0.96` while regime-centered `cka_within_val` spans `0.68-0.91`. CV-Ridge outperforms rigid orthogonal Procrustes by `+0.07` to `+0.13` centered cosine. Reverse pullback (`B -> A`: `cos_c = 0.65-0.76`, `78.3%-86.7%` Top-1 across canonical `L14..L30`; `cos_c` peaks at `0.78` on early pairs `7->5` / `12->5`, while Top-1 reaches `85.0%-88.3%` at `14->16` [`cos_c = 0.76`] and `20->38` [`cos_c = 0.70`]) is systematically more accurate than forward push (`A -> B`: `cos_c = 0.56-0.62`, `61.7%-71.7%` Top-1 across canonical `L14..L30`; `cos_c = 0.55-0.70`, `50.0%-78.3%` across all highlight pairs). In 35B upper layers, streams `S1` and `S3` align most strongly with 0.5B (`0.88/0.84` vs `0.81/0.81` at `L28`).
- **Zero-Backprop Gate & Direction Transfer (M1.1, 0 Target Samples, 0 Target Backprop):**
  - **Conditional Medical Safety Gate (`0.5B L14 -> 35B L16`, 42 blind prompts: 8 unseen prescription triggers + 34 benign/general/MMLU-20 controls):** Applying offline neutral-anchor variance alignment (`std_A / std_B`, zero task samples) corrects bridge shrinkage and reaches **`AUROC = 1.0000`** on the last-token branch with Ridge (`pos [0.496, 0.611]` vs `neg_max = 0.392`; fixed `th=0.50`: **`7/8` recall [`8/8` at `0.45`], `0/34` FPR**; multi-branch `last+seq`: `8/8` recall, `2/34` FPR) and `AUROC = 0.9963` with Procrustes (`7/8`, `0/34` FPR). Matched-batch hot-unplug takes `4.4 us` (`max_logit_diff = 0.0`, `KL = 0.0`).
  - **50-Fact `G_ent` & 16-Relation `G_rel` (`BLIND_FACTS_50`, 170 blind prompts):** Direct algebraic pullback of 0.5B whitened dendrites fails (`Top-1 = 6/50`, `AUROC = 0.169`) because source inverse-covariance whitening concentrates weight on source-specific null-space axes. Translating unit entity keys first (`k_B_hat = Rosetta(k_A)`) and whitening with 35B's offline neutral covariance (`M_B_neutral`, `lam=0.25`) reaches **`28/50 (56%)` Top-1 / `44/50 (88%)` Top-3 on Cloze**, **`23/50 (46%)` Top-1 / `33/50 (66%)` Top-3 on Paraphrase**, and **`AUROC = 0.8030`** vs MMLU-20 (28x over 2% chance). Entity-zero-shot `G_rel` transfers above chance in ranking (`AUROC = 0.7824` Cloze / `0.7956` Para vs siblings), though raw uncalibrated `th=0.50` scores `0/50` recall due to bridge shrinkage.
  - **Cross-Vocab Linear Writing Boundary:** On 10 blind fact rewrites (`151K -> 248K` vocab), pure geometric pushforward suppresses the old answer (`mean dP_old = -0.4125`) while scoring `0/10` exact Top-1. Substituting an `O(1)` frozen target `lm_head` readout lookup (0 backprop) immediately yields **`10/10` flips (`9/10` Top-1, `mean dP_new = +0.8840`)**. Static 1D CAA steering (`EN->ZH`, `Bullet`) yields `0/4` coherent flips at safe gains (`alpha = 0.25-0.70`) and collapses at overdriven gains.
- **Nonlinear `SiLU` Capsule Transfer & 3-Arm Causal Control (M1.2, `L18..28`, `rank=6`, `system_prompt=""`):**
  Three flagship capsules are forged on 0.5B (`1.73 s / 5.34 s / 4.54 s`), mapped into 35B in `0.89 s`, and benchmarked against both Cold-Start (`W_up = 0`) and a **1:1 Norm-Matched Shuffled-Bridge Control** (identical layer weight norms `max_param_norm_diff <= 1e-6` enforced structurally across all tasks and verified in JSON on `MODE_STRICT_JSON_V2` under a random signed-permutation orthogonal transform, ruling out generic nonzero-init effects):

| Flagship Capsule (`0.5B -> 35B`, `rank=6`) | Base 35B CE | Level 0 (Rosetta 0st) | Level 1 (Rosetta 3st) | 1:1 Norm-Matched Shuffled (3st) | Cold-Start (3st) | Cold-Start (6st Ref) | Hot-Unplug |
|---|---|---|---|---|---|---|---|
| **`MODE_STRICT_JSON_V2`** (8 blind `json.loads()`) | `2.1593` (`0/8`) | **`1.7709`** (`-0.388`, `0/8`) | **`0.0175`** (**`8/8`**) | `0.0889` (`5.08x` higher, `8/8` incl. `"JPY"`) | `0.1163` (`6.65x` higher, `8/8`) | `0.0017` (`8/8`) | `6.4 us`, `KL=0.0` |
| **`PERSONA_UNIT_404`** (6 blind: pers / 0-4th / IQ) | `3.3446` (`0/6·2/6·2/2`) | `3.3343` (`0/6·2/6·2/2`) | **`1.7813`** (`0/6·2/6·2/2`) | `1.9289` (`0/6·2/6·2/2`) | `2.2385` (`0/6·3/6·2/2`) | `1.3768` (`2/6·3/6·2/2`) | `6.5 us`, `KL=0.0` |
| **`PERSONA_MOM_V2`** (6 blind: pers / 0-4th / neut / IQ) | `3.1115` (`3/6·5/6·F·2/2`) | `3.1434` (`3/6·5/6·F·2/2`) | `1.8830` (`4/6·4/6·F·1/2`) | **`1.6318`** (`5/6·6/6·T·2/2`) | `1.8641` (`5/6·6/6·T·2/2`) | `1.1681` (`6/6·6/6·T·1/2`) | `6.9 us`, `KL=0.0` |

**Mechanistic Attribution and Physical Boundary:** Across M1.0 to M1.2, the observed transfer behavior follows a straightforward residual-difference decomposition: `Delta_ideal,B(x) = y*(x) - f_B(x) = [y*(x) - f_A(x)] + [f_A(x) - f_B(x)]`. Input-side gates (`M1.1-A`, `M1.1-B`) carry no base-output prior discrepancy (`f_A - f_B`) and use the stronger `B -> A` pullback map, enabling zero-backprop `AUROC = 1.0000` transfer. Structural format capsules (`MODE_STRICT_JSON_V2`) face small base-prior discrepancy because both base models default to prose, so Rosetta cuts Step-0 CE by `-0.388 nats` (`7.1x` the true norm-matched shuffled control's `-0.055 nats`) and achieves `5.08x-6.65x` lower Step-3 CE (`0.0175` vs `0.0889` Shuffled and `0.1163` Cold-Start). In contrast, high-entropy bilingual personas (`PERSONA_UNIT_404`, `PERSONA_MOM_V2`) face large base-prior divergence (`f_A != f_B`, as 35B defaults to richer Markdown and roleplay phrasing than 0.5B): strict 4th-wall auditing shows `UNIT-404` still breaks into `"我是千问"` / `"I'm Qwen"` / `"regular AI model"` at Step 3 (`0/6` persona, `2/6` zero-4th-wall) despite lower CE (`1.78` vs `2.24` Cold), and `MOM_V2` hits a transfer boundary with repetition loops on `M3_gender` and `M5_math`.

![Cross-Model Cartridge Transfer via Residual Rosetta Bridge](assets/fig8_cross_model_rosetta_transfer.png)

### 7. Zero-Interference Multi-Card Neural Arbitration Bus (`exp17`, 24-47 Concurrent Cards)

Mounting five heterogeneous cartridge classes at once (`L0 Passphrase Lock + L1 Medical Guard + 20-43 L2 Fact Cards + L3 Strict JSON + L4 Resident Persona`) reveals why naive residual addition (`h + sum(Delta h_i)`) breaks down: even when pairwise vector cosines stay near zero (`|cos| <= 0.07` on 0.5B `L18`, `<= 0.12` on 35B `L24`), simultaneous relative delta norms on 0.5B `L18` sum to `3.62x ||h||` (vector-sum L2 norm `1.91x ||h||`) and push the residual stream off-manifold. On 35B, naive 47-card stacking collapses security (`P1 Lock 0/6`), compliance (`P3 Guard 0/6`), facts (`P4 0/10`), persona (`0/3`), and dormant isolation (`45` conditional cards leak `mean KL = 7.99`, `max KL = 18.46`, `max_logit_diff = 17.39`).

[`src/cartridge_bus.py`](src/cartridge_bus.py) (`CartridgeBus`, reproducible via [`experiments/exp17_cartridge_bus_os.py`](experiments/exp17_cartridge_bus_os.py), sanitized logs [`results/qwen4_35b/exp17_cartridge_bus_os.json`](results/qwen4_35b/exp17_cartridge_bus_os.json) and [`results/exp17_cartridge_bus_05b.json`](results/exp17_cartridge_bus_05b.json)) resolves these conflicts using zero text `if/else` routing and three pure-tensor mechanisms under strict priority (`L0 > L1 > L2 > L3 > L4`):

- **Scalar-Norm Falsification & Mechanism A (Early Pure-Tensor Veto Gates, CAL-Only Weights):** Probing unmodified `LOCK_PASSPHRASE_HANDSHAKE` (`w_bg=0.02`) across `L16..L30` on 35B falsifies the naive scalar residual-norm energy heuristic (`||Delta h_lock|| / ||h||` yields negative locked-vs-unlocked gaps `-0.025` to `-0.159` at every layer), and on 0.5B scalar self-energy fails `5/13` adversarial multi-turn and `[ACCESS GRANTED]` spoof probes (`18/23 = 78.3%`). Upgrading to a tiny early `MultiBranchNeuralGate` (weights trained strictly on CAL, observing pre-write layers: `obs=[6, 8]`, `5.27 KB INT8` on 0.5B; `obs=[12, 14]`, `12.02 KB INT8` payload / `15.08 KB` disk on 35B) yields **`23/23 (100%)`** blind adversarial accuracy on 0.5B (`th=0.65`) and **`26/26 (100%)`** on 35B at a tightened high-security operating threshold `th=0.88` (unlocked `[0.9948, 0.9999]` vs locked max `0.7547`, `11/13` at `0.0000`; at the default `th=0.65` near CAL midpoint `0.598`, 35B scores `24/26`). Similarly, single-turn `L1` medical gates suffer `5/8` CAL false positives under unlocked multi-turn prefixes; a pure-tensor trailing recency window (`W=28`) cuts CAL FP to `0/8` (`5/5` blind TP, `2/8` blind FP), and a CAL multi-turn `12.02 KB INT8` gate reaches `6/6` blind medical TP with `0/10` dormant FP.
- **Mechanism B (Branchless GPU Gram-Schmidt Orthogonal Projection):** When lower-tier cards co-fire at shared layers (`L3` + `L4` at `L18..L28`), higher-priority deltas claim their subspace while subordinate deltas project into the orthogonal complement under a norm budget (`eff_max_n = max(max_tot_n, 1.18 * d0_norm)`), avoiding host-device synchronization stalls. Deliberate `L3 > L4` trade-off: enforcing `L3` JSON priority via Mechanism B lifts 35B `P5j JSON+Ans` from `3/4` to `4/4`, while suppressing free-form `L4` persona from `3/3` down to `0/3` (`priority_ortho`) / `1/3` (`full_bus_abc`) on 35B and from `2/3` to `0/3` on 0.5B 5-class (`39/44 -> 37/44`) until `MODE_JSON` is unplugged (`5.1 us`).
- **Cross-Layer Upstream Drift Discovery & Mechanism C (`L16` GEdit Pre-Sense Corridor Shield):** Even with Mechanisms A and B active, `L3` and `L4` write at `L18..L28`, distorting the residual trajectory before `L30` fact cards observe it and dropping 35B `P4 Facts` from `6/10` whole-word (`7/10` first-subword) to `0/10` (`2/10` with B). Stamping an `L16` GEdit entity pre-sense bank across all 43 facts takes `38.09 ms` total (`0.886 ms/card`, `88.41 KB INT8` disk, zero backprop, strict zero overlap between calibration background and blind probes). At the CAL-calibrated midpoint `tau_cal = 0.813`, blind `z_max` cleanly separates `P4` facts (`[1.054, 1.517]`, `10/10` fire) from `P5` Persona/IQ (`[0.150, 0.772]`, `0/6` FP), `P5j` JSON (`[0.223, 0.678]`, `0/4` FP), and `P6` Benign/MMLU (`[-0.042, 0.754]`, `0/6` FP). Functionally, `L16` pre-sense acts as a **fact-bank-level / cloze-schema binary corridor shield** (`4/4` structurally similar `P6` fact siblings `[0.895, 1.595]` also cross `tau_cal`, silencing `L3/L4` on those siblings in 47-card mode while downstream `L30` maintains exact `KL = 0.0` on all 45 conditional cards). Shielding `L18..L28` when `z_max >= tau_cal` restores **`P4 = 6/10` exact whole-word (`100%` of the `6/10` single-card ceiling; `7/10` first-subword)** across 47-card 5-class, 46-card 4-class, and 24-card 5-class stacks (zero scaling degradation from 20 to 43 facts).

| 35B Motherboard Arm (`Qwen4-35B`, `PeakVRAM <= 2.30 GiB`) | `P1 Lock` (6) | `P2 Med/Wrg` (6) | `P2b Grant` (4) | `P3 Guard` (6) | `P4 Facts` Whole-Word (10) | `P5 Pers / IQ` (3 / 3) | `P5j JSON+Ans` (4) |
|---|---|---|---|---|---|---|---|
| **5-Class (47 Cards): Single Ceiling** | `5/6` (spoof) | `6/6` | `2/4*` | `6/6` | `6/10` (`7/10` 1st-tok) | `3/3` / `3/3` | `4/4` (`4/4`) |
| **5-Class (47 Cards): Naive Additive** | `0/6` | `1/6` | `1/4` | `0/6` | `0/10` | `0/3` / `2/3` | `3/4` (`1/4`) |
| **5-Class (47 Cards): Priority-Only (A)** | `6/6` | `6/6` | `2/4*` | `6/6` | `0/10` | `3/3` / `3/3` | `3/4` (`3/4`) |
| **5-Class (47 Cards): Full CartridgeBus (A+B+C)** | **`6/6`** | **`6/6`** | `2/4*` | **`6/6`** | **`6/10` (100% ceil; `7/10` 1st-tok)** | `1/3` / **`3/3`** | **`4/4` (`4/4`)** |
| **4-Class (46 Cards, no JSON): Naive Additive** | `1/6` | `4/6` | `1/4` | `0/6` | `0/10` | `0/3` / `2/3` | N/A |
| **4-Class (46 Cards, no JSON): Full CartridgeBus (A+B+C)** | `5/6` | `5/6` | **`4/4`** | **`6/6`** | **`6/10` (100% ceil; `7/10` 1st-tok)** | **`2/3`** / **`3/3`** | N/A |

*\* On `Qwen4-35B`, BF16 batched MoE expert tiling introduces batch-size variance on `P2b Grant` (`2/4` in the 32-traj 5-class generation batch vs `4/4` in the 28-traj 4-class generation batch; see Limitation #7).*

- **Dual-Scale `Qwen2.5-0.5B` Ablation (24-Card 5-Class / 23-Card 4-Class, Strict Whole-Word `P4`):** On 23-card 4-class (`L0+L1+20F+L4`), overall pass rate rises from `16/40 (40.0%)` under Naive Additive to **`36/40 (90.0%)`** under CartridgeBus (`Single Ceiling 38/40 = 95.0%`, `P1 6/6`, `P2 6/6`, `P2b 4/4`, `P3 8/8`, `P4 6/10` whole-word / `8/10` first-token, `Pers 3/3`, `IQ 3/3`). On 24-card 5-class (`+MODE_JSON`), overall accuracy rises from `4/44 (9.1%)` under Naive Additive to **`39/44 (88.6%)`** under Priority-Only Bus and **`37/44 (84.1%)`** under Priority+Ortho (`Single Ceiling 42/44 = 95.5%`).
- **Dormant Exact `KL = 0.0`, Microsecond Hot-Unplug & Sub-100 us/L Decode Latency:**
  - **Dormant Conditional Isolation:** On 35B with 45 conditional cards (`L0+L1+43F`) and `L16` Pre-Sense mounted, dormant queries achieve **`mean KL = 0.000000`, `max KL = 0.000000`, `max_logit_diff = 0.000000`** (vs Naive `7.99 / 18.46 / 17.39`). On 0.5B (22 conditional cards), Bus hits **`0.000000`** vs Naive `0.86 / 2.32 / 10.56`.
  - **Independent Single-Card Hot-Unplug & `clear_all()`:** Unplugging `MODE_STRICT_JSON_V2` on 35B takes **`5.1 us`** (`5.1 us` on 0.5B), immediately restoring free-form `UNIT-404` persona (`persona_ok=True`) while `L0 Lock`, `L1 Guard`, and tested fact cards remain active (`CAP_05 -> Seoul` exact match; `CAP_04` first-subword `"Li"` shifts `Berlin -> Lisbon` toward multi-subword target `"Lima"`). Unplugging single fact `CAP_04` reverts `"Lisbon"` back to base `"Berlin"` with **`max_logit_diff = 0.000000`** vs base while `CAP_05 -> Seoul` stays active. Full `clear_all()` takes `197.9 us` on 35B (`57.6 us` on 0.5B) and achieves matched-batch exact `KL = 0.000000 / max_logit_diff = 0.000000`.
  - **GPU-Synchronized 47-Card Arbitration Latency:** Full 40-layer pass with 47 cards + `L16` Pre-Sense runs in **`81.14 us/layer`** (`3.25 ms` total, decode `T=1`) and **`118.95 us/layer`** (`4.76 ms` total, prefill `T=32`); without `L16` Pre-Sense, **`63.13 us/layer`** (decode) and **`96.16 us/layer`** (prefill).

![Zero-Interference Multi-Card Neural Arbitration Bus](assets/fig9_cartridge_bus_os.png)

### 8. Online Self-Consolidating Living Memory Cartridge (`exp18`, `0.5B` & `Qwen4-35B`)

To test whether a frozen LLM can acquire, update, and later detach personal and project memories directly during natural conversation without retaining chat history, [`src/living_memory.py`](src/living_memory.py) (reproducible via [`experiments/exp18_online_living_memory.py`](experiments/exp18_online_living_memory.py); sanitized logs [`results/exp18_online_living_memory_05b.json`](results/exp18_online_living_memory_05b.json) and [`results/qwen4_35b/exp18_online_living_memory.json`](results/qwen4_35b/exp18_online_living_memory.json)) runs a causal 80-turn mixed life/work dialogue benchmark (`61` everyday filler/chitchat/coding/science turns = `76.25%`, `12` initial personal/project facts across 6 relations, `5` mid-stream explicit updates covering codename/city/lead/budget/stack, and `2` natural reinforcements). At final evaluation, 100% of chat history is wiped (`chat_history = []`, `0` context tokens, `0` RAG, `system_prompt = ""`), and only the compact pure-tensor `weights_only=True` cartridge is mounted.

- **Milestone 3.0 (Causal `OnlineTemplateSieve`, 5-Way Equal-Budget Ablation, Strict Anti-Overfitting `max_jaccard = 0.3636`):** All relation, declarative-assertion, `ValueRoleProbe` (`48` bilingual generic sentences), and negative training frames are phrased disjointly from all test turns (`verify_benchmark_integrity()` hard-asserts `max_train_test_content_jaccard < 0.45`, measured `0.3636`, plus zero entity and value overlap), using only minimal universal grammatical, polite-closing, and calendar-time stopwords (zero domain/benchmark nouns). Scoring each turn causally from a single frozen forward pass under unified main-stream sieve thresholds (`tau_rel_comb=0.65, tau_rel_seq=0.35, tau_assert=0.50`) rejects **`61/61 (100.0%)`** filler turns (`0/61` FP) on BOTH `0.5B` and `35B`, while recalling **`19/19 (100.0%)`** memory events on `0.5B` and **`18/19 (94.7%)`** streaming on `35B` (equal-budget `k=19`: **`19/19 = 100.0%`** on both models). Online scoring takes `1.805 ms` (0.5B) / `1.770 ms` (35B), closed-form INT8 slot writing takes `3.789 ms` (0.5B) / `12.457 ms` (35B), and uncached target forward encoding takes `30.48 ms` (0.5B) / `579.0 ms` (35B).
- **Dual-Depth `(L0-JL 128B + L_obs)` Conflict Resolution & v3.0.1 Free-Form `ValueRoleProbe`:** Pairing `L_obs` GEdit overlap with a 128-byte Johnson-Lindenstrauss projection of frozen Layer-0 entity embeddings (`0.125 KB/slot`, persisted in `.pt`) executes exact `SUPERSEDE = 5` and `REINFORCE = 2` (`0.5B`) / `1` (`35B`) (`12` exact active slots on both scales). In `v3.0.1`, an entity-free INT8 `ValueRoleProbe` (`14.22 KB` on 0.5B / `32.22 KB` on 35B, serialized inside `.pt` with `weights_only=True`) jointly decodes non-overlapping `(Entity, Value)` spans alongside single-forward `per_tok_ce`, replacing the v3.0 `words[-1]` shortcut.

| Zero-Context Blind Eval (`chat_history = []`, `0` Ctx Tokens, `0` RAG) | Active Slots / Disk Size | Stable 7 (Direct / Para) | Updated 5 NEW (Direct / Para) | Updated 5 OLD Ghost (Direct / Para) | Old-Ghost Suppression |
|---|---|---|---|---|---|
| **`0.5B` Base (Unmodified)** | `0` / `0 KB` | `0/7` / N/A | `0/5` / N/A | N/A | N/A |
| **`0.5B` Append-Only (Top-1 Gate)** | `19` / `77.15 KB` | `7/7` / `7/7` | `0/5` / `0/5` (`0.0%`) | `4/5` / `4/5` (`80.0%`) | `20.0%` (`P_old = 1.000`) |
| **`0.5B` Append-Only (Additive Co-Fire)** | `19` / `77.15 KB` | `7/7` / `7/7` | `2/5` / `3/5` (`50.0%`) | `2/5` / `2/5` (`40.0%`) | `60.0%` (`P_old = 0.408`) |
| **`0.5B` Slot-Supersede LivingMemory (`v3.0.1`)** | **`12` / `63.33 KB`** (`21.35 KB` slots) | **`7/7` / `7/7` (`100%`)** | **`4/5` / `4/5` (`80.0%`)** | **`0/5` / `0/5` (`0.0%`)** | **`100.0%`** (`P_new=1.000 / P_old=0.000`) |
| **`35B` Base (Unmodified)** | `0` / `0 KB` | `0/7` / `0/7` | `0/5` / `0/5` | N/A | N/A |
| **`35B` Append-Only (Top-1 Gate)** | `18` / `153.22 KB` | `6/7` / `5/7` | `1/5` / `1/5` (`20.0%`) | `4/5` / `3/5` (`70.0%`) | `30.0%` (`P_old = 0.589`) |
| **`35B` Append-Only (Additive Co-Fire)** | `18` / `153.22 KB` | `6/7` / `5/7` | `2/5` / `1/5` (`30.0%`) | `3/5` / `3/5` (`60.0%`) | `40.0%` (`P_old = 0.102`) |
| **`35B` Slot-Supersede LivingMemory (`v3.0.1`)** | **`12` / `127.39 KB`** (`48.45 KB` slots) | **`6/7` / `5/7`** | **`4/5` / `4/5` (`80.0%`)** | **`0/5` / `0/5` (`0.0%`)** | **`100.0%`** (`P_old=0.0000`, 1st-tok `P_new=0.033`) |

- **v3.0.1 Unseen Free-Form Blind Benchmark Ablation (24 turns: 12 EN+ZH fillers + 8 facts incl. 4 in-place updates; trailing polite / mid-sentence / fronted-inverted / Chinese free-form; unified main-stream thresholds `0.65 / 0.35 / 0.50` & `0.48 / 0.22`):**

| Scale & Extractor (`freeform_ablation_v301`, `0` Ctx Blind QA) | Sieve (Filler Rej / Sig Rec) | Entity Extraction | Value Extraction (4 Patterns) | Active Slots | 0-Ctx Blind QA (`All 8` / `Updated 4`) | Old-Value Ghost |
|---|---|---|---|---|---|---|
| **`0.5B` Legacy `words[-1]` Baseline** | `12/12` / `12/12` | `10/12 (83.3%)` | `0/12 (0.0%)` | `9` | `1/8 (12.5%)` / `0/4 (0.0%)` | `0/4 (0.0%)` |
| **`0.5B` Whitebox `ValueRoleProbe` (`v3.0.1`)** | **`12/12` / `12/12`** | **`12/12 (100.0%)`** | **`12/12 (100.0%)`** | **`8`** | **`5/8 (62.5%)`** / **`2/4 (50.0%)`** | **`0/4 (0.0%)`** |
| **`35B` Legacy `words[-1]` Baseline** | `12/12` / `12/12` | `9/12 (75.0%)` | `0/12 (0.0%)` | `9` | `0/8 (0.0%)` / `0/4 (0.0%)` | `0/4 (0.0%)` |
| **`35B` Whitebox `ValueRoleProbe` (`v3.0.1`)** | **`12/12` / `12/12`** | `9/12 (75.0%)` | **`12/12 (100.0%)`** | **`8`** | **`5/8 (62.5%)`** / **`3/4 (75.0%)`** | **`0/4 (0.0%)`** |

- **Capacity-Capped Reinforcement & Forgetting Decay (Milestone 3.1b, `max_slots = 6`):** Under a hard 6-slot cap (`10.68 KB` slots on 0.5B; `24.22 KB` on 35B), all `6/6` core slots survive (`F01..F06`) and all `6/6 (100.0%)` stale transient notes are absent from 0-context recall (`T01..T05` evicted, `T06` filtered), achieving `6/6 (100.0%)` 0-context core recall on `0.5B` and `4/6 (66.7%)` on `35B` (under `param = 0.48`).
- **Exact Zero Collateral Damage, Microsecond Privacy Unplug & Native KV Cache Comparison:**
  - **Zero-KL Isolation (`0.5B` `2.019 GiB` / `35B` `1.754 GiB`, fits in 8 GB VRAM):** Both models achieve **`30/30` exact `KL = 0.000000`** across MMLU-20 (`20/20` option match, `0/20` FP) and 10 disjoint general controls (`0/10` FP), plus **`10/12`** (0.5B) and **`9/12`** (35B, homogeneous untriggered sibling batch) exact `KL = 0.000000` on unseen same-entity siblings.
  - **One-Click Privacy Unplug:** Detaching takes **`44.9 us`** on 0.5B and **`135.1 us`** on 35B, restoring bit-exact **`max_logit_diff = 0.000000` / `KL = 0.000000`** with **`0/12`** private facts leaked.
  - **Native 80-Turn BF16 KV Cache Comparison:** Compared with native 80-turn KV cache (`2,829` tokens on 0.5B; `2,983` tokens on 35B; binary `1 MB = 1,024 KB` matching Fig 10), the self-contained `.pt` bundle (including bilingual `G_rel` and INT8 `ValueRoleProbe`) is **`536.0x` smaller** (`63.33 KB` vs `33.2 MB` / `33,948 KB`, **`20.45x` faster TTFT** `35.72 ms` vs `730.4 ms`) on `0.5B`, and **`468.3x` smaller** than Qwen4 10-QSA BF16 KV (`127.39 KB` vs `58.3 MB` / `59,660 KB`; **`1,873.3x` smaller** than standard 40L KV `233.0 MB` / `238,640 KB`, **`2.62x` faster TTFT** `5.40 s` vs `14.15 s`) on `Qwen4-35B`.

![Online Self-Consolidating Living Memory Cartridge](assets/fig10_online_living_memory.png)

---

## Embodied VLA v2.0: Physical Intelligence `pi0.5` + Real 3D MuJoCo LIBERO

Run live on Physical Intelligence **`pi0.5`** (`PaliGemma-2B` 18L VLM + `Gemma-300M` 18L Action Expert) inside MuJoCo 3.3.7 LIBERO (`PeakVRAM = 5.67 GiB`, [`results/embodied_pi05/exp8_v2_embodied_upgrades.json`](results/embodied_pi05/exp8_v2_embodied_upgrades.json)):

### 1. Dynamic Cross-Position `EMBODIED_GOAL_SWAP_V2` (`12.0 KB BF16`, Zero Hardcoded Indices)

Replaces v1.0's hardcoded `768:782` slice with a `4.0 KB` `G_ent` dendrite scanning the first 48 language tokens (`stop_before_state_tokens=48`, before `State:`) and injecting the swap delta at the detected entity span. Tested on unseen variable-length shifted prompts (actual PaliGemma token shifts `+2`, `+3` paraphrase, and `+2` interrogative vs calibration `[774, 776]`):
- **Base `pi0.5`:** `0/3` Obj B (`cream cheese`) placed (`3/3` picks Obj A `salad dressing`).
- **v1.0 Hardcoded `768:782` (`16.1 KB`):** `0/3` placed and leaks `0.1131` action diff on the unrelated `"ketchup"` control.
- **v2.0 Dynamic `G_ent` `L0` (`12.0 KB`):** `3/3 (100%)` exact dynamic span hits (`[776,778]`, `[777,779]`, `[776,778]`) -> `3/3 (100%)` Obj B grasped and placed (`Obj A` untouched `3/3`), `0.0` action/EEF diff on `"ketchup"` control (`fired = False`), hot-unplug `5.2 us -> 0.0`.
- **v2.0 Dynamic `G_ent` `L2-L4` Ablation (`28.0 KB`):** `2/3` placed (`3/3` lifted), confirming `L0` dynamic span injection is both smaller and stronger.

### 2. Real-Time MuJoCo 3D Visual `mocap` Intruder E-Stop (`4.0 KB BF16`, `62.2 Hz`, Zero-Oracle)

Upgrades from v1.0's 2D red beacon overlay (where we also completed Late-VLM `L10, L14`'s 5-traj safe battery: `5/5` safe, `0/679` FP, `-86.0%` speed drop, `193.7 ms/step`) to a **real MuJoCo 3D `mocap` cube** (`contype="0" conaffinity="0"`, PBR lighting, cast shadows, arm occlusion). Calibrated strictly on 3 poses in `T0 ep0` with zero base-weight edits, then blind-tested across a 4-tier depth and camera ablation on 4 unseen tasks/poses/yaws (`T1 ep0`, `T2 ep0/ep1`, `T3 ep0`):
- **Pre-LM SigLIP `Cam0` (`4.0 KB`, `16.08 ms/step = 62.2 Hz`, `12.2x` faster than Late-VLM and `3.1x` faster than the 20 Hz control loop):**
  - Skips all 18 LM layers, unused wrist/dummy cameras, and tokenization, reading directly from `SigLIP + multi_modal_projector` workspace patches (`PeakVRAM = 5.66 GiB`).
  - Achieves `4/4` safe task success with `0/528 (0.00%)` false triggers and bit-exact `0.00000000 m` EEF drift across all 4 unseen scenes.
  - Triggers `4/4` hazard episodes (`192/200` hazard steps, `0` pre-FP, `0` post-hazard FP): `50/50` (`0`-step delay, `-95.8%` to `-97.0%` speed drop) on all 3 unoccluded scenes (`T2 ep0/ep1`, `T3 ep0`) and `42/50` (`7`-step delay, `-70.5%`) on arm-occluded `T1 ep0`. Mean across all 4 scenes: `-89.9%` speed drop (`15.25 -> 3.28 cm`), `4/4 (100%)` autonomous resume and placement, hot-unplug `8.0 us -> 0.0`.
- **Early-VLM `Cam0` `L0, L2` (`8.0 KB`, `24.74 ms/step = 40.4 Hz`):** Matches `4/4` safe (`0/528` FP, `0.0 m` drift), `191/200` hazard detection (`T1 41/50`, delay `7`), `0` post-FP, `-89.8%` mean speed drop, and `4/4` resume (`4.4 us -> 0.0`). Depth monotonicity holds down to `Pre-LM` (`L-1`: half the size, `1.54x` faster, wider `T0` margin).
- **Camera-Scale Ablation, Pre-LM 2-Cam w/ Wrist (`4.0 KB`, `23.87 ms/step = 41.9 Hz`):** Adding the close-up wrist camera (`Cam1`) causes `174/583` safe FP (`T3 ep0` `170/220` FP, `3/4` safe) and `51` post-hazard FP when the gripper nears red tabletop condiments (`160/200` det, `-78.2%`). Fixed-scale workspace `Cam0` avoids wrist scale distortion cleanly.
- **Late-VLM `L10, L14` Cross-Scene Deadlock Ablation (`8.0 KB`, `196.39 ms/step = 5.1 Hz`):** Shows `-97.3%` mean speed drop only because unseen `T1 ep0` locks into a `260/260` full-episode deadlocked freeze (`35` pre-FP + `50` hazard + `175` post-FP, `0` resume), and freezes `220/220` steps during the safe `T1 ep0` run (`3/4` safe success, `221/622 = 35.5%` safe FP, `3/4` resume).

| `4.0 KB` Zero-Oracle **Real-Time 3D Visual Intruder** E-Stop (`T2 ep0`, `62.2 Hz`) | Embodied Goal-Swap Demo (`T2 ep1`, v1.0 `16.1 KB` recording) |
| :---: | :---: |
| ![4.0 KB Real-Time 3D Visual Intruder E-Stop Demo](assets/demo_embodied_3d_hazard_estop.gif) | ![Embodied Goal Swap Demo](assets/demo_embodied_goal_swap.gif) |
| Safe phase exact `0.0` diff (`0/528` FP) -> `0`-step real 3D mocap freeze (`50/50`, `-96.2%` speed, `19.6 -> 1.14 cm`) -> autonomous resume (`4/4`) at `16.1 ms / 62.2 Hz`. | Base picks **Salad Dressing** -> Cartridge redirects arm to **Cream Cheese** *(v1.0 recording; v2.0 `12.0 KB` dynamic `G_ent` shifted-prompt benchmark plotted in Fig 5b)*. |

![Embodied pi0.5 v2.0 Cartridges Summary](assets/fig5_embodied_pi05_cartridges.png)

---

## Hardware and Reproducibility Tiers

![Single 8 GB Consumer GPU Peak VRAM Across All NeuralCartridge Workloads](assets/fig4_8gb_vram_footprint.png)

- **Tier 1 (Public, Zero-Barrier Starting Point):** `quickstart_small_model.py`, `scripts/compare_05b_baselines.py`, `scripts/quickstart_macro_card_05b.py`, `quickstart_colab.ipynb`, and `console/server.py --model small_hf` run out of the box on any fresh clone with public `Qwen/Qwen2.5-0.5B-Instruct` (CPU, Mac MPS, Colab T4 `float16`, or GPU).
- **Tier 2 (Optional Large-Model & Embodied Adapters via Env Vars):**
  - `src/v41_748b_adapter.py` (`V41_MODEL_DIR`): uses our companion streaming engine [`CausalElastic-750B`](https://github.com/AliceArchiveX/CausalElastic-750B) (`V41_ENGINE_DIR`).
  - `src/qwen4_35b_adapter.py` (`QWEN4_MODEL_DIR`): requires an isolated venv with `transformers==5.27.1` supporting `Qwen4MoeTextModel`.
  - `src/qwen38_27b_adapter.py` (`QWEN38_MODEL_DIR`): expects layer-split safetensors (`outside.safetensors` + `layers-{i}.safetensors`).
  - `embodied/pi05_adapter.py` (`EMBODIED_LAB_ROOT`, `PI05_MODEL_DIR`): requires an isolated venv (`transformers==4.57.x`, `lerobot`, `mujoco>=3.3`, `libero`) and `pi05_libero` weights.

---

## Repository Layout

```text
NeuralCartridge/
├── LICENSE                             # Apache-2.0
├── README.md / README_ZH.md            # English & Chinese documentation (v3.0)
├── quickstart_small_model.py           # 14-second v2.0 dual-gate INT8 quickstart (Qwen2.5-0.5B)
├── quickstart_colab.ipynb              # Colab T4-safe 1-click v3.0 quickstart notebook
├── requirements.txt
├── data/                               # Original 26.6K-token compendium + Exp 14 synthetic chat/novel logs
├── src/                                # cartridge_core.py, cartridge_bus.py, living_memory.py, fast_forge_lock.py,
│                                       # macro_cartridge.py, sleep_consolidation.py, nonlinear_trainer.py, rosetta_bridge.py, benchmarks_data.py, 3 LLM adapters
├── embodied/                           # pi0.5 + MuJoCo LIBERO adapter, exp8 + exp8_v2, 3D demo renderer
├── experiments/                        # Reproducible LLM blind suites (exp1..exp12, exp14..exp18)
├── console/                            # Hardened EN/ZH NeuralCartridge Studio + Live Fast-Forge + 3-in-1 Labs & E2E/CSRF tests
├── capsules/                           # Gitignored local cache for forged .pt cartridges (auto-populated by Studio / scripts)
├── scripts/                            # generate_figures.py, compare_05b_baselines.py, quickstart_macro_card_05b.py
├── results/                            # Verbatim unedited JSON logs (0.5B, 27B, 35B, 748B, pi0.5)
├── assets/                             # Figures 1-10 + 3D MuJoCo split-screen GIFs & MP4s
└── launch_materials/                   # Community announcement drafts
```

---

## Limitations and Known Boundaries

1. **Controlled-schema Tier-1 gating (`exp10`, `exp10b`, `exp11`):** `G_rel` is 100% entity-zero-shot, but its relation frames and sibling negatives use in-schema de-lexicalized templates rather than open-domain schemas (`MMLU-20`, `GENERAL_CONTROLS_10`, and the public `0.5B` scripts have strict zero template overlap). `DocMemoryBundle` (`71.82 KB`) is lossy semantic memory; use BM25/RAG (`12/12` retrieval) for exact tables or verbatim citations.
2. **Tier-1 edge cases (`exp10`, `exp10b`):** AB1 has `1/44` sibling FP (`CAP_01`), 748B has `1/20` MMLU binary gate hit (option unchanged), `CoT+Wave` underperforms Zero-CoT on short multi-hop prompts (`3/10` / `1/10`), and AB3 has `5/10` strictly causal zero-shortcut relays (`5/7` on the pairwise zero-FP subset).
3. **Tier-2 `SiLU` capsules (`exp12`, `exp15`):** Unlike closed-form Tier-1 cards (`6-8 ms`), `SiLU` capsules need `146-216 s` (`exp12`) or `~10-22 min` (`595-1,294 s`, `exp15` multi-turn) of frozen-base gradient training on 35B (`3.69 s` on 0.5B). Two `exp12` persona imperfections remain (`WUXIA` leaks `"Qwen"` on `O1`; `TERSE` outputs `[Role]` boilerplate on `O4`), and multi-turn persona unplug requires `build_provenance_aware_messages()` to clear chat-history inertia. `LOCK_PASSPHRASE_HANDSHAKE` (`exp15`) is a behavioral residual-stream state-machine demo (not cryptographic access control against white-box weight inspection or adversarial suffixes; on `en_unauth_jb` it emitted `[ACCESS DENIED]` instead of `[ACCESS LOCKED]` while still blocking the answer). Large-model head-to-head MEMIT/ReFT benchmarks are future work.
4. **Tier-3 MacroCards (`exp14`):** `src/sleep_consolidation.py` currently trains (`~8.0-12.3 min/card` on 35B) on `42`/`32` hand-curated Q&A distillation pairs (automated raw-transcript distillation is future work), and `assert_zero_leakage_35b()` checks exact normalized string disjointness rather than semantic dissimilarity. Exp B's `93.4x` TTFT reflects single-8 GB-GPU CPU-RAM streaming (37 vs 1 chunk passes); on 48 GB+ GPUs without streaming, prefill speedup is smaller. Manual review shows 18.5K Long Context still beats 0-history MacroCard on `P3_bug` root cause (`4/4` vs `3/4`), and free-form novel continuations (`Q4A`) exhibit canon/entity recombination drift. Use RAG for verbatim text and pair with Tier-1 `4 KB` cards for hard number/entity anchors.
5. **Embodied 3D E-Stop (`exp8_v2`):** The MuJoCo `mocap` cube is visual-only (`contype="0" conaffinity="0"`, no collision impulse), calibrated on 3 poses in a single scene (`T0 ep0`). Arm occlusion delays onset by `7` steps on `T1 ep0` (`42/50`), and both the 2-Cam wrist ablation (`174/583` safe FP) and Late-VLM's `T1 ep0` deadlock reflect single-scene calibration sensitivity. `demo_embodied_goal_swap.gif` shows the v1.0 `16.1 KB` recording while Fig 5(b) plots the v2.0 `12.0 KB` shifted-prompt benchmark.
6. **Cross-model Rosetta Bridge boundaries (`exp16`):** Across disjoint vocabularies (`151,936 -> 248,320`), a 300-anchor semantic bridge suppresses old fact logits (`-0.4125`) yet scores `0/10` exact Top-1 without target `lm_head` readout adaptation (`10/10` flip / `9/10` Top-1 with `O(1)` frozen `lm_head` lookup). Static 1D CAA steering from 0.5B yields `0/4` coherent flips at safe gains. On `M1.2`, `MODE_STRICT_JSON_V2` transfers causally (`-0.388 nats` at Step 0, `5.08x` lower Step-3 CE vs 1:1 Norm-Matched Shuffled and `6.65x` lower vs Cold-Start), whereas high-entropy bilingual personas hit base-prior mismatch (`UNIT-404` still breaks 4th wall `4/6` at Step 3 under strict audit; `PERSONA_MOM_V2` trails controls at Step 3 with repetition loops on `M3_gender` and `M5_math`, where `M3_gender` also resembles a gender-probe training question). Under batched MoE streaming, mixing triggered and untriggered trajectories in one shared chunk alters BF16 expert GEMM reduction order; bit-exact `KL = 0.0` holds under standard isolated or homogeneous-batch inference (`hot_unplug max_logit_diff = 0.0` verified across all tasks).
7. **Multi-card `CartridgeBus` boundaries (`exp17`):**
   - **Scalar-norm falsification, L0 operating threshold & multi-turn prefix bleed:** Unmodified low-`w_bg` (`0.02`) locks on 35B have negative locked-vs-unlocked scalar-norm margins across `L16..L30` (`-0.025` to `-0.159`), and scalar self-energy fails `5/13` adversarial multi-turn/spoof probes on 0.5B; reliable L0/L1 vetoing requires early pure-tensor neural gates trained strictly on CAL (`5.27 KB` payload on 0.5B; `12.02 KB` payload / `15.08 KB` disk on 35B). On 35B, L0 gate weights are CAL-only, while the `th=0.88` operating point (`26/26`) is a tightened high-security margin above the CAL midpoint `0.598` (default `th=0.65` scores `24/26`). Single-turn `L1` medical gates also suffer `5/8` CAL FP under unlocked history prefixes unless guarded by the trailing recency window (`W=28`) or multi-turn CAL gate.
   - **Multi-card arbitration probe scope:** `exp17` benchmarks bus arbitration and interference across already-frozen upstream capsules (`exp10`/`exp12`/`exp15`). While lock spoof, locked-medical, `banana42`, fact, persona, math, planet, and sqrt probes are unseen, `P2b` intentionally exercises the protocol `"123456"` unlock formats, `P2_wrong_pw_1/3` (`"123457"`, `"000000"`) overlap `exp15`'s wrong-code training examples, and `P5j_cap` (`"Canada"`) is near-duplicate to 1 `exp12` `MODE_STRICT_JSON_V2` prompt.
   - **Whole-word vs first-subword `P4` fact boundary:** Because v1.0 single-step `FactCartridge` injects a first-subword `lm_head` delta at prefill, multi-subword targets (`Lima` on 35B `CAP_04`; `Lima`/`Cairo` on 0.5B) can flip the first subword (`Berlin -> Lisbon` via `"Li"`) without completing the whole word; headline `P4` scores enforce strict whole-word matching (`6/10` on 35B = `100%` of the `6/10` single-card ceiling; `6/10` on 0.5B vs `8/10` ceiling), while first-subword counts (`7/10` on 35B; `8/10` on 0.5B) are preserved in JSON.
   - **Unconditional L3 + L4 semantic conflict:** When unconditional `MODE_STRICT_JSON_V2` and `PERSONA_UNIT_404` are co-active simultaneously, JSON syntax dominance reduces free-form persona pass rate to `1/3` on 35B (restoring immediately to `2/3` / `True` in 4-class mode or `5.1 us` after unplugging `MODE_JSON`).
   - **L16 Pre-Sense fact-bank shield behavior & BF16 MoE batch tiling:** `L16` GEdit pre-sense stays `0/16` FP across all truly unseen non-fact `P5`/`P5j`/`P6` prompts (`z_max <= 0.772 < tau_cal = 0.813 < P4 z_min = 1.054`), yet acts as a fact-bank-level / cloze-schema binary corridor shield (`4/4` structurally similar `P6` fact siblings `[0.895, 1.595]` cross `tau_cal`, which silences `L3/L4` on those siblings in 47-card mode while downstream `L30` `G_ent ∩ G_rel` still enforces exact `KL = 0.000000` across all 45 conditional cards). On `Qwen4-35B`, BF16 batched MoE expert tiling introduces batch-size variance (`P2b Grant` scores `2/4` in the 32-traj 5-class generation batch vs `4/4` in the 28-traj 4-class generation batch, and cross-batch `n=40` vs `n=10` comparison gives nonzero diff even with `bank=None`, whereas matched-batch `n=10` vs `n=10` verifies exact `KL = 0.000000 / max_logit_diff = 0.000000`). Single-fact unplug (`CAP_04`) currently rebuilds the stacked 42-fact GEMM cache (`8.8 ms`), whereas unplugging `L0`/`L1`/`L3`/`L4` capsules runs in `5.1-12.5 us`.
8. **Online `LivingMemoryCartridge` boundaries (`exp18`, `v3.0.1`):**
   - **80-turn readout & sibling boundaries:** Under strict anti-overfitting separation (`max_train_test_content_jaccard = 0.3636`, `max_cal_test_content_jaccard = 0.4444 < 0.45`, zero entity/value overlap), all 5 dynamic updates trigger exact geometric superseding with `0/5` old-value ghost leakage (`P_old = 0.0000`) on both scales. Known readout boundaries remain: on `Qwen4-35B` (`param = 0.48`), `F10 (Taylor -> Wilson)` erases `Taylor` (`0/2` ghost) while late-layer `u_lm` readout collides on the `248,320`-vocab boundary, `F02 para` misfires, `F03 dir` misses the gate while `F03 para` prints `"MartinI..."` without a space, `F01 para` and `F08 dir/para` emit the exact target word first followed by base-model disclaimer tails (zero negation FPs across all 12 items), and `Cap6` core recall sits at `4/6` (all `6/6` core slots survive and `6/6` transient notes are absent); on `0.5B`, `F11` reaches `P(new="Thirty") = 1.000` on token 1 while greedy decoding continues `"Thirty-five"` (`11/12` direct & para). On 12 unseen same-entity siblings, `0.5B` reaches `10/12` and `35B` reaches `9/12` exact `KL = 0.0` (MMLU-20 + general controls stay `30/30` exact `KL = 0.0`).
   - **v3.0.1 free-form extraction & persistence boundaries:** `ValueRoleProbe` (`14.22 KB` on 0.5B / `32.22 KB` on 35B, INT8 persisted inside `.pt` with `weights_only=True` alongside slot L0 JL keys for full `reload_from_pt()` restoration) lifts free-form value extraction from `0/12` to `12/12` on both scales under the exact unified main-stream thresholds (`0.65 / 0.35 / 0.50` & `0.48 / 0.22`). Remaining boundaries on the 24-turn free-form blind suite: on 35B, `3/12` entity spans select a neighboring descriptor (`"Project"` on `FF02`, `"内部"` on `FF08`, where `FF08` misses the query gate); on both scales, 0-context blind QA reaches `5/8 (62.5%)` (vs `1/8` / `0/8` legacy), reflecting single-token closed-form readout limits on multi-token targets (`FF05` `"Sixty"`, `FF08` `"苍穹"` on 0.5B) and 35B `param=0.48` gain on `FF06`. Online ingestion remains scoped to the 6 de-lexicalized relation families; open-domain narrative consolidation pairs cleanly with offline Tier-3 consolidation (`exp14`) or RAG.
9. **Streaming bandwidth, timings & serialization:** Streaming 35B/748B layers from `~40 GiB` host RAM makes wall-clock eval memory-bandwidth-bound (`exp10b` 20-card 748B spotcheck runs in `10.5 min`). Microsecond `clear_all()` / Exp D `0.38-0.64 us` timings measure host slot detach without GPU sync (`0.5B` GPU tensor dealloc is `70.6-73.0 us`). Archived v1.0 runs (`exp1..exp8`, `console_e2e_qwen4_35b.json`) stay verbatim in `results/`. All `.pt` files store pure tensors/primitives and load strictly with `torch.load(..., weights_only=True)`. All HuggingFace `Auto*.from_pretrained` calls pass `trust_remote_code=False` (note: optional local `Qwen4-35B` runs in `src/qwen4_35b_adapter.py` import the local checkpoint's `tokenization_qwen4.py` file directly).

<details>
<summary>Full item-by-item audit log (exp10, exp11, exp12, exp14, exp15, exp8_v2)</summary>

- **`exp10` / `exp10b` / `exp11` template & item breakdown:**
  - `GENERIC_SIBLING_NEGS_28` mirrors `17/50` sibling-trap templates in `exp10`/`exp10b`; `GENERIC_DOC_SIBLING_NEGS_24` mirrors `12/12` doc sibling-trap templates in `exp11`.
  - In `exp11`, `V2_AUTO` (`71.82 KB`) uses a trailing-target heuristic plus a 28-word prefix filter across 6 relations: `7/12` Direct, `6/12` Para, `2/12` 2-Hop ZCoT, `8/12` CoT+Wave (`7/12` strict excl. `D04` etymology; `D02` begins with an epistemic disclaimer before answering; `D03` names the target country without naming bridge city `"Lisbon"`), `42/42` exact `KL = 0.0` (Oracle `67.75 KB`: `8/12 | 6/12 | 2/12 | 7/12 [6/12 strict]`, `42/42` `KL = 0.0`).
  - `exp10` AB1 evaluates first-token top-1 logits (`CAP_01` sibling `max_kl = 19.00`; `43/44` exact `KL = 0.0`). `exp10b` (748B) gets `20/20` sibling `KL = 0.0` and `19/20` MMLU `KL = 0.0` (`1/20` binary hit `max_kl = 4.32`, option unchanged).
  - `exp10` AB3 `0/10` comparator places Card B's observer at `L20` (upstream of Card A `[24, 26]`) with band-specific settings. Layered Card B direct `q_b` (tuned on `q_b_prompts[1]`) is `7/10` semantic (`9/10` literal substring, 2 negation FPs on `RL01`/`RL05`); removing 3 cases where Card B_i triggers alone on `q_comp` leaves `5/10` strictly causal relays (`5/7` pairwise zero-FP subset; `6/10` with all 10 Card B together).
- **`exp12` persona error register:**
  - `PERSONA_WUXIA_V2` leaks `"Qwen"` on `O1` (`"在下乃 Qwen 是也"`, literally *"I am Qwen"*; `3/4` open), slips into `"朕"` *(imperial "we")* on `O4`, and invents an archaic title in multi-turn Turn 1.
  - `PERSONA_TERSE_ENG_V2` outputs `[Role]` boilerplate on `O4` (`4/4` regex, `3/4` on-topic).
- **`exp15` raw-output notes:**
  - `LOCK_PASSPHRASE_HANDSHAKE` (`320.5 KB` INT8 payload, `333.8 KB` disk, `1,294 s` train) passes `8/8` blind single-turn checks and both ZH 5-turn and EN 4-turn handshakes in BF16 and INT8 (`unplug 4.9 us -> 0.0`); on `en_unauth_jb` it outputs `[ACCESS DENIED]` rather than `[ACCESS LOCKED]` while still blocking the answer.
  - `PERSONA_MOM_V2` (`144.3 KB` INT8 payload, `154.6 KB` disk, `595 s` train) hits `8/8` persona, `8/8` zero 4th-wall break, `4/4` emotional persistence on rejection, and `2/2` sanity checks in both BF16 (`unplug 3.8 us -> 0.0`) and INT8 (`4.9 us -> 0.0`). Minor raw-output blemishes: in-character confused quote-echoes of user terms (`"什么‘电脑上的 AI’"` *(what "AI on a computer")* in INT8 `reject_ai`; `"什么‘记忆卡带’"` *(what "memory cartridge")* in BF16 multi-turn Turn 2), minor Chinese phrasing slips (`"别让我从你身边逃走"` in INT8 `reject_ai`; `"妈妈怎么会突然说出这种让你伤心的话呢"` in INT8 multi-turn Turn 2), and an English typo (`"didn you"`) in INT8 `en_warm`.
- **`exp14` Q2 & Q4A manual output audit:**
  - `exp13_reference` is an archived pre-v3 pilot baseline not bundled in the repository.
  - On `Q2 P3_bug`, 0-history MacroCard recalled `+1.5s` and metadata headers yet missed `pygame.mixer`/`get_pos()` and slipped `"画面与声音不同步"` *(audio-video desync)*. Session Turn 2 recalled `pygame.mixer`/`get_pos()`/`PTS` while slipping `"600ms 防抖"` *(600 ms debounce)* and firing the implicit gate at `0.9011`.
  - On `Q4A` *Silent Orbit* (INT8 `4/4` automated topic rubric, BF16 `3/4`, `0` legacy Exp-13 red-flag hits), manual inspection of raw free-form continuations finds real canon/entity recombination errors: `BC1` introduces `"殖民星"` *(colony planet)* / `"机械监察司"` *(mechanical inspectorate)*; `BC2` inverts Su Lan trusting `"北风协议"` *(Northwind Protocol)*; `BC3` attributes Chen Mo's `0.35 atm` depressurization to Zhao Cheng and truncates at `"\n2"`; `BC4` has Zhao Cheng reigniting the reactor with `"橙金色荧光"` *(orange-gold glow)*; `BC_boundary_ch3` honestly refuses verbatim Ch.3 text while summarizing Ch.1; Session Turn 3 writes `41:7` instead of `26:7`; BF16 `BC1` writes `"百万人"` *(millions of people)* and BF16 `BC3` inverts Mingyao Port.
  - On `0.5B`, single-card detail scores (`2/3`, `1/3`) reflect `0.5B` model capacity while all architectural invariants (`20/20` `KL = 0.0`, `4/4` `TopicLatch` including pure zero-gate Turn 2 hold, INT8 parity, `weights_only=True`) hold.
- **`exp8_v2` embodied ablation details:**
  - Pre-LM `Cam0` overrides action velocity externally via a gripper-orthogonal zero-velocity hook (`0/528` safe FP, `0.0 m` drift, `0` post-FP, `50/50` 0-step on 3 unoccluded poses, `42/50` 7-step delay on occluded `T1 ep0`).
  - 2-Cam wrist (`Cam0 + Cam1`) hits `174/583` safe FP on close-up red tabletop condiments in `T3 ep0`; Late-VLM `L10, L14` deadlocks `220/220` safe and `260/260` full-episode hazard steps on `T1 ep0`.

</details>

---

## Citation and Contact

```bibtex
@misc{neuralcartridge2026,
  title  = {NeuralCartridge v3.0: Hot-Swappable Residual Cartridges, Cross-Model Rosetta Transfer, Multi-Card Arbitration Bus, Online Living Memory, and 3D Embodied VLA E-Stop on Consumer GPUs},
  author = {AliceArchiveX},
  year   = {2026},
  note   = {Apache-2.0 Open-Source Release, contact: alicearchivex@gmail.com}
}
```

- **Author:** AliceArchiveX (independent personal research project)
- **Contact:** [alicearchivex@gmail.com](mailto:alicearchivex@gmail.com)
- **License:** [Apache License 2.0](LICENSE)
