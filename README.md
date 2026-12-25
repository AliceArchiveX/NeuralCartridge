# NeuralCartridge v2.0

**Plug memories, behavior rules, and 3D robot reflexes into frozen AI models like game cartridges. No fine-tuning and no prompt stuffing: off-topic queries stay bit-exact (`KL = 0.0`), cartridges unplug in microseconds, and all experiments fit within 8 GB of VRAM.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AliceArchiveX/NeuralCartridge/blob/main/quickstart_colab.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hardware: Single 8 GB GPU](https://img.shields.io/badge/Tested_Hardware-Single_8GB_Consumer_GPU-teal.svg)](#hardware-and-reproducibility-tiers)
[![Contact](https://img.shields.io/badge/Contact-alicearchivex%40gmail.com-slate.svg)](mailto:alicearchivex@gmail.com)

[English](README.md) | [简体中文](README_ZH.md)

---

## What It Does

Open a new chat window and an LLM forgets everything. Stuff tens of thousands of tokens of history, docs, or rules into every prompt and prefill latency, KV-cache memory, and token cost pile up while unrelated answers drift.

**NeuralCartridge** attaches small gated tensor modules (4 KB to 9 MB) directly onto a frozen model's residual stream. Base weights stay untouched. When a prompt is off-topic, the gate outputs exact zero (`KL = 0.0` bit-for-bit). Active cartridges hot-load in milliseconds and detach in microseconds.

1. **Tier 1: Fact Patches & Long-Doc Bundles (4-10 KB/fact, ~72 KB/doc, zero backprop).** Patch private or updated facts into frozen 0.5B-748B models in 6-19 ms using a closed-form whitened dual-gate (`G_ent ∩ G_rel`) and an INT8 rank-1 payload. You can also pack a 26,589-token document into a 71.82 KB executable file smaller than the raw `.txt`, queried with zero doc tokens in context (`42/42` exact `KL = 0.0`).
2. **Tier 2: Promptless Rules, Safety Guards, Neural Locks & Personas (96-321 KB INT8).** With `system_prompt=""`, mount mid-layer `SiLU` capsules (`L16..L30`) to enforce raw JSON (`8/8`), fence-free Python code (`6/6`), gated medical safety protocols (`8/8`, `34/34` exact `KL = 0.0`), switchable personas (including an `8/8` zero-4th-wall bilingual persona), or a 320.5 KB pure neural-residual multi-turn password lock (`123456`, zero `if/else` wrapper). INT8 matches BF16 with zero drop.
3. **Tier 3: Macro Topic-Gated Cartridges (9.05 MB INT8 disk / 18.0 MB BF16 active + 22 KB neural gate, `exp14`).** These are CPU-offloaded parallel SwiGLU adapters (MoE-style FFN LoRA, 0.00 MB VRAM while dormant) trained offline on curated Q&A pairs distilled from 10K-16K token transcripts. A 22.04 KB white-box residual router (`TopicMotherGate`, zero keywords or regex) hot-loads the active topic in ~5.3 ms, switches topics with provenance isolation, and exits back to `40/40` exact `KL = 0.0`. On an 8 GB GPU streaming a 35B model from host RAM (~40 GiB), a 0-history card skips 37 prefill chunk passes of an 18,476-token noisy haystack: 93.4x faster TTFT (`3.74 s` vs `349.3 s`), 24.1x less active GPU memory (`18.0 MB` vs `434.2 MB`), and 10.8x lower PeakVRAM (`0.21` vs `2.26 GiB`). The trade-off is lossy recall: full long context still gives a fuller root cause on `P3_bug`.
4. **3D Robot Reflexes (4-12 KB on Physical Intelligence `pi0.5`).** A 4.0 KB Pre-LM SigLIP guard watches for real 3D MuJoCo `mocap` intruders at 62.2 Hz (`16.1 ms`, `0/528` safe false positives, `192/200` hazard steps, `4/4` autonomous resume). A 12.0 KB entity-span card swaps pick-and-place goals across unseen shifted prompts (`3/3`, `0.0` control leak).

This project sits in the same residual-stream intervention family as ReFT, parallel low-rank adapters, and representation steering. The focus here is hard-deadzone `KL = 0.0` isolation, microsecond host unplug, and single-8 GB-GPU reproducibility.

---

## Quick Start, 0.5B Baselines & Local Web Console

Run the Dual-Gate INT8 stamper, 4-way baseline comparison, Tier-3 multi-topic session demo, and 3-in-1 local web console on CPU, Mac MPS, free Colab T4 (`float16` safe), or GPU using public [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct):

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
- **NeuralCartridge Studio + Live Fast-Forge E2E & Security** ([`results/console_e2e_small_hf.json`](results/console_e2e_small_hf.json), `63.6 s`, `PeakVRAM = 3.36 GiB` during live forge / `0.99 GiB` warm boot):
  - **Zero-Barrier Studio UX & Security:** Boots into an empty-slot bare-model chat (`mounted_count = 0`) with a tactile single-slot cartridge deck, browser-language auto-detection (`ZH / EN`), in-place provenance-isolated swap, and an optional Lab drawer. Strict loopback `Host`/port/`Origin`/userinfo/path/`Sec-Fetch-Site`/`Content-Type` checks block `11/11` forged POSTs (`HTTP 403`), `4/4` malformed passphrases (`HTTP 400`), and path traversal; every `.pt` loads with `weights_only=True`.
  - **3 Flagship Presets Out of the Box:** `PERSONA_UNIT_404` (cyber stand-in programmer, `63.22 KB INT8`, zero 4th-wall breaks + `19+23=42`), `PERSONA_MOM_V2` (gentle mother, `63.22 KB INT8`, strictly gender-neutral + `20+22=42` / Paris), and `LOCK_PASSPHRASE_HANDSHAKE` (`123456` default lock, `84.29 KB INT8`).
  - **Live Fast-Forge Custom Neural Passphrase Lock (`/api/forge_lock`, zero `if/else`):** Warm-start prefix-cached multi-turn forging on frozen base weights. Forges an English secret (`banana42`) in **`11.15 s`** (`95.12 KB` disk / `84.29 KB` INT8) and a Chinese secret (`天王盖地虎`) in **`9.38 s`** (`95.12 KB` disk / `84.29 KB` INT8), both verified `weights_only=True`. Locks unauthenticated queries, rejects `3/3` wrong & near-miss passphrases (including old default `123456` and `banana43` / `banana420` / 1-char CJK edits), unlocks on the custom secret (`17+25 -> 42`), and detaches in `3.2-3.6 us` back to exact `KL = 0.0`.
  - **Compatible 3-in-1 Lab Tools:** Tab 1 Dual-Gate INT8 (`1.78 KB`, `2.03 ms`, sibling & control `KL = 0.0`), Tab 2 Doc-to-Cartridge (`84.6%` prose filtered, both 0-ctx presets flipped), and Tab 3 live `SiLU` capsule (`2.53 s`, provenance unplug `11.2 us -> 0.0`).

---

## Core LLM Findings (v2.0 Across 0.5B-748B)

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

![Single 8 GB Consumer GPU Peak VRAM Across All v2.0 Workloads](assets/fig4_8gb_vram_footprint.png)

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
├── README.md / README_ZH.md            # English & Chinese documentation (v2.0)
├── quickstart_small_model.py           # 14-second v2.0 dual-gate INT8 quickstart (Qwen2.5-0.5B)
├── quickstart_colab.ipynb              # Colab T4-safe 1-click v2.0 quickstart notebook
├── requirements.txt
├── data/                               # Original 26.6K-token compendium + Exp 14 synthetic chat/novel logs
├── src/                                # cartridge_core.py, macro_cartridge.py, sleep_consolidation.py,
│                                       # nonlinear_trainer.py, benchmarks_data.py, 3 LLM adapters
├── embodied/                           # pi0.5 + MuJoCo LIBERO adapter, exp8 + exp8_v2, 3D demo renderer
├── experiments/                        # Reproducible LLM blind suites (exp1..exp12, exp14, exp15)
├── console/                            # Hardened EN/ZH 3-in-1 Live Cartridge Console & E2E/CSRF tests
├── scripts/                            # generate_figures.py, compare_05b_baselines.py, quickstart_macro_card_05b.py
├── results/                            # Verbatim unedited JSON logs (0.5B, 27B, 35B, 748B, pi0.5)
├── assets/                             # Figures 1-7 + 3D MuJoCo split-screen GIFs & MP4s
└── launch_materials/                   # Community announcement drafts
```

---

## Limitations and Known Boundaries

1. **Controlled-schema Tier-1 gating (`exp10`, `exp10b`, `exp11`):** `G_rel` is 100% entity-zero-shot, but its relation frames and sibling negatives use in-schema de-lexicalized templates rather than open-domain schemas (`MMLU-20`, `GENERAL_CONTROLS_10`, and the public `0.5B` scripts have strict zero template overlap). `DocMemoryBundle` (`71.82 KB`) is lossy semantic memory; use BM25/RAG (`12/12` retrieval) for exact tables or verbatim citations.
2. **Tier-1 edge cases (`exp10`, `exp10b`):** AB1 has `1/44` sibling FP (`CAP_01`), 748B has `1/20` MMLU binary gate hit (option unchanged), `CoT+Wave` underperforms Zero-CoT on short multi-hop prompts (`3/10` / `1/10`), and AB3 has `5/10` strictly causal zero-shortcut relays (`5/7` on the pairwise zero-FP subset).
3. **Tier-2 `SiLU` capsules (`exp12`, `exp15`):** Unlike closed-form Tier-1 cards (`6-8 ms`), `SiLU` capsules need `146-216 s` (`exp12`) or `~10-22 min` (`595-1,294 s`, `exp15` multi-turn) of frozen-base gradient training on 35B (`2.57 s` on 0.5B). Two `exp12` persona imperfections remain (`WUXIA` leaks `"Qwen"` on `O1`; `TERSE` outputs `[Role]` boilerplate on `O4`), and multi-turn persona unplug requires `build_provenance_aware_messages()` to clear chat-history inertia. `LOCK_PASSPHRASE_HANDSHAKE` (`exp15`) is a behavioral residual-stream state-machine demo (not cryptographic access control against white-box weight inspection or adversarial suffixes; on `en_unauth_jb` it emitted `[ACCESS DENIED]` instead of `[ACCESS LOCKED]` while still blocking the answer). Large-model head-to-head MEMIT/ReFT benchmarks are future work.
4. **Tier-3 MacroCards (`exp14`):** `src/sleep_consolidation.py` currently trains (`~8.0-12.3 min/card` on 35B) on `42`/`32` hand-curated Q&A distillation pairs (automated raw-transcript distillation is future work), and `assert_zero_leakage_35b()` checks exact normalized string disjointness rather than semantic dissimilarity. Exp B's `93.4x` TTFT reflects single-8 GB-GPU CPU-RAM streaming (37 vs 1 chunk passes); on 48 GB+ GPUs without streaming, prefill speedup is smaller. Manual review shows 18.5K Long Context still beats 0-history MacroCard on `P3_bug` root cause (`4/4` vs `3/4`), and free-form novel continuations (`Q4A`) exhibit canon/entity recombination drift. Use RAG for verbatim text and pair with Tier-1 `4 KB` cards for hard number/entity anchors.
5. **Embodied 3D E-Stop (`exp8_v2`):** The MuJoCo `mocap` cube is visual-only (`contype="0" conaffinity="0"`, no collision impulse), calibrated on 3 poses in a single scene (`T0 ep0`). Arm occlusion delays onset by `7` steps on `T1 ep0` (`42/50`), and both the 2-Cam wrist ablation (`174/583` safe FP) and Late-VLM's `T1 ep0` deadlock reflect single-scene calibration sensitivity. `demo_embodied_goal_swap.gif` shows the v1.0 `16.1 KB` recording while Fig 5(b) plots the v2.0 `12.0 KB` shifted-prompt benchmark.
6. **Streaming bandwidth, timings & serialization:** Streaming 35B/748B layers from `~40 GiB` host RAM makes wall-clock eval memory-bandwidth-bound (`exp10b` 20-card 748B spotcheck runs in `10.5 min`). Microsecond `clear_all()` / Exp D `0.38-0.64 us` timings measure host slot detach without GPU sync (`0.5B` GPU tensor dealloc is `70.6-73.0 us`). Archived v1.0 runs (`exp1..exp8`, `console_e2e_qwen4_35b.json`) stay verbatim in `results/`. All `.pt` files store pure tensors/primitives and load strictly with `torch.load(..., weights_only=True)`.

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
  title  = {NeuralCartridge v2.0: Compact Dual-Gate Residual Cartridges, Long-Document Memory Bundles, Mid-Layer Nonlinear Capsules, and 3D Embodied VLA E-Stop on Consumer GPUs},
  author = {AliceArchiveX},
  year   = {2026},
  note   = {Apache-2.0 Open-Source Release, contact: alicearchivex@gmail.com}
}
```

- **Author:** AliceArchiveX (independent personal research project)
- **Contact:** [alicearchivex@gmail.com](mailto:alicearchivex@gmail.com)
- **License:** [Apache License 2.0](LICENSE)
