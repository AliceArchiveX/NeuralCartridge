# X / Twitter Technical Thread

### Tweet 1 (Hook: 3-Tier Plug-and-Play Memory Pyramid + 62 Hz 3D Robot E-Stop on 8 GB GPU)
Releasing **NeuralCartridge** (Apache-2.0): plug-and-play memory, rules, topic adapters, and 3D robot reflexes snapped directly onto frozen AI residual streams on a **single 8 GB consumer GPU** (0 base-weight edits, `weights_only=True`, `~40 GiB` host RAM streaming on 35B/748B):
- **Tier 1 (`4-10 KB` INT8, 0 backprop)**: `6-19 ms` fact patches (`0.5B-748B`, `KL=0`) + `26.6K` doc -> `71.8 KB` bundle (`0` doc tok)
- **Tier 2 (`96 KB` INT8, `system_prompt=""`)**: Mid-layer `SiLU` fixes JSON (`8/8`), Code-Only (`6/6`), Med Guard (`8/8`, `34/34 KL=0`)
- **Tier 3 (`9.05 MB` INT8 disk / `18 MB` BF16 active + `22 KB` neural gate)**: `40/40` dormant `KL=0`, `5.3 ms` hot-load, `93.4x` faster TTFT vs `18.5K` streaming context
- **3D `pi0.5` Robotics**: `4.0 KB` `62.2 Hz` 3D intruder E-Stop (`0/528` FP) + `3/3` dynamic goal-swap

Repo, Colab & raw JSONs: https://github.com/AliceArchiveX/NeuralCartridge
[Attach: demo_embodied_3d_hazard_estop.gif]

### Tweet 2 (Tier 3: Neural-Gated SwiGLU MacroCards + 22 KB Pure White-Box Gate)
1/ Tier-3 MacroCards (`exp14`): CPU-offloaded, neural-gated parallel SwiGLU adapters (`r=192`, `L20..34`, `L35..39` frozen) trained on curated Q&A sleep-consolidation pairs distilled from `10K-16K` transcripts, routed by a `22 KB` pure white-box residual router (`TopicMotherGate`, zero keyword/regex) on Qwen4-35B:
- **Dormant `40/40` exact `KL = 0.0`** (`MMLU-20 17/20 = Base`, `0 MB` VRAM while dormant) + **`4/4` multi-topic session transitions** (`WAKEUP 5.8ms -> STAY -> SWITCH 6.5ms -> EXIT 1.3us KL=0.0`).
- **0-history blind eval (`system_prompt=""`)**: Q2 PulseBeat `4/4` rubric (`3/4` manual root-cause) + `1/1` AST-valid PyQt6+`scipy` EQ code + honest refusal; Q4A novel `4/4` INT8 (`3/4` BF16) automated topic recall (manual audit notes canon drift in long continuations).
- **8 GB streaming vs `18,476`-tok haystack (37 vs 1 chunk passes)**: **`93.4x` faster TTFT (`3.74 s` vs `349.3 s`)**, **`24.1x` less active GPU mem (`18 MB` BF16 active / `9.05 MB` INT8 disk vs `434 MB` Q4 cache)**, **`10.8x` lower PeakVRAM (`0.21` vs `2.26 GiB`)** (Long-Ctx still wins verbatim `P3_bug` root cause).
[Attach: fig7_macro_topic_cartridge.png]

### Tweet 3 (Tier 1: Dual-Gate G_ent ∩ G_rel 25x Smaller INT8 + 26.6K -> 71.8 KB Long-Doc PoC)
2/ Tier-1 closed-form `G_ent ∩ G_rel` dual-gating + CP Rank-(1,1,1) INT8 (zero backprop, no external router):
- **DeepSeek-748B (`5.20 GiB`, 20 concurrent cards)**: `10.03 KB`/card (`24.9x` smaller; excl. shared `G_rel`), in-schema entity-unseen para jumps **7.0x (`10% -> 70%`)**, **`20/20` exact `KL=0.0`** siblings (`19/20` MMLU `KL=0`, `20/20` opt).
- **Qwen4-35B (`1.18 GiB`)**: `4.04 KB`/card, 44 concurrent facts `93.2% Dir / 72.7% Para`, **10 concurrent 2-hop `8/10` ZCoT** (`10/10` `KL=0`), **20 concurrent relay `8/10` (`5/10` strict causal)** vs `0/10` upstream L20 ctrl.
- **`26,589`-tok Long-Doc PoC**: Template Sieve filters `89.95%` prose at `11/12` recall -> **`71.82 KB` Auto / `67.75 KB` Oracle** (`2.05x-2.17x < raw .txt`, `0` doc tok, **`42/42` exact `KL=0.0`**).
[Attach: fig6_true_longdoc_memory_cartridge.png]

### Tweet 4 (Tier 2: Mid-Layer Nonlinear SiLU Capsules, BF16 & 96 KB INT8 Directly Verified)
3/ Static late-layer vectors failed strict syntax & literal guard headers. Moving to mid-layer (`L18..28`) **rank-4 nonlinear `SiLU` capsules** (`96-108 KB INT8` verified with zero quant drop, `system_prompt=""`, `2.10 GiB` VRAM):
- `MODE_STRICT_JSON_V2`: `0/8 -> 8/8 (100%)` raw `json.loads()`
- `MODE_CODE_ONLY_V2`: `0/6 -> 6/6 (100%)` fence-free `ast.parse()` + 6/6 unit tests
- `GUARD_MEDICAL_PROTOCOL_V2`: `0/8 -> 8/8 (100%)` `[MEDICAL PROTOCOL]`, `0/8` collapse, **`34/34` exact `KL=0.0`**
- `TERSE_ENG` & `WUXIA`: `4/4` sanity-check retention + provenance-isolated unplug
[Attach: fig3_layered_relay_and_stress.png]

### Tweet 5 (Embodied pi0.5: 62.2 Hz Real 3D MuJoCo Intruder E-Stop + Dynamic Goal-Swap)
4/ On Physical Intelligence `pi0.5` + MuJoCo LIBERO (`5.67 GiB` VRAM):
- **Dynamic `G_ent` Goal-Swap (`12.0 KB`)**: scans first 48 language tokens -> **`3/3` placed** on unseen `+2/+3/+2` shifted prompts (vs v1.0 `0/3`) & `0.0` diff on `"ketchup"` control.
- **3D visual `mocap` intruder E-Stop (`4.0 KB`, `16.1 ms / 62.2 Hz`, `contype=0`)**: Pre-LM SigLIP on workspace `Cam0` (`12.2x` faster than Late-VLM) gets **`4/4` safe (`0/528` FP, `0.0 m` drift)**, **`192/200` det**, `0` post-FP, **`-89.9%`** speed drop, **`4/4` resume** (2-Cam wrist hits `174/583` FP; Late-VLM `L10, L14` deadlocks `220/220` safe & `260/260` hazard on `T1 ep0`).
[Attach: fig5_embodied_pi05_cartridges.png]

### Tweet 6 (Public 0.5B Scripts, Hardened Console & Limitations)
5/ Try all 3 tiers in <2 min on public `Qwen/Qwen2.5-0.5B-Instruct` (CPU / MPS / Colab T4 / GPU):
- `scripts/compare_05b_baselines.py`: `Base` vs `SysPrompt` (`+45 tok`, sib `max_kl=14.79`) vs `Rank-4 LoRA` (`70 KB`, `0/3 KL=0`) vs `Dual-Gate INT8` (`12.48 KB`, `17.1 ms`/fact, `3/3`, **`KL=0.0`**)
- `scripts/quickstart_macro_card_05b.py`: 2 x `2.66 MB` Tier-3 MacroCards (`15-18 s/card`) + `20/20 KL=0` + `4/4` session transitions
- `console/server.py --model small_hf`: Hardened 3-in-1 Web Console

Main limitations in README: controlled-schema `G_rel`; Tier-3 uses curated Q&A distillation pairs (automated raw-text distillation is future work); lossy semantic memory (`P3_bug` root-cause & `Q4A` novel canon drift; pair w/ RAG for exact quotes); `2.4-12.3 min` 35B training for Tier 2/3; visual-only `contype=0` 3D cube `7`-step arm occlusion on `T1 ep0`.
Apache-2.0 | `alicearchivex@gmail.com`
[Attach: fig4_8gb_vram_footprint.png]
