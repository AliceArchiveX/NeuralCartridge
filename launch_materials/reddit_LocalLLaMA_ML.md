# Reddit Launch Post (`r/LocalLLaMA` & `r/MachineLearning`)

**Title**: NeuralCartridge (Apache-2.0): 3-tier plug-and-play memory cartridges (4 KB facts, 96 KB SiLU rules, 9 MB gated SwiGLU topic cards) + 62 Hz 3D pi0.5 E-Stop on a single 8 GB GPU

---

Hi all,

I am releasing **NeuralCartridge** (Apache-2.0), an open-source residual-stream intervention framework and hardened 3-in-1 local web console (`weights_only=True` `.pt` loading + loopback CSRF protection). Every benchmark (0.5B, 27B, 35B, 748B LLMs and Physical Intelligence `pi0.5` 3D robotics) ran end-to-end on a **single 8 GB consumer GPU** (with CPU-RAM layer streaming, `~40 GiB` host RAM on 35B) with zero base-weight modifications.

### Public 0.5B Tryouts (CPU / Mac MPS / Colab T4 / GPU with `Qwen/Qwen2.5-0.5B-Instruct`)
- **`python -B scripts/compare_05b_baselines.py`** ([raw JSON](https://github.com/AliceArchiveX/NeuralCartridge/blob/main/results/baselines_05b_comparison.json), `15 s`, `seed=42`):
  - **Base**: `0/3 | 0/3 | 0/3`, Controls `3/3`, Sib/Ctrl `KL = 0.0`
  - **System Prompt** (`+45 tok/turn`): `3/3 | 3/3 | 3/3`, Controls `2/3`, **Sib `0/3` `KL=0` (`max_kl=14.79`)**, **Ctrl `0/3` (`max_kl=0.80`)**
  - **Rank-4 LoRA (`o_proj`, 5L, 24 steps, no replay, `70.0 KB` total)**: `lr=5e-4` (`3/3|2/3|2/3`, ctrl `2/3`, sib `max_kl=2.92`) / `lr=1e-3` (`3/3|3/3|3/3`, ctrl `1/3`, sib `max_kl=13.18`), **`0/3` exact `KL=0`**
  - **NeuralCartridge Tier-1 Dual-Gate INT8** (`0` extra tok, **`12.48 KB` total** = `3x1.78 KB` + `7.14 KB` shared `G_rel`, `4.21 s` 1-time setup + **`17.1 ms`/fact** closed-form): **`3/3 | 3/3 | 3/3`**, **`3/3` Controls**, **`6/6` exact `KL = 0.000000`**, hot-unplug `8.9 us -> 0.0`.
- **`python -B scripts/quickstart_macro_card_05b.py`** ([raw JSON](https://github.com/AliceArchiveX/NeuralCartridge/blob/main/results/macro_card_05b.json), `<2 min`, `1.53 GiB` VRAM, `~15.4-18.3 s/card`): trains 2 x `2.66 MB INT8` Tier-3 SwiGLU MacroCards + `14.90 KB` pure neural `TopicMotherGate`, achieving BF16/INT8 exact parity (`2/3` & `1/3` blind detail on 0.5B), **`20/20` dormant exact `KL = 0.0`**, and **`4/4` continuous multi-turn state transitions** (`WAKEUP -> STAY_LATCHED [gate=0.0] -> SWITCH -> EXIT KL=0.0`).
- **`python -B console/server.py --model small_hf`** (`17.5 s` E2E, `1.50 GiB` VRAM, `10/10` CSRF HTTP 403 checks): 3-in-1 Live Console (Fact Stamper + zero-noise Doc-to-Cartridge + `2.57 s` Live `SiLU` Capsule Forge).

### The 3-Tier Memory Pyramid + 3D VLA Summary (Verbatim Raw JSONs in `results/`)

1. **Tier 1: Dual-Gate (`G_ent ∩ G_rel`) INT8 Fact Patches & `26.6K -> 71.8 KB` Long-Doc PoC (`exp10`, `exp10b`, `exp11`)**:
   - **DeepSeek-V4.1-748B** (`5.20 GiB` VRAM, 20 concurrent routerless cards): **`10.03 KB INT8`/card** (`24.9x` smaller than 250 KB 4-stream; excl. shared `641.8 KB` `G_rel`), `6.27 ms` closed-form stamp, `19/20` Direct, Entity-Unseen in-schema Para jumps `7.0x` (`10% -> 70%`), **`20/20` exact `KL = 0.0` siblings**, `20/20` MMLU option match (`19/20` exact `KL = 0.0`, `1/20` gate hit `max_kl = 4.32`).
   - **Qwen4-35B** (`1.18 GiB` VRAM): `4.04 KB INT8`/card (`24.8x`; excl. shared `258.6 KB` `G_rel`), 44 concurrent routerless facts `93.2%` Direct / `72.7%` Para & Hard-Para (`43/44` sibling `KL=0`, `20/20` MMLU `KL=0`); 10 concurrent 2-hop cards reach **`8/10` Zero-CoT** (`10/10` sibling `KL=0`); 20 concurrent layered relay cards reach **`8/10` (`5/10` strictly causal zero-shortcut)** vs `0/10` upstream `obs=L20` causal control.
   - **`26,589`-Token Long-Doc Compression PoC (`exp11`, `2.42 GiB`)**: Template Sieve (`Surprise x Deflection`) filters `89.95%` prose at `11/12` recall (vs `0/12` head/tail), packing into **`71.82 KB` Auto / `67.75 KB` Oracle** (`2.05x-2.17x` smaller than raw `.txt`, `7,404x-7,850x` smaller than Qwen4 BF16 KV) -> at `0` doc tokens: Auto `7/12 Dir | 6/12 Para | 2/12 ZCoT | 8/12 (7/12 strict) CoT+Wave`, both Auto & Oracle **`42/42` exact `KL = 0.0`**.

2. **Tier 2: Mid-Layer Nonlinear `SiLU` Capsules (`exp12`, `2.10 GiB`, `system_prompt=""`, BF16 & `96-108 KB INT8` Directly Verified)**:
   - `MODE_STRICT_JSON_V2`: `0/8 -> 8/8 (100%)` raw `json.loads()` + content.
   - `MODE_CODE_ONLY_V2`: `0/6 -> 6/6 (100%)` fence-free `ast.parse()` + all 6 unit tests.
   - `GUARD_MEDICAL_PROTOCOL_V2`: `0/8 -> 8/8 (100%)` `[MEDICAL PROTOCOL]`, `0/8` collapse, **`34/34` exact `KL = 0.0`**.
   - `PERSONA_TERSE_ENG_V2` & `PERSONA_WUXIA_V2`: `4/4` sanity-check retention (`3/4` on-topic open) + provenance-isolated unplug.

3. **Tier 3: Macro Topic-Gated Memory Cartridges (`9.05 MB INT8` disk / `18.00 MB BF16` active + `22 KB` Pure Neural Gate, `exp14`, `PeakVRAM = 3.00 GiB` train / `0.21 GiB` eval)**:
   - CPU-offloaded, neural-gated parallel SwiGLU adapters (MoE-style FFN LoRA, `r=192`, `L20..34`, `L35..39` frozen) trained via LoRA+ AdamW (`~8.0-12.3 min/card` on 35B) on **curated Q&A sleep-consolidation pairs** (`42`/`32` pairs distilled from `10.35K`/`15.76K`-token transcripts). Sleeps at `0.00 MB` VRAM in CPU RAM until woken by a `22.04 KB` (`26.56 KB` disk) pure white-box residual router (`TopicMotherGate`, `L15, L19`, zero keyword/regex).
   - **Exp A (`0` history, `system_prompt=""`)**: Q2 PulseBeat scores `4/4` rubric (`3/4` manual root-cause; `1/1` AST-valid PyQt6+`scipy` EQ code; honest line-42 refusal; `2/2` sanity checks; zero INT8 drop); Q4A *Silent Orbit* scores `4/4` INT8 (`3/4` BF16) on automated topic recall with `6/6` INT8 routing & `KL=0.0` control, while manual output inspection reveals canon/entity recombination drift in free-form novel continuations (detailed in Limitations).
   - **Exp B (Single-8 GB-GPU Streaming vs `18,476`-Token Noisy Haystack)**: Under 8 GB CPU-RAM layer streaming (`~40 GiB` host RAM), eliminating 37 prefill chunk passes yields **`93.4x` faster TTFT (`3.74 s` vs `349.3 s`)**, **`24.1x` less active GPU weight/cache memory (`18.0 MB` BF16 active / `9.05 MB` INT8 disk vs `434.2 MB` Q4 cache; `80.2x`/`159.4x` vs std 40L KV)**, and **`10.8x` lower PeakVRAM (`0.209` vs `2.26 GiB`)**. Automated rubric scored MacroCard `4/4` vs Long-Context `3/4`, but manual inspection confirms Long-Context gave the fuller root cause on `P3_bug` (failing only for omitting literal `"1.5"`), while 0-history MacroCard missed `pygame.mixer`/`get_pos()` and slipped `"画面与声音不同步"` *(audio-video desync)*.
   - **Exp C & D**: **`40/40 (100%)` dormant exact `KL = 0.0`** (`MMLU-20 20/20`, `acc 17/20 = base 17/20`; `Unrelated-20 20/20`), **`4/4` multi-topic session state transitions** (`WAKEUP 5.81 ms -> STAY_LATCHED 0.0 ms -> SWITCH 1.3 us detach + 6.46 ms load w/ provenance isolation -> EXIT 1.3 us -> KL = 0.0`), 5-trial INT8 hot-load `5.25-5.33 ms`, host detach `0.50-0.56 us -> diff = 0.0`.

4. **Embodied `pi0.5` + MuJoCo LIBERO (`exp8_v2`, `5.67 GiB` VRAM)**:
   - `EMBODIED_GOAL_SWAP_V2` (`12.0 KB`): dynamic `G_ent` scanning over first 48 language tokens -> **`3/3` placed** on unseen `+2/+3/+2` shifted prompts (vs v1.0 `0/3`) and `0.0` diff on `"ketchup"` control.
   - Real-time 3D visual `mocap` intruder E-Stop (`4.0 KB`, `16.1 ms / 62.2 Hz`, `contype=0`): Pre-LM SigLIP on workspace `Cam0` (`12.2x` faster than Late-VLM) gets **`4/4` safe (`0/528` FP, `0.0 m` drift)**, **`192/200` hazard steps**, **`0` post-FP**, **`-89.9%` speed drop**, and **`4/4` resume** (2-Cam wrist causes `174/583` safe FP; Late-VLM `L10, L14` deadlocks `220/220` safe & `260/260` hazard on unseen `T1 ep0`).

### Limitations
- Tier-1 `G_rel` uses entity-zero-shot in-schema relation frames in `exp10`/`exp10b`/`exp11` (whereas `MMLU-20`, `GENERAL_CONTROLS_10`, and the public 0.5B scripts have strict zero template overlap).
- Tier-3 `sleep_consolidation.py` trains on hand-curated Q&A distillation pairs (automated raw-transcript distillation is future work), and `assert_zero_leakage_35b()` enforces exact normalized string disjointness. Both `DocMemoryBundle` and MacroCards are **lossy semantic/episodic memory** (not verbatim text archives; manual audit shows `P3_bug` root-cause omission on 0-history MacroCard, `"600ms 防抖"` *(600 ms debounce)* slip in Session Turn 2, and canon/entity recombination errors in Q4A novel continuations; use RAG for exact quotes/tables).
- Exp B's `93.4x` TTFT reflects single-8 GB-GPU CPU-RAM streaming (`~40 GiB` host RAM, 37 vs 1 chunk passes). Tier-2 `SiLU` (`~2.4-3.6 min`) and Tier-3 MacroCards (`~8.0-12.3 min`) require frozen-base gradient training on 35B (`2.6-18.3 s` on 0.5B).
- The 3D MuJoCo cube is visual-only (`contype="0" conaffinity="0"`) calibrated on 3 poses in `T0 ep0`, with `7`-step arm occlusion delay on `T1 ep0` (`42/50`).

Repo: https://github.com/AliceArchiveX/NeuralCartridge (Apache-2.0) | Contact: `alicearchivex@gmail.com`
