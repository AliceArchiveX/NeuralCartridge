# X / Twitter Technical Thread

### Tweet 1 (Hook: NeuralCartridge v3.0, Fits in 8 GB VRAM)
Releasing **NeuralCartridge v3.0** (Apache-2.0): plug-and-play memories, rules, topic adapters, cross-model transfer, a 47-card neural bus, online living memory, and 62 Hz 3D robot reflexes snapped onto frozen AI residual streams, all runnable within **8 GB of VRAM** (base weights untouched, `weights_only=True`, `~40 GiB` host RAM streaming on 35B/748B):
- **Tier 1-3 (`4 KB` facts / `96-321 KB` SiLU rules & locks / `9.05 MB` topic cards)**: `KL = 0.0` dormant, `93.4x` faster TTFT vs `18.5K` streaming context
- **Cross-Model Rosetta (`0.5B -> 35B`, `exp16`)**: `AUROC = 1.0000` zero-backprop safety gate + `5.08x-6.65x` lower JSON CE vs controls
- **47-Card `CartridgeBus` (`exp17`)**: `KL = 0.000000` dormant across 45 conditional cards, `81.1 us/layer` decode arbitration
- **Online `LivingMemoryCartridge` (`exp18`)**: writes & overwrites live in chat, `0.0%` old-value ghost, `44.9-135.1 us` privacy unplug
- **3D `pi0.5` Robotics**: `4.0 KB` `62.2 Hz` 3D intruder E-Stop (`0/528` FP) + `3/3` dynamic goal-swap

Repo, Colab & raw JSONs: https://github.com/AliceArchiveX/NeuralCartridge
[Attach: demo_embodied_3d_hazard_estop.gif]

### Tweet 2 (Cross-Model Rosetta Bridge: 0.5B Dense -> 35B MoE, exp16)
1/ Cross-Model Transfer (`exp16`, `Qwen2.5-0.5B Dense, vocab 151K -> Qwen4-35B hc=4 MoE, vocab 248K`, `PeakVRAM <= 2.29 GiB`):
- Offline linear bridge fitted strictly on 300 neutral anchors (`54`-token zero-leakage check).
- Zero target samples & zero backprop: 0.5B medical safety gate transfers to 35B at **`AUROC = 1.0000`** (`7/8` @ `th=0.50`, `0/34` FPR, unplug `4.4 us -> KL = 0.0`).
- `MODE_STRICT_JSON_V2`: 0.5B capsule (`1.73 s`) drops 35B Step-0 CE by `-0.388 nats` and hits `CE = 0.0175` (`8/8` JSON) in 3 steps (`47.5 s`), beating Cold-Start (`6.65x` higher CE) and a 1:1 norm-matched random signed-permutation orthogonal bridge (`5.08x` higher CE, `8/8` JSON).
- Honest boundary: high-entropy bilingual personas (`UNIT-404`, `MOM_V2`) hit base-prior mismatch.
[Attach: fig8_cross_model_rosetta_transfer.png]

### Tweet 3 (47-Card Zero-Interference CartridgeBus OS, exp17)
2/ Multi-Card Arbitration Bus (`exp17`, `24-47` heterogeneous cards concurrent, `PeakVRAM <= 2.30 GiB`):
- Naive addition of `L0 Lock + L1 Guard + 43 Facts + L3 JSON + L4 Persona` collapses (`0/6` Lock, `0/6` Guard, `0/10` Facts, `mean KL = 7.99`).
- `CartridgeBus` (`L0 > L1 > L2 > L3 > L4`) combines early neural veto gates (CAL-only weights: `23/23` on 0.5B; `26/26` on 35B @ `th=0.88`, `24/26` @ `th=0.65`), branchless GPU Gram-Schmidt decoupling, and an `L16` GEdit corridor shield (`0.89 ms/card`, `88.4 KB INT8`).
- On 35B 47-card stack: recovers `6/6` Lock, `6/6` Med/Wrong, `2/4*` Grant (`4/4` in 4-class), `6/6` Guard, **`6/10` whole-word Facts (`100%` ceiling; `7/10` 1st-tok)**, `1/3` Persona (`2/3` in 4-class; `True` `5.1 us` after JSON unplug), `3/3` IQ, `4/4` JSON+Ans, exact **`KL = 0.000000`** dormant, `81.1 us/layer` decode latency.
[Attach: fig9_cartridge_bus_os.png]

### Tweet 4 (Online Self-Consolidating LivingMemoryCartridge, exp18 v3.0.1)
3/ Online Living Memory (`exp18`, `v3.0.1`, `0.5B` & `35B`, `max_jaccard = 0.3636`):
- Across an 80-turn natural mixed chat (`76.25%` filler, `12` facts, `5` updates, `2` reinforcements), causal `OnlineTemplateSieve` with unified main-stream thresholds (`0.65/0.35/0.50`) rejects **`61/61 (100%)`** filler turns on both 0.5B & 35B while recalling `19/19` (0.5B) & `18/19` streaming on 35B (equal-budget `19/19` at `k=19` on both).
- Entity-free INT8 `ValueRoleProbe` (`14.2-32.2 KB`) lifts 24-turn unseen free-form value extraction (trailing polite / mid-sentence / fronted / ZH) from `0/12` to **`12/12 (100%)`** (`5/8` 0-ctx QA vs `1/8` & `0/8` legacy).
- Dual-depth `(L0-JL 128B + L_obs)` geometric superseding cuts old-value ghost errors from `40%-80%` (Append-Only) down to **`0.0%`** at `chat_history=[]` (`0` ctx tok, `0` RAG): `0.5B` `63.33 KB` (`12` slots, `11/12` dir & para, `536.0x < 80-turn BF16 KV`), `35B` `127.39 KB` (`12` slots, `10/12` dir & `9/12` para with `0` negation FPs, `468.3x < Qwen4 KV`).
- `30/30` exact `KL = 0.0` on MMLU+controls (`10/12` on 0.5B & `9/12` on 35B unseen siblings); `44.9-135.1 us` privacy unplug (`0/12` leaked).
[Attach: fig10_online_living_memory.png]

### Tweet 5 (Tier 1-3 Memory Pyramid & 3D pi0.5 Robotics)
4/ Foundation Tiers (`exp10..15`) & Embodied `pi0.5` (`exp8_v2`, `5.67 GiB` VRAM):
- **Tier 1**: DeepSeek-748B `10.03 KB INT8`/card (`20/20` sib `KL=0`); `26,589`-tok doc -> `71.82 KB` bundle (`0` doc tok, `42/42 KL=0`).
- **Tier 2**: `96-321 KB INT8` mid-layer `SiLU` capsules (`8/8` JSON, `6/6` Code, `8/8` Med Guard `34/34 KL=0`, `320.5 KB` neural `123456` password lock, `8/8` bilingual persona).
- **Tier 3**: `9.05 MB INT8` SwiGLU MacroCards + `22 KB` pure neural router (`40/40 KL=0`, `93.4x` streaming TTFT vs `18.5K` haystack).
- **3D `pi0.5`**: `4.0 KB` `62.2 Hz` Pre-LM SigLIP 3D intruder E-Stop (`0/528` FP, `192/200` det, `4/4` resume) + `12.0 KB` dynamic `3/3` goal-swap.
[Attach: fig5_embodied_pi05_cartridges.png]

### Tweet 6 (2-Min Public 0.5B Tryouts, NeuralCartridge Studio & Limitations)
5/ Try it in <2 min on public `Qwen/Qwen2.5-0.5B-Instruct` (CPU / MPS / Colab T4 / GPU):
- `scripts/compare_05b_baselines.py`: Base vs SysPrompt vs Rank-4 LoRA vs Dual-Gate INT8 (`12.48 KB`, `17.1 ms`/fact, `6/6 KL=0.0`)
- `scripts/quickstart_macro_card_05b.py`: 2 x `2.66 MB` MacroCards + `20/20 KL=0` + `4/4` session transitions
- `console/server.py --model small_hf`: **NeuralCartridge Studio v3.0** (flagship presets + live `LivingMemoryCartridge` free-form auto-write/unplug + `CartridgeBus` multi-slot mode + `10.1-12.1 s` Live Fast-Forge custom neural passphrase lock + 3-in-1 Labs)

Full limitations in README: in-schema `G_rel`; curated Q&A Tier-3 (`P3_bug` & `Q4A` lossy drift; use RAG for verbatim quotes); `exp16` cross-vocab `lm_head` & persona prior gap; `exp17` `P2b` MoE batch variance & `L3>L4` trade-off; `exp18` 6-relation schema, `2/12` (0.5B) / `3/12` (35B) sibling FPs, 35B `F10` collision / `F02 para` / `F03` / `Cap6 4/6` & free-form `5/8`, 0.5B `F11` `"Thirty-five"`.
Apache-2.0 | `alicearchivex@gmail.com`
[Attach: fig4_8gb_vram_footprint.png]
