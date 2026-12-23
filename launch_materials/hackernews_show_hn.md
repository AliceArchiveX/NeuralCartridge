# Show HN Draft

**Title**: Show HN: NeuralCartridge - Plug-and-play memory cartridges for LLMs and robots
**URL**: https://github.com/AliceArchiveX/NeuralCartridge

*(Title length: 78 chars, strictly <= 80 chars. On Hacker News, leave the `text` field BLANK and post the plain-text body below immediately as the first comment.)*

---

Hi HN,

I built NeuralCartridge (Apache-2.0) to plug new memories, behavior rules, topic adapters, and 3D robot reflexes directly into frozen AI models like game cartridges. No fine-tuning and no prompt stuffing: each module snaps onto the residual stream, stays bit-exact silent (KL = 0.0) on off-topic queries, and detaches in microseconds.

Concretely, it lets a frozen model do four things without touching base weights:
1. Learn new facts in milliseconds, or pack a long document into a tiny executable file queried with zero doc tokens in context.
2. Enforce strict JSON, raw code, medical safety guards, a persistent zero-4th-wall persona, or even a pure neural-residual password lock (123456) with an empty system prompt and zero wrapper if/else code.
3. Keep project or book memories offloaded in CPU RAM (0 MB VRAM when dormant) and hot-load the right topic automatically via a 22 KB neural gate, with zero keywords or regex.
4. Give a 3D robot arm real-time visual intruder E-stop and dynamic goal-swapping reflexes.

Here is how the 3-tier setup performs across 0.5B to 748B LLMs and Physical Intelligence's pi0.5 in MuJoCo (all experiments can run within 8 GB of VRAM, streaming layers from ~40 GiB host RAM for 35B and 748B):

- Tier 1 (4-10 KB INT8, zero backprop): Closed-form dual-gate (G_ent ∩ G_rel) patches stamped in 6-19 ms across 0.5B, 35B, and DeepSeek-748B (10.03 KB/card, 20/20 sibling KL = 0.0). A 26,589-token controlled-schema doc compiles into a 71.82 KB executable file smaller than the raw .txt (0 context tokens, 42/42 exact KL = 0.0).
- Tier 2 (96-321 KB INT8, system_prompt=""): Mid-layer SiLU capsules (L16-L30) hit 8/8 raw JSON, 6/6 fence-free Python (all unit tests passing), 8/8 gated medical protocol (34/34 exact KL = 0.0), 8/8 zero-4th-wall bilingual persona, and a 320.5 KB INT8 multi-turn neural passphrase lock (8/8 blind lock rejecting 1234567/jailbreaks, unlocking on 123456, restoring full math/coding in subsequent turns) with zero INT8 drop.
- Tier 3 (9.05 MB INT8 disk / 18 MB BF16 active + 22 KB gate): CPU-offloaded parallel SwiGLU adapters trained offline on curated Q&A pairs from 10K-16K transcripts. The 22 KB residual router (TopicMotherGate) hot-loads in ~5.3 ms, switches topics with provenance isolation, and exits back to 40/40 exact KL = 0.0. Under 8 GB CPU-RAM streaming against an 18,476-token noisy haystack, skipping 37 chunk prefill passes cuts cold TTFT by 93.4x (3.74 s vs 349.3 s) and active GPU memory by 24.1x (18.0 MB vs 434.2 MB).
- 3D Robotics (pi0.5 + MuJoCo LIBERO): A 4.0 KB Pre-LM SigLIP guard stops the arm on real 3D mocap intruders at 62.2 Hz (16.1 ms, 0/528 safe false positives, 192/200 hazard steps, 4/4 auto-resume). A 12.0 KB entity-span card swaps goals across unseen shifted prompts (3/3, 0.0 control leak).

You can test all three tiers in under 2 minutes on CPU, Mac MPS, free Colab T4, or GPU using public Qwen/Qwen2.5-0.5B-Instruct (4-way Base vs System Prompt vs Rank-4 LoRA vs Dual-Gate benchmark, Tier-3 multi-topic session demo, and a CSRF-hardened local web console).

Main limitations up front: Tier-1 G_rel uses entity-zero-shot in-schema relation frames; Tier-2 neural password lock is a behavioral state-machine demo (not cryptographic protection against white-box weight access); Tier-3 currently trains on hand-curated Q&A pairs (automated raw-transcript distillation is future work); Exp B's 93.4x TTFT reflects 8 GB CPU-RAM streaming, and manual review shows 18.5K long context still beats 0-history MacroCard on exact P3_bug root cause while free-form novel continuations (Q4A) show canon/entity drift (use RAG for verbatim quotes); Tier 2/3 require frozen-base gradient training on 35B; and the 3D MuJoCo cube is visual-only (contype=0) with a 7-step arm occlusion delay on T1 ep0.
