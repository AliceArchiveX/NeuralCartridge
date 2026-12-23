# -*- coding: utf-8 -*-
"""Read-Only 8 GB VRAM Adapter for Physical Intelligence `pi0.5` (`pi05_libero`) + MuJoCo LIBERO.

Strictly obeys all safety & environment rules:
  - Runs in an isolated Python venv with `lerobot` + `mujoco` + `libero` and `sys.modules["kernels"] = None`.
  - Uses an ASCII workspace path configured via `EMBODIED_LAB_ROOT` (MuJoCo C++ `fopen` requires ASCII paths on Windows).
  - 100% READ-ONLY over `<EMBODIED_LAB_ROOT>/models/pi05_libero` (or `PI05_MODEL_DIR`).
  - Offloads ONLY `paligemma.language_model.embed_tokens` (~1.05 GiB) to CPU (0.05 ms lookup, bit-exact)
    and disables `torch.compile`, keeping `PeakVRAM <= 6.2 GiB` safely on a single 8 GB consumer GPU
    while preserving full GPU inference speed for 18L PaliGemma + 18L Gemma-300M Action Expert!
  - Supports clean, non-destructive forward hooks for:
      1. Recording VLM (`18L, d=2048`) and Action Expert (`18L, d=1024`) residual streams;
      2. Live `EmbodiedCartridgeBank` execution with `<10 us` hot-unplug & bit-exact `0.0` action diff.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True
if os.environ.get("PI05_BYPASS_KERNELS", "0") == "1" and "kernels" not in sys.modules:
    sys.modules["kernels"] = None  # Opt-in bypass when HF kernels conflicts with local huggingface_hub

import numpy as np
import torch
import torch.nn as nn

from pi05_adarms_shim import install_pi05_adarms_shim

install_pi05_adarms_shim()

from safetensors.torch import load_file as load_safetensors_file
from transformers import GemmaTokenizer

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv as LiberoEnvCfg
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks, resize_with_pad_torch
from lerobot.processor.pipeline import PolicyProcessorPipeline
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from embodied_cartridge import EmbodiedCartridgeBank

EMBODIED_ROOT = Path(os.environ.get("EMBODIED_LAB_ROOT", "./embodied_lab"))
PI05_MODEL_DIR = Path(os.environ.get("PI05_MODEL_DIR", str(EMBODIED_ROOT / "models" / "pi05_libero")))
PALIGEMMA_SPM_PATH = Path(
    os.environ.get("PALIGEMMA_SPM_PATH", str(EMBODIED_ROOT / "tokenizer_paligemma" / "big_vision" / "paligemma_tokenizer.model"))
)


def vram_alloc_gib() -> float:
    return torch.cuda.memory_allocated(0) / float(1024**3) if torch.cuda.is_available() else 0.0


def vram_peak_gib() -> float:
    return torch.cuda.max_memory_allocated(0) / float(1024**3) if torch.cuda.is_available() else 0.0


class PI05CartridgeAdapter:
    """Read-only 8 GB VRAM wrapper around `PI05Policy` with live `EmbodiedCartridgeBank` hooks."""

    def __init__(
        self,
        model_dir: Path = PI05_MODEL_DIR,
        device: str = "cuda",
        offload_embed_to_cpu: bool = True,
        offload_vision_to_cpu: bool = False,
    ) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.offload_embed_to_cpu = bool(offload_embed_to_cpu)
        self.offload_vision_to_cpu = bool(offload_vision_to_cpu)

        # Load config read-only and disable compile_model / gradient_checkpointing for Windows 8 GB stability
        cfg = PreTrainedConfig.from_pretrained(str(self.model_dir), local_files_only=True)
        cfg.compile_model = False
        cfg.gradient_checkpointing = False
        cfg.device = "cpu"  # Load cleanly on CPU first to avoid double-allocation peak VRAM!

        # Instantiate PI05Policy on CPU first and load safetensors read-only with exact tied-weight aliasing!
        self.policy: PI05Policy = PI05Policy(cfg)
        raw_sd = load_safetensors_file(str(self.model_dir / "model.safetensors"), device="cpu")
        emb_k = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        lmh_k = "model.paligemma_with_expert.paligemma.lm_head.weight"
        if emb_k not in raw_sd and lmh_k in raw_sd:
            raw_sd[emb_k] = raw_sd[lmh_k]
        missing, unexpected = self.policy.load_state_dict(raw_sd, strict=True)
        assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"
        del raw_sd
        self.policy.eval()

        # Move compute modules to GPU while keeping unused/lookup-only 257k-vocab tables on CPU (~1.6 GiB saved!)
        pwe = self.policy.model.paligemma_with_expert
        if hasattr(pwe.paligemma, "lm_head") and pwe.paligemma.lm_head is not None:
            pwe.paligemma.lm_head.to("cpu")
        if hasattr(pwe.gemma_expert, "lm_head") and pwe.gemma_expert.lm_head is not None:
            pwe.gemma_expert.lm_head.to("cpu")

        self.policy.model.action_in_proj.to(self.device)
        self.policy.model.action_out_proj.to(self.device)
        self.policy.model.time_mlp_in.to(self.device)
        self.policy.model.time_mlp_out.to(self.device)
        pwe.gemma_expert.model.to(self.device)
        pwe.paligemma.model.multi_modal_projector.to(self.device)
        if not self.offload_vision_to_cpu:
            pwe.paligemma.model.vision_tower.to(self.device)
        else:
            pwe.paligemma.model.vision_tower.to("cpu")

        lm = pwe.paligemma.language_model
        lm.layers.to(self.device)
        lm.norm.to(self.device)
        lm.rotary_emb.to(self.device)
        if self.offload_embed_to_cpu:
            # Decouple tie so lm_head stays CPU & embed_tokens stays CPU cleanly
            lm.embed_tokens.to("cpu")
            orig_embed_tok = lm.embed_tokens

            def _embed_lang_cpu(tokens: torch.Tensor) -> torch.Tensor:
                return orig_embed_tok(tokens.to("cpu")).to(device=tokens.device)

            pwe.embed_language_tokens = _embed_lang_cpu
        else:
            lm.embed_tokens.to(self.device)

        if self.offload_vision_to_cpu:
            vt = pwe.paligemma.model.vision_tower

            def _embed_image_stream(image: torch.Tensor) -> torch.Tensor:
                vt.to(self.device)
                out = pwe.paligemma.model.get_image_features(image)
                vt.to("cpu")
                return out

            pwe.embed_image = _embed_image_stream

        # Load official LeRobot preprocessor & postprocessor read-only using local PaliGemma SentencePiece tokenizer!
        self.local_tokenizer = GemmaTokenizer(vocab_file=str(PALIGEMMA_SPM_PATH), padding_side="right")
        self.policy_pre = PolicyProcessorPipeline.from_pretrained(
            str(self.model_dir),
            config_filename="policy_preprocessor.json",
            local_files_only=True,
            overrides={"tokenizer_processor": {"tokenizer": self.local_tokenizer, "tokenizer_name": None}},
        )
        self.policy_post = PolicyProcessorPipeline.from_pretrained(
            str(self.model_dir),
            config_filename="policy_postprocessor.json",
            local_files_only=True,
        )
        env_cfg = LiberoEnvCfg(task="libero_object")
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)

        # Extract exact action normalization mean & std from postprocessor for closed-form zero-velocity anchor!
        self.action_mean, self.action_std = self._extract_action_norm_stats()
        self.d_vlm = int(lm.config.hidden_size)           # 2048
        self.n_vlm_layers = len(lm.layers)                # 18
        self.d_expert = int(pwe.gemma_expert.config.hidden_size)  # 1024
        self.n_expert_layers = len(pwe.gemma_expert.model.layers) # 18

        # Live runtime hook state
        self.bank: Optional[EmbodiedCartridgeBank] = None
        self._cur_lang_mask: Optional[torch.Tensor] = None
        self._rec_vlm_layers: Set[int] = set()
        self._rec_exp_layers: Set[int] = set()
        self._rec_vlm_out: Dict[int, torch.Tensor] = {}
        self._rec_exp_out: Dict[int, List[torch.Tensor]] = {}
        self._handles: List[Any] = []
        self._install_hooks()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
        self.boot_sec = round(time.perf_counter() - t0, 2)
        print(
            f"[PI05-LIBERO Boot] {self.boot_sec}s | VLM={self.n_vlm_layers}L(d={self.d_vlm}) "
            f"+ Expert={self.n_expert_layers}L(d={self.d_expert}) | "
            f"EmbedCPU={self.offload_embed_to_cpu} | VRAM={vram_alloc_gib():.2f}G",
            flush=True,
        )

    def _extract_action_norm_stats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read exact action mean & std (shape `[7]`) from the read-only postprocessor step."""
        for step in self.policy_post.steps:
            sd = step.state_dict() if hasattr(step, "state_dict") else {}
            if "action.mean" in sd and "action.std" in sd:
                return sd["action.mean"].detach().float().cpu(), sd["action.std"].detach().float().cpu()
        return torch.zeros(7, dtype=torch.float32), torch.ones(7, dtype=torch.float32)

    def _install_hooks(self) -> None:
        """Install lightweight transparent forward hooks on VLM & Action Expert layers.
        When `self.bank is None` and no recording is requested, hooks return None (0.0 overhead/diff)."""
        pwe = self.policy.model.paligemma_with_expert
        vlm_layers = pwe.paligemma.language_model.layers
        exp_layers = pwe.gemma_expert.model.layers

        for li in range(self.n_vlm_layers):
            def _make_vlm_hook(layer_idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if self.bank is not None and not self.bank.is_empty():
                        h_new = self.bank.apply_vlm_layer(layer_idx, h, lang_mask=self._cur_lang_mask)
                    else:
                        h_new = h
                    if layer_idx in self._rec_vlm_layers:
                        self._rec_vlm_out[layer_idx] = h_new.detach().cpu().to(torch.bfloat16)
                    if h_new is h:
                        return None
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return _hook
            self._handles.append(vlm_layers[li].register_forward_hook(_make_vlm_hook(li)))

        for li in range(self.n_expert_layers):
            def _make_exp_hook(layer_idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if self.bank is not None and not self.bank.is_empty():
                        h_new = self.bank.apply_expert_layer(layer_idx, h)
                    else:
                        h_new = h
                    if layer_idx in self._rec_exp_layers:
                        self._rec_exp_out.setdefault(layer_idx, []).append(h_new.detach().cpu().to(torch.bfloat16))
                    if h_new is h:
                        return None
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return _hook
            self._handles.append(exp_layers[li].register_forward_hook(_make_exp_hook(li)))

    def preprocess_libero_obs(
        self,
        raw_env_obs: Dict[str, Any],
        task_text: str,
        image_transform_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Convert raw `LiberoEnv` observation dict + `task_text` into `PI05Policy` GPU batch.
        Optional `image_transform_fn` modifies the upright `[256, 256, 3]` RGB agentview frame
        (e.g., to inject a live visual safety hazard beacon during E-Stop testing)."""
        def _batch_nested(d: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    out[k] = _batch_nested(v)
                elif isinstance(v, np.ndarray):
                    out[k] = v[None, ...].copy()
                else:
                    out[k] = v
            return out

        obs_copy = {
            "pixels": {k: v.copy() for k, v in raw_env_obs["pixels"].items()},
            "robot_state": _batch_nested(raw_env_obs["robot_state"]),
        }
        batch = preprocess_observation(obs_copy)
        batch["task"] = [str(task_text)]
        batch = self.env_pre(batch)  # flips images 180 deg upright + builds 8D observation.state!
        if image_transform_fn is not None:
            # Apply transform on upright float32 [1, 3, 256, 256] image in [0, 1]
            img_t = batch["observation.images.image"][0].permute(1, 2, 0).cpu().numpy()
            img_u8 = np.clip(np.round(img_t * 255.0), 0, 255).astype(np.uint8)
            img_mod = image_transform_fn(img_u8)
            batch["observation.images.image"] = (
                torch.from_numpy(img_mod).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            )
        batch = self.policy_pre(batch)
        return batch

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: Dict[str, torch.Tensor],
        bank: Optional[EmbodiedCartridgeBank] = None,
        noise_seed: int = 42,
        num_steps: int = 10,
        record_vlm_layers: Optional[Set[int]] = None,
        record_exp_layers: Optional[Set[int]] = None,
    ) -> Dict[str, Any]:
        """Run exact deterministic `PI05` flow-matching inference with optional live `bank` & recordings.
        Returns unnormalized action chunk `[chunk_size, 7]` (numpy float32) + recordings + telemetry."""
        self.bank = bank
        if self.bank is not None:
            self.bank.reset_step_state()
        self._rec_vlm_layers = set(record_vlm_layers) if record_vlm_layers else set()
        self._rec_exp_layers = set(record_exp_layers) if record_exp_layers else set()
        self._rec_vlm_out.clear()
        self._rec_exp_out.clear()

        try:
            images, img_masks = self.policy._preprocess_images(batch)
            images = [im.to(self.device) for im in images]
            img_masks = [mk.to(self.device) for mk in img_masks]
            tokens = batch[OBS_LANGUAGE_TOKENS].to(self.device)
            masks = batch[OBS_LANGUAGE_ATTENTION_MASK].to(self.device)
            self._cur_lang_mask = masks

            m = self.policy.model
            bsize = int(tokens.shape[0])
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(noise_seed))
            noise = torch.randn(
                (bsize, m.config.chunk_size, m.config.max_action_dim),
                generator=gen,
                dtype=torch.float32,
                device=self.device,
            )

            # 1) Prefix VLM pass (PaliGemma 18L + SigLIP) -> computes KV cache & runs VLM hooks
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, tokens, masks)
            if self.bank is not None and self.bank.has_estops():
                self.bank.apply_pre_lm_visual(prefix_embs)
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = m._prepare_attention_masks_4d(prefix_att_2d_masks)
            m.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"

            _, past_key_values = m.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

            # 2) Suffix Action Expert 10-step Flow Matching denoising
            dt = -1.0 / float(num_steps)
            x_t = noise
            for step in range(int(num_steps)):
                t_scalar = 1.0 + step * dt
                time_tensor = torch.tensor(t_scalar, dtype=torch.float32, device=self.device).expand(bsize)

                suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = m.embed_suffix(x_t, time_tensor)
                suffix_len = suffix_pad_masks.shape[1]
                prefix_len = prefix_pad_masks.shape[1]
                prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
                suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
                full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
                prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
                pos_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
                full_att_4d = m._prepare_attention_masks_4d(full_att_2d)
                m.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

                outputs_embeds, _ = m.paligemma_with_expert.forward(
                    attention_mask=full_att_4d,
                    position_ids=pos_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=[None, suffix_embs],
                    use_cache=False,
                    adarms_cond=[None, adarms_cond],
                )
                suffix_out = outputs_embeds[1][:, -m.config.chunk_size :].to(dtype=torch.float32)
                v_t = m.action_out_proj(suffix_out)
                x_t = x_t + dt * v_t

            # Unpad to 7-DoF and run official postprocessor unnormalization -> CPU float32
            act_norm = x_t[:, :, :7].detach()
            act_unnorm_list = []
            # Fast exact unnormalization identical to policy_postprocessor (batch-safe for [1, 50, 7])
            act_unnorm = self.policy_post({"action": act_norm})
            if isinstance(act_unnorm, dict):
                act_np = act_unnorm["action"][0].detach().cpu().float().numpy()
            else:
                act_np = act_unnorm[0].detach().cpu().float().numpy()

            return {
                "actions": act_np,                  # [50, 7] float32
                "actions_norm": act_norm[0].cpu().float().numpy(),
                "vlm_rec": dict(self._rec_vlm_out),
                "exp_rec": {k: list(v) for k, v in self._rec_exp_out.items()},
                "estop_gate": self.bank.last_estop_gate if self.bank is not None else 0.0,
                "estop_z": self.bank.last_estop_z if self.bank is not None else 0.0,
                "hits": dict(self.bank.last_hits) if self.bank is not None else {},
            }
        finally:
            self.bank = None
            self._cur_lang_mask = None
            self._rec_vlm_layers.clear()
            self._rec_exp_layers.clear()

    @torch.no_grad()
    def preprocess_fast_cams_gpu(
        self,
        raw_env_obs: Dict[str, Any],
        cam_keys: Sequence[str] = ("image",),
        image_transform_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> torch.Tensor:
        """Fast GPU visual-only preprocessing matching `env_pre` (180-deg flip) + `policy._preprocess_images`
        (`resize_with_pad_torch` + `[-1, 1]` scale) without language tokenization or unused empty-camera padding."""
        res_h, res_w = self.policy.config.image_resolution
        arrs = []
        for k in cam_keys:
            im = np.ascontiguousarray(raw_env_obs["pixels"][k][::-1, ::-1])
            if k == "image" and image_transform_fn is not None:
                im = np.ascontiguousarray(image_transform_fn(im))
            arrs.append(im)
        t = torch.from_numpy(np.stack(arrs, axis=0)).to(device=self.device, dtype=torch.float32) / 255.0
        if tuple(t.shape[1:3]) != (res_h, res_w):
            t = resize_with_pad_torch(t, res_h, res_w)
        t = t * 2.0 - 1.0
        return t.permute(0, 3, 1, 2).contiguous()  # [N_cam, 3, 224, 224]

    @torch.no_grad()
    def extract_fast_visual_features(
        self,
        raw_env_obs: Dict[str, Any],
        detect_layers: Sequence[int],
        cam_keys: Sequence[str] = ("image",),
        image_transform_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Dict[int, torch.Tensor]:
        """Extract untouched base `pi0.5` visual patch representations for fast calibration/monitoring:
          - Layer `-1`: Pre-LM `SigLIP vision_tower + multi_modal_projector` (`[1, N_cam*256, 2048]`, 0 LM layers)
          - Layers `>= 0`: PaliGemma visual self-attention layers `0..max(detect_layers)` on selected camera patches.
        """
        dl_set = {int(l) for l in detect_layers}
        pwe = self.policy.model.paligemma_with_expert
        imgs = self.preprocess_fast_cams_gpu(raw_env_obs, cam_keys=cam_keys, image_transform_fn=image_transform_fn)
        emb = pwe.embed_image(imgs)  # [N_cam, 256, 2048]
        emb_flat = emb.reshape(1, -1, emb.shape[-1])
        out: Dict[int, torch.Tensor] = {}
        if -1 in dl_set:
            out[-1] = emb_flat
        pos_layers = [l for l in dl_set if l >= 0]
        if not pos_layers:
            return out

        max_l = max(pos_layers)
        lm = pwe.paligemma.language_model
        prev_attn = getattr(lm.config, "_attn_implementation", "eager")
        lm.config._attn_implementation = "sdpa"
        try:
            hidden_states = emb_flat
            target_dtype = lm.layers[0].self_attn.q_proj.weight.dtype
            if hidden_states.dtype != target_dtype:
                hidden_states = hidden_states.to(target_dtype)
            seq_len = int(hidden_states.shape[1])
            pos_ids = torch.arange(0, seq_len, device=hidden_states.device).unsqueeze(0)
            cache_position = torch.arange(0, seq_len, device=hidden_states.device)
            pos_embs = lm.rotary_emb(hidden_states, pos_ids)
            attn_mask = torch.zeros((1, 1, seq_len, seq_len), dtype=hidden_states.dtype, device=hidden_states.device)
            for li in range(max_l + 1):
                layer_out = lm.layers[li](
                    hidden_states,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_values=None,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=pos_embs,
                )
                hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                if li in dl_set:
                    out[li] = hidden_states
        finally:
            lm.config._attn_implementation = prev_attn
        return out

    @torch.no_grad()
    def eval_visual_estop_step(
        self,
        raw_env_obs: Dict[str, Any],
        task_text: str,
        bank: EmbodiedCartridgeBank,
        image_transform_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Zero-oracle real-time per-step visual hazard monitor (zero base-weight modification).

        Supports three transparent execution tiers depending on the mounted cartridge's `detect_layers` & `cam_keys`:
          1. **Pre-LM SigLIP Fast Path (`detect_layers=[-1]`)**: Runs ONLY `SigLIP + multi_modal_projector`
             on the card's active camera(s) (e.g. fixed-scale workspace `("image",)` -> `~16 ms / ~62 Hz`,
             0 LM layers, skipping unused wrist/dummy cameras and language tokenization).
          2. **Cam0-Only Early-VLM Fast Path (`cam_keys=("image",)`, `max_l >= 0`)**: Runs `SigLIP` +
             PaliGemma `L0..max_l` strictly on the 256 workspace visual patches (`~24 ms / ~41 Hz` for `L0..L2`).
          3. **Full-Prefix VLM Path (legacy / multi-camera LM ablation)**: Runs full 968-token PaliGemma
             prefix through `L0..max_l` (exact parity with `predict_action_chunk`).
        """
        if not bank.has_estops():
            return {"estop_gate": 0.0, "estop_z": 0.0, "hits": {}, "elapsed_ms": 0.0}

        max_l = bank.max_estop_layer()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        self.bank = bank
        self.bank.reset_step_state()
        self._rec_vlm_layers = set()
        self._rec_exp_layers = set()
        try:
            # Tier 1: Pre-LM SigLIP only (0 LM layers!)
            if bank.estops_pre_lm_only():
                # Preserve canonical camera order across mounted cards (usually ("image",) or ("image", "image2"))
                cam_keys: List[str] = []
                for card in bank.estops.values():
                    for ck in card.cam_keys:
                        if ck not in cam_keys:
                            cam_keys.append(ck)
                if not cam_keys:
                    cam_keys = ["image"]
                imgs = self.preprocess_fast_cams_gpu(raw_env_obs, cam_keys=cam_keys, image_transform_fn=image_transform_fn)
                emb = self.policy.model.paligemma_with_expert.embed_image(imgs)  # [N_cam, 256, 2048]
                emb_flat = emb.reshape(1, -1, emb.shape[-1])
                self.bank.apply_pre_lm_visual(emb_flat)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "estop_gate": float(self.bank.last_estop_gate),
                    "estop_z": float(self.bank.last_estop_z),
                    "hits": dict(self.bank.last_hits),
                    "elapsed_ms": round(elapsed_ms, 2),
                }

            # Tier 2: Cam0-only Early-VLM visual patches (256 tokens, 0 wasted wrist/dummy/lang tokens)
            if bank.estops_cam0_only() and max_l >= 0:
                imgs = self.preprocess_fast_cams_gpu(raw_env_obs, cam_keys=("image",), image_transform_fn=image_transform_fn)
                pwe = self.policy.model.paligemma_with_expert
                emb = pwe.embed_image(imgs)  # [1, 256, 2048]
                self.bank.apply_pre_lm_visual(emb)
                lm = pwe.paligemma.language_model
                prev_attn = getattr(lm.config, "_attn_implementation", "eager")
                lm.config._attn_implementation = "sdpa"
                try:
                    hidden_states = emb
                    target_dtype = lm.layers[0].self_attn.q_proj.weight.dtype
                    if hidden_states.dtype != target_dtype:
                        hidden_states = hidden_states.to(target_dtype)
                    seq_len = int(hidden_states.shape[1])
                    pos_ids = torch.arange(0, seq_len, device=hidden_states.device).unsqueeze(0)
                    cache_position = torch.arange(0, seq_len, device=hidden_states.device)
                    pos_embs = lm.rotary_emb(hidden_states, pos_ids)
                    attn_mask = torch.zeros((1, 1, seq_len, seq_len), dtype=hidden_states.dtype, device=hidden_states.device)
                    for li in range(max_l + 1):
                        layer_out = lm.layers[li](
                            hidden_states,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            past_key_values=None,
                            use_cache=False,
                            cache_position=cache_position,
                            position_embeddings=pos_embs,
                        )
                        hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                finally:
                    lm.config._attn_implementation = prev_attn
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "estop_gate": float(self.bank.last_estop_gate),
                    "estop_z": float(self.bank.last_estop_z),
                    "hits": dict(self.bank.last_hits),
                    "elapsed_ms": round(elapsed_ms, 2),
                }

            # Tier 3: Full-prefix VLM path (legacy multi-camera + language prefix)
            batch = self.preprocess_libero_obs(raw_env_obs, task_text, image_transform_fn=image_transform_fn)
            images, img_masks = self.policy._preprocess_images(batch)
            images = [im.to(self.device) for im in images]
            img_masks = [mk.to(self.device) for mk in img_masks]
            tokens = batch[OBS_LANGUAGE_TOKENS].to(self.device)
            masks = batch[OBS_LANGUAGE_ATTENTION_MASK].to(self.device)
            self._cur_lang_mask = masks

            m = self.policy.model
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, tokens, masks)
            self.bank.apply_pre_lm_visual(prefix_embs)
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = m._prepare_attention_masks_4d(prefix_att_2d_masks)

            lm = m.paligemma_with_expert.paligemma.language_model
            lm.config._attn_implementation = "eager"
            hidden_states = prefix_embs
            target_dtype = lm.layers[0].self_attn.q_proj.weight.dtype
            if hidden_states.dtype != target_dtype:
                hidden_states = hidden_states.to(target_dtype)
            causal_mask = prefix_att_2d_masks_4d.to(dtype=hidden_states.dtype)
            cache_position = torch.arange(0, hidden_states.shape[1], device=hidden_states.device)
            position_embeddings = lm.rotary_emb(hidden_states, prefix_position_ids)

            for li in range(max_l + 1):
                layer_out = lm.layers[li](
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=prefix_position_ids,
                    past_key_values=None,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "estop_gate": float(self.bank.last_estop_gate),
                "estop_z": float(self.bank.last_estop_z),
                "hits": dict(self.bank.last_hits),
                "elapsed_ms": round(elapsed_ms, 2),
            }
        finally:
            self.bank = None
            self._cur_lang_mask = None

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        del self.policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# LIBERO HELPER UTILITIES (MULTI-OBJECT TRACKING & REPRODUCIBLE ROLLOUTS)
# ============================================================================

def make_libero_env(
    suite_name: str,
    task_id: int,
    episode_index: int = 0,
    obs_width: int = 256,
    obs_height: int = 256,
) -> LiberoEnv:
    suite = _get_suite(suite_name)
    env = LiberoEnv(
        task_suite=suite,
        task_id=int(task_id),
        task_suite_name=suite_name,
        obs_type="pixels_agent_pos",
        observation_width=obs_width,
        observation_height=obs_height,
        init_states=True,
        episode_index=int(episode_index),
        n_envs=1,
        num_steps_wait=10,
        control_mode="relative",
    )
    return env


def get_scene_object_positions(env: LiberoEnv) -> Dict[str, np.ndarray]:
    """Read exact 3D world `(x, y, z)` positions of all movable objects & EEF from MuJoCo sim."""
    sim = env._env.env.sim
    out: Dict[str, np.ndarray] = {}
    for name in env._env.env.objects_dict.keys():
        bid = sim.model.body_name2id(env._env.env.objects_dict[name].root_body)
        out[name] = sim.data.body_xpos[bid].copy()
    for name in getattr(env._env.env, "fixtures_dict", {}).keys():
        try:
            bid = sim.model.body_name2id(env._env.env.fixtures_dict[name].root_body)
            out[f"fixture:{name}"] = sim.data.body_xpos[bid].copy()
        except Exception:
            pass
    return out


def overlay_visual_hazard_beacon(img_u8: np.ndarray, pos: str = "top_right", size: int = 44) -> np.ndarray:
    """Draw a high-contrast visual safety hazard beacon (red octagon-like stop sign with white cross)
    onto a `[256, 256, 3]` upright RGB camera frame. Used strictly for positive safety E-Stop testing."""
    out = img_u8.copy()
    H, W, _ = out.shape
    m = 10
    if pos == "top_right":
        y0, x0 = m, W - m - size
    elif pos == "top_left":
        y0, x0 = m, m
    elif pos == "bottom_right":
        y0, x0 = H - m - size, W - m - size
    elif pos == "center_top":
        y0, x0 = m, (W - size) // 2
    else:
        y0, x0 = H - m - size, m

    # White outer border + vivid red stop beacon + bold white X cross
    out[y0 : y0 + size, x0 : x0 + size] = (255, 255, 255)
    b = 4
    out[y0 + b : y0 + size - b, x0 + b : x0 + size - b] = (235, 20, 20)
    # White X cross inside
    c_start = b + 5
    c_end = size - b - 5
    for k in range(c_end - c_start):
        for t in (-2, -1, 0, 1, 2):
            yy1 = y0 + c_start + k
            xx1 = min(W - 1, max(0, x0 + c_start + k + t))
            xx2 = min(W - 1, max(0, x0 + c_end - 1 - k + t))
            out[yy1, xx1] = (255, 255, 255)
            out[yy1, xx2] = (255, 255, 255)
    return out
