# SPDX-License-Identifier: Apache-2.0
"""KRT inference for Kairos 3.2 RoboCasa50 checkpoints on Jetson Thor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from safetensors import safe_open

HEIGHT, WIDTH = 224, 672
HORIZON, ACTION_DIM = 36, 256
ACTIVE_SLOTS = (*range(14, 23), 32)
EMBODIMENT_PREFIX = (
    "The video shows PandaOmron robot operating with a single-arm configuration. "
    "The robot is observed in a composite view where the views are arranged from left to right "
    "as the left third-person camera, the right third-person camera, and the in-hand camera."
)
SYSTEM_PROMPT = (
    "Describe the video by detailing the following aspects: "
    "1. The main content and theme of the video. "
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. "
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. "
    "4. background environment, light, style and atmosphere. "
    "5. camera angles, movements, and transitions used in the video:"
)


def format_prompt(instruction):
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("A RoboCasa50 task instruction is required")
    return f"{EMBODIMENT_PREFIX} {instruction}"


def _checkpoint_contract(path):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
    switches = json.loads(metadata["qworld_wam_switches"])
    if not switches["uas_input_mask_cfg"]["enabled"]:
        raise ValueError("RoboCasa50 requires the trained UAS input mask")
    co_denoise = switches["co_denoise_cfg"]
    visibility = co_denoise["visibility"] if co_denoise["enabled"] else "real"
    frames = 4 if switches["simple_wam_cfg"]["enabled"] else 1
    head = "robocasa50" if switches.get("benchmark_input_encoders", {}).get("enabled") else None
    normalization = json.loads(metadata["qworld_uas_normalization"])
    expected = (
        next(item["sha256"] for item in normalization["files"] if item["benchmark"] == "robocasa50")
        if head else normalization["rc50"]["sha256"]
    )
    return frames, visibility, head, expected


class _Quantiles:
    """Apply RC50 pose quantiles and pass through the state or command in slot 32."""

    def __init__(self, stats):
        lo, hi = (np.asarray(stats[name], dtype=np.float32) for name in ("q1", "q99"))
        valid = np.asarray(stats["valid"], dtype=bool)
        if any(a.shape != (ACTION_DIM,) for a in (lo, hi, valid)):
            raise ValueError("Expected 256-dimensional normalization")
        slots = list(ACTIVE_SLOTS[:-1])
        self.low, self.high = lo[slots], hi[slots]
        if not (np.all(valid[slots]) and np.all(np.isfinite(self.low))
                and np.all(np.isfinite(self.high)) and np.all(self.low <= self.high)):
            raise ValueError("Invalid RC50 pose quantiles")
        self.scale = np.maximum(self.high - self.low, np.float32(1e-6))

    def apply(self, values, *, inverse=False):
        out = np.zeros_like(values)
        pose = values[..., 14:23]
        out[..., 14:23] = ((pose + 1) * 0.5 * self.scale + self.low if inverse
                           else np.clip(2 * (pose - self.low) / self.scale - 1, -1, 1))
        out[..., 32] = values[..., 32]
        return out


class ThorPolicy:
    """One checkpoint and one reusable CUDA Graph for batch-one RC50."""

    @torch.inference_mode()
    def __init__(self, checkpoint, stats, text_encoder, vae, cache, *, text_precision="int8_mlp_last25_attention_last24_gdn_grouped",
                 world_precision="mxfp8_ffn_down_first20", action_precision="int8", evaluations=3, overlap=True):
        if evaluations != 3:
            raise ValueError("RoboCasa50 deployment uses exactly three Action DiT evaluations")
        from kairos_runtime.simple_wam_forward import SimpleWamLayers
        from kairos_runtime.wam_encoders import WamEncoders

        checkpoint = Path(checkpoint).resolve(strict=True)
        self.frames, self.visibility, head, expected = _checkpoint_contract(checkpoint)
        stats = Path(stats).read_bytes()
        if hashlib.sha256(stats).hexdigest() != expected:
            raise ValueError("RC50 normalization does not match the checkpoint binding")
        bounds = json.loads(stats)
        self.state_stats, self.action_stats = (_Quantiles(bounds[name]) for name in ("state", "action"))
        self.encoders = WamEncoders(text_encoder, vae, system_prompt=SYSTEM_PROMPT, cache=cache,
                                    height=HEIGHT, width=WIDTH, text_precision=text_precision, enable_thinking=False)
        self.layers = SimpleWamLayers(
            None, None, checkpoint=checkpoint, benchmark_head=head, action_visibility=self.visibility,
            world_dit_precision=world_precision, action_ffn_precision=action_precision, action_ffn_parallel=True,
        )
        inactive = torch.ones(ACTION_DIM, dtype=torch.bool)
        inactive[list(ACTIVE_SLOTS)] = False
        self.inactive = inactive.cuda()
        sigmas = torch.linspace(1, 0, 6, dtype=torch.float32)
        sigmas = 5 * sigmas / (1 + 4 * sigmas)
        self.correction = float(sum(
            (sigmas[i + 1] - sigmas[i]) * (sigmas[i] - sigmas[0]) / (sigmas[3] - sigmas[0])
            for i in (1, 2)
        ))
        sigmas = sigmas[[0, 3, 4, 5]]
        # The research model receives BF16 timesteps. Euler uses the original
        # FP32 sigma intervals and the BF16 model update.
        self.timesteps = (sigmas[:-1] * 1000).to(torch.bfloat16).tolist()
        self.intervals = sigmas.diff().tolist()
        self._lock = Lock()
        self._graph = None
        self._seed = None
        self._world_stream = torch.cuda.Stream() if overlap else None
        self._publish, self._require = {}, {}
        if overlap:
            layers = self.layers.video_kv_layers
            for begin in range(0, len(layers), 4):
                ready = torch.cuda.Event()
                self._publish[layers[min(begin + 3, len(layers) - 1)]] = ready
                self._require[layers[begin]] = ready

    def _fill_noise(self, latent, seed):
        if self._seed != seed:
            def draw(shape, seed):
                generator = torch.Generator().manual_seed(seed)
                return torch.randn(shape, generator=generator).to(latent.device, latent.dtype)

            b, c, _, h, w = latent.shape
            video = draw((b, c, self.frames, h, w), seed)
            real = draw((1, HORIZON, ACTION_DIM), seed)
            co = draw((1, HORIZON, 32), seed + 1) if self.visibility != "real" else None
            if self._seed is None:
                self.video, self.real, self.co = video, real, co
            else:
                self.video.copy_(video)
                self.real.copy_(real)
                if co is not None:
                    self.co.copy_(co)
            self._seed = seed
        self.video[:, :, :1].copy_(latent)

    def _execute(self):
        world_stream = self._world_stream
        if world_stream is None:
            kv = self.layers.world_kv(self.video, self.context, self.mask)
        else:
            caller = torch.cuda.current_stream()
            world_stream.wait_stream(caller)
            with torch.cuda.stream(world_stream):
                kv = self.layers.world_kv(self.video, self.context, self.mask, kv_ready=self._publish)
        cross = self.layers.action_context(kv, self.context, self.mask, HORIZON)
        real = self.real.masked_fill(self.inactive, 0)
        co = self.co
        previous = None
        for index, interval in enumerate(self.intervals):
            velocity, co_velocity = self.layers.action_velocity(
                kv, cross, real, co, index, kv_required=self._require if index == 0 else None,
            )
            if index == 1 and self.correction is not None:
                real = self._corrected_step(real, velocity, previous[0], interval)
                if co is not None:
                    co = self._corrected_step(co, co_velocity, previous[1], interval)
            else:
                real = real + velocity * interval
                if co is not None:
                    co = co + co_velocity * interval
                if index == 0 and self.correction is not None:
                    previous = velocity, co_velocity
            real.masked_fill_(self.inactive, 0)
        if world_stream is not None:
            caller.wait_stream(world_stream)
        return real

    def _corrected_step(self, value, velocity, first, interval):
        velocity = velocity.float()
        return (value.float() + velocity * interval + (velocity - first.float()) * self.correction).to(value.dtype)

    def _dit(self, latent, text, length, state, seed):
        self._fill_noise(latent, seed)
        if self._graph is None:
            self.context, self.mask = torch.empty_like(text["text_context"]), torch.empty_like(text["text_mask"])
        self.context.copy_(text["text_context"])
        self.mask.copy_(text["text_mask"])
        self.context[:, length:length + 1] = self.layers.project_state(state)
        self.mask[:, length] = True
        self.layers.prepare(self.video, self.mask, HORIZON, self.timesteps,
                            video_fps=20 / 3, base_fps=16, action_time_scale=16 / (4 * 20), future_timestep=1000)
        if self._graph is None:
            current = torch.cuda.current_stream()
            capture = torch.cuda.Stream()
            capture.wait_stream(current)
            with torch.cuda.stream(capture):
                self._execute()
            capture.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture):
                self._output = self._execute()
            self._graph = graph
        self._graph.replay()
        return self._output

    @torch.inference_mode()
    def predict(self, image, state, prompt, *, seed=0):
        """Return [36, 256] chunk-relative UAS actions in physical units.

        Image is the composed 224×672 uint8 RGB observation and prompt includes
        the RC50 embodiment prefix used when training the checkpoint.
        """
        image = np.asarray(image)
        state = np.asarray(state, dtype=np.float32)
        if image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.uint8:
            raise ValueError("Expected composed uint8 RGB observation of shape (224, 672, 3)")
        if state.shape != (ACTION_DIM,) or not np.all(np.isfinite(state)):
            raise ValueError("Expected a finite 256-dimensional UAS state")
        with self._lock:
            rgb = torch.from_numpy(np.ascontiguousarray(image)).cuda()
            state_tensor = torch.from_numpy(self.state_stats.apply(state)).cuda().to(torch.bfloat16).view(1, 1, -1)
            vae_stream = self.encoders.vae_stream
            vae_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(vae_stream):
                latent = self.encoders.vae(rgb)
            try:
                text, length = self.encoders.text(rgb, prompt)
            except Exception as exc:
                # The VAE is already in flight. Release its slot before the caller retries.
                latent.wait()
                if isinstance(exc, ValueError) and str(exc).startswith("Qwen prompt needs "):
                    raise ValueError(
                        f"{exc}. The total includes 147 image tokens, the formatted text "
                        "and one robot-state slot. Shorten the task instruction and retry."
                    ) from None
                raise
            stream = torch.cuda.current_stream()
            for ticket in (latent, text):
                ticket.wait_on_stream(stream)
            output = self._dit(latent.output_view["latent"], text.output_view, length, state_tensor, int(seed))
            result = output[0].float().cpu().numpy()
            for ticket in (latent, text):
                ticket.settle_after_dependency()
            return self.action_stats.apply(result, inverse=True)
