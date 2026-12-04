"""Evaluation-only inactive-UAS zero-action noise bridge (not latent-action masking).

Uses the training scheduler's add_noise at each input timestep. Active solver
updates and co-denoise latent solver updates are untouched. No snapshot edits.
"""
import os
import types

MODE = "fixed_noise_v1"


def configure(pipe, mask):
    mode = os.environ.get("KAIROS_INACTIVE_SLOT_MODE", "legacy")
    if mode == "legacy":
        return
    if mode != MODE:
        raise ValueError("Unknown inactive-slot mode: " + mode)
    install(pipe)
    pipe._inactive_bridge_mask = mask


def install(pipe):
    if getattr(pipe, "_inactive_bridge_installed", False):
        return
    original_infer = pipe.infer_action

    def infer(self, inputs_shared, *args, **kwargs):
        import torch
        mask = getattr(self, "_inactive_bridge_mask", None)
        initial = inputs_shared["noise_action"]
        if mask is None or tuple(mask.shape) != tuple(initial.shape):
            raise ValueError("Fixed noise bridge needs the benchmark [B,T,256] mask")
        mask = torch.as_tensor(mask, device=initial.device)
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Action mask must be binary")
        mask = mask.bool()
        fixed_noise = initial.detach().clone()
        clean = torch.zeros_like(initial)
        timesteps = self.scheduler_action.timesteps
        if len(timesteps) == 0:
            raise ValueError("Missing action denoising timesteps")

        def project(value, step):
            bridge = (self.scheduler_action.add_noise(clean, fixed_noise, timesteps[step])
                      if step < len(timesteps) else clean)
            return torch.where(mask, value, bridge)

        current = project(initial, 0)
        inputs_shared["noise_action"] = current
        original_step = self._solver_step
        had_override = "_solver_step" in self.__dict__
        previous_override = self.__dict__.get("_solver_step")
        updates = 0

        def step(this, base_scheduler, solver_scheduler, model_output, progress_id, sample):
            nonlocal current, updates
            # Tensor identity distinguishes the UAS branch even if another stream
            # happens to have the same shape or shares scheduler_action.
            is_uas = sample is current
            if is_uas and (base_scheduler is not self.scheduler_action or progress_id != updates):
                raise RuntimeError("Unexpected UAS solver order")
            value = original_step(base_scheduler, solver_scheduler, model_output, progress_id, sample)
            if is_uas:
                current = project(value, progress_id + 1)
                updates += 1
                return current
            return value

        self._solver_step = types.MethodType(step, self)
        try:
            result = original_infer(inputs_shared, *args, **kwargs)
            if updates != len(timesteps):
                raise RuntimeError("Fixed noise bridge did not intercept every UAS update")
            if not isinstance(result, dict) or "action" not in result:
                raise RuntimeError("Missing UAS action output")
            result["action"] = torch.where(mask, result["action"], clean)
            return result
        finally:
            if had_override:
                self._solver_step = previous_override
            else:
                del self._solver_step
            self._inactive_bridge_mask = None

    pipe.infer_action = types.MethodType(infer, pipe)
    pipe._inactive_bridge_installed = True
