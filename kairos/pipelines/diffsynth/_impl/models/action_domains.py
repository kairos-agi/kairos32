"""Optional latent/real routing and checked initialization, independent of RoPE."""
import numbers

import torch


class CoDenoiseDomain(tuple):
    """Co-denoise action sequence: tokens [0, real_len) are UAS (real head/FFN),
    tokens [real_len, end) are LAM latent (latent head/FFN). Passed where a plain
    domain string normally goes, so blocks can route each segment to its own FFN."""

    def __new__(cls, real_len):
        return super().__new__(cls, ("co", int(real_len)))

    @property
    def real_len(self):
        return self[1]


def co_denoise_real_len(action_domain):
    """UAS token count of a co-denoise sequence, or None for a single-domain batch."""
    return action_domain.real_len if isinstance(action_domain, CoDenoiseDomain) else None


def normalize_action_domain(value, default="real", batch_size=None):
    """One action domain per dense batch; different real datasets may coexist."""
    if isinstance(value, CoDenoiseDomain):
        return value
    aliases = {"latent": "latent", "latent_action": "latent",
               "real": "real", "real_action": "real", "robot_real": "real",
               "real_robot": "real", "handmesh_real": "real",
               "ego_wholebody_real": "real", "ego_wholebody": "real"}

    def canonical(item):
        if isinstance(item, str) and item in aliases:
            return aliases[item]
        if isinstance(item, numbers.Real) and item in (0, 1):
            return "latent" if item == 1 else "real"
        raise ValueError(f"Unsupported action_domain: {item!r}")

    if value is None:
        return canonical(default)
    if torch.is_tensor(value):
        values = value.detach().reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = [value]
    if not values or (batch_size is not None and len(values) not in (1, batch_size)):
        raise ValueError(f"action_domain has {len(values)} values for batch {batch_size}")
    domains = {canonical(item) for item in values}
    if len(domains) != 1:
        raise ValueError("Mixed latent/real action domains need separate dense batches")
    return domains.pop()


def unwrap_checkpoint_state(checkpoint):
    for _ in range(4):
        if not isinstance(checkpoint, dict):
            break
        nested = next((checkpoint[key] for key in ("state_dict", "model", "module", "weights")
                       if isinstance(checkpoint.get(key), dict)), None)
        if nested is None:
            break
        checkpoint = nested
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a state dict")
    return checkpoint


def extract_dit_state(checkpoint, dit_name):
    """Accept one model or a joint checkpoint, never mix video/action weights."""
    state = unwrap_checkpoint_state(checkpoint)
    names = (dit_name, f"{dit_name}_dit") if dit_name in ("action", "video") else (dit_name,)
    prefixes = tuple(f"{prefix}{name}." for name in names
                     for prefix in ("pipe.dit.", "dit.", ""))
    prefixed = {key[len(prefix):]: value for key, value in state.items()
                for prefix in prefixes if key.startswith(prefix)}
    if prefixed:
        return prefixed
    # A checkpoint explicitly containing another DiT is not a bare action model.
    if any(key.startswith(("pipe.dit.", "dit.", "video.", "action.",
                           "video_dit.", "action_dit.")) for key in state):
        raise ValueError(f"Checkpoint contains no weights for DiT {dit_name!r}")
    return dict(state)


def prepare_action_pretrained_state(model, state, *, allow_adapter_resize=False,
                                    strict_audit=False):
    """Validate before loading; duplicate legacy FFNs, not their parameters.

    New real adapters can be random because UAS and latent action widths differ.
    Attention, FFNs, norms, time/text embeddings must always match completely.
    Resuming a dual checkpoint must provide both branches (no silent re-seeding).
    """
    target = model.state_dict()
    result = dict(state)
    dual = getattr(model, "ffn_mode", "single") == "dual"
    legacy = dual and any(key.startswith("blocks.") and ".ffn." in key for key in state)
    allowed_missing = set()
    copies = 0
    if legacy:
        for key, tensor in state.items():
            destinations = []
            if key.startswith("blocks.") and ".ffn." in key:
                destinations = [key.replace(".ffn.", f".ffn_{domain}.", 1)
                                for domain in ("latent", "real")]
            elif key.startswith("action_encoder."):
                destinations = [key.replace("action_encoder.", "action_encoder_latent.", 1)]
            elif key.startswith("head."):
                destinations = [key.replace("head.", "head_latent.", 1)]
            if destinations:
                result.pop(key)
                for destination in destinations:
                    if destination in result:
                        raise ValueError(f"Ambiguous single/dual checkpoint key: {destination}")
                    result[destination] = tensor
                    copies += ".ffn_real." in destination
        allowed_missing.update(key for key in target
                               if key.startswith(("action_encoder_real.", "head_real.")))

    resized = []
    for key in list(result):
        value = result[key]
        if key in target and (not torch.is_tensor(value) or value.shape != target[key].shape):
            # Legacy latent input/head must load, even when UAS real adapters differ.
            permitted = key == "proprio_encoder.0.weight" or (
                not dual and key.startswith(("action_encoder.", "head.")))
            if not (allow_adapter_resize and permitted and not strict_audit):
                raise ValueError(f"Incompatible action checkpoint tensor {key}: "
                                 f"{getattr(value, 'shape', None)} != {target[key].shape}")
            result.pop(key)
            allowed_missing.add(key)
            resized.append(key)
    missing = set(target) - set(result)
    unexpected = set(result) - set(target)
    if unexpected or missing - allowed_missing:
        raise ValueError("Action checkpoint incomplete: "
                         f"missing={sorted(missing - allowed_missing)[:20]}, "
                         f"unexpected={sorted(unexpected)[:20]}")
    return result, {"real_ffn_copies": copies, "legacy_single_ffn": legacy,
                    "random_adapter_keys": sorted(missing), "resized_keys": resized}
