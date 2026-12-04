"""Small CPU checks for released benchmark-bank routing and strict loading."""
from pathlib import Path
import pytest
import torch
from torch import nn
from kairos.inference.benchmark_heads import HEADS, attach_benchmark_banks


def make_action():
    action = nn.Module()
    action.is_action_model = True
    action.ffn_mode = 'dual'
    action.head_real = nn.Linear(2, 2)
    action.action_encoder_real = nn.Linear(2, 2)
    action.proprio_encoder = nn.Linear(2, 2)
    attach_benchmark_banks(action)
    return action.eval()


def test_routing_and_strict_load():
    action = make_action()
    x = torch.ones(1, 2)
    with pytest.raises(RuntimeError):
        action.head_real(x)
    for i, name in enumerate(HEADS):
        for bank, field in [('benchmark_heads', 'head_real'),
                            ('benchmark_encoders', 'action_encoder_real'),
                            ('benchmark_encoders', 'proprio_encoder')]:
            layer = getattr(getattr(action, field), bank)[name]
            nn.init.constant_(layer.weight, i + 1)
            nn.init.zeros_(layer.bias)
        action.head_real.select(name)
        for field in ('head_real', 'action_encoder_real', 'proprio_encoder'):
            torch.testing.assert_close(getattr(action, field)(x), torch.full_like(x, 2 * (i + 1)))
    with pytest.raises(ValueError):
        action.head_real.select('unknown')
    state = action.state_dict()
    assert not any('_input_banks' in key for key in state)
    make_action().load_state_dict(state, strict=True)
    state.pop('head_real.benchmark_heads.libero.weight')
    with pytest.raises(RuntimeError):
        make_action().load_state_dict(state, strict=True)


def test_native_switch_metadata(tmp_path):
    import json
    from safetensors.torch import save_file
    from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import read_checkpoint_switches
    path = tmp_path / 'model.safetensors'
    record = {'benchmark_input_encoders': {'enabled': True}}
    save_file({'w': torch.ones(1)}, str(path), metadata={'kairos_wam_switches': json.dumps(record)})
    assert read_checkpoint_switches(path, handled_keys=('benchmark_input_encoders',)) == record
    with pytest.raises(RuntimeError, match='benchmark_input_encoders'):
        read_checkpoint_switches(path)


@pytest.mark.parametrize('keep,size,digest', [
    (False, [24, 24], 'ff16c7a5147311e606062ef073baca43e50f6a19c5f69082fc6cef527064bd4f'),
    (False, [40, 16], '4fe1bcc29e711805b025f293a5d4df6d4567706fb46d0eb079ce0255081506fb'),
    (True, [24, 24], '7ea3d8210a614f5d2cf9edbbd2ff18b7868d9b55766c2296eb10f12f98aa3f2a'),
    (True, [40, 16], 'e3ebda440edd3b6a5615d7933bde6427eea7aa5d115043871b0265971f2a6d46'),
])
def test_resize_against_reference_pixels(keep, size, digest):
    import hashlib
    from kairos.inference.image_transform import Video_Resize_To_Target_WH
    frames = (torch.arange(3 * 19 * 31, dtype=torch.int64) % 256).to(torch.uint8).reshape(1, 3, 19, 31)
    result = Video_Resize_To_Target_WH(keep_ratio=keep)(dict(video_frames=frames, target_resize_wh=size))
    assert hashlib.sha256(result['video_frames'].numpy().tobytes()).hexdigest() == digest
