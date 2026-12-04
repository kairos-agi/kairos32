import ast
from pathlib import Path
import numpy as np
from evaluation.robotwin_codec import encode_state,decode_action,camera_canvas


def test_native_codec_matches_training_encoder():
    with np.load(Path(__file__).with_name('assets') / 'training-codec-goldens.npz') as ref:
        expected = ref['robotwin_uas']
        rows = ref['robotwin_rows']
        np.testing.assert_array_equal(np.stack([encode_state(row) for row in rows]), expected)
        np.testing.assert_array_equal(decode_action(expected), rows)


def test_native_camera_layout_has_edge_padded_head_and_ordered_wrists():
    head=np.zeros((480,640,3),np.uint8)
    head[:,:320]=10;head[:,320:]=20
    observation={'observation':dict(zip(['head_camera','left_camera','right_camera'],
        [{'rgb':head},{'rgb':np.full_like(head,30)},{'rgb':np.full_like(head,40)}]))}
    image=camera_canvas(observation)
    assert image.shape==(960,1280,3)
    assert (image[:480,:320]==10).all()
    assert (image[:480,960:]==20).all()
    assert (image[480:,:640]==30).all()
    assert (image[480:,640:]==40).all()


def test_episode_noise_does_not_depend_on_previous_episode_length():
    from types import SimpleNamespace
    from evaluation.robotwin_policy import reset_model
    for previous_calls in (1, 17, 200):
        model = SimpleNamespace(calls=previous_calls, episode_noise_contract='reset_per_episode_v1')
        reset_model(model)
        assert model.calls == 0
    legacy = SimpleNamespace(calls=17, episode_noise_contract='legacy_cumulative')
    reset_model(legacy)
    assert legacy.calls == 17


def test_versioned_robotwin_job_rejects_old_noise_receipt(tmp_path):
    import json, pytest
    from evaluation.watch_suite import gripper_protocol_job, valid
    job = gripper_protocol_job(dict(benchmark='robotwin',episodes=1,args=['--task-config','demo_clean']), semantic_sha='test-semantic')
    from evaluation.server import EVALUATION_PROTOCOL, PROMPT_CONTRACT
    row = dict(denoising_steps=5,evaluation_protocol=EVALUATION_PROTOCOL,prompt_contract=PROMPT_CONTRACT,semantic_contract_sha256='test-semantic',episode_randomness_contract='python_scene_and_instruction_seed_v1',checkpoint='ck',benchmark='robotwin',episodes=1,task_config='demo_clean')
    p = tmp_path/'result.jsonl';p.write_text(json.dumps(row))
    with pytest.raises(AssertionError,match='Old RoboTwin'):
        valid(p,job,'ck')
    row['episode_noise_contract']='reset_per_episode_v1';p.write_text(json.dumps(row))
    assert valid(p,job,'ck')
