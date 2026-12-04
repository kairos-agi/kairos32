import ast
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from evaluation.libero_codec import encode_state, decode_action


def test_against_training_encoder():
    with np.load(Path(__file__).with_name('assets') / 'training-codec-goldens.npz') as ref:
        np.testing.assert_allclose(encode_state(ref['libero_states']), ref['libero_uas_state'], atol=1e-6)
        np.testing.assert_allclose(decode_action(ref['libero_uas_action']), ref['libero_actions'], atol=1e-6)


def test_invalid_rotations_rejected():
    with pytest.raises(ValueError, match='Degenerate'):
        decode_action(np.zeros((2,256)))


def test_published_gripper_matches_frozen_training_semantics():
    state = np.zeros((5, 8), dtype=np.float32)
    uas = encode_state(state)
    uas[:, 33] = [1.0, 0.0, 0.5, -0.1, 1.1]
    original = uas.copy()
    fixed = decode_action(uas, gripper_contract="published_open01_v1")
    np.testing.assert_allclose(fixed[:, 6], [-1, 1, 0, 1, -1])
    np.testing.assert_allclose(fixed[:, :6], 0, atol=1e-6)
    np.testing.assert_array_equal(uas, original)
    np.testing.assert_allclose(decode_action(uas)[:, 6], original[:, 33])


def test_old_results_rejected_for_corrected_jobs(tmp_path):
    import json
    from evaluation.watch_suite import valid, gripper_protocol_job
    job = gripper_protocol_job(dict(benchmark="libero", args=["--episode-offset", "0"]), semantic_sha="test-semantic")
    from evaluation.server import EVALUATION_PROTOCOL, PROMPT_CONTRACT
    row = dict(denoising_steps=5,evaluation_protocol=EVALUATION_PROTOCOL,prompt_contract=PROMPT_CONTRACT,semantic_contract_sha256="test-semantic",simulator_gripper_contract="native_signed",action_contract="libero_wholebody_chunk_anchor_v2_osc_scaled",checkpoint="model", benchmark="libero", episode=0, policy_calls=1)
    p = tmp_path / "result.jsonl"
    p.write_text(json.dumps(row))
    with pytest.raises(AssertionError, match="Wrong UAS LIBERO"):
        valid(p, job, "model")
    row["gripper_contract"] = "openness_0_closed_1_open"
    p.write_text(json.dumps(row))
    assert valid(p, job, "model")
    plus = dict(benchmark="libero_plus")
    assert gripper_protocol_job(plus, semantic_sha="test-semantic")["semantic_contract_sha256"] == "test-semantic"
