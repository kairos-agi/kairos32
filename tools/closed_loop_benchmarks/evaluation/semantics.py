"""Frozen multi-benchmark heads run; reject other runs and masking policies."""
import hashlib
import os
import json
from pathlib import Path

FINAL = os.environ.get("KAIROS_NATIVE_PROFILE") == "Generalist"
BINDING = json.loads((Path(__file__).resolve().parents[1]/"checkpoints/Generalist/binding.json" if FINAL else Path(__file__).with_name("heads_binding.json")).read_text())
TRAINING_ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parents[1] / ("checkpoints/Generalist" if FINAL else "checkpoints/420k")
EVALUATION_PROTOCOL = "uas-g32-v4-short-d5"
PROMPT_CONTRACT = "uas_embodiment_prompt_cmd_g32_v2"
HEAD_ROUTES = {
    "libero": "libero", "libero_plus": "libero_plus",
    "robocasa50": "robocasa50",
    "robotwin": "robotwin",
}
HEADS = ("robocasa50", "libero", "libero_plus",
         "robotwin", "robodojo", "simple")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_binding():
    for rel, sha in BINDING["run_files"].items():
        if digest(RUN / rel) != sha:
            raise ValueError("Frozen run contract changed: " + rel)
    if digest(Path(__file__).with_name("semantic_contract.json")) != BINDING["semantic_sha256"]:
        raise ValueError("Frozen semantic contract changed")


def bound_run(checkpoint):
    p = Path(checkpoint).resolve(strict=True)
    reference = json.loads((RUN / "reference.json").read_text())
    size = p.stat().st_size
    layouts = [reference] + ([reference['portable']] if FINAL else [])
    match = next((item for item in layouts if size == item['checkpoint_bytes']), None)
    if p.name != reference['checkpoint'] or match is None:
        raise ValueError("Wrong checkpoint for selected native profile")
    # Bind content metadata and tensor layout, independently of filesystem location.
    import struct
    with p.open("rb") as stream:
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
    if hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest() != match["header_sha256"]:
        raise ValueError("Released checkpoint header differs")
    validate_binding()
    cfg = json.loads((RUN / "inference_config.json").read_text())
    assert cfg["integration_summary"]["ema_backend"] ["decays"] == [0.999]
    return RUN


def run_semantics(checkpoint):
    bound_run(checkpoint)
    return json.loads((Path(__file__).with_name("semantic_contract.json")).read_text())


def semantic_identity(checkpoint):
    bound_run(checkpoint)
    return BINDING["semantic_sha256"]


def native_model_identity():
    from evaluation.g32_model import verify_model_snapshot
    return verify_model_snapshot(TRAINING_ROOT)[1]


def health_semantics(health):
    expected = json.loads((Path(__file__).with_name("semantic_contract.json")).read_text())
    if (health.get("semantic_contract") != expected or
            health.get("semantic_contract_sha256") != BINDING["semantic_sha256"]):
        raise ValueError("Wrong training semantics")
    if health.get("inactive_slot_mode") != "uas_input_mask_v1":
        raise ValueError("Expected trained zero-input mask")
    model = health.get("model_contract", {})
    if (model.get("benchmark_head_routes") != HEAD_ROUTES or
            model.get("benchmark_heads") != list(HEADS) or
            model.get("uas_input_mask") is not True or
            model.get("strict_load") is not True or
            model.get("model_snapshot_sha256") != native_model_identity()):
        raise ValueError("Wrong model/head routing/input-mask contract")
    return expected


def robocasa_quaternion_order(health):
    health_semantics(health)
    return "xyzw"


def result_semantics(health):
    health_semantics(health)
    return dict(
        semantic_contract_sha256=health["semantic_contract_sha256"],
        evaluation_protocol=EVALUATION_PROTOCOL, prompt_contract=PROMPT_CONTRACT,
        denoising_steps=5, model_snapshot_sha256=native_model_identity(),
        model_contract=health["model_contract"],
        normalization_identity=health["normalization_identity"],
        numerical_execution=health.get("numerical_execution"),
        inactive_slot_mode="uas_input_mask_v1",
        latent_action_codenoise=bool(health.get("latent_action_codenoise", True)),
    )
