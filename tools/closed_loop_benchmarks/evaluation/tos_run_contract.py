"""Effective config reconstructed through this run's actual training entry."""
import hashlib
from evaluation.semantics import FINAL
import json
from pathlib import Path
from evaluation.semantics import BINDING, TRAINING_ROOT, RUN, bound_run

SOURCES = {'robocasa50': 'robocasa50_original_success', 'libero': 'libero_published', 'libero_plus': 'libero_plus', 'robotwin': 'robotwin_sim'}


def raw_leaf(d):
    while 'dataset' in d: d=d['dataset']
    return d

def effective_config():
    p = RUN / "inference_config.json"
    config = json.loads(p.read_text())
    config = config.get("_config", config)
    config["dataset_lps"]["datasets"] = [raw_leaf(d) for d in config["dataset_lps"]["datasets"]]
    return config


def normalization_binding(checkpoint):
    bound_run(checkpoint)
    import struct
    with open(checkpoint, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    meta = header["__metadata__"]
    entries = {x["benchmark"]: x for x in json.loads(meta["qworld_uas_normalization" if FINAL else "kairos_uas_normalization"])["files"]}
    manifest = json.loads((RUN / "normalization_manifest.json").read_text())
    frozen = {x["benchmark"]: x for x in manifest["files"]}
    items = {}
    for benchmark in SOURCES:
        key = benchmark
        x, y = entries[key], frozen[key]
        path = RUN / "normalization" / (key + ".json")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != y["sha256"] or x["sha256"] != y["sha256"]:
            raise ValueError("Checkpoint normalization differs from bundled statistics: " + benchmark)
        items[benchmark] = dict(path=str(path), sha256=sha)
    if json.loads(meta["qworld_rc50_action_target_contract" if FINAL else "kairos_rc50_action_target_contract"])["normalization_sha256"] != frozen["robocasa50"]["sha256"]:
        raise ValueError("RoboCasa50 action-target normalization mismatch")
    return dict(version="run_normalization_v1", benchmarks=items,
                identity=hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest())


def load_training_config(root, checkpoint):
    bound_run(checkpoint)
    config = effective_config()
    from evaluation.g32_model import validate_method
    from evaluation.semantics import HEADS, HEAD_ROUTES
    from evaluation.slots import CONTRACTS
    from kairos.inference.benchmark_heads import route_source
    validate_method(config)
    assert config["pipeline"]["pipeline_args"]["uas_input_mask_cfg"] == {"enabled": True}
    contract = config["integration_summary"]["benchmark_action_heads"]
    assert contract["version"] == "benchmark_head_real_v1" and tuple(contract["heads"]) == HEADS
    leaves = {leaf["dataset_name"]: leaf for leaf in config["dataset_lps"]["datasets"]}
    for benchmark, name in SOURCES.items():
        leaf = leaves[name]
        asserts = [stage["source"] for stage in leaf["pipeline"]
                   if stage["type"] == "AssertIntegrationSource"]
        assert len(asserts) == 1, name
        source = asserts[0]
        assert route_source(source) == HEAD_ROUTES[benchmark], (name, source)
        assert leaf["prompt_contract"] == "official_task_v1", name
        assert any(stage["type"] == "NormalizeWholebodyUAS256" for stage in leaf["pipeline"]), name
    normalization_binding(checkpoint)
    return config
