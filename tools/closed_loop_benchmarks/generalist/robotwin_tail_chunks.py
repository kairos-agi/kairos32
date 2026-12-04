"""Small, deterministic RoboTwin jobs for higher utilization near suite tails.

The base evaluator schedules one indivisible 100-episode RoboTwin task/config
job. This module expands those jobs into frozen-seed chunks and cost balances
the resulting work across independent node shards.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from pathlib import Path
from typing import Iterable


SEED_MANIFEST = Path(__file__).with_name("robotwin_episode_seeds.json")
COST_MANIFEST = Path(__file__).with_name("robotwin_tail_costs.json")
COST_PROVENANCE = Path(__file__).with_name("robotwin_tail_costs_provenance.json")
CHUNK_PROTOCOL = "robotwin-tail-chunks-v3"
SEED_CONTRACT = "robotwin_expert_validated_seed_slice_v1"
DEFAULT_CHUNK_SIZE = 5
DEFAULT_CHUNK_POLICY = "adaptive-tail"
EPISODES_PER_JOB = 100
CHUNK_STARTUP_COST_SECONDS = 60.0
DEFAULT_PARENT_SETUP_ATTEMPTS = 10_000


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def configured_cost_paths() -> tuple[Path, Path]:
    online_cost = COST_MANIFEST.with_name("robotwin_tail_costs_online.json")
    online_provenance = COST_PROVENANCE.with_name(
        "robotwin_tail_costs_online_provenance.json"
    )
    cost_path = Path(os.environ.get(
        "KAIROS_ROBOTWIN_COST_PROFILE",
        str(online_cost if online_cost.exists() else COST_MANIFEST),
    ))
    provenance_path = Path(os.environ.get(
        "KAIROS_ROBOTWIN_COST_PROVENANCE",
        str(online_provenance if cost_path.name == online_cost.name else COST_PROVENANCE),
    ))
    return cost_path, provenance_path


def evaluate_with_pool_fallback(evaluate, *args, **kwargs):
    """Use shared work stealing when the distributed lock barrier is visible.

    The barrier is a rendezvous over the same vePFS flock primitive used to
    claim jobs. If the nodes cannot observe that barrier within its bounded
    timeout, retry with the evaluator's deterministic per-node LPT shards.
    No worker starts before the barrier returns, so the fallback cannot mix
    shared-queue and static-shard execution.
    """
    try:
        return evaluate(*args, **kwargs)
    except TimeoutError as error:
        message = str(error)
        if not (
            "Throughput startup requires ALL" in message
            or "Not all throughput owners acknowledged startup" in message
        ):
            raise
        os.environ["KAIROS_EVAL_DISABLE_POOL_BARRIER"] = "1"
        print(
            json.dumps({
                "scheduler": "static_lpt_fallback",
                "reason": message,
                "retry": "same checkpoint and frozen seed chunks",
            }),
            flush=True,
        )
        return evaluate(*args, **kwargs)


def load_seed_manifest(path: Path = SEED_MANIFEST) -> dict:
    manifest = json.loads(path.read_text())
    if manifest.get("manifest_version") != "robotwin_expert_validated_seed_sequences_v1":
        raise ValueError("Unsupported RoboTwin seed manifest version")
    stated = manifest.get("sha256")
    unsigned = {key: value for key, value in manifest.items() if key != "sha256"}
    if stated != canonical_sha256(unsigned):
        raise ValueError("RoboTwin seed manifest checksum mismatch")
    seeds = manifest.get("seeds")
    if not isinstance(seeds, dict) or len(seeds) != 100:
        raise ValueError("Expected one frozen 100-seed list for each task/config")
    for key, values in seeds.items():
        if (not isinstance(values, list) or len(values) != EPISODES_PER_JOB
                or any(not isinstance(seed, int) or seed < 0 for seed in values)
                or len(set(values)) != EPISODES_PER_JOB):
            raise ValueError(f"Invalid expert-validated seed sequence: {key}")
    return manifest


def load_cost_profile(
    cost_path: Path | None = None,
    provenance_path: Path | None = None,
    seed_manifest: dict | None = None,
) -> dict:
    """Load only a checksum-bound measured profile for this seed inventory."""
    if cost_path is None or provenance_path is None:
        configured_cost, configured_provenance = configured_cost_paths()
        cost_path = cost_path or configured_cost
        provenance_path = provenance_path or configured_provenance
    costs = json.loads(cost_path.read_text())
    provenance = json.loads(provenance_path.read_text())
    if provenance.get("schema_version") != "robotwin_task_cost_profile_v2":
        raise ValueError("Unsupported RoboTwin measured-cost profile")
    if provenance.get("cost_file_sha256") != hashlib.sha256(cost_path.read_bytes()).hexdigest():
        raise ValueError("RoboTwin measured-cost checksum mismatch")
    seed_manifest = seed_manifest or load_seed_manifest()
    if provenance.get("manifest_sha256") != seed_manifest["sha256"]:
        raise ValueError("RoboTwin costs were measured against a different task manifest")
    task_costs = {
        key.removeprefix("robotwin/"): value
        for key, value in costs.items()
        if key.startswith("robotwin/")
    }
    task_keys = set(seed_manifest["seeds"])
    if set(task_costs) != task_keys or set(provenance.get("per_task", {})) != task_keys:
        raise ValueError("RoboTwin measured costs do not exactly cover the seed inventory")
    if provenance.get("task_config_count") != len(task_keys):
        raise ValueError("RoboTwin measured-cost task count mismatch")
    if provenance.get("measurement_count") != sum(
        int(entry["observations"]) for entry in provenance["per_task"].values()
    ):
        raise ValueError("RoboTwin measured-cost observation count mismatch")
    for key in task_keys:
        entry = provenance["per_task"][key]
        value = float(task_costs[key])
        if value <= 0 or not math.isclose(
            value, float(entry["median_seconds"]), abs_tol=0.0005
        ):
            raise ValueError(f"Invalid measured runtime for RoboTwin task/config {key}")
    return costs


def _option(args: list[str], name: str) -> str:
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Missing option {name}") from exc


def _set_option(args: list[str], name: str, value: str) -> list[str]:
    result = list(args)
    try:
        index = result.index(name)
    except ValueError:
        result.extend([name, value])
    else:
        if index + 1 >= len(result):
            raise ValueError(f"Option has no value: {name}")
        result[index + 1] = value
    return result


def _chunk_setup_attempt_budget(args: list[str], episodes: int) -> int:
    """Keep the parent task's per-episode retry allowance after chunking."""
    try:
        parent_budget = int(_option(args, "--max-setup-attempts"))
    except ValueError:
        parent_budget = DEFAULT_PARENT_SETUP_ATTEMPTS
    if parent_budget <= 0:
        raise ValueError("max-setup-attempts must be positive")
    return max(
        2 * episodes,
        math.ceil(parent_budget * episodes / EPISODES_PER_JOB),
    )


def adaptive_chunk_size(parent_seconds: float, shard_count: int) -> int:
    """Use finer chunks only for historically long tasks to reduce the tail.

    The 4-hour threshold isolates the worst long-tail jobs while keeping
    chunk-start overhead bounded. Four/six-node runs otherwise use 5-episode
    chunks; eight-node runs otherwise use 4-episode chunks.
    """
    if shard_count == 4:
        if parent_seconds > 5 * 3600:
            return 2
        return 5
    if shard_count == 6:
        if parent_seconds > 4 * 3600:
            return 2
        return 5
    if shard_count == 8:
        if parent_seconds > 6 * 3600:
            return 2
        return 4
    raise ValueError("Adaptive RoboTwin chunks require 4, 6, or 8 nodes")


def expand_robotwin_jobs(
    queue: Iterable[dict],
    *,
    chunk_size: int | str = DEFAULT_CHUNK_SIZE,
    shard_count: int | None = None,
    costs: dict | None = None,
    seed_manifest: dict | None = None,
) -> list[dict]:
    """Split each 100-episode RoboTwin job while preserving its exact seeds."""
    adaptive = chunk_size == DEFAULT_CHUNK_POLICY
    if not adaptive and (
        not isinstance(chunk_size, int)
        or chunk_size < 1
        or EPISODES_PER_JOB % chunk_size
    ):
        raise ValueError("Chunk size must divide the 100-episode task exactly")
    if adaptive and (shard_count not in (4, 6, 8) or costs is None):
        raise ValueError("Adaptive chunks require a measured cost profile and 4/6/8 nodes")
    seed_manifest = seed_manifest or load_seed_manifest()
    seed_lists = seed_manifest["seeds"]
    queue = list(queue)
    expanded: list[dict] = []
    seen: set[str] = set()
    parent_keys: set[str] = set()
    boundaries: dict[str, list[tuple[int, int]]] = {}
    for job in queue:
        if job.get("benchmark") != "robotwin":
            expanded.append(dict(job))
            continue
        args = list(job.get("args", ()))
        if int(job.get("episodes", 0)) != EPISODES_PER_JOB:
            raise ValueError(f"Unexpected RoboTwin episode count in {job.get('key')}")
        task = _option(args, "--task")
        task_config = _option(args, "--task-config")
        parent_key = f"{task_config}-{task}"
        if job.get("key") != parent_key:
            raise ValueError(f"Unexpected parent key: {job.get('key')} != {parent_key}")
        if parent_key not in seed_lists:
            raise ValueError(f"No frozen expert-valid seed sequence for {parent_key}")
        parent_keys.add(parent_key)
        parent_cost_key = f"robotwin/{parent_key}"
        if adaptive:
            if parent_cost_key not in costs:
                raise ValueError(f"No measured runtime for adaptive chunking: {parent_key}")
            parent_chunk_size = adaptive_chunk_size(
                float(costs[parent_cost_key]), int(shard_count)
            )
        else:
            parent_chunk_size = int(chunk_size)
        if EPISODES_PER_JOB % parent_chunk_size:
            raise ValueError(
                f"Adaptive chunk size {parent_chunk_size} does not divide 100 episodes"
            )
        boundaries[parent_key] = []
        seeds = seed_lists[parent_key]
        seed_sequence_sha = canonical_sha256(seeds)
        for start in range(0, EPISODES_PER_JOB, parent_chunk_size):
            chunk_seeds = seeds[start:start + parent_chunk_size]
            stop = start + len(chunk_seeds)
            boundaries[parent_key].append((start, stop))
            chunk_key = f"{parent_key}-ep{start:03d}-{stop - 1:03d}"
            if chunk_key in seen:
                raise ValueError(f"Duplicate chunk job: {chunk_key}")
            seen.add(chunk_key)
            chunk_args = _set_option(args, "--episodes", str(len(chunk_seeds)))
            chunk_args = _set_option(
                chunk_args,
                "--max-setup-attempts",
                str(_chunk_setup_attempt_budget(args, len(chunk_seeds))),
            )
            chunk_args.extend([
                "--scene-seeds", ",".join(map(str, chunk_seeds)),
                "--episode-index-offset", str(start),
                "--seed-sequence-sha256", seed_sequence_sha,
                "--seed-manifest-sha256", seed_manifest["sha256"],
            ])
            expanded.append({
                **job,
                "key": chunk_key,
                "parent_key": parent_key,
                "episode_index_start": start,
                "episode_index_stop": stop,
                "episode_seeds": chunk_seeds,
                "chunk_size": parent_chunk_size,
                "chunk_policy": (
                    f"{DEFAULT_CHUNK_POLICY}-{shard_count}n" if adaptive
                    else f"fixed-{parent_chunk_size}"
                ),
                "episode_seed_sequence_sha256": seed_sequence_sha,
                "seed_manifest_sha256": seed_manifest["sha256"],
                "chunk_protocol": CHUNK_PROTOCOL,
                "episodes": len(chunk_seeds),
                "runner": "robotwin_chunk",
                "args": chunk_args,
            })
    if any(j.get("benchmark") == "robotwin" for j in queue):
        expected = {
            f"{task}-ep{start:03d}-{stop - 1:03d}"
            for task, task_boundaries in boundaries.items()
            for start, stop in task_boundaries
        }
        if seen != expected:
            raise ValueError(
                f"Expanded RoboTwin queue does not cover the manifest: "
                f"missing={len(expected - seen)} extra={len(seen - expected)}"
            )
    return expanded


def estimated_job_cost(job: dict, costs: dict) -> float:
    """Use the measured parent duration, prorated by chunk episode count."""
    if job.get("benchmark") == "robotwin" and job.get("parent_key"):
        parent = f"robotwin/{job['parent_key']}"
        if parent not in costs:
            raise ValueError(f"No measured RoboTwin runtime for {job['parent_key']}")
        return (
            float(costs[parent]) * int(job["episodes"]) / EPISODES_PER_JOB
            + CHUNK_STARTUP_COST_SECONDS
        )
    return _legacy_cost(job, costs)


def prioritized_candidate_jobs(peers: list[Path], index: int, costs: dict):
    """Globally order all shared pending work by the measured chunk cost."""
    own_manifest = json.loads((peers[index] / "manifest.json").read_text())
    immutable = (
        "checkpoint", "checkpoint_receipt", "normalization_identity",
        "evaluation_code_sha256", "inactive_slot_mode",
        "evaluation_protocol", "semantic_contract_sha256",
        "prompt_contract", "shard_count",
    )
    ranked = []
    for offset in range(len(peers)):
        peer_index = (index + offset) % len(peers)
        peer = peers[peer_index]
        peer_manifest = json.loads((peer / "manifest.json").read_text())
        if any(
            peer_manifest.get(field) != own_manifest.get(field)
            for field in immutable
        ):
            raise ValueError(f"Incompatible shard manifest: {peer}")
        pending = set(
            json.loads((peer / "throughput-pending.json").read_text())
        )
        for job in peer_manifest["jobs"]:
            if f"{job['benchmark']}/{job['key']}" not in pending:
                continue
            ranked.append((
                -estimated_job_cost(job, costs),
                offset,
                job["key"],
                peer,
                job,
            ))
    ranked.sort(key=lambda item: item[:3])
    return [(peer, job) for _, _, _, peer, job in ranked]


def _legacy_cost(job: dict, costs: dict) -> float:
    key = f"{job['benchmark']}/{job['key']}"
    if key in costs:
        return float(costs[key])
    task = job["key"].split("-", 1)[-1]
    peers = [
        value for peer_key, value in costs.items()
        if peer_key.startswith(job["benchmark"] + "/")
        and peer_key.split("/", 1)[1].split("-", 1)[-1] == task
    ]
    if peers:
        return float(statistics.median(peers))
    fallback = [
        value / (100 if peer_key.startswith("robotwin/") else 1)
        for peer_key, value in costs.items()
        if peer_key.startswith(job["benchmark"] + "/")
    ]
    if not fallback:
        return 60.0 * int(job.get("episodes", 1))
    median = statistics.median(fallback)
    return median * int(job.get("episodes", 1))


def partition_jobs(
    queue: list[dict],
    shard_count: int,
    costs: dict,
    workers_per_shard: int = 32,
) -> list[list[dict]]:
    """LPT-balance estimated completion time over every node-local worker.

    The evaluator dispatches through ``gpus * workers_per_gpu`` local workers
    on each node. Balancing only the sum of estimated seconds per node can put
    several long chunks behind the same node's worker pool. Assigning directly
    to virtual worker slots models the actual executor and reduces that risk.
    Each node then receives longest-first work, matching its runtime queue.
    """
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    if workers_per_shard < 1:
        raise ValueError("workers_per_shard must be positive")
    bins: list[list[tuple[int, dict, float]]] = [[] for _ in range(shard_count)]
    loads = [[0.0] * workers_per_shard for _ in range(shard_count)]
    weighted = [
        (index, job, estimated_job_cost(job, costs))
        for index, job in enumerate(queue)
    ]
    for index, job, duration in sorted(weighted, key=lambda item: (-item[2], item[0])):
        shard, worker = min(
            (
                (shard, worker)
                for shard in range(shard_count)
                for worker in range(workers_per_shard)
            ),
            key=lambda slot: (loads[slot[0]][slot[1]], slot[0], slot[1]),
        )
        bins[shard].append((index, job, duration))
        loads[shard][worker] += duration
    return [
        [
            job for _, job, _ in sorted(
                bucket,
                key=lambda item: (-item[2], item[0]),
            )
        ]
        for bucket in bins
    ]


def chunk_valid(row: dict, job: dict) -> bool:
    """Validate that a result is exactly this chunk's frozen episode slice."""
    if job.get("chunk_protocol") != CHUNK_PROTOCOL:
        raise ValueError("Missing chunk protocol marker")
    expected = job["episode_seeds"]
    if row.get("episodes") != len(expected):
        raise ValueError("RoboTwin chunk result has the wrong episode count")
    if row.get("episode_seeds") != expected:
        raise ValueError("RoboTwin chunk result used a different scene-seed sequence")
    if row.get("episode_index_start") != job["episode_index_start"]:
        raise ValueError("RoboTwin chunk result has the wrong starting episode index")
    if row.get("episode_seed_sequence_sha256") != job["episode_seed_sequence_sha256"]:
        raise ValueError("RoboTwin chunk result seed-sequence hash mismatch")
    if row.get("seed_manifest_sha256") != job["seed_manifest_sha256"]:
        raise ValueError("RoboTwin chunk result manifest hash mismatch")
    if row.get("chunk_protocol") != CHUNK_PROTOCOL:
        raise ValueError("RoboTwin chunk result protocol mismatch")
    if row.get("seed_contract") != SEED_CONTRACT:
        raise ValueError("RoboTwin chunk result seed contract mismatch")
    if row.get("task_config") != _option(job["args"], "--task-config"):
        raise ValueError("RoboTwin chunk result config mismatch")
    if row.get("task") != _option(job["args"], "--task"):
        raise ValueError("RoboTwin chunk result task mismatch")
    return True


def install(base_module, chunk_size: int | str = DEFAULT_CHUNK_SIZE) -> None:
    """Opt into chunking without changing the evaluator's default behavior."""
    original_inventory = base_module.inventory
    manifest = load_seed_manifest()
    cost_path, provenance_path = configured_cost_paths()
    costs = load_cost_profile(
        cost_path=cost_path,
        provenance_path=provenance_path,
        seed_manifest=manifest,
    )
    shard_count = int(os.environ.get("KAIROS_EVAL_SHARD_COUNT", "1"))

    def inventory():
        queue = original_inventory()
        if getattr(base_module, "_robotwin_tail_debug", False):
            return queue
        return expand_robotwin_jobs(
            queue,
            chunk_size=chunk_size,
            shard_count=shard_count,
            costs=costs,
            seed_manifest=manifest,
        )

    base_module.inventory = inventory
    original_gripper_protocol_job = base_module.gripper_protocol_job

    def gripper_protocol_job(job, checkpoint=None, *, semantic_sha=None):
        updated = original_gripper_protocol_job(
            job, checkpoint, semantic_sha=semantic_sha
        )
        if job.get("chunk_protocol") == CHUNK_PROTOCOL:
            updated["runner"] = "robotwin_chunk"
        return updated

    base_module.gripper_protocol_job = gripper_protocol_job
    original_valid = base_module.valid

    def valid(path, job, checkpoint):
        if original_valid(path, job, checkpoint):
            if job.get("chunk_protocol") == CHUNK_PROTOCOL:
                row = json.loads(path.read_text().splitlines()[-1])
                chunk_valid(row, job)
            return True
        return False

    base_module.valid = valid
    workers_per_shard = int(os.environ.get("KAIROS_EVAL_WORKERS_PER_NODE", "32"))
    base_module.shard_jobs = lambda queue, count, index: partition_jobs(
        queue, count, costs, workers_per_shard
    )[index]

    # The standard shared queue re-sorts every owner's pending jobs using the
    # legacy per-task key matcher. Chunk keys contain episode ranges, so that
    # matcher loses their parent task duration and collapses long/short chunks
    # to the same fallback cost. Restore global measured-cost ordering here.
    from evaluation import shared_queue

    def prioritized_candidates(peers, index, checkpoint, validate):
        return prioritized_candidate_jobs(peers, index, costs)

    shared_queue.candidates = prioritized_candidates

    original_result_tag = base_module.result_tag_for_checkpoint
    cost_profile_sha = hashlib.sha256(cost_path.read_bytes()).hexdigest()[:12]

    def result_tag(result_tag, checkpoint):
        tag = original_result_tag(result_tag, checkpoint)
        policy = (
            f"{DEFAULT_CHUNK_POLICY}-{shard_count}n"
            if chunk_size == DEFAULT_CHUNK_POLICY
            else f"fixed-s{chunk_size}"
        )
        return (
            f"{tag}-{CHUNK_PROTOCOL}-{policy}-seed435k-static-lpt-v1-"
            f"cost{cost_profile_sha}"
        )

    base_module.result_tag_for_checkpoint = result_tag
    original_evaluate = base_module.evaluate

    def evaluate(checkpoint, args):
        base_module._robotwin_tail_debug = bool(args.debug_jobs_per_benchmark)
        try:
            return original_evaluate(checkpoint, args)
        finally:
            base_module._robotwin_tail_debug = False

    base_module.evaluate = evaluate
