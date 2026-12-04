"""Run one bounded RoboTwin batch against an exact frozen scene-seed slice."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

from generalist.robotwin_tail_chunks import (
    CHUNK_PROTOCOL,
    SEED_CONTRACT,
    canonical_sha256,
    load_seed_manifest,
)
from evaluation.semantics import result_semantics


def _configure_training_cameras(config):
    for key in ("head_camera_type", "wrist_camera_type"):
        if config["camera"][key] not in ("D435", "Large_D435"):
            raise ValueError(f"Camera {config['camera'][key]} is outside the trained D435 contract")
        config["camera"][key] = "Large_D435"
    return config


def _patch_official_main(official, episodes: int, artifact_directory: Path) -> None:
    tree = ast.parse(inspect.getsource(official.main))

    def assignments(name):
        return [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
        ]

    test_num = assignments("test_num")
    if len(test_num) != 1:
        raise RuntimeError("Unexpected upstream RoboTwin main(): test_num assignment")
    test_num[0].value = ast.Constant(value=episodes)

    configs = assignments("args")
    if len(configs) != 1:
        raise RuntimeError("Unexpected upstream RoboTwin main(): config assignment")
    configs[0].value = ast.Call(
        func=ast.Name(id="_kairos_training_cameras", ctx=ast.Load()),
        args=[configs[0].value],
        keywords=[],
    )

    saves = [
        node for node in assignments("save_dir")
        if isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "Path"
    ]
    if len(saves) != 1 or "eval_result/" not in ast.unparse(saves[0].value):
        raise RuntimeError("Unexpected upstream RoboTwin main(): result directory")
    saves[0].value = ast.Call(
        func=ast.Name(id="Path", ctx=ast.Load()),
        args=[ast.Name(id="_kairos_output_directory", ctx=ast.Load())],
        keywords=[],
    )
    official._kairos_training_cameras = _configure_training_cameras
    official._kairos_output_directory = str(artifact_directory)
    exec(compile(ast.fix_missing_locations(tree), official.__file__, "exec"), official.__dict__)


def _patch_fixed_seed_loop(
    official, seeds: list[int], episode_index_offset: int, full_count: int
) -> None:
    _patch_fixed_seed_source(
        official,
        inspect.getsource(official.eval_policy),
        seeds,
        episode_index_offset,
        full_count,
    )


def _patch_fixed_seed_source(
    official, source: str, seeds: list[int], episode_index_offset: int, full_count: int
) -> None:
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != "eval_policy":
        raise RuntimeError("Unexpected upstream RoboTwin eval_policy() source")
    loops = [
        node for node in ast.walk(functions[0])
        if isinstance(node, ast.While) and "succ_seed" in ast.unparse(node.test)
    ]
    if len(loops) != 1:
        raise RuntimeError("Unexpected upstream RoboTwin seed-selection loop")

    setter = ast.Expr(ast.Call(
        func=ast.Name(id="_kairos_set_episode", ctx=ast.Load()),
        args=[ast.Name(id="succ_seed", ctx=ast.Load())],
        keywords=[],
    ))
    selected_seed = ast.Assign(
        targets=[ast.Name(id="now_seed", ctx=ast.Store())],
        value=ast.Subscript(
            value=ast.Name(id="_kairos_scene_seeds", ctx=ast.Load()),
            slice=ast.Name(id="succ_seed", ctx=ast.Load()),
            ctx=ast.Load(),
        ),
    )
    episode_id = ast.Assign(
        targets=[ast.Name(id="now_id", ctx=ast.Store())],
        value=ast.BinOp(
            left=ast.Name(id="_kairos_episode_index_offset", ctx=ast.Load()),
            op=ast.Add(),
            right=ast.Name(id="succ_seed", ctx=ast.Load()),
        ),
    )
    test_index = ast.Assign(
        targets=[ast.Attribute(
            value=ast.Name(id="TASK_ENV", ctx=ast.Load()),
            attr="test_num",
            ctx=ast.Store(),
        )],
        value=ast.BinOp(
            left=ast.Name(id="_kairos_episode_index_offset", ctx=ast.Load()),
            op=ast.Add(),
            right=ast.Name(id="succ_seed", ctx=ast.Load()),
        ),
    )
    unstable_handlers = [
        node for node in ast.walk(functions[0])
        if isinstance(node, ast.ExceptHandler)
        and isinstance(node.type, ast.Name)
        and node.type.id == "UnStableError"
    ]
    if len(unstable_handlers) != 1:
        raise RuntimeError("Unexpected upstream UnStableError handler")
    unstable_handler = unstable_handlers[0]
    # Upstream increments now_seed after each unstable initialization. Keep
    # retries on the selected manifest seed; only advance after the bounded
    # retry helper marks this episode as an evaluation failure.
    seed_increments = [
        i for i, node in enumerate(unstable_handler.body)
        if isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "now_seed"
    ]
    if len(seed_increments) != 1:
        raise RuntimeError("Unexpected upstream UnStableError seed increment")
    unstable_handler.body.insert(seed_increments[0] + 1, ast.Assign(
        targets=[ast.Name(id="now_seed", ctx=ast.Store())],
        value=ast.Subscript(
            value=ast.Name(id="_kairos_scene_seeds", ctx=ast.Load()),
            slice=ast.Name(id="succ_seed", ctx=ast.Load()),
            ctx=ast.Load(),
        ),
    ))
    skip_call = ast.Call(
        func=ast.Name(id="_kairos_skip_episode", ctx=ast.Load()),
        args=[ast.Name(id="succ_seed", ctx=ast.Load())],
        keywords=[],
    )
    count_failed_episode = ast.AugAssign(
        target=ast.Name(id="succ_seed", ctx=ast.Store()),
        op=ast.Add(),
        value=ast.Constant(value=1),
    )
    unstable_handler.body.insert(0, ast.If(
        test=skip_call, body=[count_failed_episode], orelse=[]
    ))

    # The upstream runner initializes each accepted scene twice: once for its
    # expert-validity check (inside the handler above), then again for policy
    # execution (outside that handler). A scene can be stable on the first
    # initialization and raise UnStableError on the second. Keep retrying the
    # same frozen seed; after the bounded budget, count that exact episode as
    # a failure and move to the next frozen seed.
    setup_calls = [
        node for node in ast.walk(functions[0])
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "setup_demo"
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "TASK_ENV"
    ]
    setup_calls.sort(key=lambda node: node.lineno)
    if len(setup_calls) not in (0, 2):
        raise RuntimeError("Unexpected upstream policy setup_demo call count")
    if len(setup_calls) == 2:
        policy_failure = ast.parse(
            """
try:
    pass
except UnStableError:
    TASK_ENV.close_env()
    args["render_freq"] = render_freq
    current_episode = succ_seed - 1
    if _kairos_skip_episode(current_episode):
        TASK_ENV.test_num += 1
    else:
        succ_seed -= 1
    if succ_seed < len(_kairos_scene_seeds):
        now_seed = _kairos_scene_seeds[succ_seed]
    continue
"""
        ).body[0].handlers[0]
        policy_setup_guard = ast.Try(
            body=[setup_calls[1]],
            handlers=[policy_failure],
            orelse=[],
            finalbody=[],
        )
        replaced = False
        for node in ast.walk(functions[0]):
            for _, value in ast.iter_fields(node):
                if not isinstance(value, list):
                    continue
                for index, child in enumerate(value):
                    if child is setup_calls[1]:
                        value[index] = policy_setup_guard
                        replaced = True
        if not replaced:
            raise RuntimeError("Could not wrap upstream policy setup_demo call")

    loops[0].body[:0] = [setter, selected_seed, episode_id, test_index]

    official._kairos_scene_seeds = list(seeds)
    official._kairos_episode_index_offset = int(episode_index_offset)
    state = {"episode_index": 0, "setup_attempts": 0}

    def set_episode(index):
        if index < 0 or index >= len(seeds):
            raise RuntimeError(f"Invalid frozen RoboTwin episode index: {index}")
        if index != state["episode_index"]:
            raise RuntimeError(
                f"RoboTwin seed cursor mismatch: expected index {state['episode_index']}, got {index}"
            )
        state["phase"] = 0
        state["expected_seed"] = int(seeds[index])

    official._kairos_set_episode = set_episode

    def skip_episode(index):
        if index != state["episode_index"]:
            raise RuntimeError(
                f"Cannot skip unexpected frozen episode index {index}"
            )
        if state["setup_attempts"] < state["max_setup_attempts"]:
            return False
        state["phase"] = 0
        state["episode_index"] += 1
        state["setup_attempts"] = 0
        state["unstable_episode_count"] = (
            state.get("unstable_episode_count", 0) + 1
        )
        return True

    official._kairos_skip_episode = skip_episode

    def namespace_seed_check(seed):
        if int(seed) != state.get("expected_seed"):
            # SystemExit is deliberate: upstream catches Exception around
            # setup_demo and otherwise silently advances to a different seed.
            raise SystemExit(
                f"Frozen RoboTwin seed mismatch: expected {state.get('expected_seed')}, got {seed}"
            )

    official._kairos_namespace_seed_check = namespace_seed_check
    exec(compile(ast.fix_missing_locations(tree), official.eval_policy.__code__.co_filename, "exec"),
         official.__dict__)
    # Keep a callable hook to prove that the patched function consumed every
    # requested scene seed exactly once.
    official._kairos_seed_state = state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-noise-contract", choices=["reset_per_episode_v1"], default="reset_per_episode_v1")
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--scene-seeds", required=True, help="Comma-separated frozen expert-valid seeds")
    parser.add_argument("--episode-index-offset", type=int, required=True)
    parser.add_argument("--seed-sequence-sha256", required=True)
    parser.add_argument("--seed-manifest-sha256", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, choices=[64], default=64)
    parser.add_argument("--execute-steps", type=int, default=32)
    parser.add_argument("--instruction-type", choices=["seen", "unseen"], default="unseen")
    parser.add_argument("--max-setup-attempts", type=int, default=100)
    parser.add_argument("--url", default="http://127.0.0.1:8008")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    seeds = [int(value) for value in args.scene_seeds.split(",") if value]
    if len(seeds) != args.episodes or len(set(seeds)) != len(seeds):
        parser.error("scene-seeds must contain exactly one unique seed per episode")
    manifest = load_seed_manifest()
    if manifest["sha256"] != args.seed_manifest_sha256:
        parser.error("seed-manifest-sha256 does not match the bundled manifest")
    parent_key = f"{args.task_config}-{args.task}"
    full_seeds = manifest["seeds"].get(parent_key)
    if full_seeds is None or canonical_sha256(full_seeds) != args.seed_sequence_sha256:
        parser.error("seed-sequence-sha256 does not match the bundled task/config sequence")
    if args.episode_index_offset < 0 or args.episode_index_offset + args.episodes > 100:
        parser.error("episode index slice must fit the frozen 100-episode evaluation")
    expected_seeds = full_seeds[
        args.episode_index_offset:args.episode_index_offset + args.episodes
    ]
    if seeds != expected_seeds:
        parser.error("scene-seeds are not the requested slice of the frozen sequence")
    if args.max_setup_attempts < 2 * args.episodes:
        parser.error("max-setup-attempts must allow expert validation and policy setup")
    if not 1 <= args.execute_steps <= args.horizon:
        parser.error("execute-steps must fit the trained action horizon")

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    root = Path(os.environ["KAIROS_BENCHMARK_ENV_ROOT"]) / "sources/RoboTwin"
    sys.path[:0] = [str(root), str(root / "policy"), str(root / "description/utils")]
    os.chdir(root)
    import script.eval_policy as official

    artifacts_root = output.parent / (output.name + ".official")
    artifacts_root.mkdir(parents=True, exist_ok=True)
    artifacts = Path(tempfile.mkdtemp(prefix="attempt-", dir=artifacts_root))
    _patch_official_main(official, args.episodes, artifacts)
    _patch_fixed_seed_loop(
        official, seeds, args.episode_index_offset, full_count=100
    )
    official._kairos_seed_state["max_setup_attempts"] = args.max_setup_attempts

    from evaluation.client import PolicyClient
    health = PolicyClient(args.url).health()
    result_semantics(health)
    from evaluation.run_robotwin import EpisodeRandomness
    randomness = EpisodeRandomness()
    original_descriptions = official.generate_episode_descriptions

    def descriptions(*positional, **kwargs):
        # Preserve the 100-episode language candidate pool from the original
        # full job while running only this chunk.
        if len(positional) >= 3:
            positional = (*positional[:2], 100, *positional[3:])
        elif "test_num" in kwargs:
            kwargs["test_num"] = 100
        else:
            raise RuntimeError("Unexpected generate_episode_descriptions call")
        return randomness.descriptions(original_descriptions, *positional, **kwargs)

    official.generate_episode_descriptions = descriptions
    original_factory = official.class_decorator

    def factory(task):
        env = original_factory(task)
        original_setup = env.setup_demo
        attempts = 0

        def setup(*positional, **kwargs):
            nonlocal attempts
            attempts += 1
            official._kairos_seed_state["setup_attempts"] += 1
            if attempts > args.max_setup_attempts * (args.episodes + 1):
                raise SystemExit("Frozen RoboTwin seed could not be replayed within setup-attempt limit")
            if "seed" not in kwargs:
                raise SystemExit("Official RoboTwin setup did not provide its actual scene seed")
            official._kairos_namespace_seed_check(kwargs["seed"])
            randomness.before_setup(kwargs["seed"])
            try:
                result = original_setup(*positional, **kwargs)
            except official.UnStableError:
                # Retry only the same frozen seed; never select a replacement.
                official._kairos_seed_state["phase"] = 0
                raise
            except (FileNotFoundError, ImportError) as error:
                raise SystemExit(f"RoboTwin installation error: {error}") from error
            except Exception as error:
                import traceback
                traceback.print_exc()
                raise SystemExit(f"RoboTwin setup failed: {error}") from error
            official._kairos_seed_state["phase"] += 1
            if official._kairos_seed_state["phase"] == 2:
                official._kairos_seed_state["episode_index"] += 1
                official._kairos_seed_state["phase"] = 0
                official._kairos_seed_state["setup_attempts"] = 0
            return result

        env.setup_demo = setup
        return env

    official.class_decorator = factory
    captured = {}
    patched_eval = official.eval_policy

    def record_result(*positional, **kwargs):
        result = patched_eval(*positional, **kwargs)
        captured["successes"] = int(result[1])
        captured["next_seed"] = int(result[0])
        return result

    official.eval_policy = record_result
    started = time.monotonic()
    # Wrapper timestamp includes activation, interpreter startup and imports.
    wrapper_start = os.environ.get("KAIROS_CHUNK_WRAPPER_START_S")
    setup_seconds = max(0.0, time.time() - int(wrapper_start)) if wrapper_start else None
    official.main(dict(
        task_name=args.task,
        task_config=args.task_config,
        ckpt_setting="kairos_http",
        policy_name="evaluation.robotwin_policy",
        instruction_type=args.instruction_type,
        seed=args.seed,
        url=args.url,
        horizon=args.horizon,
        execute_steps=args.execute_steps,
        episode_noise_contract=args.episode_noise_contract,
    ))
    state = official._kairos_seed_state
    if state["episode_index"] != len(seeds):
        raise RuntimeError(
            f"RoboTwin runner consumed {state['episode_index']} / {len(seeds)} frozen seeds"
        )
    if "successes" not in captured:
        raise RuntimeError("Official RoboTwin runner did not produce an evaluation result")
    receipt = dict(
        benchmark="robotwin",
        task=args.task,
        task_config=args.task_config,
        episodes=args.episodes,
        episode_seeds=seeds,
        episode_index_start=args.episode_index_offset,
        episode_seed_sequence_sha256=args.seed_sequence_sha256,
        seed_manifest_sha256=args.seed_manifest_sha256,
        chunk_protocol=CHUNK_PROTOCOL,
        seed_contract=SEED_CONTRACT,
        episode_noise_contract=args.episode_noise_contract,
        episode_randomness_contract="python_scene_and_instruction_seed_v1",
        unstable_setup_episodes=official._kairos_seed_state.get(
            "unstable_episode_count", 0
        ),
        checkpoint=health["checkpoint"],
        horizon=args.horizon,
        execute_steps=args.execute_steps,
        successes=captured["successes"],
        last_seed=captured["next_seed"],
        seconds=time.monotonic() - started,
    )
    if setup_seconds is not None:
        receipt["wrapper_to_official_main_seconds"] = round(setup_seconds, 2)
    receipt.update(result_semantics(health))
    for field in (
        "normalization_identity",
        "numerical_execution",
        "model_snapshot_sha256",
        "model_contract",
        "prompt_contract",
        "evaluation_protocol",
        "denoising_steps",
        "latent_action_codenoise",
        "inactive_slot_mode",
        "conditioning",
    ):
        if field in health:
            receipt[field] = health[field]
    with output.open("x") as handle:
        handle.write(json.dumps(receipt) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
