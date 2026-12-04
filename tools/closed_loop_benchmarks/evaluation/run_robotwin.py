"""Use RoboTwin's expert-validated evaluation seeds with the shared HTTP policy."""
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
from evaluation.semantics import result_semantics


EPISODE_RANDOMNESS_CONTRACT = 'python_scene_and_instruction_seed_v1'


class EpisodeRandomness:
    """Bind Python RNG to the actual scene, independent of expert retries."""
    def __init__(self):
        self.scene_seed = None

    def before_setup(self, seed):
        self.scene_seed = int(seed)
        # Upstream setup seeds NumPy and Torch but leaves Python random unseeded.
        # Both expert validation and policy reset use this same actual scene seed.
        random.seed(self.scene_seed)

    def descriptions(self, generator, *args, **kwargs):
        if self.scene_seed is None:
            raise RuntimeError('RoboTwin descriptions requested before a seeded scene')
        # Reset again after setup: instruction wording must not depend on how
        # many random draws scene construction or expert validation consumed.
        random.seed(self.scene_seed)
        return generator(*args, **kwargs)


def configure_training_cameras(config):
    for key in ('head_camera_type', 'wrist_camera_type'):
        if config['camera'][key] not in ('D435', 'Large_D435'):
            raise ValueError(f'Camera {config["camera"][key]} is outside the trained D435 contract')
        config['camera'][key] = 'Large_D435'
    return config


def patch_official_main(official, episodes, artifact_directory):
    """Keep the official runner, budgets and outputs in an isolated attempt."""
    artifact_directory = Path(artifact_directory).resolve()
    tree = ast.parse(inspect.getsource(official.main))
    def assignments_to(name):
        return [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    assignments = assignments_to('test_num')
    if len(assignments) != 1:
        raise RuntimeError('Unexpected upstream evaluation entry point')
    assignments[0].value = ast.Constant(value=episodes)
    config_assignments = assignments_to('args')
    if len(config_assignments) != 1:
        raise RuntimeError('Unexpected upstream task configuration loading')
    config_assignments[0].value = ast.Call(func=ast.Name(id='_kairos_training_cameras', ctx=ast.Load()),
        args=[config_assignments[0].value], keywords=[])
    output_assignments = [node for node in assignments_to('save_dir')
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
        and node.value.func.id == 'Path']
    if len(output_assignments) != 1 or 'eval_result/' not in ast.unparse(output_assignments[0].value):
        raise RuntimeError('Unexpected upstream artifact output directory')
    output_assignments[0].value = ast.Call(func=ast.Name(id='Path', ctx=ast.Load()),
        args=[ast.Name(id='_kairos_output_directory', ctx=ast.Load())], keywords=[])
    official._kairos_training_cameras = configure_training_cameras
    official._kairos_output_directory = str(artifact_directory)
    exec(compile(ast.fix_missing_locations(tree), official.__file__, 'exec'), official.__dict__)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--episode-noise-contract', choices=['reset_per_episode_v1'], default='reset_per_episode_v1')
    parser.add_argument('--task',default='beat_block_hammer')
    parser.add_argument('--task-config',default='demo_clean')
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--horizon',type=int,choices=[64],default=64)
    parser.add_argument('--execute-steps',type=int,default=32)
    parser.add_argument('--instruction-type',choices=['seen','unseen'],default='unseen')
    parser.add_argument('--max-setup-attempts',type=int,default=100)
    parser.add_argument('--url',default='http://127.0.0.1:8008')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.episodes<1 or args.max_setup_attempts<2*args.episodes:
        parser.error('Need positive episodes and at least two setup attempts per episode')
    if not 1 <= args.execute_steps <= args.horizon:
        parser.error('Execution length must fit the trained action horizon')
    output=Path(args.output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    root=Path(os.environ['KAIROS_BENCHMARK_ENV_ROOT'])/'sources/RoboTwin'
    sys.path[:0]=[str(root),str(root/'policy'),str(root/'description/utils')]
    os.chdir(root)
    import script.eval_policy as official
    # Upstream main hard-codes 100 both for execution and its success-rate
    # denominator. Parameterize that single assignment in memory so its own
    # report stays correct, without editing the pinned upstream checkout.
    # Official D435 and Large_D435 have identical 37-degree FOV; the trained
    # shared RoboTwin data contract requires native 640x480, not 320x240.
    # Upstream videos/_result.txt otherwise go into shared sources/RoboTwin
    # with only a second-resolution timestamp and constant checkpoint label.
    # The complete output filename includes task/config/checkpoint/shard; each
    # retry also gets an atomically reserved directory, never overwriting videos.
    artifacts_root = output.parent / (output.name + '.official')
    artifacts_root.mkdir(parents=True, exist_ok=True)
    artifacts = Path(tempfile.mkdtemp(prefix='attempt-', dir=artifacts_root))
    patch_official_main(official, args.episodes, artifacts)
    from evaluation.client import PolicyClient
    health=PolicyClient(args.url).health()
    result_semantics(health)
    randomness = EpisodeRandomness()
    original_descriptions = official.generate_episode_descriptions
    def descriptions(*a, **kw):
        return randomness.descriptions(original_descriptions, *a, **kw)
    official.generate_episode_descriptions = descriptions
    original_factory=official.class_decorator
    def factory(task):
        env=original_factory(task)
        original_setup=env.setup_demo
        count=0
        def setup(*a,**kw):
            nonlocal count
            count+=1
            if count>args.max_setup_attempts:
                raise SystemExit('RoboTwin setup-attempt limit exceeded; no result reported')
            if 'seed' not in kw:
                raise RuntimeError('Official RoboTwin setup must provide the actual scene seed')
            randomness.before_setup(kw['seed'])
            try:return original_setup(*a,**kw)
            except official.UnStableError:
                raise
            except (FileNotFoundError,ImportError) as error:
                raise SystemExit(f'RoboTwin installation error: {error}') from error
            except Exception as error:
                import traceback
                traceback.print_exc()
                raise SystemExit(f'RoboTwin setup failed: {error}') from error
        env.setup_demo=setup
        return env
    official.class_decorator=factory
    original_eval=official.eval_policy
    frozen = None
    rejected = []
    episodes_by_seed = []
    if os.environ.get('KAIROS_ROBOTWIN_SEED_MANIFEST'):
        frozen = json.loads(Path(os.environ['KAIROS_ROBOTWIN_SEED_MANIFEST']).read_text())[args.task_config+'-'+args.task]
        if len(frozen) != args.episodes or frozen != sorted(set(frozen)):
            raise ValueError('Invalid frozen RoboTwin seed list')
        source = inspect.getsource(original_eval)
        loop = '    while succ_seed < test_num:\n'
        assert source.count(loop) == 1 and source.count('continue') == 3
        source = source.replace(loop, '    for now_seed in _kairos_frozen_seeds:\n')
        for reason in ('unstable_setup', 'expert_exception', 'expert_unsuccessful'):
            source = source.replace('continue', f'_kairos_rejected.append((now_seed-1, {reason!r})); _kairos_skip', 1)
        source = source.replace('_kairos_skip', 'continue')
        marker = '        TASK_ENV.test_num += 1\n'
        if source.count(marker) != 1:
            raise RuntimeError('Cannot bind RoboTwin seed to outcome')
        source = source.replace(marker, '        _kairos_episode_results.append([int(now_seed), bool(succ)])\n' + marker)
        official._kairos_episode_results = episodes_by_seed

        official._kairos_frozen_seeds = frozen
        official._kairos_rejected = rejected
        exec(compile(source, official.__file__, 'exec'), official.__dict__)
        original_eval = official.eval_policy
    def evaluate(*a,**kw):
        kw['test_num']=args.episodes
        started=time.monotonic()
        result=original_eval(*a,**kw)
        report=dict(benchmark='robotwin',task=args.task,task_config=args.task_config,
            episodes=args.episodes-len(rejected),successes=int(result[1]),last_seed=int(result[0]),
            instruction_type=args.instruction_type,seconds=time.monotonic()-started,
            checkpoint=health['checkpoint'],source=str(root),conditioning=health.get('conditioning'),
            horizon=args.horizon,execute_steps=args.execute_steps,
            camera_type='Large_D435',camera_wh=[640,480],
            protocol='official expert-validated seed selection',episode_noise_contract=args.episode_noise_contract,
            episode_randomness_contract=EPISODE_RANDOMNESS_CONTRACT,
            python_seed_rule='actual expert-validated scene seed before setup and again before description generation',
            official_artifact_directory=str(artifacts))
        if frozen is not None:
            report["frozen_scene_seeds"] = frozen
            report["rejected_scene_seeds"] = rejected
            report["evaluated_scene_seeds"] = [seed for seed in frozen if seed not in {row[0] for row in rejected}]
        if frozen is not None:
            if [seed for seed, _ in episodes_by_seed] != report['evaluated_scene_seeds'] or sum(ok for _, ok in episodes_by_seed) != report['successes']:
                raise RuntimeError('RoboTwin per-seed outcomes disagree with simulator totals')
            report['episode_results_by_seed'] = episodes_by_seed
        report.update(result_semantics(health))
        with output.open('x') as file:file.write(json.dumps(report)+'\n')
        print(json.dumps(report),flush=True)
        return result
    official.eval_policy=evaluate
    official.main(dict(task_name=args.task,task_config=args.task_config,
        ckpt_setting='kairos_http',policy_name='evaluation.robotwin_policy',
        instruction_type=args.instruction_type,seed=args.seed,url=args.url,
        horizon=args.horizon,execute_steps=args.execute_steps,episode_noise_contract=args.episode_noise_contract))


if __name__=='__main__':
    main()
