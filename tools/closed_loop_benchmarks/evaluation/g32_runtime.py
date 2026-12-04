"""CPU-only G32 selection, deployment checks, and serving identity checks."""
from __future__ import annotations

import argparse
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from evaluation.semantics import BINDING, RUN
import re
import sys
import tempfile

EVALUATION_PROTOCOL = 'uas-g32-v4-short-d5'
PROMPT_CONTRACT = 'uas_embodiment_prompt_cmd_g32_v2'
MODEL_METHOD = 'g32_simple_wam_mutual'


def write_manifest(path, payload):
    """Atomic immutable manifest; a mismatch never silently resumes old work."""
    path = Path(path)
    encoded = json.dumps(payload, sort_keys=True, indent=2) + '\n'
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError('Existing manifest differs: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):os.unlink(name)


def checkpoint_receipt(checkpoint):
    from evaluation.numerics import requested_identity
    from evaluation.g32_model import checkpoint_schema
    from evaluation.semantics import semantic_identity
    from evaluation.normalization import normalization_identity
    from evaluation.wait_checkpoint import complete_signature

    path = Path(checkpoint).resolve(strict=True)
    match = re.fullmatch(r'step-(\d+)-ema0999\.safetensors', path.name)
    if path.name == 'model.safetensors':
        step = None
        marker = path.parent / 'Generalist' / '.complete'
        expected_marker = 'Generalist'
    elif match:
        step = int(match.group(1))
        marker = path.parent / f'step-{step}' / '.complete'
        expected_marker = str(step)
    else:
        raise ValueError('Evaluator requires Generalist or a completed EMA checkpoint')
    if not marker.is_file() or marker.read_text().strip() != expected_marker:
        raise ValueError('Checkpoint completion marker is absent or invalid: ' + str(marker))
    signature = complete_signature(path)
    if not signature:raise ValueError('EMA file is incomplete: ' + str(path))
    return dict(checkpoint=str(path), step=step, signature=list(signature),
                numerical_execution=requested_identity(),
                schema=checkpoint_schema(path),
                semantic_contract_sha256=semantic_identity(path),
                normalization_identity=normalization_identity(path),
                training_config_sha256=hashlib.sha256((RUN/'inference_config.json').read_bytes()).hexdigest())


def choose_checkpoint(workdir, selection=None):
    workdir = Path(workdir).resolve(strict=True)
    if selection is not None and Path(selection).is_file():
        chosen = json.loads(Path(selection).read_text())
        if Path(chosen['checkpoint']).parent != workdir or checkpoint_receipt(chosen['checkpoint']) != chosen:
            raise ValueError('Pinned checkpoint selection changed: ' + str(selection))
        return chosen
    candidates = []
    release = workdir / 'model.safetensors'
    if release.is_file(): candidates.append((float('inf'), release))
    for checkpoint in workdir.glob('step-*-ema0999.safetensors'):
        match = re.fullmatch(r'step-(\d+)-ema0999\.safetensors', checkpoint.name)
        if match:candidates.append((int(match.group(1)), checkpoint))
    skipped=[]
    for _, checkpoint in sorted(candidates, reverse=True):
        try:chosen=checkpoint_receipt(checkpoint)
        except (OSError, ValueError, KeyError) as error:
            skipped.append(dict(checkpoint=str(checkpoint), reason=str(error)));continue
        if selection is not None:write_manifest(selection, chosen)
        if skipped:print(json.dumps(dict(skipped_incomplete_candidates=skipped)),file=sys.stderr)
        return chosen
    raise ValueError('No complete, compatible G32 EMA checkpoint: '+str(workdir)+'; '+json.dumps(skipped))


@lru_cache(maxsize=8)
def expected_model_snapshot(training_root):
    from evaluation.g32_model import verify_model_snapshot
    return verify_model_snapshot(training_root)[1]


def assert_health_contract(payload, checkpoint):
    from evaluation.numerics import assert_execution_identity
    assert_execution_identity(payload)
    from evaluation.semantics import health_semantics, semantic_identity
    from evaluation.normalization import normalization_identity
    expected = {
        'checkpoint': str(checkpoint), 'evaluation_protocol': EVALUATION_PROTOCOL,
        'denoising_steps': 5, 'prompt_contract': PROMPT_CONTRACT,
        'conditioning': 'uas_g32_run_snapshot_v1',
        'semantic_contract_sha256': semantic_identity(checkpoint),
        'normalization_identity': normalization_identity(checkpoint),
        'libero_contract': dict(action='libero_wholebody_chunk_anchor_v2_osc_scaled',
            gripper='openness_0_closed_1_open', rot6d='column_major'),
    }
    for key,value in expected.items():
        if payload.get(key)!=value:raise ValueError('G32 service identity mismatch: '+key)
    health_semantics(payload)
    model=payload.get('model_contract',{})
    root=os.environ['KAIROS_TRAINING_ROOT']
    if (model.get('method')!=MODEL_METHOD or model.get('strict_load') is not True
            or model.get('model_snapshot_sha256')!=expected_model_snapshot(root)):
        raise ValueError('G32 service did not strictly load the verified dual-stream model')
    from evaluation.g32_model import checkpoint_schema
    if model.get('checkpoint_schema')!=checkpoint_schema(checkpoint):
        raise ValueError('G32 server checkpoint schema differs')
    return payload


def validate_deployment(root):
    root=Path(root).resolve(strict=True)
    path=root/'deployment-g32.json'
    receipt=json.loads(path.read_text())
    if receipt.get('evaluation_protocol')!=EVALUATION_PROTOCOL or receipt.get('target_root') not in ('.', str(root)):
        raise ValueError('Not the isolated G32 deployment')
    for relative,expected in receipt['files'].items():
        file=(root/relative).resolve(strict=True)
        if not file.is_relative_to(root) or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
            raise ValueError('Deployed evaluator changed: '+relative)
    for name in ('results','cache'):
        path=root/'env'/name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('G32 '+name+' must be isolated')
    packaged=root/'evaluation/assets/full-eval-task-inventory.json'
    cached=root/'env/cache/full-eval-task-inventory.json'
    if cached.exists() and cached.read_bytes()!=packaged.read_bytes():
        raise ValueError('Cached inventory differs from the frozen packaged inventory')
    return receipt


def evaluation_code_identity(root):
    receipt=json.loads((Path(root)/'deployment-g32.json').read_text())
    return hashlib.sha256(json.dumps(receipt['files'],sort_keys=True).encode()).hexdigest()


def preflight(training_root, checkpoint, evaluation_root):
    from evaluation.tos_run_contract import load_training_config
    from evaluation.g32_model import validate_method, temporal_contract
    from evaluation.normalization import TrainingNormalizer
    from evaluation.conditioning import TrainingConditioning
    from evaluation.slots import CONTRACTS
    from PIL import Image

    if os.environ.get('KAIROS_NUM_INFERENCE_STEPS') not in (None, '', '5'):
        raise ValueError('KAIROS_NUM_INFERENCE_STEPS must be 5 for this evaluation')
    validate_deployment(evaluation_root)
    from evaluation.rc50_native_goals import VERSION
    # The historical action contract is bundled as immutable provenance; runtime
    # implementation hashes are covered by deployment and native-source manifests.
    from evaluation.semantics import run_semantics
    contract = run_semantics(checkpoint)["rc50_action_contract"]
    if contract["version"] != VERSION:
        raise ValueError("Bundled RC50 action contract differs")
    receipt=checkpoint_receipt(checkpoint)
    config=load_training_config(training_root,checkpoint)
    validate_method(config)
    conditioning=TrainingConditioning(config,checkpoint)
    sizes={'libero':[512,256],'libero_plus':[512,256],
           'robocasa50':[672,224],'robotwin':[640,480]}
    prompts={}; clocks={}
    for benchmark in ('robocasa50','libero','libero_plus','robotwin'):
        TrainingNormalizer(training_root,benchmark,checkpoint)
        if list(conditioning.image(benchmark,Image.new('RGB',(937,413))).size)!=sizes[benchmark]:
            raise ValueError('Training/evaluation image size differs: '+benchmark)
        prompts[benchmark]=conditioning.prompt(benchmark,'preflight task')
        clocks[benchmark]=temporal_contract(config,benchmark)
        assert clocks[benchmark]['action_start_frame_offset']==1.0
        if benchmark=='robocasa50': assert clocks[benchmark]['action_horizon']==36 and clocks[benchmark]['action_fps']==20.0
    return dict(status='cpu_preflight_passed',checkpoint_receipt=receipt,
                model_snapshot_sha256=expected_model_snapshot(str(training_root)),
                sizes_wh=sizes,prompts=prompts,temporal_contracts=clocks,
                evaluation_protocol=EVALUATION_PROTOCOL,prompt_contract=PROMPT_CONTRACT,
                note='CPU contracts verified; GPU loading and rollouts are separate checks')


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    select=sub.add_parser('select')
    select.add_argument('--workdir',type=Path,required=True)
    select.add_argument('--selection',type=Path)
    check=sub.add_parser('preflight')
    check.add_argument('--training-root',type=Path,required=True)
    check.add_argument('--checkpoint',type=Path,required=True)
    check.add_argument('--evaluation-root',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='select':
        if args.selection is None:
            chosen=choose_checkpoint(args.workdir)
        else:
            args.selection.parent.mkdir(parents=True,exist_ok=True)
            with args.selection.with_suffix('.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                chosen=choose_checkpoint(args.workdir,args.selection)
        print(json.dumps(chosen,sort_keys=True),file=sys.stderr)
        print(chosen['checkpoint'])
    else:
        print(json.dumps(preflight(args.training_root,args.checkpoint,args.evaluation_root),indent=2))


if __name__=='__main__':main()
