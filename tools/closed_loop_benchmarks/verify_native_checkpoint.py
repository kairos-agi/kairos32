"""Check released DiT keys/shapes on the meta device, without loading GPU weights.

Run from the repository root with its model environment:
PYTHONPATH=.:tools/closed_loop_benchmarks python tools/closed_loop_benchmarks/verify_native_checkpoint.py --checkpoint PATH
This is a structural check, not a forward-pass or rollout equivalence test.
"""
import argparse
import json
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    import torch
    from evaluation.g32_model import verify_model_snapshot
    from evaluation.tos_run_contract import load_training_config
    from kairos.inference.policy import _ensure_single_process_group, SWITCH_KEYS
    from kairos.pipelines.diffsynth._impl.wam_checkpoint_meta import read_checkpoint_switches
    from kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper import Simple_Multi_DIT_Wrapper
    from megatron.core import parallel_state
    verify_model_snapshot()
    config = load_training_config(None, args.checkpoint)['pipeline']['pipeline_args']['dit_config']
    config.pop('dit_type')
    switches = read_checkpoint_switches(args.checkpoint, handled_keys=SWITCH_KEYS)
    if switches['benchmark_input_encoders']['enabled'] is not True:
        raise ValueError('Released checkpoint requires benchmark banks')
    for value in config.values():
        value['pretrained_path'] = ''
    config['action_dit']['benchmark_banks'] = True
    _ensure_single_process_group()
    if not parallel_state.is_initialized():
        parallel_state.initialize_model_parallel(context_parallel_size=1)
    with torch.device('meta'):
        model = Simple_Multi_DIT_Wrapper(**config)
    with open(args.checkpoint, 'rb') as handle:
        header = json.loads(handle.read(struct.unpack('<Q', handle.read(8))[0]))
    expected = {key.removeprefix('pipe.dit.'): tuple(value['shape'])
                for key, value in header.items() if key != '__metadata__'}
    actual = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    report = dict(expected_tensors=len(expected), native_tensors=len(actual),
                  missing=sorted(expected.keys() - actual.keys()),
                  extra=sorted(actual.keys() - expected.keys()),
                  shape_mismatch=[key for key in actual.keys() & expected.keys()
                                  if actual[key] != expected[key]])
    print(json.dumps(report, indent=2))
    if report['missing'] or report['extra'] or report['shape_mismatch']:
        raise ValueError('Native DiT does not match checkpoint')


if __name__ == '__main__':
    main()
