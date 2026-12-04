"""Bind existing real rollout records to logs and current source hashes."""
import hashlib
import json
from pathlib import Path
import re
from evaluation.slots import CONTRACTS

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'env/cache'
CHECKPOINT = str(ROOT/'checkpoints/420k/step-420000-ema0999.safetensors')
CASES = [
    ('libero', 'libero-spatial-task0-portable', 'libero-portable', 'run_libero.py', 220, 28),
    ('libero_plus', 'libero-plus-spatial-task0-geometry', 'libero-plus-geometry', 'run_libero.py', 220, 28),
    ('robocasa50', 'robocasa50-counter-cab-geometry', 'robocasa50-rollout-geometry', 'run_robocasa50.py', 500, 63),
    ('robotwin', 'robotwin-beat-block-native-camera', 'robotwin-beat-block-native-camera', 'run_robotwin.py', 400, 50),
]


def artifact(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def evidence(path, needles):
    path = ROOT / 'evaluation' / path
    lines = path.read_text().splitlines()
    return dict(**artifact(path), excerpts=[dict(line=i, text=line.strip())
        for i, line in enumerate(lines, 1) if any(n in line for n in needles)])


entries = []
for benchmark, stem, logstem, runner, steps, calls in CASES:
    result_path, log_path = CACHE / (stem + '.jsonl'), CACHE / (logstem + '.log')
    records = [json.loads(line) for line in result_path.read_text().splitlines() if line.strip()]
    assert len(records) == 1, (benchmark, 'unexpected result count')
    result = records[0]
    assert result['benchmark'] == benchmark and result['checkpoint'] == CHECKPOINT
    log = re.sub(r'\x1b\[[0-9;]*m', '', log_path.read_text(errors='replace'))
    logged = []
    for line in log.replace('\r', '\n').splitlines():
        try:
            logged.append(json.loads(line))
        except (ValueError, TypeError):
            pass
    assert result in logged, (benchmark, 'result absent from simulator log')
    if benchmark == 'robotwin':
        assert any(isinstance(r, dict) and r.get('event') == 'episode_progress'
                   and r.get('steps') == steps and r.get('policy_calls') == calls for r in logged)
    else:
        assert result['steps'] == steps and result['policy_calls'] == calls
    source = Path(result['source'])
    if source.is_dir():
        source = source / 'script/eval_policy.py'
    policy = 'robotwin_policy.py' if benchmark == 'robotwin' else runner
    entries.append(dict(benchmark=benchmark, result=artifact(result_path), log=artifact(log_path),
        checkpoint=CHECKPOINT, simulator_source=artifact(source),
        runner=artifact(ROOT/'evaluation'/runner),
        closed_loop=evidence(policy, ['.predict(', 'env.step(', 'take_action(', 'calls+=', 'calls +=']),
        state_slots=list(CONTRACTS[benchmark].state), action_slots=list(CONTRACTS[benchmark].action),
        steps=steps, policy_calls=calls, success=False, log_matches_result=True))

report = dict(entries=entries, checkpoint=CHECKPOINT,
    source_hash_scope='SHA256 of current deployed sources, not a retrospective immutable snapshot of sources at episode time. Result and log hashes bind existing episode artifacts.',
    slot_evidence_basis='Each completed client request validates benchmark, action_slots, finite shape and inactive zero slots before passing actions to the simulator. Existing episodes and logs are reused; no new policy requests.',
    client_validation=evidence('client.py', ["result['benchmark']", "result['action_slots']", 'Inactive action slots', 'actions.shape']),
    server_routing=evidence('server.py', ["benchmark =", 'CONTRACTS[benchmark]', 'normalizers[benchmark]', 'action_slots=']),
    contracts=artifact(ROOT/'evaluation/slots.py'),
    limitation='Historical HTTP logs do not contain full per-request response bodies. Checkpoint in episode records comes from service health, not a stored per-call checkpoint digest.')
(CACHE/'six-benchmark-acceptance.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(dict(verified=len(entries), report=str(CACHE/'six-benchmark-acceptance.json'))))
