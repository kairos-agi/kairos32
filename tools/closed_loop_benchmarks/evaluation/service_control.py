"""Start a detached singleton policy service, or inspect/reuse an existing one."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['start', 'status'])
    parser.add_argument('--timeout', type=float, default=5)
    args = parser.parse_args()
    if not 0 < args.timeout <= 30:
        parser.error('timeout must be within (0,30] seconds')
    root = Path(__file__).resolve().parents[1]
    cache = root/'env/cache'
    cache.mkdir(parents=True, exist_ok=True)
    port = int(os.environ.get('KAIROS_SERVER_PORT', '8008'))
    host = os.environ.get('KAIROS_SERVER_HOST', '127.0.0.1')
    probe_host = '127.0.0.1' if host in ('0.0.0.0', '::') else host
    state_path = cache/f'service-{port}.json'
    train = root.parents[1]
    checkpoint = Path(os.environ.get('KAIROS_CHECKPOINT', str(root/'checkpoints/420k/step-420000-ema0999.safetensors')))
    with (cache/f'service-{port}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f'http://{probe_host}:{port}/health', timeout=args.timeout) as response:
                health = json.load(response)
            if Path(health['checkpoint']).resolve() != checkpoint.resolve():
                raise SystemExit('Existing service uses a different checkpoint; no new service started')
            print(json.dumps(dict(status='ready', reused=True, health=health)))
            return
        except (OSError, ValueError):
            pass
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        pid = state.get('pid')
        alive = False
        if pid:
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                pass
        try:
            with socket.create_connection((probe_host, port), timeout=min(args.timeout, 2)):
                occupied = True
        except OSError:
            occupied = False
        if alive or occupied:
            print(json.dumps(dict(status='running_not_ready_or_busy', pid=pid,
                port_occupied=occupied, log=state.get('log'), started_new=False)))
            return
        if args.command == 'status':
            print(json.dumps(dict(status='not_running', started_new=False)))
            return
        if not os.environ.get('CUDA_VISIBLE_DEVICES'):
            raise SystemExit('Set CUDA_VISIBLE_DEVICES explicitly before starting a new service')
        if not checkpoint.is_file():
            raise SystemExit(f'Missing checkpoint: {checkpoint}')
        log_path = cache/f'server-background-{datetime.now():%Y%m%d-%H%M%S}.log'
        with log_path.open('x') as log:
            process = subprocess.Popen(['bash', str(root/'scripts/serve_policy.sh')],
                cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        state = dict(pid=process.pid, log=str(log_path), checkpoint=str(checkpoint), port=port)
        state_path.write_text(json.dumps(state, indent=2)+'\n')
        print(json.dumps(dict(status='starting', started_new=True, **state)))


if __name__ == '__main__':
    main()
