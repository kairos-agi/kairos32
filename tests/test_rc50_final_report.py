"""Exercise the RC50 score publication boundary without a simulator or model."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'tools/closed_loop_benchmarks/generalist/rc50'
sys.path.insert(0, str(ROOT/'scripts'))
from report import rc50


class FinalReceipt(unittest.TestCase):
    def test_full_inventory_then_changed_episode_receipt(self):
        tasks = json.loads((SRC/'experiment.json').read_text())['tasks']
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp); out = run/'videos'; audit = run/'audit'; rldx = run/'rldx'
            table = rldx/'run_scripts/eval/robocasa_kitchen/eval_robocasa.sh'
            table.parent.mkdir(parents=True); table.write_text('TASK_NAMES=(\n'+ '\n'.join(json.dumps(t) for t in tasks)+'\n)\n')
            for task in tasks:
                folder = audit/'pass0'/task; folder.mkdir(parents=True); (out/task).mkdir(parents=True)
                for lane in range(5):
                    init = []; inputs = []
                    for ep in range(10):
                        result = 'success' if ep%2 else 'failure'
                        (out/task/f'robocasa_panda_omron_{task}_PandaOmron_Env_env{lane}-episode_{ep}-{result}.mp4').touch()
                        init.append(json.dumps(dict(episode=ep,lane=lane,constructor_seed=42+lane,seed=(42+lane)*100000+ep-1,init_sha256='0'*64,scene=[1,1])))
                        inputs.append(json.dumps(dict(episode=ep,step=0,bad=False)))
                    (folder/f'lane{lane}-init.jsonl').write_text('\n'.join(init)); (folder/f'lane{lane}-input.jsonl').write_text('\n'.join(inputs))
            env=dict(os.environ, RC_EXP=str(SRC), RC_RUN=temp, RC_RESULTS=str(out), RC_AUDIT=str(audit), RLDX_ROOT=str(rldx), RC_CHECKPOINT_SHA256='0'*64)
            numerical=dict(protocol='fixed_triton_configurations_v1',profile_sha256='1'*64)
            preflight=json.dumps(dict(model_snapshot_sha256='0'*64,
                checkpoint_receipt=dict(numerical_execution=numerical)))
            (run/'cpu-preflight.json').write_text(preflight)
            manifest=out/'swap_manifest.json'; command=[sys.executable,str(SRC/'protocol.py'),'quality','0']
            manifest.write_text(json.dumps(dict(contaminated=[],undecodable=['broken'])))
            self.assertNotEqual(subprocess.run(command,env=env,capture_output=True).returncode,0); self.assertFalse((run/'final.pending').exists())
            manifest.write_text(json.dumps(dict(contaminated=[],undecodable=[])))
            subprocess.run(command,env=env,capture_output=True,check=True)
            final=run/'final.json'; (run/'final.pending').replace(final)
            self.assertEqual(rc50(final)['all']['successes'],600)
            data=json.loads(final.read_text())
            self.assertEqual(data['numerical_execution'],numerical)
            changed=dict(data,numerical_execution=None);final.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'numerical execution'):rc50(final)
            final.write_text(json.dumps(data))
            (run/'cpu-preflight.json').write_text(preflight+' ')
            with self.assertRaisesRegex(ValueError,'preflight receipt'):rc50(final)
            (run/'cpu-preflight.json').write_text(preflight)
            ep=run/'episodes.jsonl'; lines=ep.read_text().splitlines(); lines[0]=lines[1]; ep.write_text('\n'.join(lines))
            with self.assertRaises(ValueError): rc50(final)
            data=json.loads(final.read_text()); data['episodes_sha256']=hashlib.sha256(ep.read_bytes()).hexdigest(); final.write_text(json.dumps(data))
            with self.assertRaises((KeyError,ValueError)): rc50(final)
