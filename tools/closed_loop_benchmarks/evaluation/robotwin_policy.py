"""HTTP policy plugin for RoboTwin's unmodified official evaluation protocol."""
from evaluation.client import PolicyClient
from evaluation.robotwin_codec import encode_state,decode_action,camera_canvas


class HTTPPolicy:
    def __init__(self,args):
        self.client=PolicyClient(args.get('url','http://127.0.0.1:8008'),timeout=900)
        self.health=self.client.health()
        self.horizon=int(args.get('horizon',96))
        self.execute_steps=int(args.get('execute_steps',8))
        if not 1<=self.execute_steps<=self.horizon:
            raise ValueError('Invalid RoboTwin action execution chunk')
        self.seed=int(args.get('seed',0))
        self.calls=0
        self.episode_noise_contract=args.get("episode_noise_contract", "legacy_cumulative")
        if self.episode_noise_contract not in ("legacy_cumulative", "reset_per_episode_v1"):
            raise ValueError("Unknown episode noise contract")


def get_model(usr_args):
    return HTTPPolicy(usr_args)


def eval(TASK_ENV,model,observation):
    instruction=TASK_ENV.get_instruction()
    if model.calls==0: print('RoboTwin episode instruction:',instruction,flush=True)
    uas,_=model.client.predict('robotwin',encode_state(observation['joint_action']['vector']),
        camera_canvas(observation),instruction,horizon=model.horizon,
        seed=model.seed+model.calls)
    model.calls+=1
    for action in decode_action(uas)[:model.execute_steps]:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt>=TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action,action_type='qpos')
    if model.calls % 10 == 0:
        import json
        print(json.dumps(dict(event='episode_progress',benchmark='robotwin',
            steps=TASK_ENV.take_action_cnt,policy_calls=model.calls)),flush=True)
    return TASK_ENV.get_obs()


def reset_model(model):
    # New evaluations use the same noise sequence in each independent episode.
    # Preserve legacy scheduling for already running evaluators.
    if model.episode_noise_contract == "reset_per_episode_v1":
        model.calls = 0
