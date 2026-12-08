"""Regenerate configs/posttrain/examples/*.py from configs/posttrain/example_lerobot.py (only the EMBODIMENT block,
the recipe comment and a header change). Run from the repository root: python tools/make_example_configs.py"""
import os
import sys

REPO = sys.argv[1] if len(sys.argv) > 1 else '.'
base = open(os.path.join(REPO, 'configs/posttrain/example_lerobot.py')).read()
a = base.index('# How your parquet columns map onto the unified action space')
b = base.index('# Co-denoising with CD-LAM')

EXAMPLES = {
    'single_arm_6dof_gripper': ('''Single 6-DoF arm with a parallel gripper (e.g. a UR5e / Piper / xArm6-class arm), one fixed
third-person camera and one wrist camera.

Assumed LeRobot columns (a common layout; check your meta/info.json):
  observation.state / action = [j1 .. j6, gripper]   7 values, gripper raw position (0 = closed, 0.08 = open in m)''', '''EMBODIMENT = dict(
    name='single_arm_6dof',
    cameras=['observation.images.front', 'observation.images.wrist'],   # concatenated left to right
    arm_control_mode='joint',
    # A single arm always uses the *left* fields (convention of the pre-training data).
    # Six joints fill arm slots 0-5; slot 6 of the left arm stays unused (masked).
    state={
        'arm_joint.left': ('observation.state', [0, 1, 2, 3, 4, 5]),
        'gripper.left': ('observation.state', [6]),
    },
    action={
        'arm_joint.left': ('action', [0, 1, 2, 3, 4, 5]),
        'gripper.left': ('action', [6]),
    },
    gripper=dict(closed=0.0, open=0.08),   # raw values; mapped to openness 0 (closed) .. 1 (open)
)

'''),
    'single_arm_7dof_eef': ('''Single 7-DoF arm (e.g. Franka Panda) trained on end-effector poses instead of joints.

Assumed LeRobot columns:
  observation.state = [x, y, z, qx, qy, qz, qw, gripper]   end-effector pose in the robot base frame, gripper 0..1
  action            = [x, y, z, qx, qy, qz, qw, gripper]   target pose in the same frame, gripper command 0..1
The base frame must not move during a chunk (true for a fixed-base arm).''', '''EMBODIMENT = dict(
    name='single_arm_7dof_eef',
    cameras=['observation.images.agentview', 'observation.images.wrist'],
    arm_control_mode='eef',          # the model predicts eef_pose (+ gripper); arm joints are not used
    quaternion_order='xyzw',
    state={
        'eef_pose.left': ('observation.state', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left': ('observation.state', [7]),
    },
    action={
        'eef_pose.left': ('action', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left': ('action', [7]),
    },
    # state and action must use the same gripper convention (here both 0 = closed, 1 = open)
    gripper=dict(closed=0.0, open=1.0),
)

'''),
    'dual_arm_6dof_gripper': ('''Two 6-DoF arms with parallel grippers, ALOHA / Agilex style (14-D state and action).

Assumed LeRobot columns (ALOHA convention):
  observation.state / action = [left j1..j6, left gripper, right j1..j6, right gripper]
Cameras: one high camera and two wrist cameras.''', '''EMBODIMENT = dict(
    name='dual_arm_6dof_aloha',
    cameras=['observation.images.cam_high', 'observation.images.cam_left_wrist', 'observation.images.cam_right_wrist'],
    arm_control_mode='joint',
    state={
        'arm_joint.left': ('observation.state', [0, 1, 2, 3, 4, 5]),
        'gripper.left': ('observation.state', [6]),
        'arm_joint.right': ('observation.state', [7, 8, 9, 10, 11, 12]),
        'gripper.right': ('observation.state', [13]),
    },
    action={
        'arm_joint.left': ('action', [0, 1, 2, 3, 4, 5]),
        'gripper.left': ('action', [6]),
        'arm_joint.right': ('action', [7, 8, 9, 10, 11, 12]),
        'gripper.right': ('action', [13]),
    },
    gripper=dict(closed=0.0, open=1.0),   # set to the raw closed / open values of YOUR recordings
)

'''),
    'dual_arm_7dof_gripper': ('''Two 7-DoF arms with parallel grippers (e.g. a dual-Franka or AgiBot-style upper body), plus a
2-DoF head and a 2-DoF waist (yaw, pitch).

Assumed LeRobot columns:
  observation.state / action = [left j1..j7, right j1..j7, left gripper, right gripper, head yaw, head pitch,
                                waist yaw, waist pitch]   20 values
Head and waist actions are learned as changes relative to the chunk start; the policy adds the current
state back, so you receive absolute targets.''', '''EMBODIMENT = dict(
    name='dual_arm_7dof',
    cameras=['observation.images.head', 'observation.images.left_wrist', 'observation.images.right_wrist'],
    arm_control_mode='joint',
    state={
        'arm_joint.left': ('observation.state', [0, 1, 2, 3, 4, 5, 6]),
        'arm_joint.right': ('observation.state', [7, 8, 9, 10, 11, 12, 13]),
        'gripper.left': ('observation.state', [14]),
        'gripper.right': ('observation.state', [15]),
        'head': ('observation.state', [16, 17]),          # yaw, pitch
        'waist': ('observation.state', [18, 19]),         # yaw, pitch (prefix of yaw, pitch, roll)
    },
    action={
        'arm_joint.left': ('action', [0, 1, 2, 3, 4, 5, 6]),
        'arm_joint.right': ('action', [7, 8, 9, 10, 11, 12, 13]),
        'gripper.left': ('action', [14]),
        'gripper.right': ('action', [15]),
        'head': ('action', [16, 17]),
        'waist': ('action', [18, 19]),
    },
    gripper=dict(closed=0.0, open=1.0),
)

'''),
    'humanoid_unitree_g1': ('''Humanoid: Unitree G1 with two 7-DoF arms and two 6-DoF dexterous hands, head camera.
Recordings come in two widths, both supported in one dataset (the variant is picked per episode by the
width of observation.state):
  26-D  [left arm j1..j7, right arm j1..j7, left hand 6, right hand 6]                      upper body only
  44-D  [left arm 7, right arm 7, left leg 6, right leg 6, waist yaw, waist roll, waist pitch,
         root roll, root pitch, root yaw rate, left hand 6, right hand 6]                    whole body''', '''_G1_UPPER = {
    'arm_joint.left': list(range(0, 7)), 'arm_joint.right': list(range(7, 14)),
    'dex_hand_joint.left': list(range(14, 20)), 'dex_hand_joint.right': list(range(20, 26)),
}
_G1_WHOLE = {
    'arm_joint.left': list(range(0, 7)), 'arm_joint.right': list(range(7, 14)),
    'leg_joint.left': list(range(14, 20)), 'leg_joint.right': list(range(20, 26)),
    'waist': [26, 28, 27],          # UAS waist order is yaw, pitch, roll; the recording stores yaw, roll, pitch
    'torso': [29, 30, 31],          # dataset-defined channels, described by torso_contract below
    'dex_hand_joint.left': list(range(32, 38)), 'dex_hand_joint.right': list(range(38, 44)),
}
_CAM = ['observation.images.cam_high_left']
EMBODIMENT = {
    26: dict(name='unitree_g1_dex', cameras=_CAM, arm_control_mode='joint',
             state={k: ('observation.state', v) for k, v in _G1_UPPER.items()},
             action={k: ('action', v) for k, v in _G1_UPPER.items()}),
    44: dict(name='unitree_g1_dex_wholebody', cameras=_CAM, arm_control_mode='joint',
             state={k: ('observation.state', v) for k, v in _G1_WHOLE.items()},
             action={k: ('action', v) for k, v in _G1_WHOLE.items()},
             torso_contract=dict(state='absolute root_roll, root_pitch, root_yaw_ang_vel',
                                 action='absolute root_roll, root_pitch, root_yaw_ang_vel',
                                 units='rad, rad, rad/s', frame='root')),
}

'''),
    'libero': ('''One model for the four LIBERO suites (spatial, object, goal, 10) trained together, as in docs/EXAMPLES.md
("LIBERO"): KAIROS_DATA=root1,root2,root3,root4. With these settings (global batch 64, 15000 steps) the
step-15000 checkpoint reaches a 97.6% average closed-loop success rate (raw weights; EMA 97.2%), see the table in
docs/EXAMPLES.md. The run is not fully converged: it verifies that the post-training pipeline is set up correctly.

LIBERO / LIBERO-Plus (Franka Panda, robosuite OSC_POSE control). Run tools/convert_libero.py first: it turns
the recorded OSC increments into the absolute end-effector targets used below (docs/EXAMPLES.md, "LIBERO").

Columns after conversion:
  observation.eef_pose / action.eef_target   [x, y, z, qx, qy, qz, qw] in the robot base frame
  observation.gripper_open / action.gripper_open   openness, 0 = closed .. 1 = open
Cameras: agent view + wrist (published LeRobot sets: observation.images.image / wrist_image; LIBERO-Plus:
observation.images.front / wrist), 256 x 256 each -> one 512 x 256 canvas. 20 Hz data: 36-step chunks
(1.8 s) with one video frame every 3 action steps.''', '''EMBODIMENT = dict(
    name='libero_panda',
    cameras=['observation.images.image', 'observation.images.wrist_image'],   # LIBERO-Plus: front, wrist
    arm_control_mode='eef',
    quaternion_order='xyzw',
    # A single arm uses the left fields: end-effector pose slots 14-22, gripper slot 32.
    state={
        'eef_pose.left': ('observation.eef_pose', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left': ('observation.gripper_open', [0]),
    },
    action={
        'eef_pose.left': ('action.eef_target', [0, 1, 2, 3, 4, 5, 6]),
        'gripper.left': ('action.gripper_open', [0]),
    },
    gripper=dict(closed=0.0, open=1.0),   # already openness after tools/convert_libero.py
)

''', {'ACTION_HORIZON': '36          # 1.8 s of 20 Hz actions per chunk (multiple of 4 * VIDEO_ACTION_RATIO)',
      'VIDEO_ACTION_RATIO': '3       # one video frame every 3 action frames (20 Hz data -> 6.67 Hz video)',
      'MODEL_VIDEO_W, MODEL_VIDEO_H': '512, 256   # two 256 x 256 views side by side',
      'DATA_ROOT': ("os.environ.get('KAIROS_DATA', 'data/my_lerobot_dataset')\n"
                    "DATA_ROOT = DATA_ROOT.split(',') if ',' in DATA_ROOT else DATA_ROOT   # several roots: KAIROS_DATA=root1,root2,..."),
      'NUM_GPUS': "int(os.environ.get('WORLD_SIZE', '32'))   # total GPUs of the job (reference run: 4 nodes x 8 GPUs)",
      'GLOBAL_BATCH': '64            # reference run: 2 per GPU on 32 GPUs; keep 64 on other GPU counts',
      'SAVE_STEPS': '1000            # step-N.safetensors + step-N-ema.safetensors',
      'SAVE_STEPS_OPT': '3000        # full training state step-N/ (resume point, ~90 GB each)'}),
}

out_dir = os.path.join(REPO, 'configs/posttrain/examples')
os.makedirs(out_dir, exist_ok=True)
for name, spec in EXAMPLES.items():
    doc, emb = spec[0], spec[1]
    overrides = spec[2] if len(spec) > 2 else {}
    text = base[:a] + emb + base[b:]
    for const, new in overrides.items():   # recipe constants that differ from the base config (whole line)
        lines = text.split('\n')
        hit = [k for k, l in enumerate(lines) if l.startswith(f'{const} = ')]
        if len(hit) != 1:
            raise SystemExit(f'{name}: cannot override {const}')
        lines[hit[0]] = f'{const} = {new}'
        text = '\n'.join(lines)
    head_start = text.index('"""')
    head_end = text.index('"""', head_start + 3) + 3
    if overrides:
        tail = ('Besides EMBODIMENT, these settings differ from configs/posttrain/example_lerobot.py:\n'
                + ', '.join(overrides) + '. See that file and docs/EXAMPLES.md.')
    else:
        tail = ('Everything except EMBODIMENT is the same as configs/posttrain/example_lerobot.py; see that file\n'
                'and docs/EXAMPLES.md.')
    header = f'"""Example post-training config: {name.replace("_", " ")}.\n\n{doc}\n\n{tail}\n"""'
    text = text[:head_start] + header + text[head_end:]
    open(os.path.join(out_dir, f'{name}.py'), 'w').write(text)
    print('wrote', name)
