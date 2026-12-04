"""Build the four-benchmark episode inventory."""
from pathlib import Path
from evaluation.task_inventory import load_inventory
ROOT = Path(__file__).resolve().parents[1]

# Excluded from the 24-task RoboCasa50 evaluation protocol.
ROBOCASA50_EXCLUDED_TASKS = frozenset({
    'NavigateKitchen', 'ArrangeVegetables', 'MicrowaveThawing',
    'RestockPantry', 'PreSoakPan', 'PrepareCoffee',
})


def jobs():
    inventory = load_inventory(ROOT)
    items = []
    def add(benchmark, key, args, episodes=1):
        items.append(dict(benchmark=benchmark, key=key, args=args, episodes=episodes))
    for benchmark, repeats in [('libero', 50), ('libero_plus', 1)]:
        for suite, limit in dict(libero_spatial=220, libero_object=280, libero_goal=300, libero_10=520).items():
            for task in range(len(inventory[benchmark][suite])):
                for episode in range(repeats):
                    add(benchmark, f'{suite}-{task:04d}-{episode:03d}',
                        ['--suite', suite, '--task', str(task), '--episode-offset', str(episode),
                         '--max-steps', str(limit), '--episodes', '1'])
    # Evaluate only the 24 shared native tasks; preserve the source inventory.
    for task, config in inventory['robocasa50'].items():
        if task in ROBOCASA50_EXCLUDED_TASKS:
            continue
        for episode in range(50):
            add('robocasa50', f'{task}-{episode:03d}',
                ['--task', task, '--max-steps', str(config['horizon']),
                 '--episode-offset', str(episode), '--episodes', '1'])
    for config in ['demo_clean', 'demo_randomized']:
        for task in inventory['robotwin']:
            add('robotwin', f'{config}-{task}', ['--task', task, '--task-config', config,
                '--episodes', '100', '--max-setup-attempts', '10000', '--instruction-type', 'unseen'], 100)
    return items
