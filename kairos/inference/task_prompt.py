# SPDX-License-Identifier: Apache-2.0
"""Task-only language contract shared by six-source training and serving."""
VERSION = 'official_task_v1'
POV = "A video recorded from a robot's point of view executing the following instruction: "
BENCHMARKS = {'libero', 'libero_plus', 'robocasa50', 'robotwin'}

def task_instruction(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Official task instruction must be nonempty')
    value = value.strip()
    if value.startswith(POV) or value.startswith('The video shows '):
        raise ValueError('Expected raw official task instruction, not a decorated prompt')
    return value

def model_prompt(benchmark, value):
    if benchmark not in BENCHMARKS:
        raise ValueError('Unknown benchmark: ' + str(benchmark))
    if not isinstance(value, str):
        raise ValueError('Instruction must be text')
    # Old rollout clients supply one POV wrapper. Strip it at the service boundary.
    value = value.strip()
    if value.startswith(POV):
        value = value[len(POV):]
    return task_instruction(value)
