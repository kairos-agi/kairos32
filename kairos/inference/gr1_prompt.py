# SPDX-License-Identifier: Apache-2.0
"""Official GR1 language contract, shared by training and serving."""
VERSION = 'gr1_official_v1'
POV = "A video recorded from a robot's point of view executing the following instruction: "

def official_prompt(instruction):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('GR1 instruction must be nonempty')
    value = instruction.strip()
    # Compatibility with existing rollout clients; never expose this wrapper to the model.
    if value.startswith(POV):
        value = value[len(POV):].strip()
    if value.startswith('locked_waist:'):
        raise ValueError('GR1ArmsAndWaist requires unlocked_waist')
    if value.startswith('unlocked_waist:'):
        value = value[len('unlocked_waist:'):].strip()
    if not value or 'waist:' in value or 'franka panda' in value.lower() or value.startswith('The video shows'):
        raise ValueError('Invalid or decorated official GR1 instruction')
    return 'unlocked_waist: ' + value
