# SPDX-License-Identifier: Apache-2.0
"""Stable robot and camera wording for the UAS-aligned V3.2 mixture."""

single_view_prompt_mapping = {
    "observation.images.robot0_agentview_left": "the left third-person camera",
    "observation.images.robot0_agentview_right": "the right third-person camera",
    "observation.images.robot0_eye_in_hand": "the in-hand camera",
    "observation.images.front": "the front third-person camera",
    "observation.images.wrist": "the wrist camera",
    "observation.images.image": "the front third-person camera",
    "observation.images.wrist_image": "the wrist camera",
    "observation.images.cam_high": "the high-mounted camera",
    "observation.images.cam_left_wrist": "the left wrist camera",
    "observation.images.cam_right_wrist": "the right wrist camera",
    "observation_images_head": "the high-mounted camera",
    "observation_images_left": "the left wrist camera",
    "observation_images_right": "the right wrist camera",
    "observation.images.ego_view": "the head-mounted egocentric camera",
}

multi_view_prompt_mapping = dict(single_view_prompt_mapping)

# FastWAM and Robotwin_sim share one platform-level description despite source
# records naming different grippers or cameras. Per-episode arm counts remain
# authoritative for other robot families.
embodiment_prompt_mapping = {
    "PandaOmron_PandaOmron": {"subject": "PandaOmron robot", "arms": 1},
    "PandaOmron_gripper": {"subject": "PandaOmron robot", "arms": 1},
    "libero_panda": {"subject": "Panda robot", "arms": 1},
    "libero_plus_panda": {"subject": "Panda robot", "arms": 1},
    "Aloha_gripper": {"subject": "Aloha robot", "arms": 2},
    "robotwin_sim_dual_arm6_gripper": {"subject": "Aloha robot", "arms": 2},
    "robodojo_arx_x5": {"subject": "RoboDojo ARX X5 robot", "arms": 2},
}

# Leaf fallbacks keep both canonical and Caption Tree records on the same
# wording contract, including records that omit an embodiment id.
embodiment_prompt_mapping.update({
    "leaf:robocasa50_original_success": {"subject": "PandaOmron robot", "arms": 1},
    "leaf:libero_plus": {"subject": "Panda robot", "arms": 1},
    "leaf:libero_published": {"subject": "Panda robot", "arms": 1},
    "leaf:robotwin_fastwam_unified": {"subject": "Aloha robot", "arms": 2},
    "leaf:robotwin_sim": {"subject": "Aloha robot", "arms": 2},
    "leaf:robocasa50_original_success_caption_tree": {"subject": "PandaOmron robot", "arms": 1},
    "leaf:libero_plus_caption_tree": {"subject": "Panda robot", "arms": 1},
    "leaf:libero_published_caption_tree": {"subject": "Panda robot", "arms": 1},
    "leaf:robotwin_fastwam_unified_caption_tree": {"subject": "Aloha robot", "arms": 2},
    "leaf:robotwin_sim_caption_tree": {"subject": "Aloha robot", "arms": 2},
    "leaf:robodojo_mixed_caption25hz_v1": {"subject": "RoboDojo ARX X5 robot", "arms": 2},
})

leaf_prompt_contract = {
    'robocasa50_original_success': dict(subject='PandaOmron robot', arms=1, layout='horizontal'),
    'libero_plus': dict(subject='Panda robot', arms=1, layout='horizontal'),
    'libero_published': dict(subject='Panda robot', arms=1, layout='horizontal'),
    'robotwin_fastwam_unified': dict(subject='Aloha robot', arms=2, layout='robotwin-style'),
    'robotwin_sim': dict(subject='Aloha robot', arms=2, layout='robotwin-style'),
    'robocasa50_original_success_caption_tree': dict(subject='PandaOmron robot', arms=1, layout='horizontal'),
    'libero_plus_caption_tree': dict(subject='Panda robot', arms=1, layout='horizontal'),
    'libero_published_caption_tree': dict(subject='Panda robot', arms=1, layout='horizontal'),
    'robotwin_fastwam_unified_caption_tree': dict(subject='Aloha robot', arms=2, layout='robotwin-style'),
    'robotwin_sim_caption_tree': dict(subject='Aloha robot', arms=2, layout='robotwin-style'),
    'robodojo_mixed_caption25hz_v1': dict(subject='RoboDojo ARX X5 robot', arms=2, layout='robotwin-style'),
}
