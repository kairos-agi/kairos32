"""Use the target run's exact embodiment renderer, clocks and image transform."""
import random

from evaluation.g32_model import BENCHMARK_LEAVES, temporal_contract


class TrainingConditioning:
    def __init__(self, config, checkpoint=None):
        from kairos.inference.embodiment_prompt import (
            prepare_embodiment_prompt_cfg, build_embodiment_prefix,
            maybe_apply_embodiment_prompt,
        )
        leaves = {leaf['dataset_name']: leaf for leaf in config['dataset_lps']['datasets']}
        self.contracts = {}
        self._render = maybe_apply_embodiment_prompt
        for name, source in BENCHMARK_LEAVES.items():
            leaf = leaves[source]
            prompt = prepare_embodiment_prompt_cfg(leaf['embodiment_prompt_cfg'])
            if not prompt.get('enable') or prompt.get('drop_prob') != 0.0:
                raise ValueError('Expected deterministic training embodiment prompt: ' + source)
            cameras = leaf['camera_keys']
            metadata = dict(dataset_name=source, primary_camera=cameras[0],
                            eposide_view_name=cameras[0], multi_view_view_names=cameras)
            prefix = build_embodiment_prefix(metadata, prompt)
            if not prefix or 'unspecified' in prefix:
                raise ValueError('Unresolved training embodiment prompt: ' + source)
            sizes = {tuple(bucket['target_wh']) for bucket in leaf['bucket_cfg'].values()}
            if len(sizes) != 1:
                raise ValueError('Expected a fixed training image size: ' + source)
            self.contracts[name] = dict(temporal_contract(config, name),
                target_wh=list(sizes.pop()), embodiment_prefix=prefix,
                prompt_cfg=prompt, prompt_metadata=metadata)

    def prompt(self, benchmark, instruction):
        from kairos.inference.task_prompt import model_prompt
        contract = self.contracts[benchmark]
        task = model_prompt(benchmark, instruction)
        return self._render(task, contract['prompt_metadata'], contract['prompt_cfg'], random.Random(0))

    def rope(self, benchmark):
        contract = self.contracts[benchmark]
        return {key:contract[key] for key in ('fps','action_fps','fps_rope_base_fps',
                                             'action_rope_mode','action_start_frame_offset')}

    def image(self, benchmark, image):
        import numpy as np
        import torch
        from PIL import Image
        from kairos.inference.image_transform import Video_Resize_To_Target_WH
        frames = torch.from_numpy(np.array(image,dtype=np.uint8)).permute(2,0,1)[None]
        result = Video_Resize_To_Target_WH(keep_ratio=True,padding_mode='edge')(
            dict(video_frames=frames,target_resize_wh=self.contracts[benchmark]['target_wh']))
        return Image.fromarray(result['video_frames'][0].permute(1,2,0).numpy())
