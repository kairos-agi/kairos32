from typing import Any, Callable, Dict, List, Optional, Union

import os
import torch
import torch.nn as nn

from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer
from transformers import AutoProcessor

class Qwen3_5_TextEncoder(nn.Module):
    def __init__(self, 
        dtype=torch.bfloat16, 
        device='cuda',
        model_path='',
        tokenizer_max_length = 1024,
        prompt_template_encode_start_idx=97,
        prompt_template_encode_post_len=5,
        max_pixels=448 * 448,
        system_prompt='',
        enable_thinking=None,
        ):
        super().__init__()
        self.tokenizer_max_length = tokenizer_max_length
        self.prompt_template_encode_start_idx = prompt_template_encode_start_idx
        self.prompt_template_encode_post_len = prompt_template_encode_post_len
        self.max_pixels = max_pixels
        # None = don't pass to chat template (legacy behavior); 9B configs
        # pass False explicitly (release slice contract).
        self.enable_thinking = enable_thinking

        print('Loading text encoder (Qwen3_5_ForConditionalGeneration)')


        if model_path:
            pretrain_path = model_path
        else:
            KAIROS_HF_CHECKPOINTS_ROOT = os.environ.get('KAIROS_HF_CHECKPOINTS_ROOT','')
            pretrain_path = f'{KAIROS_HF_CHECKPOINTS_ROOT}/Qwen/Qwen3.5-2B'


        print(f'Loading text encoder from {pretrain_path} with dtype {dtype} and device {device}')
        self.kairos_rm_sys_prompt_in_vlm = int(os.environ.get('KAIROS_RM_SYS_PROMPT_IN_VLM','0')) == 1
        self.kairos_drop_img_in_vlm = int(os.environ.get('KAIROS_DROP_IMG_IN_VLM','0')) == 1

        print('RNV: kairos_rm_sys_prompt_in_vlm: {}'.format(self.kairos_rm_sys_prompt_in_vlm))
        print('RNV: kairos_drop_img_in_vlm: {}'.format(self.kairos_drop_img_in_vlm))

        self.text_encoder = Qwen3_5ForConditionalGeneration.from_pretrained(pretrain_path, dtype=dtype)
        print('Loading text tokenizer (Qwen3_5Tokenizer)')
        self.tokenizer = AutoTokenizer.from_pretrained(pretrain_path)

        # self.text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(f'{KAIROS_HF_CHECKPOINTS_ROOT}/Qwen/Qwen-Image/text_encoder')
        # print('Loading text tokenizer (Qwen2Tokenizer)')
        # self.tokenizer = Qwen2Tokenizer.from_pretrained(f'{KAIROS_HF_CHECKPOINTS_ROOT}/Qwen/Qwen-Image/tokenizer')
        # self.text_encoder.to(device=device, dtype=dtype)

        # for vision-language embed || max_pixels is setting at processor init
        self.processor = AutoProcessor.from_pretrained(pretrain_path, max_pixels=max_pixels)
        self.processor.tokenizer.padding_side = "right"

        if system_prompt:
            self.system_prompt = system_prompt
        else:
            self.system_prompt = (
                "Describe the video by detailing the following aspects: "
                "1. The main content and theme of the video. "
                "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. "
                "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. "
                "4. background environment, light, style and atmosphere. "
                "5. camera angles, movements, and transitions used in the video:"
            )
        
        if torch.distributed.get_rank() == 0:
            print('TEXT_ENCODER-setting|| pretrain_path:  {}'.format(pretrain_path))
            print('TEXT_ENCODER-setting|| prompt_template_encode_start_idx: {}'.format(self.prompt_template_encode_start_idx))
            print('TEXT_ENCODER-setting|| prompt_template_encode_post_len: {}'.format(self.prompt_template_encode_post_len))
            print('TEXT_ENCODER-setting|| system_prompt: {}'.format(self.system_prompt))
            print('TEXT_ENCODER-setting|| tokenizer_max_length: {}'.format(self.tokenizer_max_length))
            print('TEXT_ENCODER-setting|| enable_thinking: {}'.format(self.enable_thinking))
            print('TEXT_ENCODER-setting|| kairos_rm_sys_prompt_in_vlm: {}'.format(self.kairos_rm_sys_prompt_in_vlm))
            print('TEXT_ENCODER-setting|| kairos_drop_img_in_vlm: {}'.format(self.kairos_drop_img_in_vlm))
            print('TEXT_ENCODER-setting|| max_pixels: {}'.format(self.max_pixels))
            print('TEXT_ENCODER-setting|| dtype: {}'.format(dtype))
            print('TEXT_ENCODER-setting|| device: {}'.format(device))

    def _apply_chat_template(self, messages):
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if self.enable_thinking is not None:
            kwargs["enable_thinking"] = bool(self.enable_thinking)
        return self.processor.apply_chat_template(messages, **kwargs)

    def _encode_single_qwen_prompt(self, prompt, image, device, dtype):
        if prompt is None or not str(prompt).strip():
            prompt = ' '
        if image is not None:
            user_content = [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ]
        else:
            user_content = [
                {"type": "text", "text": prompt},
            ]

        if self.kairos_rm_sys_prompt_in_vlm:
            messages = [{"role": "user", "content": user_content}]
        else:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ]

        chat_text = self._apply_chat_template(messages)
        proc_images = [image] if image is not None else None
        model_inputs = self.processor(
            text=[chat_text],
            images=proc_images,
            padding=True,
            truncation=True,
            max_length=self.tokenizer_max_length,
            return_tensors="pt",
            images_kwargs=dict(max_pixels=448 * 448, do_resize=True),
        )
        model_inputs = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in model_inputs.items()
        }
        out = self.text_encoder(**model_inputs, output_hidden_states=True)
        hidden_states = out.hidden_states[-1]
        input_ids = model_inputs["input_ids"]
        attn_mask = model_inputs.get(
            "attention_mask", torch.ones_like(input_ids, dtype=torch.long)
        )
        valid_len = int(attn_mask[0].sum().item())
        start = self.prompt_template_encode_start_idx
        h = hidden_states[0, start:valid_len, :]
        m = torch.ones((h.shape[0],), device=device, dtype=torch.bool)
        return h, m

    def _get_qwen_prompt_embeds(
        self,
        prompt: Union[str, List[str]],
        images: Optional[Union[Any, List[Any]]] = None,  # PIL.Image / np.ndarray / torch.Tensor are OK
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """
        Returns:
            prompt_embeds: [B, L, D]  (only prompt-text token span, padded)
            encoder_attention_mask: [B, L] bool
        """
        # Move model (you may prefer doing this once in __init__ for performance)
        device = device or torch.device("cuda")
        dtype = dtype or self.text_encoder.dtype
        self.text_encoder.to(device=device, dtype=dtype)

        # Normalize batch
        if isinstance(prompt, str):
            prompt_list = [prompt]
        else:
            prompt_list = prompt
        bsz = len(prompt_list)

        # Normalize images
        if images is None:
            images_list = [None] * bsz
        else:
            if isinstance(images, list):
                images_list = images
            else:
                images_list = [images]
            if len(images_list) != bsz:
                raise ValueError(f"len(images)={len(images_list)} must match len(prompt)={bsz}")

        has_image = [img is not None for img in images_list]
        if any(has_image):
            prompt_h_list = []
            prompt_m_list = []
            for p, img in zip(prompt_list, images_list):
                h, m = self._encode_single_qwen_prompt(p, img, device, dtype)
                prompt_h_list.append(h)
                prompt_m_list.append(m)
            max_L = max(h.shape[0] for h in prompt_h_list) if bsz > 0 else 0
            if max_L == 0:
                D = self.text_encoder.config.hidden_size
                prompt_embeds = torch.zeros((bsz, 1, D), device=device, dtype=dtype)
                encoder_attention_mask = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
                return prompt_embeds, encoder_attention_mask
            D = prompt_h_list[0].shape[-1]
            prompt_embeds = torch.zeros((bsz, max_L, D), device=device, dtype=dtype)
            encoder_attention_mask = torch.zeros((bsz, max_L), device=device, dtype=torch.bool)
            for i, (h, m) in enumerate(zip(prompt_h_list, prompt_m_list)):
                L = h.shape[0]
                prompt_embeds[i, :L] = h
                encoder_attention_mask[i, :L] = m
            return prompt_embeds.to(dtype=dtype), encoder_attention_mask

        chat_texts = []
        for p, img in zip(prompt_list, images_list):
            if p is None or not str(p).strip():
                p = ' '
            if img is not None:
                user_content = [
                    {"type": "image"},
                    {"type": "text", "text": p},
                ]
            else:
                user_content = [
                    {"type": "text", "text": p},
                ]

            if self.kairos_rm_sys_prompt_in_vlm:
                messages = [{"role": "user", "content": user_content}]
            else:
                messages = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_content},
                ]

            chat_texts.append(self._apply_chat_template(messages))

        model_inputs = self.processor(
            text=chat_texts,
            images=None,
            padding=True,
            truncation=True,
            max_length=self.tokenizer_max_length,
            return_tensors="pt",
            images_kwargs=dict(max_pixels=448 * 448, do_resize=True),
        )

        # Qwen2.5 patch_size= 14 || Qwen3.5 patch_size= 16
        # pixel_values: [N, D] N = H-patches * W-patches -> resize to [H-patches * patch-size,  W-patches * patch-size]

        # The processor returns different keys depending on whether images exist
        model_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in model_inputs.items()}

        out = self.text_encoder(
            **model_inputs,
            output_hidden_states=True,
        )
        hidden_states = out.hidden_states[-1]  # [B, N, D]
        input_ids = model_inputs["input_ids"]  # [B, N]
        attn_mask = model_inputs.get("attention_mask", torch.ones_like(input_ids, dtype=torch.long))

        # Slice hidden states for prompt span only, then pad to max prompt length in batch
        prompt_h_list = []
        prompt_m_list = []
        for i in range(bsz):
            # Valid token count from attention mask
            valid_len = int(attn_mask[i].sum().item())
            ids_i = input_ids[i, :valid_len].detach().cpu()

            start = self.prompt_template_encode_start_idx
            end = valid_len

            h = hidden_states[i, start:end, :]  # [Li, D]
            m = torch.ones((h.shape[0],), device=device, dtype=torch.bool)

            prompt_h_list.append(h)
            prompt_m_list.append(m)

        max_L = max(h.shape[0] for h in prompt_h_list) if bsz > 0 else 0
        if max_L == 0:
            # Degenerate fallback (shouldn’t happen unless everything got truncated away)
            D = hidden_states.shape[-1]
            prompt_embeds = hidden_states.new_zeros((bsz, 1, D))
            encoder_attention_mask = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            return prompt_embeds.to(dtype=dtype), encoder_attention_mask

        D = hidden_states.shape[-1]
        prompt_embeds = hidden_states.new_zeros((bsz, max_L, D))
        encoder_attention_mask = torch.zeros((bsz, max_L), device=device, dtype=torch.bool)

        for i, (h, m) in enumerate(zip(prompt_h_list, prompt_m_list)):
            L = h.shape[0]
            prompt_embeds[i, :L] = h
            encoder_attention_mask[i, :L] = m

        return prompt_embeds.to(dtype=dtype), encoder_attention_mask

    def encode_prompt(self, prompt, images=None, positive=True, device='cuda'):
        # if not positive:
        #     print('Warning: positive is False but the relative code is not implemented.')

        if self.kairos_drop_img_in_vlm:
            _images = None
        else:
            _images = images

        embeds, attention_mask = self._get_qwen_prompt_embeds(
            prompt=prompt, 
            images=_images, 
            device=device
        )
        if embeds.shape[0] == 1:
            attention_mask = None
        return embeds, attention_mask

