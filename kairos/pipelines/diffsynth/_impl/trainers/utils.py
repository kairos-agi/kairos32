import imageio, os, torch, warnings, torchvision, argparse, json
import torch.distributed as dist
from ..utils import ModelConfig
from ..models.utils import load_state_dict
from ..wam_checkpoint_meta import save_safetensors
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image
import pandas as pd
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs


def _split_param_for_rank(param_flat: torch.Tensor, global_rank: int, world_size: int) -> torch.Tensor:
    """Split a flattened parameter across ranks (same rule as model_sharding)."""
    padding_size = (world_size - param_flat.numel() % world_size) % world_size
    if padding_size > 0:
        param_flat = torch.nn.functional.pad(param_flat.view(-1), [0, padding_size])
    else:
        param_flat = param_flat.view(-1)
    return param_flat.split(param_flat.numel() // world_size)[global_rank]


def get_model_sharding_helpers():
    """Only borrow distributed parameter sharding helpers."""
    raise NotImplementedError('sharded (ZeRO-3) EMA is not part of this release')
    return model_sharding, model_gathering, record_model_param_shape


def setup_sharded_ema_model(train_model: torch.nn.Module, device):
    """Create an EMA model on GPU and shard it across ranks."""
    from copy import deepcopy

    model_sharding, _, record_model_param_shape = get_model_sharding_helpers()
    ema_model = deepcopy(train_model).to(device)
    ema_model.eval()
    ema_shape_dict = record_model_param_shape(ema_model)
    model_sharding(ema_model)
    return ema_model, ema_shape_dict


def load_full_state_dict_into_sharded_model(
    sharded_model: torch.nn.Module,
    full_state_dict: dict,
    remove_prefix: str = None,
):
    """Load a full checkpoint into a model that is sharded with model_sharding."""
    if full_state_dict is None:
        return
    global_rank = dist.get_rank()
    world_size = dist.get_world_size()
    for name, param in sharded_model.named_parameters():
        if not param.requires_grad:
            continue
        key = name
        if remove_prefix is not None and key.startswith(remove_prefix):
            key = key[len(remove_prefix):]
        if key not in full_state_dict:
            continue
        shard = _split_param_for_rank(
            full_state_dict[key].detach().float().view(-1),
            global_rank,
            world_size,
        )
        param.data.copy_(shard.to(device=param.device, dtype=param.dtype))


@torch.no_grad()
def update_sharded_ema(ema_model: torch.nn.Module, train_model: torch.nn.Module, decay: float = 0.9999):
    """
    Update sharded EMA parameters from the training model.
    Training model weights are expected to be replicated on each rank (e.g. DeepSpeed ZeRO-1/2).
    """
    global_rank = dist.get_rank()
    world_size = dist.get_world_size()
    one_minus = 1.0 - decay
    ema_params = dict(ema_model.named_parameters())
    for name, src_param in train_model.named_parameters():
        if not src_param.requires_grad:
            continue
        ema_param = ema_params.get(name)
        if ema_param is None or not ema_param.requires_grad:
            continue
        shard = _split_param_for_rank(src_param.data.detach(), global_rank, world_size)
        shard = shard.to(device=ema_param.device, dtype=ema_param.dtype)
        ema_param.data.mul_(decay).add_(shard, alpha=one_minus)


def save_sharded_ema_checkpoint(
    ema_model: torch.nn.Module,
    ema_shape_dict: dict,
    save_path: str,
    accelerator: Accelerator,
    remove_prefix: str = None,
    state_dict_converter=lambda x: x,
):
    """Gather sharded EMA weights on rank0 and save as safetensors."""
    model_sharding, model_gathering, _ = get_model_sharding_helpers()
    model_gathering(ema_model, ema_shape_dict)
    if accelerator.is_main_process:
        ema_state_dict = ema_model.export_trainable_state_dict(
            ema_model.state_dict(),
            remove_prefix=remove_prefix,
        )
        ema_state_dict = state_dict_converter(ema_state_dict)
        save_safetensors(accelerator, ema_state_dict, save_path)
        print(f'Saved EMA checkpoint {save_path}')
        model_sharding(ema_model)
    accelerator.wait_for_everyone()



class ImageDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path=None, metadata_path=None,
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
        data_file_keys=("image",),
        image_file_extension=("jpg", "jpeg", "png", "webp"),
        repeat=1,
        args=None,
    ):
        if args is not None:
            base_path = args.dataset_base_path
            metadata_path = args.dataset_metadata_path
            height = args.height
            width = args.width
            max_pixels = args.max_pixels
            data_file_keys = args.data_file_keys.split(",")
            repeat = args.dataset_repeat
            
        self.base_path = base_path
        self.max_pixels = max_pixels
        self.height = height
        self.width = width
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor
        self.data_file_keys = data_file_keys
        self.image_file_extension = image_file_extension
        self.repeat = repeat

        if height is not None and width is not None:
            print("Height and width are fixed. Setting `dynamic_resolution` to False.")
            self.dynamic_resolution = False
        elif height is None and width is None:
            print("Height and width are none. Setting `dynamic_resolution` to True.")
            self.dynamic_resolution = True
            
        if metadata_path is None:
            print("No metadata. Trying to generate it.")
            metadata = self.generate_metadata(base_path)
            print(f"{len(metadata)} lines in metadata.")
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]
        elif metadata_path.endswith(".json"):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.data = metadata
        elif metadata_path.endswith(".jsonl"):
            metadata = []
            with open(metadata_path, 'r') as f:
                for line in tqdm(f):
                    metadata.append(json.loads(line.strip()))
            self.data = metadata
        else:
            metadata = pd.read_csv(metadata_path)
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]


    def generate_metadata(self, folder):
        image_list, prompt_list = [], []
        file_set = set(os.listdir(folder))
        for file_name in file_set:
            if "." not in file_name:
                continue
            file_ext_name = file_name.split(".")[-1].lower()
            file_base_name = file_name[:-len(file_ext_name)-1]
            if file_ext_name not in self.image_file_extension:
                continue
            prompt_file_name = file_base_name + ".txt"
            if prompt_file_name not in file_set:
                continue
            with open(os.path.join(folder, prompt_file_name), "r", encoding="utf-8") as f:
                prompt = f.read().strip()
            image_list.append(file_name)
            prompt_list.append(prompt)
        metadata = pd.DataFrame()
        metadata["image"] = image_list
        metadata["prompt"] = prompt_list
        return metadata
    
    
    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image
    
    
    def get_height_width(self, image):
        if self.dynamic_resolution:
            width, height = image.size
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width
    
    
    def load_image(self, file_path):
        image = Image.open(file_path).convert("RGB")
        image = self.crop_and_resize(image, *self.get_height_width(image))
        return image
    
    
    def load_data(self, file_path):
        return self.load_image(file_path)


    def __getitem__(self, data_id):
        data = self.data[data_id % len(self.data)].copy()
        for key in self.data_file_keys:
            if key in data:
                if isinstance(data[key], list):
                    path = [os.path.join(self.base_path, p) for p in data[key]]
                    data[key] = [self.load_data(p) for p in path]
                else:
                    path = os.path.join(self.base_path, data[key])
                    data[key] = self.load_data(path)
                if data[key] is None:
                    warnings.warn(f"cannot load file {data[key]}.")
                    return None
        return data
    

    def __len__(self):
        return len(self.data) * self.repeat



class VideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path=None, metadata_path=None,
        num_frames=81,
        time_division_factor=4, time_division_remainder=1,
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
        data_file_keys=("video",),
        image_file_extension=("jpg", "jpeg", "png", "webp"),
        video_file_extension=("mp4", "avi", "mov", "wmv", "mkv", "flv", "webm", "gif"),
        repeat=1,
        args=None,
    ):
        if args is not None:
            base_path = args.dataset_base_path
            metadata_path = args.dataset_metadata_path
            height = args.height
            width = args.width
            max_pixels = args.max_pixels
            num_frames = args.num_frames
            data_file_keys = args.data_file_keys.split(",")
            repeat = args.dataset_repeat
        
        self.base_path = base_path
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        self.max_pixels = max_pixels
        self.height = height
        self.width = width
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor
        self.data_file_keys = data_file_keys
        self.image_file_extension = image_file_extension
        self.video_file_extension = video_file_extension
        self.repeat = repeat
        
        if height is not None and width is not None:
            print("Height and width are fixed. Setting `dynamic_resolution` to False.")
            self.dynamic_resolution = False
        elif height is None and width is None:
            print("Height and width are none. Setting `dynamic_resolution` to True.")
            self.dynamic_resolution = True
            
        if metadata_path is None:
            print("No metadata. Trying to generate it.")
            metadata = self.generate_metadata(base_path)
            print(f"{len(metadata)} lines in metadata.")
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]
        elif metadata_path.endswith(".json"):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.data = metadata
        else:
            metadata = pd.read_csv(metadata_path)
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]
            
    
    def generate_metadata(self, folder):
        video_list, prompt_list = [], []
        file_set = set(os.listdir(folder))
        for file_name in file_set:
            if "." not in file_name:
                continue
            file_ext_name = file_name.split(".")[-1].lower()
            file_base_name = file_name[:-len(file_ext_name)-1]
            if file_ext_name not in self.image_file_extension and file_ext_name not in self.video_file_extension:
                continue
            prompt_file_name = file_base_name + ".txt"
            if prompt_file_name not in file_set:
                continue
            with open(os.path.join(folder, prompt_file_name), "r", encoding="utf-8") as f:
                prompt = f.read().strip()
            video_list.append(file_name)
            prompt_list.append(prompt)
        metadata = pd.DataFrame()
        metadata["video"] = video_list
        metadata["prompt"] = prompt_list
        return metadata
        
        
    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image
    
    
    def get_height_width(self, image):
        if self.dynamic_resolution:
            width, height = image.size
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width
    
    
    def get_num_frames(self, reader):
        num_frames = self.num_frames
        if int(reader.count_frames()) < num_frames:
            num_frames = int(reader.count_frames())
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames
    
    def _load_gif(self, file_path):
        gif_img = Image.open(file_path)
        frame_count = 0
        delays, frames = [], []
        while True:
            delay = gif_img.info.get('duration', 100) # ms
            delays.append(delay)
            rgb_frame = gif_img.convert("RGB")   
            croped_frame = self.crop_and_resize(rgb_frame, *self.get_height_width(rgb_frame))
            frames.append(croped_frame)             
            frame_count += 1
            try:
                gif_img.seek(frame_count)
            except:
                break
        # delays canbe used to calculate framerates
        # i guess it is better to sample images with stable interval,
        # and using minimal_interval as the interval, 
        # and framerate = 1000 / minimal_interval
        if any((delays[0] != i) for i in delays):
            minimal_interval = min([i for i in delays if i > 0])
            # make a ((start,end),frameid) struct
            start_end_idx_map = [((sum(delays[:i]), sum(delays[:i+1])), i) for i in range(len(delays))]
            _frames = []
            # according gemini-code-assist, make it more efficient to locate
            # where to sample the frame
            last_match = 0
            for i in range(sum(delays) // minimal_interval):
                current_time = minimal_interval * i
                for idx, ((start, end), frame_idx) in enumerate(start_end_idx_map[last_match:]):
                    if start <= current_time < end:
                        _frames.append(frames[frame_idx])
                        last_match = idx + last_match
                        break
            frames = _frames
        num_frames = len(frames)
        if num_frames > self.num_frames:
            num_frames = self.num_frames
        else:
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        frames = frames[:num_frames]
        return frames
    
    def load_video(self, file_path):
        if file_path.lower().endswith(".gif"):
            return self._load_gif(file_path)
        reader = imageio.get_reader(file_path)
        num_frames = self.get_num_frames(reader)
        frames = []
        for frame_id in range(num_frames):
            frame = reader.get_data(frame_id)
            frame = Image.fromarray(frame)
            frame = self.crop_and_resize(frame, *self.get_height_width(frame))
            frames.append(frame)
        reader.close()
        return frames
    
    
    def load_image(self, file_path):
        image = Image.open(file_path).convert("RGB")
        image = self.crop_and_resize(image, *self.get_height_width(image))
        frames = [image]
        return frames
    
    
    def is_image(self, file_path):
        file_ext_name = file_path.split(".")[-1]
        return file_ext_name.lower() in self.image_file_extension
    
    
    def is_video(self, file_path):
        file_ext_name = file_path.split(".")[-1]
        return file_ext_name.lower() in self.video_file_extension
    
    
    def load_data(self, file_path):
        if self.is_image(file_path):
            return self.load_image(file_path)
        elif self.is_video(file_path):
            return self.load_video(file_path)
        else:
            return None


    def __getitem__(self, data_id):
        data = self.data[data_id % len(self.data)].copy()
        for key in self.data_file_keys:
            if key in data:
                path = os.path.join(self.base_path, data[key])
                data[key] = self.load_data(path)
                if data[key] is None:
                    warnings.warn(f"cannot load file {data[key]}.")
                    return None
        return data
    

    def __len__(self):
        return len(self.data) * self.repeat



class DiffusionTrainingModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
        
    def to(self, *args, **kwargs):
        for name, model in self.named_children():
            model.to(*args, **kwargs)
        return self
        
        
    def trainable_modules(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.parameters())
        return trainable_modules
    
    
    def trainable_param_names(self):
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.named_parameters()))
        trainable_param_names = set([named_param[0] for named_param in trainable_param_names])
        return trainable_param_names
    
    
    def add_lora_to_model(self, model, target_modules, lora_rank, lora_alpha=None, upcast_dtype=None):
        if lora_alpha is None:
            lora_alpha = lora_rank
        lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=target_modules)
        model = inject_adapter_in_model(lora_config, model)
        if upcast_dtype is not None:
            for param in model.parameters():
                if param.requires_grad:
                    param.data = param.to(upcast_dtype)
        return model


    def mapping_lora_state_dict(self, state_dict):
        new_state_dict = {}
        for key, value in state_dict.items():
            if "lora_A.weight" in key or "lora_B.weight" in key:
                new_key = key.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight")
                new_state_dict[new_key] = value
            elif "lora_A.default.weight" in key or "lora_B.default.weight" in key:
                new_state_dict[key] = value
        return new_state_dict


    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        trainable_param_names = self.trainable_param_names()
        state_dict = {name: param for name, param in state_dict.items() if name in trainable_param_names}
        if remove_prefix is not None:
            state_dict_ = {}
            for name, param in state_dict.items():
                if name.startswith(remove_prefix):
                    name = name[len(remove_prefix):]
                state_dict_[name] = param
            state_dict = state_dict_
        return state_dict
    
    
    def transfer_data_to_device(self, data, device, torch_float_dtype=None):
        for key in data:
            if isinstance(data[key], torch.Tensor):
                data[key] = data[key].to(device)
                if torch_float_dtype is not None and data[key].dtype in [torch.float, torch.float16, torch.bfloat16]:
                    data[key] = data[key].to(torch_float_dtype)
        return data
    
    
    def parse_model_configs(self, model_paths, model_id_with_origin_paths, enable_fp8_training=False):
        offload_dtype = torch.float8_e4m3fn if enable_fp8_training else None
        model_configs = []
        if model_paths is not None:
            model_paths = json.loads(model_paths)
            model_configs += [ModelConfig(path=path, offload_dtype=offload_dtype) for path in model_paths]
        if model_id_with_origin_paths is not None:
            model_id_with_origin_paths = model_id_with_origin_paths.split(",")
            model_configs += [ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1], offload_dtype=offload_dtype) for i in model_id_with_origin_paths]
        return model_configs
    
    
    def switch_pipe_to_training_mode(
        self,
        pipe,
        trainable_models,
        trainable_keys,
        lora_base_model, lora_target_modules, lora_rank, lora_checkpoint=None,lora_alpha=None,
        enable_fp8_training=False,
        unfreeze_keys_after_lora=None,
    ):
        # Scheduler
        # pipe.scheduler.set_timesteps(1000, training=True)
        
        # Freeze untrainable models
        pipe.freeze_except([] if trainable_models is None else trainable_models.split(","))
        # then freeze the parameters by keys in model
        if trainable_keys is not None:
            pipe.freeze_except_keywords(trainable_keys.split(','))
            
        # Enable FP8 if pipeline supports
        if enable_fp8_training and hasattr(pipe, "_enable_fp8_lora_training"):
            pipe._enable_fp8_lora_training(torch.float8_e4m3fn)
        
        # Add LoRA to the base models
        if lora_base_model is not None:
            model = self.add_lora_to_model(
                getattr(pipe, lora_base_model),
                target_modules=lora_target_modules.split(","),
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                upcast_dtype=pipe.torch_dtype,
            )
            if lora_checkpoint is not None:
                state_dict = load_state_dict(lora_checkpoint)
                state_dict = self.mapping_lora_state_dict(state_dict)
                load_result = model.load_state_dict(state_dict, strict=False)
                print(f"LoRA checkpoint loaded: {lora_checkpoint}, total {len(state_dict)} keys")
                if len(load_result[1]) > 0:
                    print(f"Warning, LoRA key mismatch! Unexpected keys in LoRA checkpoint: {load_result[1]}")
            setattr(pipe, lora_base_model, model)

            
            if unfreeze_keys_after_lora is not None:
                unfreeze_keys_after_lora_list = unfreeze_keys_after_lora.split(',')
                for name, param in pipe.named_parameters():
                    if any(k in name for k in unfreeze_keys_after_lora_list):
                        param.requires_grad = True
                        print(f'unfreeze after lora: {name}')

def get_exported_trainable_state_dict(accelerator, model, model_logger):
    """Gather trainable weights (same format as checkpoint save)."""
    is_zero3 = model.zero3_training
    if is_zero3:
        state_dict = accelerator.get_state_dict(model.pipe)
        unwrapped = accelerator.unwrap_model(model.pipe)
    else:
        state_dict = accelerator.get_state_dict(model)
        unwrapped = accelerator.unwrap_model(model)
    state_dict = unwrapped.export_trainable_state_dict(
        state_dict, remove_prefix=model_logger.remove_prefix_in_ckpt
    )
    state_dict = model_logger.state_dict_converter(state_dict)
    return state_dict


def init_ema_state_dict_from_model(accelerator, model, model_logger):
    """Initialize EMA weights from the current training model.

    NOTE: For very large models, avoid `accelerator.get_state_dict(...)` which may
    trigger expensive gathering and GPU memory spikes. Here we build EMA weights
    directly from the (replicated) model parameters on rank0.
    """
    unwrapped = accelerator.unwrap_model(model.pipe) if model.zero3_training else accelerator.unwrap_model(model)
    remove_prefix = model_logger.remove_prefix_in_ckpt

    ema_state_dict = {}
    for name, p in unwrapped.named_parameters():
        if not p.requires_grad:
            continue
        key = name
        if remove_prefix is not None and key.startswith(remove_prefix):
            key = key[len(remove_prefix):]
        ema_state_dict[key] = p.detach().float().cpu().clone()
    ema_state_dict = model_logger.state_dict_converter(ema_state_dict)
    return ema_state_dict


def load_ema_state_dict(ema_path):
    from ..models.utils import load_state_dict_from_safetensors

    if not os.path.isfile(ema_path):
        return None
    state_dict = load_state_dict_from_safetensors(ema_path, torch_dtype=torch.float32, device="cpu")
    return {name: param.clone() for name, param in state_dict.items()}


@torch.no_grad()
def update_ema_state_dict(ema_state_dict, model_state_dict, decay=0.9999):
    """EMA update: ema = decay * ema + (1 - decay) * model."""
    for name, param in model_state_dict.items():
        param_f32 = param.detach().float().cpu()
        if name not in ema_state_dict:
            ema_state_dict[name] = param_f32.clone()
        else:
            ema_state_dict[name].mul_(decay).add_(param_f32, alpha=1 - decay)


@torch.no_grad()
def update_ema_state_dict_from_model_params(accelerator, model, model_logger, ema_state_dict, decay=0.9999):
    """Update EMA directly from model parameters (rank0 only).

    This avoids `accelerator.get_state_dict`, preventing GPU OOM when models are huge.
    Assumes parameters are replicated on rank0 (typical for ZeRO-1/2 or DDP).
    """
    unwrapped = accelerator.unwrap_model(model.pipe) if model.zero3_training else accelerator.unwrap_model(model)
    remove_prefix = model_logger.remove_prefix_in_ckpt
    one_minus = 1.0 - decay

    for name, p in unwrapped.named_parameters():
        if not p.requires_grad:
            continue
        key = name
        if remove_prefix is not None and key.startswith(remove_prefix):
            key = key[len(remove_prefix):]

        v = p.detach().float().cpu()
        if key not in ema_state_dict:
            ema_state_dict[key] = v.clone()
        else:
            ema_state_dict[key].mul_(decay).add_(v, alpha=one_minus)


class ModelLogger:
    def __init__(
        self,
        output_path,
        remove_prefix_in_ckpt=None,
        state_dict_converter=lambda x: x,
        use_ema: bool = False,
        ema_decay: float = 0.999,
        ema_update_step: int = 1,
    ):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0
        # ZeRO-3 fallback: CPU state dict.
        self.ema_state_dict = None
        # Default: EMA nn.Module on GPU, sharded across ranks.
        self.ema_model = None
        self.ema_model_shape_dict = None

        # EMA
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.ema_update_step = ema_update_step
        self._ema_params: dict | None = None  # {name: tensor(fp32)} EMA weights

    # ------------------------------------------------------------------
    # EMA helpers
    # ------------------------------------------------------------------

    def _get_trainable_named_params(self, model):
        """Named trainable parameters of the model (unwrapped, frozen ones excluded)."""
        unwrapped = model.module if hasattr(model, 'module') else model
        if hasattr(unwrapped, 'trainable_modules'):
            # DiffusionTrainingModule.trainable_modules() returns an iterable of parameters
            # but we need names, so filter named_parameters
            trainable_params_set = {id(p) for p in unwrapped.trainable_modules()}
            return {
                n: p
                for n, p in unwrapped.named_parameters()
                if id(p) in trainable_params_set
            }
        return dict(unwrapped.named_parameters())

    def init_ema(self, model):
        """Call once at the start (or after resuming): EMA = fp32 copy of the current weights."""
        if not self.use_ema:
            return
        named_params = self._get_trainable_named_params(model)
        self._ema_params = {
            n: p.detach().float().clone()
            for n, p in named_params.items()
        }
        print(f"[EMA] Initialized EMA shadow with {len(self._ema_params)} parameters, decay={self.ema_decay}")

    def update_ema(self, model):
        """Update the EMA shadow from the current weights (every ema_update_step steps)."""
        if not self.use_ema or self._ema_params is None:
            return
        named_params = self._get_trainable_named_params(model)
        decay = self.ema_decay
        for name, shadow in self._ema_params.items():
            if name not in named_params:
                continue
            current = named_params[name].detach().float()
            shadow.mul_(decay).add_(current, alpha=1.0 - decay)

    def save_ema(self, accelerator, model, file_name: str):
        """Save the EMA weights as step-N-ema.safetensors."""
        if not self.use_ema or self._ema_params is None:
            return

        accelerator.wait_for_everyone()
        if not accelerator.is_main_process:
            return

        output_path = self.output_path
        os.makedirs(output_path, exist_ok=True)

        # state_dict from the EMA weights (same prefix handling as the normal one)
        unwrapped = accelerator.unwrap_model(model)
        if hasattr(unwrapped, 'zero3_training') and unwrapped.zero3_training:
            unwrapped = accelerator.unwrap_model(model.pipe)

        ema_state_dict = {}
        for name, shadow_fp32 in self._ema_params.items():
            # original dtype of the parameter
            orig_p = dict(unwrapped.named_parameters()).get(name)
            tgt_dtype = orig_p.dtype if orig_p is not None else torch.float32
            ema_state_dict[name] = shadow_fp32.to(dtype=tgt_dtype)

        # apply remove_prefix and state_dict_converter
        if self.remove_prefix_in_ckpt:
            prefix = self.remove_prefix_in_ckpt
            ema_state_dict = {
                (k[len(prefix):] if k.startswith(prefix) else k): v
                for k, v in ema_state_dict.items()
            }
        ema_state_dict = self.state_dict_converter(ema_state_dict)

        ema_file_name = file_name.replace('.safetensors', '-ema.safetensors')
        path = os.path.join(output_path, ema_file_name)
        save_safetensors(accelerator, ema_state_dict, path)
        print(f'[EMA] Saved EMA checkpoint {path}')

    # ------------------------------------------------------------------

    def on_step_end(self, accelerator, model, save_steps=None, save_steps_opt=None):
        self.num_steps += 1

        # update the EMA (every ema_update_step synchronized steps)
        if (
            self.use_ema
            and self._ema_params is not None
            and self.ema_update_step > 0
            and self.num_steps % self.ema_update_step == 0
        ):
            self.update_ema(model)

        # try save opt first
        if save_steps_opt is not None and self.num_steps % save_steps_opt == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
            self.save_ema(accelerator, model, f"step-{self.num_steps}.safetensors")
        elif save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors", save_opt=False)
            self.save_ema(accelerator, model, f"step-{self.num_steps}.safetensors")


    def on_epoch_end(self, accelerator, model, epoch_id):
        return
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)


    def on_training_end(self, accelerator, model, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
            self.save_ema(accelerator, model, f"step-{self.num_steps}.safetensors")


    def save_model(self, accelerator, model, file_name, save_opt=True):
        # # check free space first
        # accelerator.wait_for_everyone()
        # free_gb = free / (1024 ** 3)
        # if free_gb < 300:
        #     print(f'No enough space left ({free_gb:.1f} GB) on the disk, temporally save to {output_path}.')
        # else:
        #     output_path = self.output_path
        output_path = self.output_path
        os.makedirs(output_path, exist_ok=True)
        if save_opt:
            accelerator.save_state(output_dir=os.path.join(output_path, file_name.replace('.safetensors', '')))
        
        accelerator.wait_for_everyone()

        is_zero3 = model.zero3_training

        if is_zero3:
            state_dict = accelerator.get_state_dict(model.pipe)

        if accelerator.is_main_process:
            
            if not is_zero3:
                state_dict = accelerator.get_state_dict(model)
                state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            else:
                state_dict = accelerator.unwrap_model(model.pipe).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)

            state_dict = self.state_dict_converter(state_dict)
            path = os.path.join(output_path, file_name)
            save_safetensors(accelerator, state_dict, path)
            print(f'Saved checkpoint {path}')

        # Save EMA.
        #
        # Priority:
        # 1) ema_model (GPU sharded, gathered on rank0 for saving)
        # 2) ema_state_dict (CPU dict fallback)
        if self.ema_model is not None:
            if self.ema_model_shape_dict is None:
                raise ValueError("ema_model_shape_dict is required when saving ema_model.")
            ema_path = os.path.join(output_path, file_name.replace('.safetensors', '-ema.safetensors'))
            save_sharded_ema_checkpoint(
                self.ema_model,
                self.ema_model_shape_dict,
                ema_path,
                accelerator,
                remove_prefix=self.remove_prefix_in_ckpt,
                state_dict_converter=self.state_dict_converter,
            )
        elif self.ema_state_dict is not None and accelerator.is_main_process:
            ema_path = os.path.join(output_path, file_name.replace('.safetensors', '-ema.safetensors'))
            save_safetensors(accelerator, self.ema_state_dict, ema_path)
            print(f'Saved EMA checkpoint {ema_path}')


def launch_training_task(
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 8,
    save_steps: int = None,
    num_epochs: int = 1,
    gradient_accumulation_steps: int = 1,
    find_unused_parameters: bool = False,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        gradient_accumulation_steps = args.gradient_accumulation_steps
        find_unused_parameters = args.find_unused_parameters
    
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=find_unused_parameters)],
    )
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                model_logger.on_step_end(accelerator, model, save_steps)
                scheduler.step()
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, save_steps)


def launch_data_process_task(
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    accelerator = Accelerator()
    model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in tqdm(enumerate(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data, return_inputs=True)
                torch.save(data, save_path)



def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--max_pixels", type=int, default=1280*720, help="Maximum number of pixels per frame, used for dynamic resolution..")
    parser.add_argument("--height", type=int, default=None, help="Height of images or videos. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--width", type=int, default=None, help="Width of images or videos. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames per video. Frames are sampled from the video prefix.")
    parser.add_argument("--data_file_keys", type=str, default="image,video", help="Data file keys in the metadata. Comma-separated.")
    parser.add_argument("--dataset_repeat", type=int, default=1, help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt", type=str, default="pipe.dit.", help="Remove prefix in ckpt.")
    parser.add_argument("--trainable_models", type=str, default=None, help="Models to train, e.g., dit, vae, text_encoder.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument("--lora_target_modules", type=str, default="q,k,v,o,ffn.0,ffn.2", help="Which layers LoRA is added to.")
    parser.add_argument("--lora_rank", type=int, default=32, help="Rank of LoRA.")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to the LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint.")
    parser.add_argument("--extra_inputs", default=None, help="Additional model inputs, comma-separated.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true", help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--find_unused_parameters", default=False, action="store_true", help="Whether to find unused parameters in DDP.")
    parser.add_argument("--save_steps", type=int, default=None, help="Number of checkpoint saving invervals. If None, checkpoints will be saved every epoch.")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for data loading.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    return parser



def flux_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--max_pixels", type=int, default=1024*1024, help="Maximum number of pixels per frame, used for dynamic resolution..")
    parser.add_argument("--height", type=int, default=None, help="Height of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--width", type=int, default=None, help="Width of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--data_file_keys", type=str, default="image", help="Data file keys in the metadata. Comma-separated.")
    parser.add_argument("--dataset_repeat", type=int, default=1, help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt", type=str, default="pipe.dit.", help="Remove prefix in ckpt.")
    parser.add_argument("--trainable_models", type=str, default=None, help="Models to train, e.g., dit, vae, text_encoder.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument("--lora_target_modules", type=str, default="q,k,v,o,ffn.0,ffn.2", help="Which layers LoRA is added to.")
    parser.add_argument("--lora_rank", type=int, default=32, help="Rank of LoRA.")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to the LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint.")
    parser.add_argument("--extra_inputs", default=None, help="Additional model inputs, comma-separated.")
    parser.add_argument("--align_to_opensource_format", default=False, action="store_true", help="Whether to align the lora format to opensource format. Only for DiT's LoRA.")
    parser.add_argument("--use_gradient_checkpointing", default=False, action="store_true", help="Whether to use gradient checkpointing.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true", help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--find_unused_parameters", default=False, action="store_true", help="Whether to find unused parameters in DDP.")
    parser.add_argument("--save_steps", type=int, default=None, help="Number of checkpoint saving invervals. If None, checkpoints will be saved every epoch.")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for data loading.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    return parser



def qwen_image_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--max_pixels", type=int, default=1024*1024, help="Maximum number of pixels per frame, used for dynamic resolution..")
    parser.add_argument("--height", type=int, default=None, help="Height of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--width", type=int, default=None, help="Width of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--data_file_keys", type=str, default="image", help="Data file keys in the metadata. Comma-separated.")
    parser.add_argument("--dataset_repeat", type=int, default=1, help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Paths to tokenizer.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt", type=str, default="pipe.dit.", help="Remove prefix in ckpt.")
    parser.add_argument("--trainable_models", type=str, default=None, help="Models to train, e.g., dit, vae, text_encoder.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument("--lora_target_modules", type=str, default="q,k,v,o,ffn.0,ffn.2", help="Which layers LoRA is added to.")
    parser.add_argument("--lora_rank", type=int, default=32, help="Rank of LoRA.")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to the LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint.")
    parser.add_argument("--extra_inputs", default=None, help="Additional model inputs, comma-separated.")
    parser.add_argument("--use_gradient_checkpointing", default=False, action="store_true", help="Whether to use gradient checkpointing.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true", help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--find_unused_parameters", default=False, action="store_true", help="Whether to find unused parameters in DDP.")
    parser.add_argument("--save_steps", type=int, default=None, help="Number of checkpoint saving invervals. If None, checkpoints will be saved every epoch.")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for data loading.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--processor_path", type=str, default=None, help="Path to the processor. If provided, the processor will be used for image editing.")
    parser.add_argument("--enable_fp8_training", default=False, action="store_true", help="Whether to enable FP8 training. Only available for LoRA training on a single GPU.")
    parser.add_argument("--task", type=str, default="sft", required=False, help="Task type.")
    return parser
