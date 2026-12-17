"""Matrix-Game inference with generation and VAE decoding on separate GPUs."""
import copy
import types
import torch
from einops import rearrange
from tqdm import tqdm
from pipeline.causal_inference import cond_current, ZERO_VAE_CACHE

def inference(self, noise: torch.Tensor, conditional_dict, initial_latent=None, return_latents=False, mode='universal', profile=False) -> torch.Tensor | list[torch.Tensor]:
    """Generate video blocks from visual context and controls in conditional_dict.

    Both noise and the optional initial_latent prefix have shape (B, 16, T, H, W).
    Their frame counts may differ, but each must be a multiple of the block size.
    The mode selects the controls for each block. Set profile to print block
    timings and frame rates.

    Return a list of decoded RGB blocks shaped (B, frames, 3, height, width)
    in [-1, 1], excluding the prefix. With return_latents=True, return a single
    tensor shaped (B, 16, prefix_frames + generated_frames, H, W) instead.
    """
    assert noise.shape[1] == 16
    (batch_size, num_channels, num_frames, height, width) = noise.shape
    assert num_frames % self.num_frame_per_block == 0
    num_blocks = num_frames // self.num_frame_per_block
    num_input_frames = initial_latent.shape[2] if initial_latent is not None else 0
    num_output_frames = num_frames + num_input_frames
    output = torch.zeros([batch_size, num_channels, num_output_frames, height, width], device=noise.device, dtype=noise.dtype)
    videos = []
    pending = []
    stream = self._decode_stream
    generator_stream = torch.cuda.current_stream(noise.device)

    def submit(denoised_pred, vae_cache):
        if len(pending) == 2:
            pending.pop(0).synchronize()
            self._decode_sources.pop(0)
        ready = torch.cuda.Event()
        latent = denoised_pred.transpose(1, 2).half().clone()
        ready.record(generator_stream)
        host_latent = latent.cpu().pin_memory()
        with torch.cuda.device(self._decode_device), torch.cuda.stream(stream):
            stream.wait_event(ready)
            latent_remote = host_latent.to(self._decode_device, non_blocking=True)
            (video, vae_cache) = self.vae_decoder(latent_remote, *vae_cache)
            done = torch.cuda.Event()
            done.record(stream)
        self._decode_sources.append(host_latent)
        pending.append(done)
        if self._decode_sync:
            done.synchronize()
        videos.append(video)
        return vae_cache
    vae_cache = copy.deepcopy(ZERO_VAE_CACHE)
    for j in range(len(vae_cache)):
        vae_cache[j] = None
    self.kv_cache1 = self.kv_cache_keyboard = self.kv_cache_mouse = self.crossattn_cache = None
    if self.kv_cache1 is None:
        self._initialize_kv_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        self._initialize_kv_cache_mouse_and_keyboard(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        self._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
    else:
        for block_index in range(self.num_transformer_blocks):
            self.crossattn_cache[block_index]['is_init'] = False
        for block_index in range(len(self.kv_cache1)):
            self.kv_cache1[block_index]['global_end_index'] = torch.tensor([0], dtype=torch.long, device=noise.device)
            self.kv_cache1[block_index]['local_end_index'] = torch.tensor([0], dtype=torch.long, device=noise.device)
            self.kv_cache_mouse[block_index]['global_end_index'] = torch.tensor([0], dtype=torch.long, device=noise.device)
            self.kv_cache_mouse[block_index]['local_end_index'] = torch.tensor([0], dtype=torch.long, device=noise.device)
            self.kv_cache_keyboard[block_index]['global_end_index'] = torch.tensor([0], dtype=torch.long, device=noise.device)
            self.kv_cache_keyboard[block_index]['local_end_index'] = torch.tensor([0], dtype=torch.long, device=noise.device)
    current_start_frame = 0
    if initial_latent is not None:
        timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
        assert num_input_frames % self.num_frame_per_block == 0
        num_input_blocks = num_input_frames // self.num_frame_per_block
        for _ in range(num_input_blocks):
            current_ref_latents = initial_latent[:, :, current_start_frame:current_start_frame + self.num_frame_per_block]
            output[:, :, current_start_frame:current_start_frame + self.num_frame_per_block] = current_ref_latents
            self.generator(noisy_image_or_video=current_ref_latents, conditional_dict=cond_current(conditional_dict, current_start_frame, self.num_frame_per_block, mode=mode), timestep=timestep * 0, kv_cache=self.kv_cache1, kv_cache_mouse=self.kv_cache_mouse, kv_cache_keyboard=self.kv_cache_keyboard, crossattn_cache=self.crossattn_cache, current_start=current_start_frame * self.frame_seq_length)
            current_start_frame += self.num_frame_per_block
    all_num_frames = [self.num_frame_per_block] * num_blocks
    if profile:
        diffusion_start = torch.cuda.Event(enable_timing=True)
        diffusion_end = torch.cuda.Event(enable_timing=True)
    for current_num_frames in tqdm(all_num_frames):
        noisy_input = noise[:, :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]
        if profile:
            torch.cuda.synchronize()
            diffusion_start.record()
        for (index, current_timestep) in enumerate(self.denoising_step_list):
            timestep = torch.ones([batch_size, current_num_frames], device=noise.device, dtype=torch.int64) * current_timestep
            if index < len(self.denoising_step_list) - 1:
                (_, denoised_pred) = self.generator(noisy_image_or_video=noisy_input, conditional_dict=cond_current(conditional_dict, current_start_frame, self.num_frame_per_block, mode=mode), timestep=timestep, kv_cache=self.kv_cache1, kv_cache_mouse=self.kv_cache_mouse, kv_cache_keyboard=self.kv_cache_keyboard, crossattn_cache=self.crossattn_cache, current_start=current_start_frame * self.frame_seq_length)
                next_timestep = self.denoising_step_list[index + 1]
                noisy_input = self.scheduler.add_noise(rearrange(denoised_pred, 'b c f h w -> (b f) c h w'), torch.randn_like(rearrange(denoised_pred, 'b c f h w -> (b f) c h w')), next_timestep * torch.ones([batch_size * current_num_frames], device=noise.device, dtype=torch.long))
                noisy_input = rearrange(noisy_input, '(b f) c h w -> b c f h w', b=denoised_pred.shape[0])
            else:
                (_, denoised_pred) = self.generator(noisy_image_or_video=noisy_input, conditional_dict=cond_current(conditional_dict, current_start_frame, self.num_frame_per_block, mode=mode), timestep=timestep, kv_cache=self.kv_cache1, kv_cache_mouse=self.kv_cache_mouse, kv_cache_keyboard=self.kv_cache_keyboard, crossattn_cache=self.crossattn_cache, current_start=current_start_frame * self.frame_seq_length)
        output[:, :, current_start_frame:current_start_frame + current_num_frames] = denoised_pred
        if not self._decode_sync:
            vae_cache = submit(denoised_pred, vae_cache)
        context_timestep = torch.ones_like(timestep) * self.args.context_noise
        self.generator(noisy_image_or_video=denoised_pred, conditional_dict=cond_current(conditional_dict, current_start_frame, self.num_frame_per_block, mode=mode), timestep=context_timestep, kv_cache=self.kv_cache1, kv_cache_mouse=self.kv_cache_mouse, kv_cache_keyboard=self.kv_cache_keyboard, crossattn_cache=self.crossattn_cache, current_start=current_start_frame * self.frame_seq_length)
        if self._decode_sync:
            vae_cache = submit(denoised_pred, vae_cache)
        current_start_frame += current_num_frames
        if profile:
            stream.synchronize()
            torch.cuda.synchronize()
            diffusion_end.record()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            print(f'diffusion_time: {diffusion_time}', flush=True)
            fps = videos[-1].shape[1] * 1000 / diffusion_time
            print(f'  - FPS: {fps:.2f}')
    stream.synchronize()
    self._decode_sources.clear()
    if return_latents:
        return output
    else:
        return videos

def install(runtime, synchronous=False, decoder_device=1):
    pipe = runtime.pipeline
    device = torch.device('cuda', decoder_device)
    generator_device = next(runtime.model.parameters()).device.index
    if decoder_device == generator_device:
        raise ValueError('Split decoding needs a different CUDA device')
    pipe._decode_device = device
    pipe.vae_decoder.cpu().to(device)
    pipe._decode_stream = torch.cuda.Stream(device=device)
    pipe._decode_sources = []
    pipe._decode_sync = synchronous

    def run_inference(self, *args, **kwargs):
        try:
            return inference(self, *args, **kwargs)
        except BaseException:
            self._decode_stream.synchronize()
            self._decode_sources.clear()
            raise
    pipe.inference = types.MethodType(run_inference, pipe)
    settings = {
        'decoder_device': decoder_device,
        'generator_device': generator_device,
        'synchronous': synchronous,
        'sync_order': 'refresh cache then decode' if synchronous else 'submit decode then refresh cache',
        'peer_access': torch.cuda.can_device_access_peer(generator_device, decoder_device),
        'transfer_route': 'explicit pinned host',
    }
    pipe._tracer_split_decode = settings
    return settings
