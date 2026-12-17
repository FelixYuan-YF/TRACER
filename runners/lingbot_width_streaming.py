"""Two auxiliary-device streaming decode; global attention retained on each shard."""
import copy
import torch
from runners.lingbot_split_decode import StreamingDecoder

class WidthStreamingDecoder:

    def __init__(self, vae, devices, sync=False, halo=16):
        self.sync = sync
        self.device = devices
        self.shards = []
        original_device = next(vae.model.encoder.parameters()).device
        vae.model.cpu()
        replicas = [copy.deepcopy(vae) for _ in devices]
        vae.model.to(original_device)
        for (rank, (device, replica)) in enumerate(zip(devices, replicas)):
            left = 104 * rank // len(devices)
            right = 104 * (rank + 1) // len(devices)
            start = max(0, left - halo)
            end = min(104, right + halo)
            replica.model.clear_cache()
            decoder = StreamingDecoder(replica, device, sync)

            def crop(module, args, start=start, end=end):
                return (args[0][..., start:end].contiguous(), *args[1:])
            replica.model.decoder.upsamples[0].register_forward_pre_hook(crop)
            self.shards.append((decoder, (left - start) * 8, (right - start) * 8))

    def submit(self, latent):
        for (decoder, _, _) in self.shards:
            decoder.submit(latent)

    def finish(self, device):
        parts = []
        for (decoder, left, right) in self.shards:
            with torch.cuda.device(decoder.device), torch.cuda.stream(decoder.stream):
                decoder.outputs = [v[..., left:right].contiguous() for v in decoder.outputs]
            parts.append(decoder.finish(device)[0])
        return [torch.cat(parts, dim=-1)]

    def clear(self):
        for (decoder, _, _) in self.shards:
            decoder.clear()
