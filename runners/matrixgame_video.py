"""Export one raw video using Matrix's encoder, without annotation artifacts."""
import numpy as np

def video_renderer(original, fps, frame_count, output_path=None):
    exporter = original.__globals__['export_to_video']

    def process(frames, native_output, *args, **kwargs):
        if len(frames) < frame_count:
            raise ValueError(f'Matrix decoded {len(frames)} frames; requested {frame_count}')
        destination = output_path or kwargs.get('raw_output_video') or native_output
        raw_frames = [frame.astype(np.float32) / 255.0 for frame in frames[:frame_count]]
        return exporter(raw_frames, str(destination), fps=fps)
    return process
