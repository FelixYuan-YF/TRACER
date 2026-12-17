"""Synchronized full-generation timing and absolute GPU memory accounting."""
from __future__ import annotations

import gc
import os
import statistics
import threading
import time

import torch


class ProcessMemorySampler:
    """Optional sampled NVML process usage; never substitutes for CUDA peaks."""
    def __init__(self, device=0, interval=.01):
        self.interval, self.peak, self.error = interval, None, None
        self._stop = threading.Event()
        self._thread = None
        self._nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            props = torch.cuda.get_device_properties(device)
            uuid = getattr(props, 'uuid', None)
            if uuid is None:
                raise RuntimeError('CUDA device UUID unavailable; refusing ambiguous NVML index mapping')
            uuid = str(uuid)
            if not uuid.startswith(('GPU-', 'MIG-')):
                uuid = 'GPU-' + uuid
            self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        except Exception as error:
            self.error = str(error)

    def _sample(self):
        try:
            for process in self._nvml.nvmlDeviceGetComputeRunningProcesses(self.handle):
                value = process.usedGpuMemory
                if process.pid == os.getpid() and isinstance(value, int) and 0 <= value < 1 << 60:
                    self.peak = max(self.peak or 0, value)
        except Exception as error:
            self.error = str(error)

    def start(self):
        if self.error is not None:
            return
        self._sample()
        def loop():
            while not self._stop.wait(self.interval):
                self._sample()
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._sample()
        if self._nvml is not None:
            self._nvml.nvmlShutdown()


def summary(records):
    measured = [r for r in records if r['phase'] == 'measured']
    if not measured:
        raise ValueError('At least one measured generation is required')
    shapes = {tuple(r['output_shape']) for r in records}
    if len(shapes) != 1:
        raise ValueError('Warmup and measured output shapes differ')
    times = [r['seconds'] for r in measured]
    median = statistics.median(times)
    frames = measured[0]['output_shape'][1]
    return dict(repeats=len(times), median_seconds=median,
        min_seconds=min(times), max_seconds=max(times),
        stdev_seconds=statistics.stdev(times) if len(times)>1 else None,
        actual_frames=frames, output_shape=measured[0]['output_shape'],
        generated_frames_per_second=frames/median,
        # Includes resident tensors; deliberately NOT peak minus idle usage.
        peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in records),
        peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in records),
        steady_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in measured),
        warmup_peak_allocated_bytes=max((r['peak_allocated_bytes'] for r in records if r['phase']=='warmup'),default=None),
        sampled_process_peak_bytes=max((r['sampled_process_peak_bytes'] for r in records if r['sampled_process_peak_bytes'] is not None),default=None))


def measure_generation(call, *, before_trial, warmup=1, repeats=3, device=0,
                       on_record=None, cuda=None, sampler_factory=ProcessMemorySampler,
                       allocator_policy="clear_each_trial"):
    """Return the final video and records; do not retain prior video allocations.

    before_trial clears request caches, outside the timing/memory interval.
    The measured callable must include preprocessing, encoders, denoising,
    KV cache work and VAE decode. Model loading and file saving belong outside.
    Memory includes all live allocations, including canonical and prepared
    quantized weights. With allocator_policy="warm", cached allocator blocks
    are preserved after the first trial; peak counters still reset each trial
    and include all reserved pools. The legacy policy clears before each call.
    The overall peak includes warmup/first-generation setup;
    steady-state memory is reported separately.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError('Need nonnegative warmup and positive repeats')
    if allocator_policy not in ("clear_each_trial", "warm"):
        raise ValueError("Unknown allocator policy: " + allocator_policy)
    cuda = torch.cuda if cuda is None else cuda
    records, output = [], None
    for index in range(warmup+repeats):
        output = None
        gc.collect()
        before_trial()
        cuda.synchronize(device)
        if allocator_policy == "clear_each_trial" or index == 0:
            cuda.empty_cache()
        cuda.reset_peak_memory_stats(device)
        idle_allocated = cuda.memory_allocated(device)
        idle_reserved = cuda.memory_reserved(device)
        sampler = sampler_factory(device)
        sampler.start()
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                output = call()
            cuda.synchronize(device)
            elapsed = time.perf_counter()-start
            peak_allocated = cuda.max_memory_allocated(device)
            peak_reserved = cuda.max_memory_reserved(device)
        finally:
            sampler.stop()
        if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[0] != 3:
            raise ValueError('Expected decoded video tensor [3, frames, height, width]')
        record = dict(allocator_policy=allocator_policy, phase='warmup' if index<warmup else 'measured',
            iteration=index if index<warmup else index-warmup,
            seconds=elapsed, idle_allocated_bytes=idle_allocated,
            idle_reserved_bytes=idle_reserved, peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved, output_shape=list(output.shape),
            sampled_process_peak_bytes=sampler.peak,
            process_memory_sampling_interval_seconds=sampler.interval,
            process_memory_sampling_error=sampler.error)
        records.append(record)
        if on_record is not None:
            on_record(record)
    return output, records


def compare_cases(cases, *, allow_kv_difference=False, allow_tracer_difference=False,
                  allow_official_baseline=False):
    """Reject mismatched runs; never turn OOM/failure into a speedup number."""
    valid = [case for case in cases if case.get('status') == 'ok']
    baselines = [case for case in valid if case['method'] == 'BF16']
    if len(baselines) != 1:
        raise ValueError('Exactly one successful BF16 reference is required')
    base = baselines[0]
    if allow_official_baseline:
        identity = base.get('implementation', {})
        if (identity.get('kind') != 'official' or identity.get('modified') is not False
                or not identity.get('git_commit') or not identity.get('source_sha256')):
            raise ValueError('Official comparison requires verified upstream provenance')
        if any(base['protocol'].get('runtime_optimizations', {}).values()):
            raise ValueError('Official BF16 must not use TRACER runtime optimizations')
        # Runtime/source differences are intentional only across official BF16
        # and the quantized system. Quantized cases must still share one runtime.
        quantized = [c for c in valid if c['method'] != 'BF16']
        if quantized:
            ref = quantized[0]
            for candidate in quantized:
                for key in ('source_signature',):
                    if candidate[key] != ref[key]:
                        raise ValueError(f'Incomparable quantized {key}')
                if candidate['protocol'].get('runtime_optimizations') != ref['protocol'].get('runtime_optimizations'):
                    raise ValueError('Incomparable quantized runtime optimizations')
    rows = []
    for case in cases:
        row = dict(case=case['case'], method=case['method'], bits=case['bits'], status=case['status'])
        protocol = case.get('protocol', {})
        row['kv_cache'] = protocol.get('kv_cache') if isinstance(protocol, dict) else None
        row['tracer'] = protocol.get('tracer',False) if isinstance(protocol,dict) else None
        if case['status'] == 'ok':
            for key in ('protocol','hardware','sample_signature','source_signature'):
                actual, expected = case[key], base[key]
                if key == 'source_signature' and allow_official_baseline:
                    continue
                if key == 'protocol' and (allow_kv_difference or allow_tracer_difference or allow_official_baseline):
                    if not isinstance(actual, dict) or not isinstance(expected, dict):
                        raise ValueError(f'Incomparable protocol: {case["case"]}')
                    # Only explicitly selected experiment axes may vary.
                    axes = ({'kv_cache'} if allow_kv_difference else set()) | ({'tracer'} if allow_tracer_difference else set()) | ({'runtime_optimizations'} if allow_official_baseline else set())
                    actual = {k:v for k,v in actual.items() if k not in axes}
                    expected = {k:v for k,v in expected.items() if k not in axes}
                if actual != expected:
                    raise ValueError(f'Incomparable {key}: {case["case"]}')
            if case['summary']['output_shape'] != base['summary']['output_shape']:
                raise ValueError('Actual video shapes differ')
            s, b = case['summary'], base['summary']
            row.update(s)
            row.update(speedup=b['median_seconds']/s['median_seconds'],
                memory_ratio=b['peak_allocated_bytes']/s['peak_allocated_bytes'],
                memory_saved_percent=100*(1-s['peak_allocated_bytes']/b['peak_allocated_bytes']))
        rows.append(row)
    return rows
