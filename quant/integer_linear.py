"""Inference modules for checked native checkpoints. No eager Triton import."""
import torch
from torch import nn
from quant.checkpoint_compat import canonical_format
from quant.integer_weights import LINEARS_FORMAT, PLAIN_PRECISIONS, validate_weight

class IntegerLinear(nn.Module):
    _cuda_packed_runtime = True

    def __init__(self, value, bias=None, *, device=None, activation_bits=8,
                 activation_group_size=None, legacy=True, backend='triton'):
        super().__init__()
        (n, k, bits, group) = validate_weight(value)
        if (bits, activation_bits) not in PLAIN_PRECISIONS:
            raise ValueError('Expected W3A8, W4A8 or W4A6')
        self.activation_bits = activation_bits
        if group != k and (group < 32 or group % 32):
            raise ValueError('Native grouped weights need a multiple-of-32 group size')
        (self.in_features, self.out_features) = (k, n)
        (self.bits, self.group_size) = (bits, group)
        (self.activation_group_size, self.legacy) = (activation_group_size, legacy)
        if backend not in ('triton', 'nunchaku-cuda'):
            raise ValueError('Unknown integer kernel backend')
        self.backend = backend
        self._cpu_canonical = backend == 'nunchaku-cuda' and self._cuda_packed_runtime
        self.register_buffer('_device_anchor', torch.empty(0, device=device), persistent=False)
        self.register_buffer('_cuda_weight', None, persistent=False)
        self.register_buffer('_cuda_scales', None, persistent=False)
        self.register_buffer('_cuda_zeros', None, persistent=False)
        self._cuda_weight_version = None
        self.source_dtype = getattr(torch, value['source_dtype'])
        self._cast_activation_to_source = False
        for name in ('qweight', 'scales', 'zeros'):
            target = 'cpu' if self._cpu_canonical else device
            self.register_buffer(name, value[name].detach().to(device=target).contiguous())
        self.register_buffer('bias', None if bias is None else bias.detach().to(device=device, dtype=self.source_dtype))

    @property
    def device(self):
        return self._device_anchor.device

    def _apply(self, fn, recurse=True):
        self._cuda_weight = self._cuda_scales = self._cuda_zeros = None
        self._cuda_weight_version = None
        names = ('qweight', 'scales', 'zeros') if self._cpu_canonical else ('scales',)
        canonical = {name: self._buffers.pop(name) for name in names}
        try:
            super()._apply(fn, recurse=recurse)
        finally:
            for (name, tensor) in canonical.items():
                target = 'cpu' if self._cpu_canonical else self._device_anchor.device
                self._buffers[name] = tensor.to(device=target)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        self._cuda_weight = self._cuda_scales = self._cuda_zeros = None
        self._cuda_weight_version = None
        return super()._load_from_state_dict(*args, **kwargs)

    def forward(self, x):
        if self._cast_activation_to_source:
            x = x.to(self.source_dtype)
        if x.shape[-1] != self.in_features:
            raise ValueError('Integer linear input width mismatch')
        kwargs = {}
        if self.backend == 'nunchaku-cuda':
            from quant.kernels.nunchaku_cuda import packed_linear, prepare_weight
            if x.device != self._device_anchor.device:
                raise ValueError('Input and integer module must be on the same device')
            version = None if self.qweight.is_inference() else self.qweight._version
            key = (self.qweight.data_ptr(), version, self._device_anchor.device, self.scales.data_ptr(), None if self.scales.is_inference() else self.scales._version, self.zeros.data_ptr(), None if self.zeros.is_inference() else self.zeros._version)
            if self._cuda_weight is None or self._cuda_weight_version != key:
                self._cuda_weight = prepare_weight(self.qweight.to(x.device), self.in_features, self.bits)
                self._cuda_scales = self.scales.T.contiguous().reshape_as(self.scales).to(x.device)
                self._cuda_zeros = self.zeros.T.contiguous().reshape_as(self.zeros).to(x.device)
                self._cuda_weight_version = key
            weight = self._cuda_weight
            kwargs['prepared_parameters'] = (self._cuda_scales, self._cuda_zeros)
        else:
            from quant.kernels.integer_linear import packed_linear
            weight = self.qweight
        return packed_linear(x, weight, self.scales, self.zeros, self.bits, self.group_size,
                             self.bias, self.activation_group_size, self.legacy,
                             output_dtype=self.source_dtype, activation_bits=self.activation_bits, **kwargs)

@torch.no_grad()
def install_integer_linears(model, payload, *, backend='triton', activation_bits=None):
    """Install integer block linears while retaining existing TRACER corrections.

    Call after activation wrappers and TRACER checkpoint loading.
    """
    from quant.activation import ActivationQuantLinear, replace_submodule
    from quant.tracer import TracerLinear
    if canonical_format(payload.get('format')) != LINEARS_FORMAT:
        raise ValueError(
            'Expected integer weights. Convert the full checkpoint with '
            'quant.integer_weights.convert_checkpoint() before installing its layers.'
        )
    if backend not in ('triton', 'nunchaku-cuda', 'humming-cuda'):
        raise ValueError('Unknown integer kernel backend')
    entries = payload.get('layers', {})
    if not entries:
        raise ValueError('Empty integer checkpoint')
    expected = set()
    for (name, module) in model.named_modules():
        if not (name.startswith('blocks.') or '.blocks.' in name):
            continue
        if isinstance(module, (nn.Linear, ActivationQuantLinear, TracerLinear)):
            if not any((name.startswith(parent + '.') for parent in expected)):
                expected.add(name)
    if set(entries) | set(payload.get('preserved', [])) != expected or set(entries) & set(payload.get('preserved', [])):
        raise ValueError('Integer checkpoint must cover exactly all block linears')
    targets = []
    weight_bits = set()
    for (name, entry) in entries.items():
        module = model.get_submodule(name)
        target = module.base if isinstance(module, TracerLinear) else module
        linear = target.linear if isinstance(target, ActivationQuantLinear) else target
        if not isinstance(linear, nn.Linear):
            raise ValueError(f'{name}: expected an unconverted Linear')
        (n, k, bits, group) = validate_weight(entry['weight'])
        if group != k and (group < 32 or group % 32):
            raise ValueError('Native grouped weights need a multiple-of-32 group size')
        if (n, k) != tuple(linear.weight.shape) or linear.weight.dtype != getattr(torch, entry['weight']['source_dtype']):
            raise ValueError(f'{name}: shape/source dtype mismatch')
        kind = entry.get('kind')
        if kind != 'linear':
            raise ValueError(f'{name}: integer runtime does not support {kind}')
        if isinstance(target, ActivationQuantLinear):
            if activation_bits is None:
                activation_bits = target.bits
            if target.bits != activation_bits or target.granularity != 'token':
                raise ValueError(f'{name}: expected token-wise A{activation_bits} activations')
        weight_bits.add(bits)
        use_humming = backend == 'humming-cuda' and group == k and n % 64 == 0 and k % 64 == 0
        targets.append((name, entry, module, linear, use_humming))
    # Direct callers with bare nn.Linear layers historically use A8.
    if activation_bits is None:
        activation_bits = 8
    if any((bits, activation_bits) not in PLAIN_PRECISIONS for bits in weight_bits):
        raise ValueError('Expected W3A8, W4A8 or W4A6')
    native_backend = 'nunchaku-cuda' if backend == 'humming-cuda' else backend
    humming_count = 0
    for name, entry, module, linear, use_humming in targets:
        kwargs = dict(device=linear.weight.device, activation_bits=activation_bits)
        if use_humming:
            from quant.humming_linear import HummingLinear
            native = HummingLinear(entry['weight'], linear.bias, **kwargs)
            humming_count += 1
        else:
            native = IntegerLinear(entry['weight'], linear.bias, backend=native_backend, **kwargs)
        from quant.matrixgame_activation import MatrixActivationQuantLinear
        target = module.base if isinstance(module, TracerLinear) else module
        native._cast_activation_to_source = isinstance(target, MatrixActivationQuantLinear)
        native.eval()
        if isinstance(module, TracerLinear):
            module.base = native
        else:
            replace_submodule(model, name, native)
    if backend == 'humming-cuda':
        import logging
        from quant.humming_linear import fuse_humming_ffns
        fused = fuse_humming_ffns(model)
        logging.getLogger(__name__).info('Humming: %d linears, %d fused GELU FFNs, %d Nunchaku fallbacks', humming_count, fused, len(targets) - humming_count)
    return len(targets)

def validate_plain_checkpoint(checkpoint):
    payload = checkpoint.get('linears', {})
    if ((checkpoint.get('weight_bits'), checkpoint.get('activation_bits')) not in PLAIN_PRECISIONS
            or checkpoint.get('activation_granularity', 'token') != 'token'
            or canonical_format(payload.get('format')) != LINEARS_FORMAT or not payload.get('layers')
            or any(entry.get('kind') != 'linear' for entry in payload['layers'].values())):
        raise ValueError('This runner requires a converted plain W3A8/W4A8/W4A6 token-quantized checkpoint')
    if any(entry['weight'].get('bits') != checkpoint['weight_bits'] for entry in payload['layers'].values()):
        raise ValueError('Checkpoint integer bit metadata mismatch')
