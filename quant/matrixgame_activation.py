"""Matrix-Game activation-quantized linear wrappers."""


from quant.activation import ActivationQuantLinear, named_block_linears, replace_submodule








class MatrixActivationQuantLinear(ActivationQuantLinear):
    # Native FFN and keyboard embedding code reads these properties directly.
    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def out_features(self):
        return self.linear.out_features

    def forward(self, x):
        return super().forward(x.to(self.weight.dtype))


def install_matrix_activations(model, bits, granularity):
    if bits is None or bits >= 16:
        return
    for name, module in list(named_block_linears(model).items()):
        replace_submodule(model, name, MatrixActivationQuantLinear(module, bits, granularity))
