#pragma once

#include <c10/util/Exception.h>
#include <cstdint>

// Match the symmetric per-token range of fake_quantize_activation. Both
// precisions use signed byte lanes for the INT8 Tensor Core instructions.
inline int activation_qmax(int64_t bits) {
    TORCH_CHECK(bits == 6 || bits == 8, "Expected 6- or 8-bit activations");
    return (1 << (bits - 1)) - 1;
}
