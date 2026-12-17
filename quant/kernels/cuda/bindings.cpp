#include <torch/extension.h>
std::vector<torch::Tensor> prepare(torch::Tensor,int64_t,int64_t);
std::vector<torch::Tensor> quantize(torch::Tensor,int64_t,bool,int64_t,int64_t);
std::vector<torch::Tensor> quantize_cached(torch::Tensor,int64_t,bool,int64_t,int64_t);
std::vector<torch::Tensor> quantize_unfused(torch::Tensor,int64_t,bool,int64_t,int64_t);
torch::Tensor gemm(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
                  c10::optional<torch::Tensor>,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
torch::Tensor gemm_tiled(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
                  c10::optional<torch::Tensor>,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
torch::Tensor dvd(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,
                 c10::optional<torch::Tensor>,int64_t,int64_t,int64_t,int64_t,int64_t,bool);
std::vector<torch::Tensor> humming_input(torch::Tensor,bool,int64_t);
std::vector<torch::Tensor> humming_input_adapter(torch::Tensor,int64_t);
torch::Tensor humming_adapter_add(torch::Tensor,torch::Tensor,double);
torch::Tensor dvd_rotate(torch::Tensor,int64_t);
std::vector<torch::Tensor> dvd_arq(torch::Tensor,int64_t,int64_t,int64_t,bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    using pybind11::arg;
    m.def("dvd_rotate", &dvd_rotate);
    m.def("dvd_arq", &dvd_arq);
    m.def("humming_input_adapter", &humming_input_adapter, arg("x"), arg("activation_bits") = 8);
    m.def("humming_adapter_add", &humming_adapter_add);
    m.def("humming_input", &humming_input, arg("x"), arg("gelu"), arg("activation_bits") = 8);
    m.def("prepare", &prepare);
    m.def("quantize", &quantize, arg("x"), arg("group"), arg("legacy"), arg("BM"),
          arg("activation_bits") = 8);
    m.def("quantize_unfused", &quantize_unfused, arg("x"), arg("group"), arg("legacy"), arg("BM"),
          arg("activation_bits") = 8);
    m.def("quantize_cached", &quantize_cached, arg("x"), arg("group"), arg("legacy"), arg("BM"),
          arg("activation_bits") = 8);
    m.def("gemm", &gemm);
    m.def("gemm_tiled", &gemm_tiled);
    m.def("dvd", &dvd, pybind11::arg("a"), pybind11::arg("w"), pybind11::arg("as"), pybind11::arg("ws"), pybind11::arg("z"), pybind11::arg("bias"), pybind11::arg("wg"), pybind11::arg("tb"), pybind11::arg("cb"), pybind11::arg("bits"), pybind11::arg("dtype"), pybind11::arg("tiled")=false);
}
