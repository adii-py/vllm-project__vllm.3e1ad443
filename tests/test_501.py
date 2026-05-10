def test_rocm_scale_logic():
    with open('vllm/model_executor/layers/fused_moe/rocm_aiter_fused_moe.py', 'r') as f:
        src = f.read()
    if 'if a1q_scale is not None else' in src:
        raise AssertionError("BUG: Scale logic inverted")

def test_marlin_dtype():
    with open('vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py', 'r') as f:
        src = f.read()
    if 'if input_dtype == torch.float8_e4m3fn:' in src:
        raise AssertionError("BUG: Dtype check inverted")
