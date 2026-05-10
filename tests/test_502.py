def test_w4a8_validation():
    with open('vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a8_fp8.py', 'r') as f:
        src = f.read()
    if 'if self.group_size != 128 and self.strategy' in src:
        raise AssertionError("BUG: Validation uses 'and' not 'or'")

def test_marlin_fp8():
    with open('vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py', 'r') as f:
        src = f.read()
    if 'if input_dtype == torch.float8_e4m3fn:' in src:
        raise AssertionError("BUG: Dtype check inverted")
