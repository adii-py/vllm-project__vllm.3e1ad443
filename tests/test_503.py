def test_w4a8_validation():
    with open('vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a8_fp8.py', 'r') as f:
        src = f.read()
    if 'if self.group_size != 128 and self.strategy' in src:
        raise AssertionError("BUG: Validation uses 'and' not 'or'")

def test_filterbank_window():
    with open('vllm/transformers_utils/processors/cohere_asr.py', 'r') as f:
        src = f.read()
    if 'periodic=True' in src:
        raise AssertionError("BUG: Window should be non-periodic")
