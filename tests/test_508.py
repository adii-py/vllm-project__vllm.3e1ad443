import re

def test_moe_parameter_duplication():
    with open('vllm/model_executor/layers/fused_moe/rocm_aiter_fused_moe.py', 'r') as f:
        src = f.read()
    match = re.search(r'def rocm_aiter_fused_experts\([^)]*\)', src, re.DOTALL)
    if match and match.group(0).count('topk_ids:') >= 2:
        raise AssertionError("BUG: topk_ids duplicated")

def test_moe_scale_logic():
    with open('vllm/model_executor/layers/fused_moe/rocm_aiter_fused_moe.py', 'r') as f:
        src = f.read()
    if 'if a1q_scale is not None else' in src:
