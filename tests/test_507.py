def test_cuda_hip_platform_check():
    with open('setup.py', 'r') as f:
        src = f.read()
    # Check platform check uses OR not AND
    if '_is_cuda() and _is_hip()' in src:
        raise AssertionError("BUG: Platform check uses 'and' instead of 'or'")

def test_rocm_version_arg_order_v2():
    with open('setup.py', 'r') as f:
        src = f.read()
    # Check correct argument order in second location
    if 'ctypes.byref(patch), ctypes.byref(minor), ctypes.byref(major)' in src:
        raise AssertionError("BUG: ROCm version arg order incorrect")
