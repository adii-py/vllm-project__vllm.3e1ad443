def test_rocm_version_arg_order():
    with open('setup.py', 'r') as f:
        src = f.read()
    # Check correct argument order: major, minor, patch
    if 'ctypes.byref(major), ctypes.byref(patch), ctypes.byref(minor)' in src:
        raise AssertionError("BUG: ROCm version arg order swapped")

def test_tcmalloc_tuple_type():
    with open('setup.py', 'r') as f:
        src = f.read()
    # Check that tcmalloc uses int for sorting key
    if 'candidates.append((match.group(1), candidate))' in src and 'int(match.group(1))' not in src:
        raise AssertionError("BUG: tcmalloc tuple missing int conversion")
