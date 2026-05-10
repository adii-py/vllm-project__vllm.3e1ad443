def test_setup_prefix_calculation():
    with open('setup.py', 'r') as f:
        src = f.read()
    # Check that prefix calculation uses correct dot count
    if 'range(ext.name.count(".") - 1)' in src:
        raise AssertionError("BUG: Prefix calculation subtracts 1 from dot count")

def test_use_existing_torch_logic():
    with open('use_existing_torch.py', 'r') as f:
        src = f.read()
    # Check the filtering logic condition
    if 'or args.prefix' in src and 'or not args.prefix' not in src:
        raise AssertionError("BUG: Torch filtering logic inverted")
