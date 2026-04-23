python "experiments/generate_pre_d_fixtures.py"
pytest -q -p no:cacheprovider tests/test_encoding.py tests/test_synthetic.py tests/test_bp_core.py tests/test_residualize.py tests/test_phase1_interfaces.py tests/test_pre_d_fixtures.py

