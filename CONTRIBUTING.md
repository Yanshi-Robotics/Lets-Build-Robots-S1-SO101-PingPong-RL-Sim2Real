# Contributing to SO-101 5V Ping-Pong RL Sim2Real

Thank you for contributing to the open-source SO-101 5V Ping-Pong Balancing Real2Sim & RL stack!

## Pull Request Checklist

1. **Keep frozen upstream baseline intact**:
   - **Never modify** any file under `balance/`. Its 50 files are locked against `balance/MANIFEST.json` (SHA-256 verified in CI) and retain their upstream MIT license (`balance/LICENSE`).
2. **Never commit local hardware identities, calibration files, or secrets**:
   - Keep `calibration/`, `configs/cameras.json`, `*.local.json`, `runs_local/`, `.venv/`, and any API tokens outside Git.
   - Zero `/home/<user>/`, `/Users/<user>/`, or `/dev/v4l/by-path/pci-...` strings in tracked code, configs, or docs.
3. **Run the offline test suite and OSS hygiene gate before opening a PR**:
   ```bash
   python3 scripts/check_oss_hygiene.py
   pytest -v real2sim/tests/ rl_v2/tests/
   ```
4. **Use clear English Conventional Commits** (`feat(...)`, `fix(...)`, `docs(...)`, `test(...)`, `chore(...)`).
5. **Separate evidence layers strictly**:
   - Clearly distinguish offline CPU/MuJoCo simulation tests from physical 5V SO-101 hardware experiments. Never claim real-robot acceptance from simulation checks alone.
6. **Hardware safety discipline**:
   - Any real-robot change must preserve the 4-layer STS3215 protection (`arm_kp=32, arm_kd=32, gripper_kp=16, gripper_torque_limit=300`), hand-supported torque-off confirmation, and `52 °C / 58 °C` thermal guardrails.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
