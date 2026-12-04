## Summary

- What changed and why?

## Evidence Layer (Check all verified)

- [ ] Offline unit/integration tests pass (`pytest -v real2sim/tests/ rl_v2/tests/`)
- [ ] OSS hygiene & `balance/MANIFEST.json` 50/50 check pass (`python3 scripts/check_oss_hygiene.py`)
- [ ] Browser / SIM sandbox verified (if UI or SIM touched)
- [ ] Physical 5V SO-101 hardware verified (only check if actually tested on hardware!)

## Safety & Hygiene Checklist

- [ ] Zero changes inside frozen `balance/` directory
- [ ] Zero local paths (`/home/...`, `/Users/...`), calibration files, `cameras.json`, or tokens committed
