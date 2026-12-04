# Security & Physical Robot Safety Policy

## Software Security Disclosures

If you discover a security vulnerability (for example, path traversal in the local HTTP server or credential exposure), please do **not** open a public issue with exploit details. Instead, report it privately via GitHub Security Advisories on this repository.

- The Test Harness HTTP server binds strictly to `127.0.0.1` by default and is intended for local single-operator laboratory use. Do **not** expose it directly to untrusted networks without authentication and TLS termination.
- Never commit API keys, HuggingFace tokens, local calibration files, or host device paths to Git. Run `python3 scripts/check_oss_hygiene.py` before pushing.

## Physical 5V SO-101 Robot Safety Notice

Operating a physical SO-101 robot arm with a 118 g table-tennis paddle on 5V STS3215 servos carries real mechanical and thermal risks. Users operate hardware at their own responsibility and must observe these mandatory guardrails:

1. **Always start with read-only Dry-Run**: Verify 6-servo telemetry, EEPROM calibration match (anti-swap check), and wrist-camera vision before enabling torque.
2. **Never disable torque while suspended**: Always support the arm and paddle with one hand before confirming **Torque OFF** (`4. Safe Torque OFF`).
3. **Respect 5V thermal duty cycles**: Static holding torque (`~0.508 N·m`) exceeds the 5V continuous thermal rating (`0.350 N·m`). Limit continuous powered sessions to **3–5 minutes**, rest and cool between runs, and obey automatic software cutoffs (`52 °C` warn / `58 °C` stop / `< 4.4 V` RL gate).
4. **Keep hands and eyes clear**: Keep `Space` / `H` (instant `HOLD`) and the physical 5V power switch within immediate reach at all times.
