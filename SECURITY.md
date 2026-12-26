# Security, Dual-Use & Responsible Research Policy

## Dual-Use Notice

The controlled Zenodo dataset bundles associated with DoScope-Bench ([DOI: 10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955)) include 2,000 computation-exhaustion (C-DoS) prompts and loopback traffic captures of simulated pressure and cost Denial-of-Service workloads collected strictly on an isolated local testbed (`127.0.0.1`).

- **Intended use**: Defensive detection research, robustness evaluation under legitimate heavy workloads, latency/throughput engineering, and reproducible academic benchmarking.
- **Prohibited use**: Using any prompts, traffic patterns, or replay harnesses from DoScope-Bench to attack, degrade, or probe external or production LLM services without explicit authorization.
- **No offensive tooling**: This repository does not include external attack generators, target-exploitation scripts, or live traffic replay against third-party endpoints. The localhost gateway benchmark (`doscope/gateway.py`) binds exclusively to `127.0.0.1` against an in-process `NullBackend`.

## Reporting Issues or Data Concerns

If you discover a security bug in the code, a potential privacy/leakage concern in any dataset artifact, or an upstream licensing concern, please report it via GitHub Issues (for non-sensitive bugs) or directly through the Zenodo record contact channel for sensitive takedown requests.
