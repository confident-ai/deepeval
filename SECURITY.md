# Security Policy

## Reporting a vulnerability

Please report security vulnerabilities privately. **Do not open a public issue, pull request or discussion for a vulnerability.**

Use GitHub's private vulnerability reporting: go to the [Security tab](https://github.com/confident-ai/deepeval/security) of this repository and choose **Report a vulnerability** (or open [a new advisory](https://github.com/confident-ai/deepeval/security/advisories/new) directly).

To help us triage quickly, please include as much of the following as you can:

- the type of issue (for example SSRF, command injection, unsafe deserialization, credential exposure);
- the affected DeepEval version(s) and the affected files or modules;
- the configuration needed to reproduce it, and your environment (OS, Python version);
- step-by-step reproduction instructions, and a proof of concept if you have one;
- the impact, and how an attacker could exploit it;
- a suggested fix or mitigation, if you have one.

## Supported versions

Security fixes are made against the latest release of DeepEval. Older releases are not patched, so please upgrade to the latest version first and check whether the problem still reproduces.

| Version        | Supported          |
| -------------- | ------------------ |
| Latest release | :white_check_mark: |
| Older releases | :x:                |

## Scope

This policy covers the `deepeval` Python package in this repository. For issues in the Confident AI platform or its hosted API, please contact Confident AI through its official channels rather than this repository.
