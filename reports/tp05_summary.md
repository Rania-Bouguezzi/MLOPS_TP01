# TP05 — GitHub Actions and DevSecOps for an ML Project

## 1. Objective

The objective of this practical work is to automate code quality checks, tests, dependency security audits, and secret detection using GitHub Actions.

## 2. Continuous Integration

A GitHub Actions workflow was configured in `.github/workflows/ci.yml`.

The workflow runs on:

- Push events to the `main` branch.
- Pull requests targeting the `main` branch.

It contains two jobs:

- **quality:** installs dependencies using uv, runs Ruff checks, verifies formatting, executes tests, and audits Python dependencies.
- **secrets:** scans the repository for exposed secrets using Gitleaks.

Environment:

- Python 3.11
- uv 0.13.7

## 3. Local Quality Checks

The following commands were executed successfully:

- `uv sync --locked`
- `uv run --locked ruff check .`
- `uv run --locked ruff format --check .`
- `uv run --locked pytest -q`

Results:

- Ruff checks passed.
- 19 files were already formatted.
- All 4 tests passed.

## 4. Regression Testing

A regression was deliberately introduced by changing the OneHotEncoder parameter `handle_unknown` from `ignore` to `error`.

The test failed when the model encountered an unseen category (`Special Contract`).

The original configuration was restored to `handle_unknown="ignore"`, and the tests passed again.

This experiment demonstrated how automated tests detect regressions before code integration.

## 5. Dependency Security Audit

`pip-audit` was added as a development dependency and integrated into the CI workflow.

Command:

`uv run --locked pip-audit`

Result: No known vulnerabilities found.

The local project package was not audited because it is not published on PyPI.

## 6. Secret Scanning with Gitleaks

Gitleaks 8.30.1 was integrated into GitHub Actions.

The workflow:

- Downloads the official release archive.
- Verifies its SHA-256 checksum.
- Installs the Gitleaks binary.
- Scans the repository for secrets.

A synthetic test marker was detected during local testing and no longer detected after its removal.

Local scan findings were limited to the ignored `.venv` directory.

An issue caused by extracting the complete Gitleaks archive into the repository workspace was identified and fixed. The workflow now extracts only the Gitleaks binary into `${RUNNER_TEMP}/gitleaks`, preventing the archive's README from overwriting the project's README.

## 7. Dependabot

A Dependabot configuration was added in `.github/dependabot.yml`.

It schedules weekly dependency update checks for:

- Python dependencies managed by uv.
- GitHub Actions.

Dependabot update pull requests will be enabled once the configuration is merged into the default branch.

## 8. Conclusion

This practical work established an automated CI and DevSecOps workflow for the ML project.

The pipeline checks code quality, formatting, tests, dependency vulnerabilities, and exposed secrets. Regression testing demonstrated the value of automated tests, while Dependabot provides a mechanism for keeping project dependencies and GitHub Actions up to date.
