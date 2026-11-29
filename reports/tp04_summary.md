# TP04 — Testing and Code Quality for an ML Project

## 1. Objective

The objective of this practical work was to improve the reliability and maintainability of the Telco Churn prediction project through automated testing, static code analysis, test coverage measurement, and pre-commit hooks.

## 2. Automated tests

Four focused tests were implemented using pytest and a synthetic dataset containing 16 samples.

| Test                                  | Risk covered                     | Result |
| ------------------------------------- | -------------------------------- | ------ |
| Missing required feature              | Invalid input schema             | PASSED |
| Missing values and unknown categories | Robustness during prediction     | PASSED |
| Probability contract                  | Invalid prediction probabilities | PASSED |
| Serialization preserves predictions   | Model persistence inconsistency  | PASSED |

All four tests passed successfully.

## 3. Regression demonstration

A regression was intentionally introduced by changing:

`OneHotEncoder(handle_unknown="ignore")`

to:

`OneHotEncoder(handle_unknown="error")`

The test `test_missing_values_and_unknown_categories` failed because the pipeline rejected the unseen category `Special Contract`.

The original implementation was restored, and all four tests passed again.

This demonstrated that the test suite detects a real prediction robustness regression.

## 4. Static analysis and formatting

Ruff was configured and executed.

Commands:

- `uv run ruff check .`
- `uv run ruff format --check .`

Initial linting detected several issues, including unused imports, import ordering, and unused variables. These were corrected.

Final results:

- Ruff check: All checks passed.
- Ruff format: 18 files already formatted.

## 5. Test coverage

Coverage was measured using:

`uv run pytest --cov=src/telco_churn --cov-report=term-missing --cov-report=xml:coverage.xml`

Results:

- Total statements: 121
- Covered statements: 26
- Missed statements: 95
- Overall coverage: 21%

The modules `pipeline.py` and `artifacts.py` achieved 100% coverage.

The data loading, evaluation, metadata, training, and workflow modules remain uncovered.

A useful next improvement would be to add tests for data validation and model evaluation.

The XML report was generated as `coverage.xml`.

## 6. Pre-commit hooks

A `.pre-commit-config.yaml` file was created with two pinned Ruff hooks:

- `ruff-check`
- `ruff-format`

The configuration was validated and the Git hook installed.

The first commit attempt was interrupted because Ruff automatically fixed two lint errors and reformatted the demonstration file.

After staging the corrected file again, the second commit succeeded.

This demonstrated that pre-commit prevents unreviewed automatic changes from silently entering a commit.

The demonstration file was subsequently removed.

## 7. README documentation

The README was extended with:

- Automated test commands.
- Ruff lint and formatting commands.
- Coverage command.
- Pre-commit installation and execution instructions.
- Quality limitations and future improvements.

## 8. SonarQube and Quality Gate reflection

A Quality Gate can combine several indicators to assess software quality before integration or deployment.

Relevant indicators include:

- Test success and reliability.
- Code coverage.
- Static analysis issues.
- Code duplication.
- Maintainability and security findings.

Pytest verifies expected behavior, Ruff checks Python code quality, and Coverage measures executed code.

SonarQube can complement these tools by centralizing static analysis and quality metrics.

The current project has a limited test coverage of 21%, so additional tests should be implemented before defining a strict coverage threshold.

## 9. Conclusion

The project now includes four automated tests, successful Ruff checks, a coverage report, and working pre-commit hooks.

The regression experiment demonstrated the value of automated testing in detecting changes that could break prediction behavior.

Further work should focus on testing data validation, evaluation, metadata generation, and the complete training workflow.
