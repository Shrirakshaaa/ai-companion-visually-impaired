# Contributing Guidelines

Contributions to improve accessibility, model efficiency on edge hardware, or test coverage are welcome.

## Development Workflow

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
3. Run linting and tests before opening a pull request:
   ```bash
   ruff check src tests scripts
   pytest
   ```
4. Keep hardware-dependent imports lazy inside backend classes so the core package and CI test suite continue to run cleanly without Raspberry Pi GPIO or GPU hardware.
