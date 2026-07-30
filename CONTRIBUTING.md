# Contributing Guidelines

Thank you for your interest in contributing to the **RF Signal Classification Framework**! We welcome contributions from researchers, engineers, and open-source developers.

---

## 1. Code of Conduct

All contributors are expected to adhere to our [Code of Conduct](CODE_OF_CONDUCT.md) to ensure a welcoming and inclusive environment.

---

## 2. Getting Started

### Prerequisites
- Python >= 3.10
- `git`
- `virtualenv` or `conda`

### Repository Setup
1. Fork and clone the repository:
   ```bash
   git clone https://github.com/anujmundu/rf-signal-classification.git
   cd rf-signal-classification
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On Linux/macOS:
   source .venv/bin/activate
   ```

3. Install dependencies in editable mode:
   ```bash
   pip install -r requirements.txt
   pip install -e .[dev]
   ```

---

## 3. Development Workflow

### Running Unit Tests
Before submitting any changes, ensure all unit tests pass cleanly:
```bash
python -m pytest
```

### Running Validation Scripts
Run individual subsystem validation scripts to verify real dataset pipeline behavior:
```bash
python validate_deployment.py
python validate_observability.py
```

### Code Formatting & Quality
We maintain strict formatting and static typing standards:
- **Formatter**: `black` & `isort`
- **Linter**: `flake8`
- **Type Checker**: `mypy`

Format your code before committing:
```bash
black src/ tests/
isort src/ tests/
mypy src/
```

---

## 4. Commit Message Guidelines

We follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:
- `feat(package)`: New feature or capability
- `fix(package)`: Bug fix
- `docs`: Documentation updates
- `test`: Adding or modifying tests
- `refactor`: Code changes that neither fix a bug nor add a feature

Example:
```text
feat(deployment): implement pluggable ONNX exporter interface
```

---

## 5. Submitting Pull Requests (PR)

1. Create a feature branch off `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. Make your changes and commit them with conventional commit messages.
3. Push to your fork and submit a Pull Request targeting the `main` branch.
4. Ensure CI tests pass on your PR.
