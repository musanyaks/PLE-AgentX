# PLE-AgentX — Physical Engineering Agent

**PLE-AgentX** is an engineering-focused AI agent developed for the Physical Engineering's Last Exam (PLE). It extends the official PLE custom harness with engineering-domain classification, reusable engineering calculations, input validation, unit conversion, and independent verification.

The project aims to develop a reliable engineering agent capable of interpreting engineering tasks, performing calculations, validating assumptions, and producing technically defensible results.

> **Development status:** Engineering foundation and beam-analysis quality-control workflow implemented. Full competition evaluation and broader engineering-domain integration remain in progress.

## 1. Project objectives

- Build an AI agent that can solve diverse physical engineering tasks.
- Classify engineering problems by discipline.
- Provide reusable and validated engineering calculation modules.
- Apply independent verification to engineering results.
- Integrate engineering workflows with the official PLE harness.
- Improve reliability through automated testing and quality control.

## 2. Architecture

```text
PLE-AgentX/
│
├── agent/
│   ├── classifier.py
│   ├── domains/
│   ├── engineering/
│   │   ├── units.py
│   │   ├── validation.py
│   │   ├── beam.py
│   │   └── beam_workflow.py
│   └── verification/
│       └── beam_checks.py
│
├── config/
├── docs/
├── tests/
│   ├── test_classifier.py
│   ├── test_units.py
│   ├── test_validation.py
│   ├── test_beam.py
│   ├── test_beam_verification.py
│   └── test_beam_workflow.py
│
├── requirements.txt
├── serve.py
├── taskbridge.py
├── submission.yaml
└── README.md
```

## 3. Implemented components

### 3.1 Engineering task classifier

The classifier identifies engineering disciplines from task instructions:

- Structural engineering
- Civil engineering
- Electrical engineering
- Mechanical engineering
- Multi-discipline engineering

Classification provides additional domain guidance to the agent. It does not restrict the agent from identifying other disciplines when inspecting a task.

### 3.2 Engineering unit conversion

The unit conversion module supports conversions across several engineering dimensions:

- Length
- Area
- Volume
- Mass
- Time
- Force
- Pressure and stress
- Energy
- Power
- Temperature

Conversions validate unit compatibility and reject invalid numerical inputs.

### 3.3 Engineering parameter validation

The validation framework checks:

- Missing and null parameters
- Invalid numerical values
- Boolean values supplied as numbers
- Infinite and non-finite values
- Minimum and maximum constraints
- Allowed values
- Unsupported units
- Unexpected parameters when strict validation is enabled

### 3.4 Structural engineering: beam analysis

The initial structural engineering calculation module implements a simply supported beam subjected to a uniformly distributed load across its full span.

It calculates:

- Left support reaction
- Right support reaction
- Maximum shear force
- Maximum bending moment
- Maximum deflection

The calculation uses SI units and the linear-elastic Euler–Bernoulli beam model.

### 3.5 Independent engineering verification

The verification module independently checks calculated beam results, including:

- Vertical equilibrium
- Moment equilibrium
- Support reactions
- Maximum shear
- Maximum bending moment
- Maximum deflection

### 3.6 Beam quality-control workflow

The integrated workflow combines:

1. Input validation
2. Physical parameter checks
3. Beam calculation
4. Independent verification
5. Quality-control status reporting

A result receives `PASS` only when the independent verification succeeds. Invalid inputs are rejected, while calculation or verification failures are reported separately.

## 4. Technology stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core development |
| uv | Python environment and dependency management |
| Docker | Containerized execution |
| WSL2 / Ubuntu | Linux development environment |
| Git | Version control |
| OpenAI-compatible API | Model communication |
| PLE Taskbridge | Competition task communication |
| Python unittest | Automated testing |

## 5. Installation

Clone the project:

```bash
git clone <your-repository-url>
cd PLE-AgentX
```

Create a virtual environment:

```bash
uv venv --python 3.12
```

Install dependencies:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

## 6. Running tests

Run the complete test suite:

```bash
python3 -m unittest discover -s tests -v
```

Compile the project modules:

```bash
python3 -m compileall -q agent tests
```

Check Git whitespace errors:

```bash
git diff --check
```

## 7. Current development status

| Component | Status |
|---|---|
| Project foundation | Implemented |
| Engineering classifier | Implemented |
| Unit conversion | Implemented |
| Parameter validation | Implemented |
| Simply supported beam solver | Implemented |
| Independent beam verification | Implemented |
| Beam quality-control workflow | Implemented |
| Automated unit tests | Implemented |
| Full PLE task evaluation | Pending |
| Expanded engineering solvers | Planned |
| Production-level engineering validation | Pending |

The current automated test suite contains 70 passing tests. This confirms the tested software behaviours, not the correctness of every possible engineering scenario.

## 8. Development roadmap

### Phase 1 — Engineering foundation
- Establish the project architecture.
- Implement engineering classification.
- Build unit conversion and validation.
- Develop structural beam calculations.
- Implement independent verification.

### Phase 2 — Engineering domain expansion
- Structural analysis
- Civil engineering calculations
- Mechanical engineering calculations
- Electrical engineering calculations
- Engineering material properties
- Additional numerical methods

### Phase 3 — Agent intelligence
- Improve task interpretation.
- Develop specialist engineering workflows.
- Integrate calculation tools with model reasoning.
- Improve tool selection and execution reliability.

### Phase 4 — Verification and evaluation
- Expand independent verification.
- Add engineering benchmark tests.
- Evaluate against selected PLE tasks.
- Measure accuracy, reliability and task completion.
- Improve performance based on documented failures.

### Phase 5 — Competition readiness
- Validate submission configuration.
- Build and test the Docker image.
- Configure the authorized model endpoint.
- Run selected public evaluation tasks.
- Review failures and improve the agent.
- Prepare the final competition submission.

## 9. Engineering reliability principles

PLE-AgentX follows these development principles:

- Validate inputs before performing calculations.
- Use explicit units and documented assumptions.
- Reject unsupported or invalid numerical inputs.
- Separate calculation from independent verification.
- Never report an unverified result as verified.
- Preserve the official PLE communication protocol.
- Avoid task-specific hardcoding and unsupported assumptions.
- Maintain automated regression tests.

## 10. Project vision

PLE-AgentX aims to become a reliable, modular engineering AI agent capable of interpreting complex physical engineering problems, selecting appropriate analytical methods, executing calculations, verifying results, and producing technically defensible deliverables.

**Project:** PLE-AgentX
**Focus:** AI-powered physical engineering problem solving
**Language:** Python
**Evaluation:** Physical Engineering's Last Exam (PLE)