# PLE-AgentX

### An AI-Powered Physical Engineering Agent

<p align="center">
  <strong>Engineering Intelligence | Computational Workflows | Independent Verification</strong>
</p>


<p align="center">
  <a href="#technology-stack">
    <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python 3.12 — Technology Stack">
  </a>
  <a href="#engineering-modules">
    <img src="https://img.shields.io/badge/Engineering-5%20Disciplines-orange" alt="Five Engineering Disciplines">
  </a>
  <a href="#verification-and-quality-control">
    <img src="https://img.shields.io/badge/Verification-Independent-success" alt="Independent Verification">
  </a>
  <a href="#testing-and-validation">
    <img src="https://img.shields.io/badge/Tests-824%20Passing-brightgreen" alt="824 Passing Tests">
  </a>
  <a href="#development-status">
    <img src="https://img.shields.io/badge/Status-Active%20Development-yellow" alt="Active Development">
  </a>
  <a href="#roadmap">
    <img src="https://img.shields.io/badge/Roadmap-View%20Progress-blueviolet" alt="View Project Roadmap">
  </a>
</p>


PLE-AgentX is an engineering-focused AI agent developed for Google's **Physical Engineering's Last Exam (PLE)**.

It extends the official PLE custom harness with engineering-domain classification, reusable calculation modules, structured input validation, unit conversion, independent verification, and tool-driven engineering workflows.

The project combines AI-based task interpretation with deterministic engineering software. Its central principle is that engineering calculations should not be trusted merely because a model produced an answer. Inputs, assumptions, calculations, and outputs should be checked through explicit verification.

> **Development status:** Structural, civil, electrical, mechanical, fluid mechanics, thermodynamics, and engineering materials calculation foundations are implemented and integrated into the agent. Fluid capabilities include combined major and minor pipe head-loss calculations, pipe-network flow-distribution solving, and idealized quadratic pump-curve integration in individual network pipes, supported by independent verification. Core engineering workflows and regression tests are established. Further engineering capabilities, agent reliability improvements, and official competition evaluation remain in progress.

---

## Contents

- [Project Overview](#project-overview)
- [Core Capabilities](#core-capabilities)
- [System Architecture](#system-architecture)
- [Engineering Modules](#engineering-modules)
- [Verification and Quality Control](#verification-and-quality-control)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Testing and Validation](#testing-and-validation)
- [Development Status](#development-status)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [Project Vision](#project-vision)

---

## Project Overview

PLE-AgentX combines AI-based task interpretation with dedicated engineering calculation tools.

The system is designed to:

1. Interpret physical engineering tasks.
2. Identify relevant engineering disciplines.
3. Select and execute supported calculation workflows.
4. Validate inputs and engineering parameters.
5. Independently verify calculated results.
6. Return structured results to the agent for its final response.

The engineering classifier provides domain guidance. It does not prevent the agent from identifying additional disciplines when inspecting a task.

## Core Capabilities

| Capability | Description |
|---|---|
| Engineering classification | Identifies structural, civil, electrical, mechanical, and fluid tasks |
| Unit conversion | Converts supported engineering units |
| Input validation | Checks parameter types, ranges, and numerical validity |
| Engineering calculations | Executes deterministic calculation methods |
| Independent verification | Recalculates and checks supported results |
| Quality control | Controls whether a workflow can report PASS |
| Agent integration | Exposes engineering calculations through agent tools |
| Automated testing | Tests calculation, verification, and integration behaviour |

## System Architecture

PLE-AgentX separates task orchestration, engineering computation, and independent verification.

```text
                 PLE TASK ENVIRONMENT
                          |
                          v
                OFFICIAL PLE HARNESS
                          |
                          v
                 AGENT ORCHESTRATOR
                          |
                          v
                ENGINEERING CLASSIFIER
                          |
          +---------------+---------------+---------------+---------------+---------------+
          |               |               |               |               |
          v               v               v               v               v
      STRUCTURAL        CIVIL         ELECTRICAL       MECHANICAL          FLUID
      WORKFLOWS       WORKFLOWS       WORKFLOWS        WORKFLOWS        WORKFLOWS
          |               |               |               |               |
          +---------------+---------------+---------------+---------------+---------------+
                                          |
                                          v
                                 INPUT VALIDATION
                                          |
                                          v
                                ENGINEERING CALCULATORS
                                          |
                                          v
                              INDEPENDENT VERIFICATION
                                          |
                                          v
                                QUALITY-CONTROL REPORT
                                          |
                                          v
                                    AGENT RESPONSE
```

### Architectural layers

- **Orchestration:** Uses the PLE communication interface and tool-calling loop to interpret tasks and execute available tools.
- **Classification:** Identifies likely engineering domains and supplies relevant guidance to the agent.
- **Calculation:** Implements deterministic engineering equations in dedicated Python modules.
- **Validation:** Checks input types, parameter constraints, and numerical validity.
- **Verification:** Independently recalculates supported results.
- **Quality control:** Combines validation, calculation, and verification into structured reports.

---

## Engineering Modules

### 1. Structural Engineering

Implemented modules:

- `agent/engineering/beam.py`
- `agent/engineering/beam_workflow.py`
- `agent/engineering/structural_design.py`
- `agent/verification/beam_checks.py`
- `agent/verification/structural_checks.py`
- `agent/engineering/truss.py`
- `agent/engineering/truss_workflow.py`
- `agent/verification/truss_checks.py`

**Simply supported beam analysis**

The solver analyses a simply supported prismatic beam subjected to a uniformly distributed load across its full span.

Calculated quantities:

- Left and right support reactions
- Maximum shear force
- Maximum bending moment
- Maximum elastic deflection

The model uses linear-elastic material behaviour, small deflections, constant flexural rigidity, and SI units.

**Rectangular beam design checks**

The structural design module calculates:

- Cross-sectional area
- Second moment of area
- Section modulus
- Bending stress
- Approximate maximum rectangular-section shear stress
- Bending utilization
- Shear utilization
- Optional deflection utilization

The module compares calculated stresses against user-supplied allowable values. It does not claim structural-code compliance.

**Planar 2D pin-jointed truss analysis**

The truss solver uses the matrix-stiffness method to analyse stable, linear-elastic planar trusses.

Calculated quantities:

- Horizontal and vertical nodal displacements
- Support reactions
- Member axial forces, with tension positive and compression negative
- Member lengths

The solver supports multiple nodal load records, restrained degrees of freedom, and stable redundantly supported structures. Unstable or numerically singular systems are rejected.

An independent verifier recalculates member axial forces from the reported displacements and checks member consistency, support constraints, nodal force equilibrium, and global external moment equilibrium. The agent reports `PASS` only when independent verification succeeds.

The model assumes pin-jointed members carrying axial force only, constant elastic properties, small displacements, and static nodal loads. Member self-weight is excluded unless represented by equivalent nodal loads. This module does not perform member capacity or buckling design, connection design, second-order analysis, geometric nonlinear analysis, or structural-code compliance checks.

### 2. Civil Engineering

Implemented modules:

- `agent/engineering/civil_quantities.py`
- `agent/engineering/civil_workflow.py`
- `agent/verification/civil_checks.py`

Five supported quantity calculations:

1. Rectangular concrete volume
2. Cylindrical concrete volume
3. Rectangular excavation volume
4. Rectangular beam formwork area
5. Reinforcement bar mass

The reinforcement calculation supports a default steel density of 7,850 kg/m³ or a user-supplied density.

The workflows validate inputs and independently recalculate quantities before returning a passing verification status.

### 3. Electrical Engineering

Implemented modules:

- `agent/engineering/electrical.py`
- `agent/engineering/electrical_workflow.py`
- `agent/verification/electrical_checks.py`

**DC circuits**

- Ohm's law
- Current
- Electrical power

**Single-phase AC**

- Apparent power
- Real power
- Reactive power

**Balanced three-phase AC**

- Apparent power
- Real power
- Reactive power

AC calculations use RMS voltage and current and documented power-factor assumptions.

The initial implementation does not provide cable sizing, protection coordination, fault analysis, or electrical-code compliance.

### 4. Mechanical Engineering

Implemented modules:

- `agent/engineering/mechanical.py`
- `agent/engineering/mechanical_workflow.py`
- `agent/verification/mechanical_checks.py`

Six supported calculation methods:

| Method | Calculation |
|---|---|
| Newton's second law | Force from mass and acceleration |
| Work done | Work from constant force and parallel displacement |
| Kinetic energy | Translational kinetic energy |
| Gravitational potential energy | Potential energy using mass, height, and gravity |
| Rotational torque | Torque from perpendicular force and moment arm |
| Rotational power | Power from torque and angular velocity |

The methods document their physical assumptions and use SI units.

The initial mechanical module does not implement fatigue design, bearing selection, pressure-vessel design, or machine-code compliance.

### 5. Fluid Mechanics

Implemented modules:

- `agent/engineering/fluid_mechanics.py`
- `agent/engineering/fluid_workflow.py`
- `agent/verification/fluid_checks.py`


Thirteen supported calculation methods:

| Method | Supported calculations |
|---|---|
| Fluid properties | Specific weight and specific gravity from density |
| Hydrostatic pressure | Gauge pressure at a specified fluid depth |
| Continuity | Volumetric flow rate and mass flow rate |
| Bernoulli equation | Downstream pressure using velocity, elevation, pump head, turbine head, and head loss |
| Reynolds number | Dimensionless flow characterization |
| Flow regime | Laminar, transitional, and turbulent classification |
| Darcy friction factor | Laminar friction factor and turbulent Swamee–Jain correlation |
| Darcy–Weisbach head loss | Straight-pipe friction head loss and pressure drop |
| Minor head loss | Localized fitting and component losses using a supplied loss coefficient |
| Combined pipe head loss | Combined Darcy–Weisbach distributed loss and multiple localized losses, including total head loss and pressure drop |
| Series equivalent pipe resistance | Equivalent resistance for 2–5 circular pipes connected in series |
| Parallel equivalent pipe resistance | Equivalent resistance for 2–5 circular pipes connected in parallel |
| Pipe-network analysis | Steady-state flow distribution, junction continuity, boundary supply, pipe hydraulic heads, and optional quadratic pump curves on individual pipes |

The fluid workflows use SI units and independently verify calculated quantities before returning a passing status.

**Model conventions and assumptions**

- Equivalent pipe resistance uses $R_i=8f_iL_i/(g\pi^2D_i^5)$, with head loss expressed as $h=RQ^2$.
- Series arrangements use $R_{\mathrm{eq}}=\sum_i R_i$, assuming common flow through each pipe.
- Parallel arrangements use $R_{\mathrm{eq}}=(\sum_i R_i^{-1/2})^{-2}$, assuming equal head loss across branches.
- Equivalent-resistance calculations support 2–5 circular pipes with caller-supplied, fixed Darcy friction factors and positive pipe lengths and diameters.
- The equivalent-resistance model assumes steady incompressible flow and constant gravity. It excludes minor losses, elevation differences, pumps, turbines, and flow-dependent friction-factor recalculation.
- Combined pipe head loss uses Darcy–Weisbach for distributed loss and the sum of caller-supplied dimensionless loss coefficients for localized losses: $h_f=f(L/D)V^2/(2g)$, $h_m=(\sum K_i)V^2/(2g)$, and $h_{total}=h_f+h_m$. Pressure drop is calculated as $\Delta p=\rho g h_{total}$.
- Combined head-loss calculations assume steady incompressible flow, a common reference mean velocity for all supplied loss coefficients, and caller-supplied friction factor and loss coefficients. The method does not derive fitting coefficients from geometry.
- Pipe-network analysis assumes steady-state incompressible flow through connected circular pipes. Each pipe uses a caller-supplied fixed Darcy friction factor and optional minor-loss coefficient. Each connected component must contain at least one fixed-head boundary node. Junction demands are positive for withdrawals and negative for injections; boundary-node supply or withdrawal is calculated by the solver.
- The pipe-network solver enforces junction continuity and pipe energy relationships, supports reverse flow in pump-free pipes, and reports node hydraulic heads, pipe flow rates, velocities, and continuity residuals. It supports up to 50 nodes and 100 pipes. Individual pipes may optionally specify both a positive pump shut-off head $H_0$ and a non-negative quadratic coefficient $a$, giving the idealized pump curve $H_p=H_0-aQ^2$. Pump-equipped pipes permit forward flow only; for positive $a$, the zero-pump-head point limits the physical operating flow. A zero coefficient represents an ideal constant-head pump. The verifier independently checks pump head and the pipe energy relationship. This model does not represent detailed manufacturer curves or pump equipment performance. Turbines, transient flow, and automatic friction-factor iteration are not supported.
- Hydrostatic pressure is expressed as gauge pressure.
- Bernoulli pressures use a common gauge-pressure reference.
- Bernoulli velocities are non-negative speeds; elevations may be signed.
- Pump head adds energy, while turbine head and head loss subtract energy.
- Standard gravity defaults to 9.80665 m/s².
- Reference water density defaults to 1,000 kg/m³ for specific-gravity calculations.
- Minor head loss uses $h_m=KV^2/(2g)$, where $K$ is a supplied dimensionless loss coefficient and $V$ is its associated reference mean velocity.
- The supplied loss coefficient may represent one fitting or an aggregate of fittings. Aggregated coefficients must use the same reference velocity.
- Minor head loss returns both the localized head loss and its corresponding pressure drop.

The fluid calculations use idealized engineering models. Minor losses are represented using caller-supplied coefficients; the module does not automatically estimate fitting coefficients from geometry. Equivalent pipe resistance calculates an equivalent resistance for a specified series or parallel arrangement. Pipe-network analysis solves steady-state flow distribution under the stated fixed-friction-factor and boundary-head assumptions, with optional idealized quadratic pump curves on individual pipes. The pump model does not perform pump selection or sizing and excludes NPSH, cavitation, efficiency and power calculations, speed variation, and detailed manufacturer curves. Turbine integration, transient-flow and surge analysis, automatic friction-factor iteration, and hydraulic-code compliance are not yet implemented.


### 6. Engineering Materials and Properties

Implemented modules:

- `agent/engineering/materials.py`
- `agent/engineering/materials_workflow.py`
- `agent/verification/materials_checks.py`

The materials module derives the following properties from caller-supplied SI inputs:

| Property | Relationship |
|---|---|
| Shear modulus | $G=E/[2(1+\nu)]$ |
| Bulk modulus | $K=E/[3(1-2\nu)]$ |
| Thermal diffusivity | $\alpha=k/(\rho c_p)$ |
| Specific weight | $\gamma=\rho g$ |

Required inputs are density, Young's modulus, Poisson's ratio, thermal conductivity, specific heat capacity, and gravitational acceleration.

**Model conventions and assumptions**

- The elastic relationships assume a homogeneous, isotropic, linear-elastic material.
- Poisson's ratio must satisfy the strict isotropic stability interval $-1<\nu<0.5$.
- All inputs and outputs use SI units.
- The workflow validates inputs and independently verifies supplied inputs, derived quantities, units, method, and assumptions before returning `PASS`.
- Material properties must be supplied by the caller. The module does not infer material identity or provide an authoritative material-property catalogue.
- These calculations do not replace material testing, applicable design codes, or professional engineering judgement.

---

## Verification and Quality Control

Independent verification is a core architectural feature of PLE-AgentX.

The calculation and verification layers are separate modules. The verifier independently recalculates expected quantities and checks them against calculation outputs.

### Workflow

```text
       ENGINEERING INPUT
               |
               v
       PARAMETER VALIDATION
               |
          +----+----+
          |         |
       INVALID    VALID
          |         |
          v         v
       REJECTED  CALCULATION
                    |
                    v
             INDEPENDENT CHECKS
                    |
              +-----+-----+
              |           |
            PASS         FAIL
              |           |
              v           v
         VERIFIED      FAILED
           RESULT       RESULT
```

### Quality-control principles

- Reject invalid or unsupported input values.
- Check numerical finiteness.
- Enforce method-specific parameter requirements.
- Recalculate results independently.
- Compare expected and reported values using explicit tolerances.
- Prevent failed verification from being reported as a passing result.
- Preserve assumptions and verification details in structured reports.

A `PASS` status means the implemented checks succeeded for the supplied inputs and model assumptions. It is not a certification of engineering safety or regulatory compliance.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Engineering calculations and agent implementation |
| uv | Python environment and dependency management |
| Docker | Containerized execution |
| Ubuntu / WSL2 | Development environment |
| Git and GitHub | Version control and collaboration |
| OpenAI-compatible API | Model communication interface |
| PLE Taskbridge | Competition task communication |
| Python unittest | Automated regression testing |

## Repository Structure

```text
PLE-AgentX/
│
├── agent/
│   ├── __init__.py
│   ├── classifier.py
│   ├── domains/
│   │   └── __init__.py
│   ├── engineering/
│   │   ├── __init__.py
│   │   ├── units.py
│   │   ├── validation.py
│   │   ├── beam.py
│   │   ├── beam_workflow.py
│   │   ├── structural_design.py
│   │   ├── civil_quantities.py
│   │   ├── civil_workflow.py
│   │   ├── electrical.py
│   │   ├── electrical_workflow.py
│   │   ├── mechanical.py
│   │   ├── mechanical_workflow.py
│   │   ├── fluid_mechanics.py
│   │   ├── fluid_workflow.py
│   │   ├── materials.py
│   │   └── materials_workflow.py
│   │
│   └── verification/
│       ├── __init__.py
│       ├── beam_checks.py
│       ├── structural_checks.py
│       ├── civil_checks.py
│       ├── electrical_checks.py
│       ├── mechanical_checks.py
│       ├── fluid_checks.py
│       └── materials_checks.py
│
├── tests/
│   ├── test_agent_loop.py
│   ├── test_beam.py
│   ├── test_beam_verification.py
│   ├── test_beam_workflow.py
│   ├── test_civil_quantities.py
│   ├── test_civil_verification.py
│   ├── test_civil_workflow.py
│   ├── test_classifier.py
│   ├── test_electrical.py
│   ├── test_electrical_verification.py
│   ├── test_electrical_workflow.py
│   ├── test_engineering_tools.py
│   ├── test_fluid_mechanics.py
│   ├── test_fluid_verification.py
│   ├── test_fluid_workflow.py
│   ├── test_mechanical.py
│   ├── test_mechanical_verification.py
│   ├── test_mechanical_workflow.py
│   ├── test_materials.py
│   ├── test_materials_verification.py
│   ├── test_materials_workflow.py
│   ├── test_orchestration.py
│   ├── test_structural_design.py
│   ├── test_structural_verification.py
│   ├── test_units.py
│   └── test_validation.py
│
├── requirements.txt
├── serve.py
├── taskbridge.py
├── submission.yaml
├── README.md
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.12
- uv
- Git
- Docker Desktop with WSL2 integration for containerized execution

### 1. Clone the repository

```bash
git clone https://github.com/musanyaks/PLE-AgentX.git
cd PLE-AgentX
```

### 2. Create a virtual environment

```bash
uv venv --python 3.12
```

### 3. Install dependencies

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

### 4. Run the test suite

```bash
uv run python -m unittest discover -s tests -v
```

### 5. Compile the project

```bash
uv run python -m compileall -q agent tests serve.py
```

### Competition execution

The project retains the official PLE harness entry point and submission configuration.

Competition execution requires the appropriate authorized model endpoint and evaluation configuration. A successful local unit-test run does not by itself demonstrate successful competition execution.

## Testing and Validation

PLE-AgentX uses Python's built-in `unittest` framework.

The automated tests cover:

- Engineering-domain classification
- Unit conversion
- Input validation
- Structural calculations and verification
- Civil quantity calculations and verification
- Electrical calculations and verification
- Mechanical calculations and verification
- Fluid mechanics calculations and verification
- Engineering materials calculations and independent verification
- Engineering workflow behaviour
- Agent tool registration and execution
- Orchestration behaviour

### Latest regression result

```text
Ran 1000 tests
OK
```

Recorded on 14 December 2026, after integrating verified 2D truss analysis and quadratic pump-curve integration.

Additional checks:

```bash
uv run python -m compileall -q agent tests serve.py
git diff --check
git diff --cached --check
```

Test results establish the behaviour covered by the automated suite. They are not proof of correctness for every engineering scenario or a substitute for professional engineering review.

## Development Status

| Component | Status |
|---|---|
| PLE custom harness foundation | Integrated |
| Engineering task classifier | Implemented |
| Unit conversion framework | Implemented |
| Shared input validation | Implemented |
| Structural beam analysis | Implemented |
| Rectangular beam design checks | Implemented |
| Structural independent verification | Implemented |
| Planar 2D truss analysis and independent verification | Implemented |
| Civil quantity calculations | Implemented |
| Civil independent verification | Implemented |
| Electrical calculations | Implemented |
| Electrical independent verification | Implemented |
| Mechanical calculations | Implemented |
| Mechanical independent verification | Implemented |
| Fluid mechanics calculations | Implemented |
| Fluid independent verification | Implemented |
| Pipe-network analysis and flow-distribution solving | Implemented |
| Engineering materials calculations | Implemented |
| Engineering materials independent verification | Implemented |
| Engineering tool integration | Implemented |
| Automated regression tests | 1,000 passing |
| Full official PLE evaluation | Not yet completed |
| Competition performance benchmarking | Pending |

## Roadmap

### Phase 1 — Engineering foundation

- [x] Establish the PLE custom harness project.
- [x] Implement engineering task classification.
- [x] Implement unit conversion.
- [x] Implement shared parameter validation.
- [x] Build structural beam analysis.
- [x] Add independent verification.

### Phase 2 — Multi-discipline engineering

- [x] Structural calculation workflows.
- [x] Civil quantity workflows.
- [x] Electrical calculation workflows.
- [x] Mechanical calculation workflows.
- [x] Integrate calculation tools into the agent.
- [x] Add regression and verification tests.

### Phase 3 — Engineering capability expansion

- [x] Basic fluid mechanics calculations and verification.
- [x] Extended fluid mechanics calculations, including combined major and minor pipe head loss and independent verification.
- [x] Complete pipe-network analysis and flow-distribution solving with independent verification.
- [x] Thermodynamics and heat transfer.
- [ ] HVAC engineering.
- [x] Idealized quadratic pump-curve integration in pipe networks.
- [ ] Pump selection, sizing, and broader piping calculations.
- [x] Expanded structural analysis.
- [x] Engineering materials and properties.
- [ ] Additional numerical methods.

### Phase 4 — Agent intelligence and reliability

- [ ] Improve task interpretation and decomposition.
- [ ] Expand multi-discipline orchestration.
- [ ] Improve engineering method selection.
- [ ] Expand independent verification coverage.
- [ ] Improve structured engineering deliverables.
- [ ] Benchmark tool selection and execution reliability.

### Phase 5 — Competition evaluation

- [ ] Validate the complete submission configuration.
- [ ] Configure the authorized model endpoint.
- [ ] Build and validate the submission container.
- [ ] Run selected public PLE evaluation tasks.
- [ ] Analyze failures and improve the agent.
- [ ] Complete broader evaluation before final submission.

## Limitations

PLE-AgentX is an active engineering software project.

Its current calculation library covers selected analytical methods and simplified engineering models. It does not yet provide comprehensive engineering design across all disciplines.

In particular:

- Independent verification is limited to implemented calculation methods.
- Verification does not prove that the selected physical model is appropriate for every real-world situation.
- User-supplied allowable stresses and design assumptions are not a substitute for applicable engineering codes.
- Code compliance, professional certification, and construction approval are not claimed.
- Full competition performance has not yet been established.

Engineering outputs should be reviewed against actual project requirements, applicable standards, and qualified professional judgement.

## Contributing

Contributions are welcome in engineering calculations, numerical methods, verification, testing, documentation, and agent reliability.

Suggested contribution workflow:

1. Create a focused feature branch.
2. Implement a clearly scoped engineering capability.
3. Document equations, units, and assumptions.
4. Add independent verification.
5. Add positive, negative, and boundary-condition tests.
6. Run the complete regression suite.
7. Review the changes before submitting a pull request.

A new calculation should not be considered complete merely because its calculation function returns a numerical result. Validation, verification, assumptions, and tests are part of the implementation.

## Project Vision

The long-term vision is to develop PLE-AgentX into a modular, reliable engineering AI agent that can:

- Interpret complex physical engineering tasks.
- Decompose problems into appropriate engineering workflows.
- Select suitable analytical methods.
- Execute deterministic calculations.
- Independently verify supported results.
- Communicate assumptions and limitations.
- Produce structured, technically defensible engineering deliverables.

The objective is not simply to make an AI agent that can calculate.

It is to build an AI engineering system whose calculations can be inspected, tested, challenged, and verified.

---

**Project:** PLE-AgentX
**Focus:** AI-powered physical engineering problem solving
**Language:** Python
**Competition:** Google's Physical Engineering's Last Exam (PLE)
**Repository:** https://github.com/musanyaks/PLE-AgentX