# Engineering Classifier Vocabulary Specification

## Purpose

Define transparent vocabulary rules for identifying engineering disciplines
in PLE-AgentX. Classification identifies the discipline of a task; it does
not guarantee that the current calculation tools can solve that task.

The indicators below describe engineering concepts, not a promise that every
listed phrase is a literal classifier trigger. The executable registry in
`agent/classifier.py` defines the actual phrase matches and contextual rules.
Matching uses normalized phrase boundaries rather than unrestricted substring
or single-word matching.

## Classification principles

1. Prefer specific engineering phrases over generic individual words.
2. Recognize disciplines even when a requested calculation is not implemented.
3. Permit multiple disciplines when the task genuinely spans disciplines.
4. Do not infer a discipline from ambiguous words without sufficient context.
5. Preserve unknown classification for non-engineering tasks.

## 1. Structural engineering

### Core indicators
- beam
- girder
- bending moment
- shear force
- deflection
- simply supported
- uniformly distributed load
- structural steel
- reinforcement
- rebar

### Broader discipline indicators
- steel strut
- Euler buckling
- Euler instability
- reinforcing bar
- reinforced concrete retaining wall
- steel support structure
- axial buckling
- compression member
- welded connection
- gusset plate
- bolted connection
- retaining wall
- structural frame

### Capability boundary
Current calculations cover simply supported beam analysis and simplified
rectangular beam design checks. General connection design, buckling design,
retaining-wall design and structural-code compliance are not implemented.

## 2. Civil engineering

### Core indicators
- excavation
- earthwork
- concrete volume
- formwork
- reinforcement mass
- cut-and-fill
- site grading

### Broader discipline indicators
- embankment
- highway alignment
- culvert
- contour mapping
- terrain model
- topographic survey
- land surveying
- geotechnical investigation

### Capability boundary
Current calculations cover specified concrete, excavation, formwork and
reinforcement quantities. General surveying, road, culvert, embankment and
geotechnical design calculations are not implemented.

## 3. Electrical engineering

### Core indicators
- DC circuit
- Ohm's law
- voltage
- electric current
- single-phase AC
- three-phase AC
- power factor
- resistive circuit

### Broader discipline indicators
- impedance
- short-circuit current
- switchboard
- conductor sizing
- power cable
- cable cross-section
- inverter
- photovoltaic array

### Capability boundary
Current calculations cover DC resistive circuits and single-phase and
balanced three-phase AC power. Cable sizing, fault analysis, inverter design,
protection coordination and electrical-code compliance are not implemented.

## 4. Mechanical engineering

### Core indicators
- Newton's second law
- force
- work done
- kinetic energy
- gravitational potential energy
- rotational torque
- angular velocity
- rotational power

### Broader discipline indicators
- rotating shaft
- transmitted torque
- rolling-element bearing
- bearing selection
- compressor
- gearbox
- gear ratio
- mechanical transmission

### Capability boundary
Current calculations cover force, work, energy, torque and rotational power.
Bearing selection, compressor design, gearbox design, fatigue design and
machine-code compliance are not implemented.

## 5. Fluid mechanics

### Core indicators
- Bernoulli equation
- continuity equation
- Reynolds number
- flow regime
- Darcy friction factor
- Darcy-Weisbach
- head loss
- pipe network
- hydrostatic pressure
- fluid density
- specific gravity
- minor head loss

### Broader discipline indicators
- orifice discharge (only when discharge behaviour is explicit)
- Venturi meter
- water conduit
- flowing pipeline
- frictional resistance
- culvert hydraulics involving water velocity and pressure
- pipe bends
- valve losses

An isolated mention of an orifice does not trigger fluid mechanics. The
classifier recognizes orifice context when both "orifice" and "discharge"
occur. A culvert is a civil-engineering indicator; fluid mechanics is added
when the task also includes hydraulic context such as velocity, pressure,
discharge, flow or hydraulic behaviour.

### Capability boundary
Current calculations cover the implemented fluid-property, hydrostatic,
continuity, Bernoulli, Reynolds, friction-factor, pipe-loss, equivalent
resistance and steady-state pipe-network methods. Dedicated orifice-meter
and Venturi-meter calculations, transient flow and pump/turbine integration
are not implemented.

## 6. Thermodynamics

### Core indicators
- sensible heat
- latent heat
- heat transfer
- thermal conduction
- heat conduction
- convection
- thermal resistance
- first law
- energy balance
- internal energy

### Broader discipline indicators
- entropy
- isothermal expansion
- constant-volume process
- heat engine
- reversible process
- Carnot efficiency
- refrigeration cycle
- vapor-compression cycle
- vapour-compression cycle

### Capability boundary
Current calculations cover sensible and latent heat, conduction, convection,
thermal resistance and first-law energy balance. Entropy calculations,
complete thermodynamic-cycle analysis and heat-engine efficiency calculations
are not implemented.

## 7. Ambiguous terms

The following terms must not independently trigger a discipline:

- power
- load
- pressure
- energy
- survey
- stability
- resistance
- flow
- current
- work
- heat

They may be used only when accompanied by sufficiently specific engineering
context. The classifier therefore uses phrases such as "electrical power",
"pressure loss", "head loss", "thermal resistance" and "work done" rather
than treating the corresponding generic words as independent triggers.
Contextual rules are documented with the relevant discipline above and in
`agent/classifier.py`.

## 8. Interdisciplinary classification

A task may belong to more than one discipline. Examples include:

- Pump and pipe-network analysis: mechanical and fluid.
- Concrete structural design and geotechnical assessment: structural and civil.
- Electrical supply and mechanical equipment: electrical and mechanical.
- Refrigeration equipment and thermodynamic cycle analysis: mechanical and
  thermodynamics.

Do not force a single discipline when multiple disciplines are materially
involved.

## 9. Evaluation safeguards

- Keep the original development benchmark and its historical reports.
- Treat the inspected holdout as an exposed validation set.
- Do not repeatedly tune against the exposed holdout and describe it as
  independent testing.
- Retain unknown-task and ambiguous-language negative controls.
- Create a separate final test set after classifier changes are frozen.
- Report primary-domain and multi-label performance separately.
- Describe classifier confidence as a heuristic, not a calibrated probability.
