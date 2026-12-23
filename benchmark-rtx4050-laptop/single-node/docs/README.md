# RTX benchmark diagrams

The architecture diagrams show components and measurement data flow on one laptop. The timing diagram shows the energy measurement boundary for one request. They deliberately leave command-line options and error-handling branches in the suite documentation and runner source.

| Diagram | Purpose |
|---|---|
| [Full GPU architecture](full-gpu-architecture.svg) | Workload, selected GPU backend, telemetry and offline analysis |
| [Hybrid architecture](hybrid-architecture.svg) | The same measurement pipeline with GPU + CPU/RAM inference |
| [Decode-energy window](decode-energy-window.svg) | Prefill versus the first-token-to-completion interval |

SVGs are the editable vector sources and can be opened in a vector editor. Text remains selectable; no external fonts or image dependencies are required.

Notation: solid arrows indicate requests, responses or measurement flow. Dashed boundaries separate runtime work from after-run analysis. Blue boxes process work, purple boxes hold measurements, and teal boxes identify the execution target or resulting outputs. Backends are alternatives, not simultaneous stages.

The report generator runs after the sweep. Chart generation is a separate manual step. Both use the saved measurements and the same GPU-energy calculation. GPU power excludes CPU/RAM energy; the timing figure records the first-token counting convention explicitly.

Design references: [C4 diagram notation](https://c4model.com/diagrams/notation) and [Microsoft architecture-diagram guidance](https://learn.microsoft.com/en-us/azure/well-architected/architect-role/design-diagrams). These informed the use of consistent abstraction, named relationships and explicit boundaries; these figures are architecture/data-flow views, not a claim of strict C4 conformance.
