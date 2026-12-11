# Anvil

Tier-0 `#![no_std]` hardware capability ontology and GPU/NPU instruction
router. Anvil sits **side-by-side with QualiaDB** and is an **enabler for
Etalon**.

## Ownership

- **QualiaDB** owns the CPU path: 48-byte nquin sieves, `.q42` graph runtime,
  vault crypto dispatch, and host SIMD. It also **manages** the human-centric
  cryptographic identifier fabric (did:q42 binding, Sanctuary Mode, Human
  Agency, Personal Autonomy) for Webizen / Wellfair.
- **Anvil** does not take that path and is not a QualiaDB crate. Folding it
  in would grow the monolith Etalon was extracted to avoid.
- **Anvil** publishes hardware *facts*: `.q42` SuperBlock ontology, GPU/NPU
  adapter truth, Prism/WGSL specialization hints, memory/DMA routes, and
  tiered identifier *slots* (TPM quote hash, GPU `deviceUUID`, NVMe EUI-64,
  timing fingerprint). QualiaDB decides Sanctuary / vault policy over those
  facts. Etalon binds shaders, `deviceUUID`, and zero-copy vs PCIe from them.
- Etalon may depend on QualiaDB for graph/vault/human-centric fabric. GPU
  routing still comes from Anvil so Etalon does not pull the database engine
  for workgroup sizes.

## Crates

- `anvil-core` — `#![no_std]`, zero external runtime dependencies
- `anvil-gpu` — adapter report + Prism/WGSL specialization hints for Etalon
- `anvil-npu` — graph-slot handles for NPU / WebNN
- `anvil-wasm` — browser bootstrap types (relaxed-simd, WebGPU, WebNN)
- `tools/anvil-scraper` — compiles `schemas/hardware_ontology.yaml` into `assets/anvil_ontology.q42`; `probe` writes a live [`NodeProfile64`](docs/NODE-PROFILE.md) (`assets/anvil_node_profile.np64`)

## Guardrails

- Primitive is an **nquin** (never "qualiaquin")
- Human-rights language: Human Agency, Personal Autonomy, Sanctuary Mode
- "Identity" only for enumerated cryptography-supported identifiers
- Tests use generic placeholders (`0x55`, `0xAA`, `Device_001`, `Node_Alpha`)
- Live host facts are [`NodeProfile64`](docs/NODE-PROFILE.md) (64 bytes, magic `NP64`). Seeded ontology and live profile are separate files. Do not advertise a hardware-attested vault until Qualia reads the profile (N2), Etalon binds `deviceUUID` (N3), and N4’s advertising gate is true on that box. N3 writes the UUID into the existing profile; it does not invent a profile from GPU facts alone.

## Consumers

```toml
# Etalon (GPU / shader routing)
anvil-core = { git = "https://github.com/mediaprophet/anvil", default-features = false, features = ["std"] }
anvil-gpu  = { git = "https://github.com/mediaprophet/anvil" }

# QualiaDB (identifier-fabric facts; Sanctuary policy stays in QualiaDB)
anvil-core = { git = "https://github.com/mediaprophet/anvil", default-features = false, features = ["vault-security"] }
```

## Scraper

```text
cargo run -p anvil-scraper -- ontology
cargo run -p anvil-scraper -- probe
```

`ontology` writes the five seeded SKUs. `probe` writes a live NodeProfile64 for this box. Layout: [`docs/NODE-PROFILE.md`](docs/NODE-PROFILE.md).
