//! Guardrails: no restricted civic terms, nquin naming, generic test bytes.

const LIB: &str = include_str!("../src/lib.rs");
const ID: &str = include_str!("../src/id_fabric.rs");
const IR: &str = include_str!("../src/ir.rs");
const CAL: &str = include_str!("../src/calibrate.rs");
const NP: &str = include_str!("../src/node_profile.rs");
const HP: &str = include_str!("../src/host_probe.rs");
const HMC: &str = include_str!("../src/hmc_streaming.rs");
const MAT: &str = include_str!("../src/maturity_gate.rs");
const RIG: &str = include_str!("../src/display_rig.rs");
const RIG_TOPO: &str = include_str!("../src/display_rig/topology.rs");
const RIG_YAML: &str = include_str!("../src/display_rig/yaml.rs");
const BURST: &str = include_str!("../src/burst_offload.rs");
const SYNC: &str = include_str!("../src/cluster_sync.rs");

fn forbidden(hay: &str) {
    let lower = hay.to_ascii_lowercase();
    assert!(!lower.contains("sovereign"), "human-centric modality");
    assert!(!lower.contains("qualiaquin"), "primitive is nquin");
}

#[test]
fn core_sources_keep_guardrails() {
    for src in [LIB, ID, IR, CAL, NP, HP, HMC, MAT, RIG, RIG_TOPO, RIG_YAML, BURST, SYNC] {
        forbidden(src);
    }
    for src in [HMC, MAT, RIG, RIG_TOPO, RIG_YAML, BURST, SYNC] {
        let lower = src.to_ascii_lowercase();
        assert!(!lower.contains("payload"), "use non-weaponized 'parcel' terminology");
        assert!(!lower.contains("3d asset"), "use Characterized Form terminology");
        assert!(!lower.contains("3d scene"), "use Characterized Place terminology");
    }
    assert!(CAL.contains("0x55"));
    assert!(CAL.contains("0xAA"));
    assert!(ID.contains("Human Agency") || ID.contains("Sanctuary"));
}

#[test]
fn identifier_word_is_enumerated_only() {
    let lower = ID.to_ascii_lowercase();
    // "identity" is reserved; this module talks about identifier slots.
    assert!(!lower.contains("identity"));
    assert!(lower.contains("identifier"));
    let np = NP.to_ascii_lowercase();
    assert!(!np.contains("identity"));
}
