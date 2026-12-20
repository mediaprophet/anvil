//! Structured fail-closed `display-rig.q42.yaml` parser for [`DisplayRigTopology`].
//!
//! Pure `#![no_std]` + `alloc` with zero external crate dependencies. Rejects naive AFR
//! strategies (`"afr"` / `"alternate_frame_rendering"`), unknown keys, malformed numeric tuples,
//! and invalid topology constraints fail-closed.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use alloc::{
    string::{String, ToString},
    vec::Vec,
};

use super::{
    matches_any_ascii_ci, BezelCompensation, ClockSyncLadder, ClusterSyncPolicy,
    DisplayFrustumSpec, DisplayProjectionKind, DisplayRigError, DisplayRigTopology,
    DisplayTransferCurve, GpuAdapterSpec, HostNodeSpec, MultiGpuStrategy, OffAxisFrustum,
    WarpEdgeBlend,
};
use crate::hmc_streaming::AnvilHardwareTier;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RawProjTag {
    DirectView,
    Cylindrical,
    SphericalDome,
    CaveWall,
}

struct DisplayBuilder {
    display_id: String,
    width_px: u32,
    height_px: u32,
    refresh_hz: f32,
    transfer_curve: DisplayTransferCurve,
    proj_tag: RawProjTag,
    bezel: BezelCompensation,
    frustum: OffAxisFrustum,
    lut_3d_id: Option<String>,
    warp_mesh_uri: Option<String>,
    warp_blend: WarpEdgeBlend,
    radius_m: f32,
    arc_degrees: f32,
    fov_degrees: f32,
    wall_width_m: f32,
    wall_height_m: f32,
    origin_m: [f32; 3],
    orientation_quat: [f32; 4],
}

impl Default for DisplayBuilder {
    fn default() -> Self {
        Self {
            display_id: String::new(),
            width_px: 0,
            height_px: 0,
            refresh_hz: 60.0,
            transfer_curve: DisplayTransferCurve::Srgb,
            proj_tag: RawProjTag::DirectView,
            bezel: BezelCompensation::default(),
            frustum: OffAxisFrustum::symmetric(0.577, 0.325, 0.1, 10_000.0),
            lut_3d_id: None,
            warp_mesh_uri: None,
            warp_blend: WarpEdgeBlend::default(),
            radius_m: 10.0,
            arc_degrees: 90.0,
            fov_degrees: 180.0,
            wall_width_m: 4.0,
            wall_height_m: 2.5,
            origin_m: [0.0, 0.0, 0.0],
            orientation_quat: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl DisplayBuilder {
    fn finish(self) -> DisplayFrustumSpec {
        let projection = match self.proj_tag {
            RawProjTag::DirectView => DisplayProjectionKind::DirectViewMonitor {
                bezel: self.bezel,
                frustum: self.frustum,
                lut_3d_id: self.lut_3d_id,
            },
            RawProjTag::Cylindrical => DisplayProjectionKind::CylindricalProjection {
                frustum: self.frustum,
                radius_m: self.radius_m,
                arc_degrees: self.arc_degrees,
                warp_mesh_uri: self.warp_mesh_uri,
                warp_blend: self.warp_blend,
                lut_3d_id: self.lut_3d_id,
            },
            RawProjTag::SphericalDome => DisplayProjectionKind::SphericalDomeProjection {
                frustum: self.frustum,
                radius_m: self.radius_m,
                fov_degrees: self.fov_degrees,
                warp_mesh_uri: self.warp_mesh_uri,
                warp_blend: self.warp_blend,
                lut_3d_id: self.lut_3d_id,
            },
            RawProjTag::CaveWall => DisplayProjectionKind::CaveWallProjection {
                frustum: self.frustum,
                wall_width_m: self.wall_width_m,
                wall_height_m: self.wall_height_m,
                warp_mesh_uri: self.warp_mesh_uri,
                warp_blend: self.warp_blend,
                lut_3d_id: self.lut_3d_id,
            },
        };
        DisplayFrustumSpec {
            display_id: self.display_id,
            width_px: self.width_px,
            height_px: self.height_px,
            refresh_hz: self.refresh_hz,
            transfer_curve: self.transfer_curve,
            projection,
            origin_m: self.origin_m,
            orientation_quat: self.orientation_quat,
        }
    }
}

struct GpuBuilder {
    adapter_id: String,
    hardware_tier: AnvilHardwareTier,
    vram_mib: u32,
    strategy: MultiGpuStrategy,
    ema_gpu_ms: f64,
    displays: Vec<DisplayFrustumSpec>,
}

impl Default for GpuBuilder {
    fn default() -> Self {
        Self {
            adapter_id: String::new(),
            hardware_tier: AnvilHardwareTier::H3,
            vram_mib: 0,
            strategy: MultiGpuStrategy::PerDisplayAffinity,
            ema_gpu_ms: 8.33,
            displays: Vec::new(),
        }
    }
}

#[derive(Default)]
struct HostBuilder {
    node_id: String,
    endpoint: Option<String>,
    qecp_pubkey_hex: Option<String>,
    gpus: Vec<GpuAdapterSpec>,
}

fn strip_comment(line: &str) -> &str {
    let (mut sq, mut dq) = (false, false);
    for (idx, b) in line.bytes().enumerate() {
        match b {
            b'\'' if !dq => sq = !sq,
            b'"' if !sq => dq = !dq,
            b'#' if !sq && !dq => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn unquote(raw: &str) -> &str {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn parse_opt_str(raw: &str) -> Option<String> {
    let v = unquote(raw).trim();
    (!(v.is_empty() || v.eq_ignore_ascii_case("null") || v == "~")).then(|| v.to_string())
}

fn parse_bool(raw: &str, line: usize) -> Result<bool, DisplayRigError> {
    let v = unquote(raw).trim();
    match () {
        _ if v.eq_ignore_ascii_case("true") => Ok(true),
        _ if v.eq_ignore_ascii_case("false") => Ok(false),
        _ => Err(DisplayRigError::InvalidYamlValue { line }),
    }
}

fn parse_tier(raw: &str) -> Result<AnvilHardwareTier, DisplayRigError> {
    let bytes = unquote(raw).trim().as_bytes();
    if bytes.len() == 2 && matches!(bytes[0], b'h' | b'H') && bytes[1].is_ascii_digit() {
        if let Some(t) = AnvilHardwareTier::from_u8(bytes[1] - b'0') {
            return Ok(t);
        }
    }
    Err(DisplayRigError::UnknownHardwareTier)
}

fn parse_proj_tag(raw: &str) -> Result<RawProjTag, DisplayRigError> {
    let s = unquote(raw).trim();
    const TABLE: &[(&[&str], RawProjTag)] = &[
        (&["direct-view-monitor", "direct_view_monitor", "directviewmonitor"], RawProjTag::DirectView),
        (&["cylindrical-projection", "cylindrical_projection", "cylindricalprojection"], RawProjTag::Cylindrical),
        (&["spherical-dome-projection", "spherical_dome_projection", "sphericaldomeprojection"], RawProjTag::SphericalDome),
        (&["cave-wall-projection", "cave_wall_projection", "cavewallprojection"], RawProjTag::CaveWall),
    ];
    TABLE
        .iter()
        .find_map(|(names, tag)| matches_any_ascii_ci(s, names).then_some(*tag))
        .ok_or(DisplayRigError::UnknownProjectionKind)
}

fn parse_tuple<T: core::str::FromStr + Copy + Default, const N: usize>(
    raw: &str,
    line: usize,
) -> Result<[T; N], DisplayRigError> {
    let inner = unquote(raw).trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = [T::default(); N];
    let mut count = 0;
    for part in inner.split(',') {
        if count >= N {
            return Err(DisplayRigError::InvalidYamlValue { line });
        }
        out[count] = part.trim().parse::<T>().map_err(|_| DisplayRigError::InvalidYamlValue { line })?;
        count += 1;
    }
    if count != N {
        return Err(DisplayRigError::InvalidYamlValue { line });
    }
    Ok(out)
}

fn split_kv(content: &str, line: usize) -> Result<(&str, &str), DisplayRigError> {
    let Some(colon) = content.find(':') else {
        return Err(DisplayRigError::MalformedYaml { line });
    };
    let key = content[..colon].trim();
    if key.is_empty() {
        return Err(DisplayRigError::MalformedYaml { line });
    }
    Ok((key, content[colon + 1..].trim()))
}

fn parse_num<T: core::str::FromStr>(raw: &str, line: usize) -> Result<T, DisplayRigError> {
    raw.trim().parse::<T>().map_err(|_| DisplayRigError::InvalidYamlValue { line })
}

fn apply_display_kv(d: &mut DisplayBuilder, key: &str, val: &str, line: usize) -> Result<(), DisplayRigError> {
    match key {
        "display_id" => d.display_id = unquote(val).to_string(),
        "width_px" => d.width_px = parse_num(val, line)?,
        "height_px" => d.height_px = parse_num(val, line)?,
        "refresh_hz" => d.refresh_hz = parse_num(val, line)?,
        "transfer_curve" => d.transfer_curve = DisplayTransferCurve::parse_tag(unquote(val))?,
        "projection" => d.proj_tag = parse_proj_tag(val)?,
        "bezel_mm" => {
            let [l, r, t, b] = parse_tuple::<f32, 4>(val, line)?;
            (d.bezel.left_mm, d.bezel.right_mm, d.bezel.top_mm, d.bezel.bottom_mm) = (l, r, t, b);
        }
        "bezel_px" => {
            let [l, r, t, b] = parse_tuple::<u32, 4>(val, line)?;
            (d.bezel.left_px, d.bezel.right_px, d.bezel.top_px, d.bezel.bottom_px) = (l, r, t, b);
        }
        "frustum" => {
            let [l, r, b, t, n, f] = parse_tuple::<f32, 6>(val, line)?;
            d.frustum = OffAxisFrustum { left_tan: l, right_tan: r, bottom_tan: b, top_tan: t, near_m: n, far_m: f };
        }
        "lut_3d_id" => d.lut_3d_id = parse_opt_str(val),
        "warp_mesh_uri" => d.warp_mesh_uri = parse_opt_str(val),
        "soft_edge_blend_gamma" => d.warp_blend.soft_edge_blend_gamma = parse_num(val, line)?,
        "black_level_lift" => d.warp_blend.black_level_lift = parse_num(val, line)?,
        "overscan_guard_band" => d.warp_blend.overscan_guard_band = parse_num(val, line)?,
        "radius_m" => d.radius_m = parse_num(val, line)?,
        "arc_degrees" => d.arc_degrees = parse_num(val, line)?,
        "fov_degrees" => d.fov_degrees = parse_num(val, line)?,
        "wall_size_m" => {
            let [w, h] = parse_tuple::<f32, 2>(val, line)?;
            (d.wall_width_m, d.wall_height_m) = (w, h);
        }
        "origin_m" => d.origin_m = parse_tuple::<f32, 3>(val, line)?,
        "orientation_quat" => d.orientation_quat = parse_tuple::<f32, 4>(val, line)?,
        _ => return Err(DisplayRigError::UnknownYamlKey { line }),
    }
    Ok(())
}

fn apply_gpu_kv(g: &mut GpuBuilder, key: &str, val: &str, line: usize) -> Result<(), DisplayRigError> {
    match key {
        "adapter_id" => g.adapter_id = unquote(val).to_string(),
        "hardware_tier" => g.hardware_tier = parse_tier(val)?,
        "vram_mib" => g.vram_mib = parse_num(val, line)?,
        "strategy" => g.strategy = MultiGpuStrategy::parse_tag(unquote(val))?,
        "ema_gpu_ms" => g.ema_gpu_ms = parse_num(val, line)?,
        _ => return Err(DisplayRigError::UnknownYamlKey { line }),
    }
    Ok(())
}

fn apply_host_kv(h: &mut HostBuilder, key: &str, val: &str, line: usize) -> Result<(), DisplayRigError> {
    match key {
        "node_id" => h.node_id = unquote(val).to_string(),
        "endpoint" => h.endpoint = parse_opt_str(val),
        "qecp_pubkey_hex" => h.qecp_pubkey_hex = parse_opt_str(val),
        _ => return Err(DisplayRigError::UnknownYamlKey { line }),
    }
    Ok(())
}

#[derive(Default)]
struct ParseState {
    hosts: Vec<HostNodeSpec>,
    hosts_indent: Option<usize>,
    gpus_indent: Option<usize>,
    displays_indent: Option<usize>,
    cur_host: Option<HostBuilder>,
    cur_gpu: Option<GpuBuilder>,
    cur_display: Option<DisplayBuilder>,
}

impl ParseState {
    fn flush_display(&mut self) {
        if let (Some(d), Some(g)) = (self.cur_display.take(), self.cur_gpu.as_mut()) {
            g.displays.push(d.finish());
        }
    }

    fn flush_gpu(&mut self) {
        self.flush_display();
        if let (Some(g), Some(h)) = (self.cur_gpu.take(), self.cur_host.as_mut()) {
            h.gpus.push(GpuAdapterSpec {
                adapter_id: g.adapter_id,
                hardware_tier: g.hardware_tier,
                vram_mib: g.vram_mib,
                strategy: g.strategy,
                ema_gpu_ms: g.ema_gpu_ms,
                displays: g.displays,
            });
        }
    }

    fn flush_host(&mut self) {
        self.flush_gpu();
        if let Some(h) = self.cur_host.take() {
            self.hosts.push(HostNodeSpec {
                node_id: h.node_id,
                endpoint: h.endpoint,
                qecp_pubkey_hex: h.qecp_pubkey_hex,
                gpus: h.gpus,
            });
        }
    }
}

/// Parse and fail-closed validate a declarative `display-rig.q42.yaml` descriptor.
pub fn parse_display_rig_yaml(yaml: &str) -> Result<DisplayRigTopology, DisplayRigError> {
    let mut rig_id = String::new();
    let mut sync_policy = ClusterSyncPolicy::SoftPace;
    let mut clock_sync = ClockSyncLadder::LocalSwapGroup;
    let mut deadline_ms = 16.667_f32;
    let mut rig_locked_exposure = true;
    let mut st = ParseState::default();
    let mut seen_body = false;
    let mut doc_ended = false;

    for (idx, raw_line) in yaml.lines().enumerate() {
        let line_no = idx + 1;
        let clean = strip_comment(raw_line).trim_end();
        if clean.trim().is_empty() {
            continue;
        }
        if doc_ended {
            return Err(DisplayRigError::MalformedYaml { line: line_no });
        }
        let indent = clean.bytes().take_while(|b| *b == b' ').count();
        let trimmed = &clean[indent..];
        if indent == 0 && !seen_body && (trimmed == "---" || trimmed.starts_with("%YAML") || trimmed.starts_with("%TAG")) {
            continue;
        }
        if indent == 0 && trimmed == "..." {
            doc_ended = true;
            continue;
        }
        seen_body = true;

        if let Some(after_dash) = trimmed
            .strip_prefix('-')
            .and_then(|s| if s.is_empty() { Some("") } else { s.strip_prefix(' ') })
        {
            let rest = after_dash.trim();
            if st.displays_indent.is_some_and(|d| indent >= d) {
                st.flush_display();
                let mut d = DisplayBuilder::default();
                if !rest.is_empty() {
                    let (k, v) = split_kv(rest, line_no)?;
                    apply_display_kv(&mut d, k, v, line_no)?;
                }
                st.cur_display = Some(d);
            } else if st.gpus_indent.is_some_and(|g| indent >= g) {
                st.flush_gpu();
                st.displays_indent = None;
                let mut g = GpuBuilder::default();
                if !rest.is_empty() {
                    let (k, v) = split_kv(rest, line_no)?;
                    if k == "displays" && (v.is_empty() || v == "[]") {
                        if v.is_empty() {
                            st.displays_indent = Some(indent + 2);
                        }
                    } else {
                        apply_gpu_kv(&mut g, k, v, line_no)?;
                    }
                }
                st.cur_gpu = Some(g);
            } else if st.hosts_indent.is_some_and(|h| indent >= h) {
                st.flush_host();
                st.gpus_indent = None;
                st.displays_indent = None;
                let mut h = HostBuilder::default();
                if !rest.is_empty() {
                    let (k, v) = split_kv(rest, line_no)?;
                    apply_host_kv(&mut h, k, v, line_no)?;
                }
                st.cur_host = Some(h);
            } else {
                return Err(DisplayRigError::MalformedYaml { line: line_no });
            }
            continue;
        }

        let (key, val) = split_kv(trimmed, line_no)?;
        if indent == 0 {
            st.flush_host();
            (st.hosts_indent, st.gpus_indent, st.displays_indent) = (None, None, None);
            match key {
                "rig_id" => rig_id = unquote(val).to_string(),
                "sync_policy" => sync_policy = ClusterSyncPolicy::parse_tag(unquote(val))?,
                "clock_sync" => clock_sync = ClockSyncLadder::parse_tag(unquote(val))?,
                "deadline_ms" => {
                    deadline_ms = val.parse().map_err(|_| DisplayRigError::InvalidYamlValue { line: line_no })?;
                }
                "rig_locked_exposure" => rig_locked_exposure = parse_bool(val, line_no)?,
                "hosts" => {
                    if !val.is_empty() && val != "[]" {
                        return Err(DisplayRigError::MalformedYaml { line: line_no });
                    }
                    st.hosts_indent = Some(indent);
                }
                _ => return Err(DisplayRigError::UnknownYamlKey { line: line_no }),
            }
        } else if st.displays_indent.is_some_and(|d| indent > d) {
            let d = st.cur_display.as_mut().ok_or(DisplayRigError::MalformedYaml { line: line_no })?;
            apply_display_kv(d, key, val, line_no)?;
        } else if st.gpus_indent.is_some_and(|g| indent > g) {
            st.flush_display();
            st.displays_indent = None;
            if key == "displays" {
                if val.is_empty() {
                    st.displays_indent = Some(indent);
                } else if val != "[]" {
                    return Err(DisplayRigError::MalformedYaml { line: line_no });
                }
            } else {
                let g = st.cur_gpu.as_mut().ok_or(DisplayRigError::MalformedYaml { line: line_no })?;
                apply_gpu_kv(g, key, val, line_no)?;
            }
        } else if st.hosts_indent.is_some_and(|h| indent > h) {
            st.flush_gpu();
            (st.gpus_indent, st.displays_indent) = (None, None);
            if key == "gpus" {
                if val.is_empty() {
                    st.gpus_indent = Some(indent);
                } else if val != "[]" {
                    return Err(DisplayRigError::MalformedYaml { line: line_no });
                }
            } else {
                let h = st.cur_host.as_mut().ok_or(DisplayRigError::MalformedYaml { line: line_no })?;
                apply_host_kv(h, key, val, line_no)?;
            }
        } else {
            return Err(DisplayRigError::MalformedYaml { line: line_no });
        }
    }

    st.flush_host();
    let rig = DisplayRigTopology {
        rig_id,
        sync_policy,
        clock_sync,
        deadline_ms,
        rig_locked_exposure,
        hosts: st.hosts,
    };
    rig.validate()?;
    Ok(rig)
}
