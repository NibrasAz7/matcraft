//! Interactive wgpu 3-D figure viewport (gaps.md G26).
//!
//! Figures holding `plot3`/`mesh`/`surf`/`quiver3`/`contour3` series get a
//! live GPU viewport inside the figure dock instead of the static SVG
//! bitmap: drag orbits the camera (writing `fig.view` back to the session,
//! like the 2-D path writes `xlim`), scroll zooms, Shift/right-drag pans.
//! Geometry and the orthographic projection mirror [`matplot::to_svg`]'s
//! 3-D path so the viewport and `saveas` exports agree.
//!
//! egui's callback render pass has no depth attachment, so surf faces are
//! painter-sorted far→near per frame on the CPU — the same ordering rule
//! `to_svg` uses — while lines draw last without a depth test (a `mesh`
//! wireframe is its own geometry and box edges stay readable).

use std::sync::Arc;

use egui_wgpu::wgpu;
use matplot::{Figure, SeriesKind};

/// One vertex: normalized position ([-1,1]³ data space) + RGBA colour.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vert {
    pos: [f32; 3],
    col: [f32; 4],
}

/// A triangle plus its normalized-space centroid for painter sorting.
struct Tri {
    v: [Vert; 3],
    c: [f64; 3],
}

/// Screen-space viewport state. `az`/`el` live in `fig.view` (session
/// state); `zoom`/`pan` stay in the app.
#[derive(Clone, Copy)]
pub struct View3d {
    pub zoom: f32,
    pub pan: [f32; 2],
}

impl Default for View3d {
    fn default() -> Self {
        View3d { zoom: 1.0, pan: [0.0, 0.0] }
    }
}

/// Pre-built geometry for one figure revision — line vertex list, sortable
/// triangle list, and the data limits (for tick labels).
pub struct Geom {
    pub id: usize,
    lines: Vec<Vert>,
    tris: Vec<Tri>,
    pub bounds: [f64; 6],
}

static GEOM_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

fn vert(x: f64, y: f64, z: f64, c: matplot::Rgb) -> Vert {
    vert_a(x, y, z, c, 1.0)
}

/// A vertex with opacity `a` (`FaceAlpha`); faces blend over what is
/// already drawn, which the far-to-near order makes correct.
fn vert_a(x: f64, y: f64, z: f64, c: matplot::Rgb, a: f64) -> Vert {
    Vert { pos: [x as f32, y as f32, z as f32], col: [c.0 as f32 / 255.0, c.1 as f32 / 255.0, c.2 as f32 / 255.0, a.clamp(0.0, 1.0) as f32] }
}

/// Flatten a figure's 3-D series into normalized-space GPU vertex lists —
/// the same vertex order and colouring rules as `to_svg`'s 3-D path.
pub fn build_geom(fig: &Figure) -> Geom {
    let [(x0, x1), (y0, y1), (z0, z1)] = matplot::limits3d(fig);
    let (cl, ch) = matplot::caxis(fig);
    let cspan = (ch - cl).abs().max(f64::EPSILON);
    let norm = |v: f64, lo: f64, hi: f64| (v - (lo + hi) / 2.0) / (hi - lo).abs().max(f64::EPSILON) * 2.0;
    let n3 = |p: (f64, f64, f64)| (norm(p.0, x0, x1), norm(p.1, y0, y1), norm(p.2, z0, z1));

    let mut lines: Vec<Vert> = Vec::new();
    let mut tris: Vec<Tri> = Vec::new();
    let mut seg = |a: (f64, f64, f64), bq: (f64, f64, f64), c: matplot::Rgb| {
        let (a, bq) = (n3(a), n3(bq));
        lines.push(vert(a.0, a.1, a.2, c));
        lines.push(vert(bq.0, bq.1, bq.2, c));
    };

    for s in fig.series.iter().filter(|s| s.is_3d()) {
        match s.kind {
            SeriesKind::Line3 => {
                let col = s.spec.color.unwrap_or(matplot::CYCLE[0]);
                let n = s.x.len().min(s.y.len()).min(s.z.len());
                if s.spec.dash != matplot::DashStyle::None {
                    for i in 1..n {
                        let (px, py, pz) = (s.x[i - 1], s.y[i - 1], s.z[i - 1]);
                        let (x, y, z) = (s.x[i], s.y[i], s.z[i]);
                        if [px, py, pz, x, y, z].iter().all(|v| v.is_finite()) {
                            seg((px, py, pz), (x, y, z), col);
                        }
                    }
                }
                if s.spec.marker.is_some() {
                    // Markers as small three-axis crosses (1.2% of each
                    // axis span), so points read from every viewing angle.
                    let half = [(x1 - x0) * 0.012, (y1 - y0) * 0.012, (z1 - z0) * 0.012];
                    for i in 0..n {
                        let (x, y, z) = (s.x[i], s.y[i], s.z[i]);
                        if ![x, y, z].iter().all(|v| v.is_finite()) {
                            continue;
                        }
                        let c = matplot::marker_style(s, i).color;
                        seg((x - half[0], y, z), (x + half[0], y, z), c);
                        seg((x, y - half[1], z), (x, y + half[1], z), c);
                        seg((x, y, z - half[2]), (x, y, z + half[2]), c);
                    }
                }
            }
            SeriesKind::Quiver3 => {
                let col = s.spec.color.unwrap_or(matplot::CYCLE[0]);
                for i in 0..s.x.len().min(s.y.len()).min(s.z.len()).min(s.vectors.len()) {
                    let (u, v, w) = s.vectors[i];
                    let (a, tip) = ((s.x[i], s.y[i], s.z[i]), (s.x[i] + u, s.y[i] + v, s.z[i] + w));
                    seg(a, tip, col);
                    // Two head barbs a fifth of the arrow long, in the plane
                    // of the arrow and the axis it is least aligned with.
                    let len = (u * u + v * v + w * w).sqrt();
                    if len > 0.0 && len.is_finite() {
                        let d = (u / len, v / len, w / len);
                        let ref_axis = if d.2.abs() < 0.9 { (0.0, 0.0, 1.0) } else { (1.0, 0.0, 0.0) };
                        let side = (d.1 * ref_axis.2 - d.2 * ref_axis.1, d.2 * ref_axis.0 - d.0 * ref_axis.2, d.0 * ref_axis.1 - d.1 * ref_axis.0);
                        let sl = (side.0 * side.0 + side.1 * side.1 + side.2 * side.2).sqrt().max(f64::EPSILON);
                        let (h, wdt) = (0.2 * len, 0.08 * len / sl);
                        for sign in [-1.0, 1.0] {
                            let barb =
                                (tip.0 - h * d.0 + sign * wdt * side.0, tip.1 - h * d.1 + sign * wdt * side.1, tip.2 - h * d.2 + sign * wdt * side.2);
                            seg(barb, tip, col);
                        }
                    }
                }
            }
            SeriesKind::Contour3 | SeriesKind::Contour3Base => {
                let base = z0 + 0.01 * (z1 - z0).max(f64::EPSILON);
                for lv in matplot::contour_levels(s, cl, ch) {
                    // Each level takes its colormap colour, like `contour`.
                    let col = fig.cmap.map((lv - cl) / cspan);
                    let z = if s.kind == SeriesKind::Contour3 { lv } else { base };
                    for (a, bq) in matplot::contour_segments(s, lv) {
                        seg((a.0, a.1, z), (bq.0, bq.1, z), col);
                    }
                }
            }
            SeriesKind::TriSurf | SeriesKind::TriMesh => {
                // Triangle meshes: the same colouring as grid surfaces, with
                // the edge-underlay trick (or edge lines when see-through).
                let look = matplot::SurfaceLook::of(s, fig.shading);
                let cmap = |v: f64| fig.cmap.map((v - cl) / cspan);
                let at = |i: usize| -> Option<(f64, f64, f64)> {
                    match (s.x.get(i), s.y.get(i), s.z.get(i)) {
                        (Some(&x), Some(&y), Some(&z)) if x.is_finite() && y.is_finite() && z.is_finite() => Some((x, y, z)),
                        _ => None,
                    }
                };
                for (ti, t) in s.tris.iter().enumerate() {
                    let (Some(a), Some(b), Some(c)) = (at(t[0]), at(t[1]), at(t[2])) else { continue };
                    let outline = s.tri_edges.get(ti).copied();
                    let corners = [a, b, c];
                    let vals: Vec<f64> = t.iter().filter_map(|&i| s.cval(i)).filter(|v| v.is_finite()).collect();
                    let mean = if vals.is_empty() { f64::NAN } else { vals.iter().sum::<f64>() / vals.len() as f64 };
                    let shade = if fig.lighting { matplot::lambert(a, b, c) } else { 1.0 };
                    let (face, edge) = look.colors(cmap(mean), shade);
                    let Some(face) = face else {
                        if let Some(e) = edge {
                            for k in 0..3 {
                                seg(corners[k], corners[(k + 1) % 3], e);
                            }
                        }
                        continue;
                    };
                    let pts = corners.map(n3);
                    let mut key = [0, 1, 2].map(|ax| pts.iter().map(|p| [p.0, p.1, p.2][ax]).sum::<f64>() / 3.0);
                    // A sort height (waterfall curtains sort by their base).
                    if let Some(&zs) = s.levels.first() {
                        key[2] = n3((0.0, 0.0, zs)).2;
                    }
                    let corner_col = |k: usize| match s.cval(t[k]).filter(|v| look.interp && v.is_finite()) {
                        Some(v) => cmap(v).scale(shade),
                        None => face,
                    };
                    let mut tri = |p: [(f64, f64, f64); 3], col: [matplot::Rgb; 3], a: f64| {
                        tris.push(Tri { v: [0, 1, 2].map(|k| vert_a(p[k].0, p[k].1, p[k].2, col[k], a)), c: key });
                    };
                    if look.alpha < 1.0 {
                        // See-through faces: edges drawn as lines.
                        tri(pts, [0, 1, 2].map(corner_col), look.alpha);
                        if let Some(e) = edge {
                            for k in 0..3 {
                                if outline.is_none_or(|m| m & (1 << k) != 0) {
                                    seg(corners[k], corners[(k + 1) % 3], e);
                                }
                            }
                        }
                    } else if let (Some(e), Some(mask)) = (edge, outline) {
                        // Polygon pieces: the underlay shows only along the
                        // outline edges, the face pulled back from just
                        // those (in barycentric terms), so hidden edges stay
                        // hidden and diagonals never show.
                        tri(pts, [e; 3], 1.0);
                        let d = |k: usize| if mask & (1 << k) != 0 { 0.08 } else { 0.0 };
                        // Edge k joins vertices k and k+1, opposite vertex k+2.
                        let opp = [d(1), d(2), d(0)];
                        let inner = [0, 1, 2].map(|i| {
                            let lam = [0, 1, 2].map(|j| if j == i { 1.0 - (0..3).filter(|&q| q != i).map(|q| opp[q]).sum::<f64>() } else { opp[j] });
                            (
                                lam[0] * pts[0].0 + lam[1] * pts[1].0 + lam[2] * pts[2].0,
                                lam[0] * pts[0].1 + lam[1] * pts[1].1 + lam[2] * pts[2].1,
                                lam[0] * pts[0].2 + lam[1] * pts[1].2 + lam[2] * pts[2].2,
                            )
                        });
                        tri(inner, [face; 3], 1.0);
                    } else if let Some(e) = edge {
                        tri(pts, [e; 3], 1.0);
                        let mid = [0, 1, 2].map(|ax| pts.iter().map(|p| [p.0, p.1, p.2][ax]).sum::<f64>() / 3.0);
                        let inset = pts.map(|p| (mid[0] + (p.0 - mid[0]) * 0.88, mid[1] + (p.1 - mid[1]) * 0.88, mid[2] + (p.2 - mid[2]) * 0.88));
                        tri(inset, [face; 3], 1.0);
                    } else {
                        tri(pts, [0, 1, 2].map(corner_col), 1.0);
                    }
                }
            }
            SeriesKind::Mesh | SeriesKind::Surf => {
                let (rows, cols) = s.zshape;
                let vtx = |r: usize, c: usize| -> Option<(f64, f64, f64)> {
                    let i = c * rows + r;
                    match (s.x.get(i), s.y.get(i), s.z.get(i)) {
                        (Some(&x), Some(&y), Some(&z)) if x.is_finite() && y.is_finite() && z.is_finite() => Some((x, y, z)),
                        _ => None,
                    }
                };
                let look = matplot::SurfaceLook::of(s, fig.shading);
                let cmap = |v: f64| fig.cmap.map((v - cl) / cspan);
                // Quads as two triangles each, coloured by their mean colour
                // value; `lighting` Lambert-shades the face. A mesh has
                // white faces, so lines behind it stay hidden.
                for r in 0..rows.saturating_sub(1) {
                    for c in 0..cols.saturating_sub(1) {
                        let vs = [vtx(r, c), vtx(r + 1, c), vtx(r + 1, c + 1), vtx(r, c + 1)];
                        if !vs.iter().all(Option::is_some) {
                            continue;
                        }
                        let corners: [(f64, f64, f64); 4] = vs.map(|v| v.unwrap_or((0.0, 0.0, 0.0)));
                        let shade = if fig.lighting { matplot::lambert(corners[0], corners[1], corners[2]) } else { 1.0 };
                        let mapped = cmap(matplot::quad_cval(s, rows, r, c));
                        let (face, edge) = look.colors(mapped, shade);
                        let Some(face) = face else {
                            // 'FaceColor', 'none': the grid lines only.
                            if let Some(e) = edge {
                                for k in 0..4 {
                                    seg(corners[k], corners[(k + 1) % 4], e);
                                }
                            }
                            continue;
                        };
                        // One sort key per quad: the pieces of a face keep
                        // their push order (the sort is stable), so a
                        // faceted face's inset fill lands on its edge quad.
                        let pts = corners.map(n3);
                        let key = [0, 1, 2].map(|a| pts.iter().map(|p| [p.0, p.1, p.2][a]).sum::<f64>() / 4.0);
                        let cidx = [(r, c), (r + 1, c), (r + 1, c + 1), (r, c + 1)];
                        let corner_col = |k: usize| {
                            let (rr, cc) = cidx[k];
                            match s.cval(cc * rows + rr).filter(|v| look.interp && v.is_finite()) {
                                Some(v) => cmap(v).scale(shade),
                                None => face,
                            }
                        };
                        let mut quad = |p: [(f64, f64, f64); 4], col: [matplot::Rgb; 4], a: f64| {
                            for tri in [[0, 1, 2], [0, 2, 3]] {
                                tris.push(Tri { v: tri.map(|k| vert_a(p[k].0, p[k].1, p[k].2, col[k], a)), c: key });
                            }
                        };
                        let alpha = look.alpha;
                        if alpha < 1.0 {
                            // See-through faces: the edge-quad trick would
                            // cover them, so the edges are drawn as lines.
                            quad(pts, [0, 1, 2, 3].map(corner_col), alpha);
                            if let Some(e) = edge {
                                for k in 0..4 {
                                    seg(corners[k], corners[(k + 1) % 4], e);
                                }
                            }
                        } else if let Some(e) = edge {
                            // Edge quad, then the face inset by 8%: edges
                            // that the painter order hides correctly.
                            quad(pts, [e; 4], 1.0);
                            let inset = pts.map(|p| (key[0] + (p.0 - key[0]) * 0.92, key[1] + (p.1 - key[1]) * 0.92, key[2] + (p.2 - key[2]) * 0.92));
                            quad(inset, [face; 4], 1.0);
                        } else {
                            quad(pts, [0, 1, 2, 3].map(corner_col), 1.0);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Axes box wireframe (12 edges, same corner indexing as `to_svg`).
    let boxc = matplot::box_corners(x0, x1, y0, y1, z0, z1);
    let gray = matplot::Rgb(0xcc, 0xcc, 0xcc);
    for a in 0..8 {
        for &bix in &[a ^ 4, a ^ 2, a ^ 1] {
            if a < bix {
                seg(boxc[a], boxc[bix], gray);
            }
        }
    }
    Geom { id: GEOM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), lines, tris, bounds: [x0, x1, y0, y1, z0, z1] }
}

/// The `to_svg` orthonormal camera basis for `(az, el)` in degrees —
/// `r`/`s` are screen right/up, `c` the view direction.
pub fn view_basis(az: f64, el: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (az, el) = (az.to_radians(), el.to_radians());
    let c = [el.cos() * az.sin(), -el.cos() * az.cos(), el.sin()];
    let hl = (c[0] * c[0] + c[1] * c[1]).sqrt();
    let (rx, ry) = if hl > 1e-9 { (-c[1] / hl, c[0] / hl) } else { (1.0, 0.0) };
    let r = [rx, ry, 0.0];
    let s = [-c[2] * ry, c[2] * rx, c[0] * ry - c[1] * rx];
    (r, s, c)
}

/// Project a normalized point through the camera basis → `(u, v, depth)`.
pub fn project(az: f64, el: f64, n: (f64, f64, f64)) -> (f64, f64, f64) {
    let (r, s, c) = view_basis(az, el);
    (r[0] * n.0 + r[1] * n.1 + r[2] * n.2, s[0] * n.0 + s[1] * n.1 + s[2] * n.2, c[0] * n.0 + c[1] * n.1 + c[2] * n.2)
}

/// NDC `(x, y)` of a normalized point under the same transform the
/// callback's uniform applies — used to overlay tick labels in egui.
pub fn to_ndc(az: f64, el: f64, v: View3d, aspect: f32, n: (f64, f64, f64)) -> (f32, f32) {
    let m = view_matrix(az, el, v, aspect);
    let x = m[0][0] * n.0 as f32 + m[1][0] * n.1 as f32 + m[2][0] * n.2 as f32 + m[3][0];
    let y = m[0][1] * n.0 as f32 + m[1][1] * n.1 as f32 + m[2][1] * n.2 as f32 + m[3][1];
    (x, y)
}

/// Clip-space matrix (column-major, wgpu layout): ortho projection + fit +
/// zoom/pan + depth remap into [0, 1].
fn view_matrix(az: f64, el: f64, v: View3d, aspect: f32) -> [[f32; 4]; 4] {
    let (mut u0, mut u1, mut v0, mut v1, mut d0, mut d1) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..8 {
        let n = (((i >> 2) & 1) as f64 * 2.0 - 1.0, ((i >> 1) & 1) as f64 * 2.0 - 1.0, (i & 1) as f64 * 2.0 - 1.0);
        let p = project(az, el, n);
        u0 = u0.min(p.0);
        u1 = u1.max(p.0);
        v0 = v0.min(p.1);
        v1 = v1.max(p.1);
        d0 = d0.min(p.2);
        d1 = d1.max(p.2);
    }
    let us = (u1 - u0).max(f64::EPSILON);
    let vs = (v1 - v0).max(f64::EPSILON);
    let ds = (d1 - d0).max(f64::EPSILON);
    let dm = (d0 + d1) / 2.0;
    let aspect = f64::from(aspect).max(1e-3);
    let z = f64::from(v.zoom).max(0.02);
    let kx = 0.9 * z * (2.0 / us).min(2.0 / (vs * aspect));
    let ky = 0.9 * z * (2.0 * aspect / us).min(2.0 / vs);
    let kd = 0.9 / ds;
    let rows = [
        [view_basis(az, el).0[0] * kx, view_basis(az, el).0[1] * kx, 0.0, f64::from(v.pan[0])],
        {
            // Clip-space +y is up (SVG's is down, hence no sign flip here).
            let s = view_basis(az, el).1;
            [s[0] * ky, s[1] * ky, s[2] * ky, f64::from(v.pan[1])]
        },
        {
            let c = view_basis(az, el).2;
            [c[0] * kd, c[1] * kd, c[2] * kd, 0.5 - dm * kd]
        },
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut m = [[0.0f32; 4]; 4];
    for (row, rr) in rows.iter().enumerate() {
        for (col, x) in rr.iter().enumerate() {
            m[col][row] = *x as f32;
        }
    }
    m
}

/// Shared GPU state — pipelines, uniform buffer, bind group, and cached
/// vertex buffers keyed by `Geom::id` — stored once in
/// `RenderState.callback_resources` by the app.
struct GpuPipes {
    line_pipe: wgpu::RenderPipeline,
    tri_pipe: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
    verts: std::collections::HashMap<usize, VBufs>,
}

struct VBufs {
    line: wgpu::Buffer,
    tri: wgpu::Buffer,
    nline: u32,
    ntri: u32,
}

/// Create the shared pipeline state — called once per `RenderState` by
/// [`insert_pipes`].
fn new_pipes(device: &wgpu::Device, format: wgpu::TextureFormat) -> GpuPipes {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gpufig"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gpufig"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
struct U { m: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u: U;
struct In { @location(0) p: vec3<f32>, @location(1) c: vec4<f32> };
struct Out { @builtin(position) p: vec4<f32>, @location(0) c: vec4<f32> };
@vertex fn vs(i: In) -> Out { var o: Out; o.p = u.m * vec4<f32>(i.p, 1.0); o.c = i.c; return o; }
@fragment fn fs(i: Out) -> @location(0) vec4<f32> { return i.c; }
"#
            .into(),
        ),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gpufig"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
    let mk = |tri: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpufig"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vert>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: if tri { wgpu::PrimitiveTopology::TriangleList } else { wgpu::PrimitiveTopology::LineList },
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpufig"),
        size: 64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpufig"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
    });
    GpuPipes { line_pipe: mk(false), tri_pipe: mk(true), bind, ubuf, verts: std::collections::HashMap::new() }
}

/// Idempotently insert the shared pipeline state into a `RenderState`'s
/// callback resources. Call once per frame before adding paint callbacks —
/// cheap after the first call.
pub fn insert_pipes(render_state: &egui_wgpu::RenderState) {
    let mut renderer = render_state.renderer.write();
    if renderer.callback_resources.get::<GpuPipes>().is_none() {
        renderer.callback_resources.insert(new_pipes(&render_state.device, render_state.target_format));
    }
}

/// One paint callback — carries its geometry plus the resolved camera.
pub struct GpuFig {
    pub geom: Arc<Geom>,
    pub az: f64,
    pub el: f64,
    pub view: View3d,
    pub aspect: f32,
}

impl egui_wgpu::CallbackTrait for GpuFig {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _enc: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(pipes) = resources.get_mut::<GpuPipes>() else { return Vec::new() };
        if !pipes.verts.contains_key(&self.geom.id) {
            let cap = |vs: usize| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpufig verts"),
                    size: (vs.max(1) * std::mem::size_of::<Vert>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            if pipes.verts.len() >= 16 {
                pipes.verts.clear();
            }
            pipes.verts.insert(
                self.geom.id,
                VBufs {
                    line: cap(self.geom.lines.len()),
                    tri: cap(self.geom.tris.len() * 3),
                    nline: self.geom.lines.len() as u32,
                    ntri: (self.geom.tris.len() * 3) as u32,
                },
            );
        }
        let Some(vb) = pipes.verts.get(&self.geom.id) else { return Vec::new() };
        if !self.geom.lines.is_empty() {
            queue.write_buffer(&vb.line, 0, bytemuck::cast_slice(&self.geom.lines));
        }
        if !self.geom.tris.is_empty() {
            // Painter sort far→near by projected centroid depth (matches
            // `to_svg`): the order is view-dependent, so it happens per frame.
            let (_, _, cdir) = view_basis(self.az, self.el);
            let mut order: Vec<(f64, usize)> =
                self.geom.tris.iter().enumerate().map(|(i, t)| (cdir[0] * t.c[0] + cdir[1] * t.c[1] + cdir[2] * t.c[2], i)).collect();
            order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut flat: Vec<Vert> = Vec::with_capacity(self.geom.tris.len() * 3);
            for (_, i) in order {
                if let Some(t) = self.geom.tris.get(i) {
                    flat.extend_from_slice(&t.v);
                }
            }
            queue.write_buffer(&vb.tri, 0, bytemuck::cast_slice(&flat));
        }
        let m = view_matrix(self.az, self.el, self.view, self.aspect);
        let mut bytes = [0u8; 64];
        for (i, col) in m.iter().enumerate() {
            for (j, v) in col.iter().enumerate() {
                let off = i * 16 + j * 4;
                bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        queue.write_buffer(&pipes.ubuf, 0, &bytes);
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, render_pass: &mut wgpu::RenderPass<'static>, resources: &egui_wgpu::CallbackResources) {
        let Some(pipes) = resources.get::<GpuPipes>() else { return };
        let Some(vb) = pipes.verts.get(&self.geom.id) else { return };
        if vb.ntri > 0 {
            render_pass.set_pipeline(&pipes.tri_pipe);
            render_pass.set_bind_group(0, &pipes.bind, &[]);
            render_pass.set_vertex_buffer(0, vb.tri.slice(..));
            render_pass.draw(0..vb.ntri, 0..1);
        }
        if vb.nline > 0 {
            render_pass.set_pipeline(&pipes.line_pipe);
            render_pass.set_bind_group(0, &pipes.bind, &[]);
            render_pass.set_vertex_buffer(0, vb.line.slice(..));
            render_pass.draw(0..vb.nline, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geom_collects_3d_series_and_box() {
        let mut f = Figure::new();
        // One 2×2 surf quad → 2 triangles; one plot3 segment → 2 line
        // verts; the 12-edge box adds 24 more.
        f.push_grid(
            SeriesKind::Surf,
            vec![1.0, 2.0, 1.0, 2.0],
            vec![1.0, 1.0, 2.0, 2.0],
            vec![0.0, 1.0, 1.0, 0.0],
            2,
            2,
            Vec::new(),
            matplot::LineSpec::new(),
        );
        f.push_xyz(vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0], matplot::LineSpec::new());
        assert!(matplot::is_3d_view(&f));
        let g = build_geom(&f);
        // Faceted (the default): an edge quad and the inset face, two
        // triangles each, sharing one sort key per quad.
        assert_eq!(g.tris.len(), 4);
        assert!(g.tris.windows(2).all(|w| w[0].c == w[1].c));
        assert_eq!(g.lines.len(), 24 + 2);
        f.shading = matplot::Shading::Flat;
        assert_eq!(build_geom(&f).tris.len(), 2);
    }

    #[test]
    fn surface_looks_reach_the_3d_window() {
        let quad = |kind: SeriesKind| {
            let mut f = Figure::new();
            f.push_grid(
                kind,
                vec![1.0, 2.0, 1.0, 2.0],
                vec![1.0, 1.0, 2.0, 2.0],
                vec![0.0, 1.0, 1.0, 0.0],
                2,
                2,
                Vec::new(),
                matplot::LineSpec::new(),
            );
            f
        };
        let colours = |g: &Geom| g.tris.iter().flat_map(|t| t.v.iter().map(|v| v.col)).collect::<Vec<_>>();
        let white = [1.0, 1.0, 1.0, 1.0];
        // A mesh: a coloured edge quad under a white inset face.
        let g = build_geom(&quad(SeriesKind::Mesh));
        assert_eq!(g.tris.len(), 4);
        let c = colours(&g);
        assert!(c[..6].iter().all(|v| *v != white) && c[6..].iter().all(|v| *v == white), "{c:?}");
        // 'EdgeColor','none': one face, no edge quad.
        let mut f = quad(SeriesKind::Surf);
        f.series[0].face.no_edge = true;
        assert_eq!(build_geom(&f).tris.len(), 2);
        // 'FaceColor','none': grid lines only (4 edges + the 12-edge box).
        let mut f = quad(SeriesKind::Surf);
        f.series[0].face.no_face = true;
        let g = build_geom(&f);
        assert_eq!((g.tris.len(), g.lines.len()), (0, 2 * 4 + 24));
        // A fixed face colour and colour data C.
        let mut f = quad(SeriesKind::Surf);
        f.shading = matplot::Shading::Flat;
        f.series[0].colors = vec![matplot::Rgb(255, 0, 0)];
        assert!(colours(&build_geom(&f)).iter().all(|v| *v == [1.0, 0.0, 0.0, 1.0]));
        let mut f = quad(SeriesKind::Surf);
        f.shading = matplot::Shading::Flat;
        f.series[0].cdata = vec![5.0; 4];
        f.push_grid(SeriesKind::Surf, vec![3.0, 4.0, 3.0, 4.0], vec![1.0, 1.0, 2.0, 2.0], vec![0.0; 4], 2, 2, Vec::new(), matplot::LineSpec::new());
        f.series[1].cdata = vec![-5.0; 4];
        let c = colours(&build_geom(&f));
        // The two quads sit at opposite ends of the colormap.
        assert_ne!(c[0], c[c.len() - 1]);
        // A triangle mesh: an edge underlay and an inset face per triangle;
        // polygon pieces edge only their outline.
        let mut f = Figure::new();
        f.push_trimesh(
            SeriesKind::TriSurf,
            vec![0.0, 1.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0; 4],
            vec![[0, 1, 2], [0, 2, 3]],
            matplot::LineSpec::new(),
        );
        assert_eq!((build_geom(&f).tris.len(), build_geom(&f).lines.len()), (4, 24));
        f.series[0].tri_edges = vec![3, 6];
        let g = build_geom(&f);
        assert_eq!((g.tris.len(), g.lines.len()), (4, 24));
        // The face of the first triangle (outline edges 0-1 and 1-2) keeps
        // its corner on the diagonal 2-0 side: vertex 0 moves only along
        // that diagonal, not off it.
        let face = &g.tris[1].v;
        let (v0, v2) = (face[0].pos, face[2].pos);
        assert!((v0[0] - v2[0]).abs() > 1e-6 && (v0[0] - v0[1]).abs() < 1e-6 && (v2[0] - v2[1]).abs() < 1e-6, "{v0:?} {v2:?}");
        // 'FaceAlpha': see-through faces, edges as lines.
        let mut f = quad(SeriesKind::Surf);
        f.series[0].face.alpha = Some(0.4);
        let g = build_geom(&f);
        assert_eq!((g.tris.len(), g.lines.len()), (2, 2 * 4 + 24));
        assert!(colours(&g).iter().all(|v| (v[3] - 0.4).abs() < 1e-6));
    }

    #[test]
    fn view_matrix_and_ndc_stay_finite() {
        let m = view_matrix(-37.5, 30.0, View3d::default(), 1.0);
        assert!(m.iter().flatten().all(|v| v.is_finite()));
        let (x, y) = to_ndc(-37.5, 30.0, View3d::default(), 1.0, (0.0, 0.0, 0.0));
        assert!(x.abs() <= 1.0 && y.abs() <= 1.0);
        // Ortho basis at view(0,0): camera looks along -y, screen-right
        // is +x, so +x projects to +u.
        let (px, _, _) = project(0.0, 0.0, (1.0, 0.0, 0.0));
        assert!(px > 0.0);
    }

    #[test]
    fn up_is_up_in_clip_space() {
        // wgpu clip space has +y up (unlike SVG): the top of the box must
        // land above its bottom, and +x to the right at view(0,0).
        for (az, el) in [(-37.5, 30.0), (0.0, 0.0), (120.0, 45.0), (-60.0, -20.0)] {
            let (_, top) = to_ndc(az, el, View3d::default(), 1.0, (0.0, 0.0, 1.0));
            let (_, bot) = to_ndc(az, el, View3d::default(), 1.0, (0.0, 0.0, -1.0));
            assert!(top > bot, "view({az},{el}): top {top} must be above bottom {bot}");
        }
        let (xr, _) = to_ndc(0.0, 0.0, View3d::default(), 1.0, (1.0, 0.0, 0.0));
        let (xl, _) = to_ndc(0.0, 0.0, View3d::default(), 1.0, (-1.0, 0.0, 0.0));
        assert!(xr > xl);
    }

    #[test]
    fn pan_moves_the_scene_in_clip_space() {
        let v = View3d { zoom: 1.0, pan: [0.25, -0.5] };
        let (x0, y0) = to_ndc(-37.5, 30.0, View3d::default(), 1.0, (0.0, 0.0, 0.0));
        let (x1, y1) = to_ndc(-37.5, 30.0, v, 1.0, (0.0, 0.0, 0.0));
        assert!((x1 - x0 - 0.25).abs() < 1e-6 && (y1 - y0 + 0.5).abs() < 1e-6);
    }
}
