//! Interactive wgpu 3-D figure viewport (gaps.md G26).
//!
//! Figures holding `plot3`/`mesh`/`surf`/`quiver3`/`contour3` series get a
//! live GPU viewport inside the figure dock instead of the static SVG
//! bitmap: drag orbits the camera (writing `fig.view` back to the session,
//! like the 2-D path writes `xlim`), scroll zooms, Shift/right-drag pans.
//! Geometry and the orthographic projection mirror [`matplot::to_svg`]'s
//! 3-D path so the viewport and `saveas` exports agree.
//!
//! The host gives egui's render pass a depth buffer ([`DEPTH_BITS`]), so
//! faces, lines and markers are depth-tested per pixel: surfaces that cut
//! through each other meet along a clean line. Everything is also sorted
//! far→near per frame on the CPU (the rule `to_svg` uses), which blends
//! see-through faces in the right order. Lines and face edges become
//! screen-space strips of a fixed pixel width, built per frame for the
//! current view and lifted a hair toward the camera so they win over
//! their own face; edges stay thin whatever the size of their face.

use std::sync::Arc;

use egui_wgpu::wgpu;
use matplot::{Figure, Marker, SeriesKind};

/// One vertex: normalized position ([-1,1]³ data space) + RGBA colour.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vert {
    pos: [f32; 3],
    col: [f32; 4],
}

/// What one sorted item draws.
#[derive(Clone, Copy)]
enum Prim {
    /// A face triangle.
    Tri([Vert; 3]),
    /// A line piece, drawn as a strip `width` points wide on screen.
    Stroke { a: [f64; 3], b: [f64; 3], col: [f32; 4], width: f32 },
    /// A marker of radius `r` points centred on `p`: outlined in `edge`,
    /// and filled with `face` when it has one.
    Mark { p: [f64; 3], shape: Marker, r: f32, edge: [f32; 4], face: Option<[f32; 4]> },
}

/// A primitive and the normalized-space point it sorts by.
struct Item {
    key: [f64; 3],
    prim: Prim,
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

/// Pre-built geometry for one figure revision — the sortable items and
/// the data limits (for tick labels).
pub struct Geom {
    pub id: usize,
    items: Vec<Item>,
    pub bounds: [f64; 6],
}

static GEOM_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

fn rgba(c: matplot::Rgb, a: f64) -> [f32; 4] {
    [c.0 as f32 / 255.0, c.1 as f32 / 255.0, c.2 as f32 / 255.0, a.clamp(0.0, 1.0) as f32]
}

/// A vertex with opacity `a` (`FaceAlpha`); faces blend over what is
/// already drawn, which the far-to-near order makes correct.
fn vert_a(p: [f64; 3], c: matplot::Rgb, a: f64) -> Vert {
    Vert { pos: p.map(|v| v as f32), col: rgba(c, a) }
}

fn mid(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]
}

/// Default width of face edges, the axes box and unstyled lines, points.
const THIN: f32 = 1.0;

/// Bits of the depth buffer the host must give egui's render pass
/// (`NativeOptions::depth_buffer` / `WebOptions::depth_buffer`): the 3-D
/// pipeline is built for that format.
pub const DEPTH_BITS: u8 = 24;

/// How far lines and markers move toward the camera (normalized units, the
/// box spanning 2 per axis) so they pass the depth test over the faces
/// they lie on.
const LIFT: f64 = 0.004;

/// Flatten a figure's 3-D series into normalized-space sortable items —
/// the same vertex order and colouring rules as `to_svg`'s 3-D path.
pub fn build_geom(fig: &Figure) -> Geom {
    let [(x0, x1), (y0, y1), (z0, z1)] = matplot::limits3d(fig);
    let (cl, ch) = matplot::caxis(fig);
    let cspan = (ch - cl).abs().max(f64::EPSILON);
    let norm = |v: f64, lo: f64, hi: f64| (v - (lo + hi) / 2.0) / (hi - lo).abs().max(f64::EPSILON) * 2.0;
    let n3 = |p: (f64, f64, f64)| [norm(p.0, x0, x1), norm(p.1, y0, y1), norm(p.2, z0, z1)];

    let mut items: Vec<Item> = Vec::new();
    // A line piece in data coordinates, sorted by its midpoint.
    let seg = |items: &mut Vec<Item>, a: (f64, f64, f64), b: (f64, f64, f64), c: matplot::Rgb, width: f32| {
        let (a, b) = (n3(a), n3(b));
        items.push(Item { key: mid(a, b), prim: Prim::Stroke { a, b, col: rgba(c, 1.0), width } });
    };
    // A face's edge (normalized coordinates), sorted with the face so it
    // is drawn right after it.
    let edge = |items: &mut Vec<Item>, key: [f64; 3], a: [f64; 3], b: [f64; 3], c: matplot::Rgb| {
        items.push(Item { key, prim: Prim::Stroke { a, b, col: rgba(c, 1.0), width: THIN } });
    };

    for s in fig.series.iter().filter(|s| s.is_3d()) {
        let width = matplot::line_px(s.spec.width, f64::from(THIN)) as f32;
        match s.kind {
            SeriesKind::Line3 => {
                let col = s.spec.color.unwrap_or(matplot::CYCLE[0]);
                let n = s.x.len().min(s.y.len()).min(s.z.len());
                if s.spec.dash != matplot::DashStyle::None {
                    for i in 1..n {
                        let (px, py, pz) = (s.x[i - 1], s.y[i - 1], s.z[i - 1]);
                        let (x, y, z) = (s.x[i], s.y[i], s.z[i]);
                        if [px, py, pz, x, y, z].iter().all(|v| v.is_finite()) {
                            seg(&mut items, (px, py, pz), (x, y, z), col, width);
                        }
                    }
                }
                if let Some(shape) = s.spec.marker {
                    for i in 0..n {
                        let (x, y, z) = (s.x[i], s.y[i], s.z[i]);
                        if ![x, y, z].iter().all(|v| v.is_finite()) {
                            continue;
                        }
                        let st = matplot::marker_style(s, i);
                        let p = n3((x, y, z));
                        let prim = Prim::Mark { p, shape, r: st.radius as f32, edge: rgba(st.color, 1.0), face: st.face.map(|f| rgba(f, 1.0)) };
                        items.push(Item { key: p, prim });
                    }
                }
            }
            SeriesKind::Quiver3 => {
                let col = s.spec.color.unwrap_or(matplot::CYCLE[0]);
                for i in 0..s.x.len().min(s.y.len()).min(s.z.len()).min(s.vectors.len()) {
                    let (u, v, w) = s.vectors[i];
                    let (a, tip) = ((s.x[i], s.y[i], s.z[i]), (s.x[i] + u, s.y[i] + v, s.z[i] + w));
                    seg(&mut items, a, tip, col, width);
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
                            seg(&mut items, barb, tip, col, width);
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
                        seg(&mut items, (a.0, a.1, z), (bq.0, bq.1, z), col, width);
                    }
                }
            }
            SeriesKind::TriSurf | SeriesKind::TriMesh => {
                // Triangle meshes: the same colouring as grid surfaces; a
                // polygon split into triangles edges only its outline.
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
                    let (face, edge_col) = look.colors(cmap(mean), shade);
                    let Some(face) = face else {
                        if let Some(e) = edge_col {
                            for k in 0..3 {
                                seg(&mut items, corners[k], corners[(k + 1) % 3], e, THIN);
                            }
                        }
                        continue;
                    };
                    let pts = corners.map(n3);
                    let mut key = [0, 1, 2].map(|ax| pts.iter().map(|p| p[ax]).sum::<f64>() / 3.0);
                    // A sort height (waterfall curtains sort by their base).
                    if let Some(&zs) = s.levels.first() {
                        key[2] = n3((0.0, 0.0, zs))[2];
                    }
                    let corner_col = |k: usize| match s.cval(t[k]).filter(|v| look.interp && v.is_finite()) {
                        Some(v) => cmap(v).scale(shade),
                        None => face,
                    };
                    let alpha = look.alpha.min(1.0);
                    items.push(Item { key, prim: Prim::Tri([0, 1, 2].map(|k| vert_a(pts[k], corner_col(k), alpha))) });
                    if let Some(e) = edge_col {
                        for k in 0..3 {
                            if outline.is_none_or(|m| m & (1 << k) != 0) {
                                edge(&mut items, key, pts[k], pts[(k + 1) % 3], e);
                            }
                        }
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
                        let (Some(q0), Some(q1), Some(q2), Some(q3)) = (vtx(r, c), vtx(r + 1, c), vtx(r + 1, c + 1), vtx(r, c + 1)) else {
                            continue;
                        };
                        let corners = [q0, q1, q2, q3];
                        let shade = if fig.lighting { matplot::lambert(corners[0], corners[1], corners[2]) } else { 1.0 };
                        let mapped = cmap(matplot::quad_cval(s, rows, r, c));
                        let (face, edge_col) = look.colors(mapped, shade);
                        let Some(face) = face else {
                            // 'FaceColor', 'none': the grid lines only.
                            if let Some(e) = edge_col {
                                for k in 0..4 {
                                    seg(&mut items, corners[k], corners[(k + 1) % 4], e, THIN);
                                }
                            }
                            continue;
                        };
                        // One sort key per quad: the pieces of a face keep
                        // their push order (the sort is stable), so its
                        // edges land on it.
                        let pts = corners.map(n3);
                        let key = [0, 1, 2].map(|a| pts.iter().map(|p| p[a]).sum::<f64>() / 4.0);
                        let cidx = [(r, c), (r + 1, c), (r + 1, c + 1), (r, c + 1)];
                        let corner_col = |k: usize| {
                            let (rr, cc) = cidx[k];
                            match s.cval(cc * rows + rr).filter(|v| look.interp && v.is_finite()) {
                                Some(v) => cmap(v).scale(shade),
                                None => face,
                            }
                        };
                        let alpha = look.alpha.min(1.0);
                        for tri in [[0, 1, 2], [0, 2, 3]] {
                            items.push(Item { key, prim: Prim::Tri(tri.map(|k| vert_a(pts[k], corner_col(k), alpha))) });
                        }
                        if let Some(e) = edge_col {
                            for k in 0..4 {
                                edge(&mut items, key, pts[k], pts[(k + 1) % 4], e);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Axes box wireframe (12 edges, same corner indexing as `to_svg`), in
    // short pieces so each sorts against the surfaces near it.
    let boxc = matplot::box_corners(x0, x1, y0, y1, z0, z1);
    let gray = matplot::Rgb(0xcc, 0xcc, 0xcc);
    const PIECES: usize = 16;
    for a in 0..8 {
        for &bix in &[a ^ 4, a ^ 2, a ^ 1] {
            if a < bix {
                let (p, q) = (boxc[a], boxc[bix]);
                let at = |t: f64| (p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t, p.2 + (q.2 - p.2) * t);
                for k in 0..PIECES {
                    seg(&mut items, at(k as f64 / PIECES as f64), at((k + 1) as f64 / PIECES as f64), gray, THIN);
                }
            }
        }
    }
    Geom { id: GEOM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), items, bounds: [x0, x1, y0, y1, z0, z1] }
}

impl Geom {
    /// The frame's triangle list for a view: items sorted far to near, with
    /// strokes and markers expanded into screen-space shapes for a viewport
    /// `px` pixels across at `ppp` pixels per point.
    fn vertices(&self, az: f64, el: f64, view: View3d, aspect: f32, px: [f32; 2], ppp: f32) -> Vec<Vert> {
        let (r, s, c) = view_basis(az, el);
        let [kx, ky, _, _] = fit(az, el, view, aspect);
        // Pixels per normalized unit along screen right and up.
        let (sx, sy) = (kx * f64::from(px[0]) / 2.0, ky * f64::from(px[1]) / 2.0);
        if !(sx > 0.0 && sy > 0.0 && sx.is_finite() && sy.is_finite()) {
            return Vec::new();
        }
        let ppp = f64::from(ppp.max(0.1));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // A normalized point moved (ox, oy) pixels on screen (y up).
        let shift = |p: [f64; 3], ox: f64, oy: f64| [0, 1, 2].map(|k| p[k] + r[k] * ox / sx + s[k] * oy / sy);
        // Lines and markers sit a hair toward the camera (`c` points at it).
        let lift = |p: [f64; 3]| [0, 1, 2].map(|k| p[k] + c[k] * LIFT);
        let mut order: Vec<(f64, usize)> = self.items.iter().enumerate().map(|(i, it)| (dot(c, it.key), i)).collect();
        order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut out: Vec<Vert> = Vec::with_capacity(self.items.len() * 6);
        let push = |out: &mut Vec<Vert>, p: [[f64; 3]; 3], col: [f32; 4]| out.extend(p.map(|q| Vert { pos: q.map(|v| v as f32), col }));
        // A strip `w` pixels wide from `a` to `b`, with square ends so
        // joined pieces leave no gaps.
        let strip = |out: &mut Vec<Vert>, a: [f64; 3], b: [f64; 3], col: [f32; 4], w: f64| {
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let (dx, dy) = (dot(r, d) * sx, dot(s, d) * sy);
            let len = (dx * dx + dy * dy).sqrt();
            let (ux, uy) = if len > 1e-9 { (dx / len, dy / len) } else { (1.0, 0.0) };
            let h = w / 2.0;
            let (nx, ny) = (-uy * h, ux * h);
            let (ex, ey) = (ux * h, uy * h);
            let a1 = shift(a, -ex + nx, -ey + ny);
            let a2 = shift(a, -ex - nx, -ey - ny);
            let b1 = shift(b, ex + nx, ey + ny);
            let b2 = shift(b, ex - nx, ey - ny);
            push(out, [a1, a2, b2], col);
            push(out, [a1, b2, b1], col);
        };
        for (_, i) in order {
            let Some(item) = self.items.get(i) else { continue };
            match item.prim {
                Prim::Tri(v) => out.extend_from_slice(&v),
                Prim::Stroke { a, b, col, width } => strip(&mut out, lift(a), lift(b), col, f64::from(width) * ppp),
                Prim::Mark { p, shape, r: rad, edge, face } => {
                    let p = lift(p);
                    let rr = f64::from(rad) * ppp;
                    let ring = |n: usize, rad: f64| -> Vec<(f64, f64)> {
                        (0..n).map(|k| (k as f64 * std::f64::consts::TAU / n as f64).sin_cos()).map(|(sn, cs)| (rad * cs, rad * sn)).collect()
                    };
                    // Outline points (screen pixels, y up) of closed shapes;
                    // the others are crossed strokes.
                    let closed: Vec<(f64, f64)> = match shape {
                        Marker::Circle => ring(16, rr),
                        Marker::Point => ring(12, rr * 0.45),
                        Marker::Square => vec![(-rr, -rr), (rr, -rr), (rr, rr), (-rr, rr)],
                        Marker::Diamond => vec![(0.0, rr), (rr, 0.0), (0.0, -rr), (-rr, 0.0)],
                        Marker::TriUp => vec![(0.0, rr), (-rr, -rr), (rr, -rr)],
                        Marker::TriDown => vec![(0.0, -rr), (rr, rr), (-rr, rr)],
                        Marker::TriLeft => vec![(-rr, 0.0), (rr, -rr), (rr, rr)],
                        Marker::TriRight => vec![(rr, 0.0), (-rr, rr), (-rr, -rr)],
                        Marker::Plus | Marker::Cross | Marker::Star => Vec::new(),
                    };
                    if closed.is_empty() {
                        let (arms, len, w): (Vec<f64>, f64, f64) = match shape {
                            Marker::Plus => (vec![0.0, 90.0], rr, 1.6),
                            Marker::Cross => (vec![45.0, 135.0], rr * std::f64::consts::SQRT_2, 1.6),
                            _ => (vec![90.0, 30.0, 150.0], rr * 1.4, 1.4),
                        };
                        for deg in arms {
                            let (sn, cs) = f64::to_radians(deg).sin_cos();
                            strip(&mut out, shift(p, -cs * len, -sn * len), shift(p, cs * len, sn * len), edge, w * ppp);
                        }
                        continue;
                    }
                    let at = |k: usize| closed.get(k % closed.len()).map(|&(ox, oy)| shift(p, ox, oy)).unwrap_or(p);
                    if let Some(f) = face {
                        for k in 0..closed.len() {
                            push(&mut out, [p, at(k), at(k + 1)], f);
                        }
                    }
                    let w = if face.is_some() { 1.0 } else { 1.2 } * ppp;
                    for k in 0..closed.len() {
                        strip(&mut out, at(k), at(k + 1), edge, w);
                    }
                }
            }
        }
        out
    }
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

/// The orthographic fit of the box for a view: clip-space units per
/// normalized unit along screen right (`kx`) and up (`ky`), the depth
/// scale and the depth midpoint.
fn fit(az: f64, el: f64, v: View3d, aspect: f32) -> [f64; 4] {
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
    let aspect = f64::from(aspect).max(1e-3);
    let z = f64::from(v.zoom).max(0.02);
    let kx = 0.9 * z * (2.0 / us).min(2.0 / (vs * aspect));
    let ky = 0.9 * z * (2.0 * aspect / us).min(2.0 / vs);
    [kx, ky, 0.9 / ds, (d0 + d1) / 2.0]
}

/// Clip-space matrix (column-major, wgpu layout): ortho projection + fit +
/// zoom/pan + depth remap into [0.05, 0.95], nearer points smaller (the
/// depth buffer clears to 1 and keeps the least).
fn view_matrix(az: f64, el: f64, v: View3d, aspect: f32) -> [[f32; 4]; 4] {
    let [kx, ky, kd, dm] = fit(az, el, v, aspect);
    let (r, s, c) = view_basis(az, el);
    // Clip-space +y is up (SVG's is down, hence no sign flip here).
    let rows = [
        [r[0] * kx, r[1] * kx, 0.0, f64::from(v.pan[0])],
        [s[0] * ky, s[1] * ky, s[2] * ky, f64::from(v.pan[1])],
        [-c[0] * kd, -c[1] * kd, -c[2] * kd, 0.5 + dm * kd],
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

/// Shared GPU state — pipeline, uniform buffer, bind group, and cached
/// vertex buffers keyed by `Geom::id` — stored once in
/// `RenderState.callback_resources` by the app.
struct GpuPipes {
    tri_pipe: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
    verts: std::collections::HashMap<usize, VBuf>,
}

/// A figure's vertex buffer: room for `cap` vertices, `n` in use.
struct VBuf {
    buf: wgpu::Buffer,
    cap: usize,
    n: u32,
}

/// The depth format matching [`DEPTH_BITS`].
pub fn depth_format() -> Option<wgpu::TextureFormat> {
    egui_wgpu::depth_format_from_bits(DEPTH_BITS, 0)
}

/// Create the shared pipeline state — called once per `RenderState` by
/// [`insert_pipes`]. `depth` is the render pass's depth format, if any.
fn new_pipes(device: &wgpu::Device, format: wgpu::TextureFormat, depth: Option<wgpu::TextureFormat>) -> GpuPipes {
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
    let tri_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
            targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: depth.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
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
    GpuPipes { tri_pipe, bind, ubuf, verts: std::collections::HashMap::new() }
}

/// Idempotently insert the shared pipeline state into a `RenderState`'s
/// callback resources. Call once per frame before adding paint callbacks —
/// cheap after the first call.
pub fn insert_pipes(render_state: &egui_wgpu::RenderState) {
    let mut renderer = render_state.renderer.write();
    if renderer.callback_resources.get::<GpuPipes>().is_none() {
        renderer.callback_resources.insert(new_pipes(&render_state.device, render_state.target_format, depth_format()));
    }
}

/// One paint callback — carries its geometry plus the resolved camera.
pub struct GpuFig {
    pub geom: Arc<Geom>,
    pub az: f64,
    pub el: f64,
    pub view: View3d,
    pub aspect: f32,
    /// The viewport's size in points (line widths and markers are drawn
    /// in screen units).
    pub size: [f32; 2],
}

impl egui_wgpu::CallbackTrait for GpuFig {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _enc: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(pipes) = resources.get_mut::<GpuPipes>() else { return Vec::new() };
        let ppp = screen.pixels_per_point;
        // The sort and the screen-space strips depend on the view, so the
        // vertex list is rebuilt every frame.
        let flat = self.geom.vertices(self.az, self.el, self.view, self.aspect, [self.size[0] * ppp, self.size[1] * ppp], ppp);
        if !pipes.verts.contains_key(&self.geom.id) && pipes.verts.len() >= 16 {
            pipes.verts.clear();
        }
        let fits = pipes.verts.get(&self.geom.id).is_some_and(|vb| vb.cap >= flat.len());
        if !fits {
            let cap = flat.len().max(1).next_power_of_two();
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpufig verts"),
                size: (cap * std::mem::size_of::<Vert>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            pipes.verts.insert(self.geom.id, VBuf { buf, cap, n: 0 });
        }
        let Some(vb) = pipes.verts.get_mut(&self.geom.id) else { return Vec::new() };
        if !flat.is_empty() {
            queue.write_buffer(&vb.buf, 0, bytemuck::cast_slice(&flat));
        }
        vb.n = flat.len() as u32;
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
        if vb.n > 0 {
            render_pass.set_pipeline(&pipes.tri_pipe);
            render_pass.set_bind_group(0, &pipes.bind, &[]);
            render_pass.set_vertex_buffer(0, vb.buf.slice(..));
            render_pass.draw(0..vb.n, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts of face triangles, line pieces and markers.
    fn census(g: &Geom) -> (usize, usize, usize) {
        let tris = g.items.iter().filter(|i| matches!(i.prim, Prim::Tri(_))).count();
        let strokes = g.items.iter().filter(|i| matches!(i.prim, Prim::Stroke { .. })).count();
        (tris, strokes, g.items.len() - tris - strokes)
    }

    /// The colours of every face vertex.
    fn face_colours(g: &Geom) -> Vec<[f32; 4]> {
        g.items
            .iter()
            .filter_map(|i| match i.prim {
                Prim::Tri(v) => Some(v.map(|v| v.col)),
                _ => None,
            })
            .flatten()
            .collect()
    }

    /// The axes box: 12 edges in 16 pieces each.
    const BOX: usize = 12 * 16;

    #[test]
    fn geom_collects_3d_series_and_box() {
        let mut f = Figure::new();
        // One 2x2 surf quad (two triangles and four edges), one plot3
        // segment, and the axes box.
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
        assert_eq!(census(&g), (2, 4 + 1 + BOX, 0));
        // Faceted (the default): the face's edges share its sort key and
        // come right after it.
        assert!(g.items[..6].windows(2).all(|w| w[0].key == w[1].key));
        assert!(matches!(g.items[2].prim, Prim::Stroke { .. }));
        f.shading = matplot::Shading::Flat;
        assert_eq!(census(&build_geom(&f)), (2, 1 + BOX, 0));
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
        let white = [1.0, 1.0, 1.0, 1.0];
        // A mesh: a white face with coloured edges.
        let g = build_geom(&quad(SeriesKind::Mesh));
        assert_eq!(census(&g), (2, 4 + BOX, 0));
        assert!(face_colours(&g).iter().all(|v| *v == white));
        let edge = g.items.iter().find_map(|i| match i.prim {
            Prim::Stroke { col, .. } if i.key == g.items[0].key => Some(col),
            _ => None,
        });
        assert!(edge.is_some_and(|c| c != white), "{:?}", edge.map(|c| c.to_vec()));
        // 'EdgeColor','none': the face alone.
        let mut f = quad(SeriesKind::Surf);
        f.series[0].face.no_edge = true;
        assert_eq!(census(&build_geom(&f)), (2, BOX, 0));
        // 'FaceColor','none': grid lines only.
        let mut f = quad(SeriesKind::Surf);
        f.series[0].face.no_face = true;
        assert_eq!(census(&build_geom(&f)), (0, 4 + BOX, 0));
        // A fixed face colour and colour data C.
        let mut f = quad(SeriesKind::Surf);
        f.shading = matplot::Shading::Flat;
        f.series[0].colors = vec![matplot::Rgb(255, 0, 0)];
        assert!(face_colours(&build_geom(&f)).iter().all(|v| *v == [1.0, 0.0, 0.0, 1.0]));
        let mut f = quad(SeriesKind::Surf);
        f.shading = matplot::Shading::Flat;
        f.series[0].cdata = vec![5.0; 4];
        f.push_grid(SeriesKind::Surf, vec![3.0, 4.0, 3.0, 4.0], vec![1.0, 1.0, 2.0, 2.0], vec![0.0; 4], 2, 2, Vec::new(), matplot::LineSpec::new());
        f.series[1].cdata = vec![-5.0; 4];
        let c = face_colours(&build_geom(&f));
        // The two quads sit at opposite ends of the colormap.
        assert_ne!(c[0], c[c.len() - 1]);
        // A triangle mesh: each triangle edged; polygon pieces edge only
        // their outline, never the diagonal between them.
        let mut f = Figure::new();
        f.push_trimesh(
            SeriesKind::TriSurf,
            vec![0.0, 1.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0; 4],
            vec![[0, 1, 2], [0, 2, 3]],
            matplot::LineSpec::new(),
        );
        assert_eq!(census(&build_geom(&f)), (2, 6 + BOX, 0));
        f.series[0].tri_edges = vec![3, 6];
        let g = build_geom(&f);
        assert_eq!(census(&g), (2, 4 + BOX, 0));
        let diagonal = g.items.iter().any(|i| match i.prim {
            Prim::Stroke { a, b, .. } => (a[0] - a[1]).abs() < 1e-9 && (b[0] - b[1]).abs() < 1e-9 && (a[0] - b[0]).abs() > 1.0,
            _ => false,
        });
        assert!(!diagonal);
        // 'FaceAlpha': see-through faces keep their edges.
        let mut f = quad(SeriesKind::Surf);
        f.series[0].face.alpha = Some(0.4);
        let g = build_geom(&f);
        assert_eq!(census(&g), (2, 4 + BOX, 0));
        assert!(face_colours(&g).iter().all(|v| (v[3] - 0.4).abs() < 1e-6));
    }

    #[test]
    fn markers_keep_their_shape_and_fill() {
        let mut f = Figure::new();
        let mut spec = matplot::LineSpec::parse("o");
        spec.dash = matplot::DashStyle::None;
        f.push_xyz(vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0], spec.clone());
        spec.marker_face = Some(matplot::Rgb(255, 0, 0));
        spec.marker = Some(matplot::Marker::Square);
        f.push_xyz(vec![0.5], vec![0.5], vec![0.5], spec);
        let g = build_geom(&f);
        assert_eq!(census(&g), (0, BOX, 3));
        let marks: Vec<(matplot::Marker, bool)> = g
            .items
            .iter()
            .filter_map(|i| match i.prim {
                Prim::Mark { shape, face, .. } => Some((shape, face.is_some())),
                _ => None,
            })
            .collect();
        assert_eq!(marks, vec![(matplot::Marker::Circle, false), (matplot::Marker::Circle, false), (matplot::Marker::Square, true)]);
        // On screen: a hollow circle is a ring of 16 strips, a filled square
        // four fan triangles and its outline.
        let v = g.vertices(-37.5, 30.0, View3d::default(), 1.0, [400.0, 400.0], 1.0);
        assert_eq!(v.len(), (BOX + 16 + 16) * 6 + (4 + 4 * 2) * 3);
    }

    #[test]
    fn strokes_keep_their_pixel_width_and_hide_behind_faces() {
        let mut f = Figure::new();
        // A big flat face at z = 1 and a long line under it at z = 0.
        f.push_grid(
            SeriesKind::Surf,
            vec![0.0, 10.0, 0.0, 10.0],
            vec![0.0, 0.0, 10.0, 10.0],
            vec![1.0; 4],
            2,
            2,
            Vec::new(),
            matplot::LineSpec::new(),
        );
        f.series[0].face.no_edge = true;
        f.series[0].colors = vec![matplot::Rgb(0, 0, 255)];
        let mut spec = matplot::LineSpec::new();
        spec.width = Some(2.0);
        spec.color = Some(matplot::Rgb(255, 0, 0));
        f.push_xyz(vec![0.0, 10.0], vec![5.0, 5.0], vec![0.0, 0.0], spec);
        let g = build_geom(&f);
        let (az, el, view) = (-37.5, 30.0, View3d { zoom: 1.5, pan: [0.0, 0.0] });
        let (w, h) = (600.0f32, 400.0f32);
        let v = g.vertices(az, el, view, w / h, [w, h], 2.0);
        // Seen from above, the line is drawn before the face covering it.
        let face_at = v.iter().position(|q| q.col == [0.0, 0.0, 1.0, 1.0]).unwrap_or(usize::MAX);
        let line_at = v.iter().position(|q| q.col == [1.0, 0.0, 0.0, 1.0]).unwrap_or(usize::MAX);
        assert!(line_at < face_at, "line {line_at}, face {face_at}");
        // The line strip is 2 pt (= 1 + 1.5 * 4/3 px at 1 pixel per point,
        // doubled at 2) wide on screen, whatever the zoom.
        let px = |q: &Vert| {
            let (x, y) = to_ndc(az, el, view, w / h, (f64::from(q.pos[0]), f64::from(q.pos[1]), f64::from(q.pos[2])));
            (f64::from(x) * f64::from(w) / 2.0, f64::from(y) * f64::from(h) / 2.0)
        };
        let strip: Vec<(f64, f64)> = v[line_at..line_at + 6].iter().map(px).collect();
        let (a1, a2) = (strip[0], strip[1]);
        let width = ((a1.0 - a2.0).powi(2) + (a1.1 - a2.1).powi(2)).sqrt();
        let want = matplot::line_px(Some(2.0), f64::from(THIN)) * 2.0;
        assert!((width - want).abs() < 1e-3, "{width} vs {want}");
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

    const W: u32 = 1024;
    const H: u32 = 768;
    const FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// The Studio's 3-D figure view, driven by scripted input and drawn by
    /// egui's own wgpu renderer (the one the window uses, paint callbacks
    /// included) into an offscreen texture: the pixels a window would show,
    /// without opening one. `None` when the machine has no GPU adapter.
    struct Offscreen {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: egui_wgpu::Renderer,
        ctx: egui::Context,
        t: f64,
        /// Keys held this frame (Shift while Shift-dragging).
        mods: egui::Modifiers,
    }

    impl Offscreen {
        fn new() -> Option<Self> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
            let options = egui_wgpu::RendererOptions { depth_stencil_format: depth_format(), ..Default::default() };
            let mut renderer = egui_wgpu::Renderer::new(&device, FMT, options);
            renderer.callback_resources.insert(new_pipes(&device, FMT, depth_format()));
            Some(Offscreen { device, queue, renderer, ctx: egui::Context::default(), t: 0.0, mods: egui::Modifiers::NONE })
        }

        /// Run one frame of figure 1 with `events` and return its RGBA pixels.
        fn frame(&mut self, app: &mut crate::MatApp, events: Vec<egui::Event>) -> Vec<u8> {
            self.t += 1.0 / 60.0;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(W as f32, H as f32))),
                time: Some(self.t),
                predicted_dt: 1.0 / 60.0,
                events,
                ..Default::default()
            };
            let mut out = self.ctx.run_ui(input, |ui| app.figure_3d(ui, 0, 0.0, false));
            for (id, deltas) in &out.textures_delta.set {
                for delta in deltas {
                    self.renderer.update_texture(&self.device, &self.queue, *id, delta);
                }
            }
            let prims = self.ctx.tessellate(out.shapes, out.pixels_per_point);
            let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [W, H], pixels_per_point: out.pixels_per_point };
            let size = wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 };
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FMT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            // The depth buffer the app asks eframe for, cleared to 1 per frame.
            let depth = depth_format().map(|format| {
                self.device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("offscreen depth"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            });
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let mut cmds = self.renderer.update_buffers(&self.device, &self.queue, &mut enc, &prims, &screen);
            {
                let bg = self.ctx.global_style().visuals.panel_fill;
                let c = |v: u8| f64::from(v) / 255.0;
                let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("offscreen"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: c(bg.r()), g: c(bg.g()), b: c(bg.b()), a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: depth.as_ref().map(|view| wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.renderer.render(&mut pass.forget_lifetime(), &prims, &screen);
            }
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("offscreen"),
                size: u64::from(W * H * 4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
                },
                size,
            );
            cmds.push(enc.finish());
            self.queue.submit(cmds);
            buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            let px = buf.slice(..).get_mapped_range().map(|v| v.to_vec()).unwrap_or_default();
            for id in &out.textures_delta.free {
                self.renderer.free_texture(id);
            }
            // Every delta was applied above; mark them handled.
            out.textures_delta.clear();
            px
        }

        fn press(&mut self, app: &mut crate::MatApp, button: egui::PointerButton, pressed: bool, p: egui::Pos2) -> Vec<u8> {
            let modifiers = self.mods;
            self.frame(app, vec![egui::Event::PointerButton { pos: p, button, pressed, modifiers }])
        }

        /// Drag from `a` by `by` in `steps` moves (holding `button`, with
        /// Shift if asked), then hold still for three frames and release.
        /// Returns the held frames.
        fn drag(
            &mut self,
            app: &mut crate::MatApp,
            button: egui::PointerButton,
            shift: bool,
            a: egui::Pos2,
            by: egui::Vec2,
            steps: usize,
        ) -> Vec<Vec<u8>> {
            self.mods = if shift { egui::Modifiers::SHIFT } else { egui::Modifiers::NONE };
            let _ = self.frame(app, vec![egui::Event::ModifiersChanged(self.mods), egui::Event::PointerMoved(a)]);
            let _ = self.press(app, button, true, a);
            for k in 1..=steps {
                let _ = self.frame(app, vec![egui::Event::PointerMoved(a + by * (k as f32 / steps as f32))]);
            }
            let held: Vec<Vec<u8>> = (0..3).map(|_| self.frame(app, Vec::new())).collect();
            let _ = self.press(app, button, false, a + by);
            self.mods = egui::Modifiers::NONE;
            let _ = self.frame(app, vec![egui::Event::ModifiersChanged(self.mods)]);
            held
        }
    }

    /// Write `px` as `<name>.png` into the folder `MATCRAFT_SHOTS` names, if set.
    fn save_shot(name: &str, px: &[u8]) {
        let Some(dir) = std::env::var_os("MATCRAFT_SHOTS") else { return };
        let Ok(file) = std::fs::File::create(std::path::Path::new(&dir).join(format!("{name}.png"))) else { return };
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        // Blending leaves partial alpha in the target; a window shows it opaque.
        let opaque: Vec<u8> = px.chunks(4).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        if let Ok(mut w) = enc.write_header() {
            let _ = w.write_image_data(&opaque);
        }
    }

    /// Pixels that differ between two frames.
    fn changed(a: &[u8], b: &[u8]) -> usize {
        a.chunks(4).zip(b.chunks(4)).filter(|(p, q)| p[..3] != q[..3]).count()
    }

    fn app_with(code: &str) -> crate::MatApp {
        let mut app = crate::MatApp::with_options(crate::MatAppOptions::default());
        let _ = app.exec_command("eval.line", serde_json::json!({ "code": code }));
        app
    }

    #[test]
    fn rendered_3d_window_orbits_pans_and_zooms_without_jitter() {
        let Some(mut g) = Offscreen::new() else {
            eprintln!("no GPU adapter: offscreen 3-D render skipped");
            return;
        };
        let mut app = app_with("surf(peaks(25)); title('peaks'); colorbar");
        let c = egui::pos2(480.0, 400.0);
        let _ = g.frame(&mut app, vec![egui::Event::PointerMoved(c)]);
        let start = g.frame(&mut app, Vec::new());
        save_shot("orbit0_start", &start);
        // Something is drawn: well over a tenth of the frame is not background.
        let bg = start[..4].to_vec();
        assert!(start.chunks(4).filter(|p| p[..3] != bg[..3]).count() > (W * H / 10) as usize);
        // Orbit: drag 80 px right and 40 px down. The view follows the
        // pointer exactly, and a pointer held still keeps the picture still.
        let held = g.drag(&mut app, egui::PointerButton::Primary, false, c, egui::vec2(80.0, 40.0), 8);
        let fig_view = app.session.lang().figures()[0].view;
        assert!((fig_view.0 - (-77.5)).abs() < 1e-9 && (fig_view.1 - 50.0).abs() < 1e-9, "{fig_view:?}");
        assert_eq!(changed(&held[0], &held[1]), 0, "held frames must not move");
        assert_eq!(changed(&held[1], &held[2]), 0, "held frames must not move");
        assert!(changed(&start, &held[0]) > 10_000, "orbit must change the picture");
        let after = g.frame(&mut app, Vec::new());
        assert_eq!(changed(&held[2], &after), 0, "releasing must not snap back");
        save_shot("orbit1_turned", &after);
        // A second drag continues from where the first left off.
        let _ = g.drag(&mut app, egui::PointerButton::Primary, false, c, egui::vec2(-160.0, 0.0), 8);
        let fig_view = app.session.lang().figures()[0].view;
        assert!((fig_view.0 - 2.5).abs() < 1e-9, "{fig_view:?}");
        save_shot("orbit2_back", &g.frame(&mut app, Vec::new()));
        // Pan with the right button and with Shift + left: the picture moves
        // with the pointer and stays put once the pointer rests.
        let before = g.frame(&mut app, Vec::new());
        let held = g.drag(&mut app, egui::PointerButton::Secondary, false, c, egui::vec2(120.0, -60.0), 6);
        assert_eq!(changed(&held[0], &held[2]), 0);
        assert!(changed(&before, &held[2]) > 10_000);
        let pan = app.fig_3d.get(&0).copied().unwrap_or_default().pan;
        assert!((pan[0] - 240.0 / W as f32).abs() < 1e-4 && (pan[1] - 120.0 / H as f32).abs() < 1e-4, "{pan:?}");
        let _ = g.drag(&mut app, egui::PointerButton::Primary, true, c, egui::vec2(-120.0, 60.0), 6);
        let pan = app.fig_3d.get(&0).copied().unwrap_or_default().pan;
        assert!(pan[0].abs() < 1e-4 && pan[1].abs() < 1e-4, "Shift-drag pans back: {pan:?}");
        save_shot("pan_back", &g.frame(&mut app, Vec::new()));
        // Wheel zoom: one notch in enlarges the drawn surface.
        let wheel = |dy: f32| egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: egui::Modifiers::NONE,
        };
        let before = g.frame(&mut app, Vec::new());
        let _ = g.frame(&mut app, vec![wheel(1.0)]);
        let mut zoomed = Vec::new();
        for _ in 0..30 {
            zoomed = g.frame(&mut app, Vec::new());
        }
        let ink = |px: &[u8]| px.chunks(4).filter(|p| p[..3] != bg[..3]).count();
        assert!(ink(&zoomed) > ink(&before) * 11 / 10, "zoom in draws larger: {} vs {}", ink(&zoomed), ink(&before));
        save_shot("zoom_in", &zoomed);
    }

    #[test]
    fn rendered_3d_window_draws_every_surface_kind() {
        let Some(mut g) = Offscreen::new() else {
            eprintln!("no GPU adapter: offscreen 3-D render skipped");
            return;
        };
        let scenes = [
            ("mesh", "[X, Y] = meshgrid(-2:0.25:2); mesh(X, Y, X.*exp(-X.^2 - Y.^2)); title('mesh')"),
            ("alpha", "[X, Y] = meshgrid(-2:0.2:2); surf(X, Y, sin(X) + cos(Y), 'FaceAlpha', 0.5); hold on; surf(X, Y, 0*X - 1, 'FaceColor', 'r', 'EdgeColor', 'none'); title('see-through')"),
            ("trisurf", "[x, y] = meshgrid(linspace(-1, 1, 9)); x = x(:); y = y(:); T = delaunay(x, y); trisurf(T, x, y, x.^2 - y.^2); title('trisurf')"),
            ("isosurface", "[x, y, z] = meshgrid(-1:0.15:1); V = x.^2 + y.^2 + z.^2; isosurface(x, y, z, V, 0.6); title('isosurface')"),
            ("bar3", "bar3(magic(4)); title('bar3')"),
            ("waterfall", "[X, Y] = meshgrid(-3:0.25:3); waterfall(X, Y, peaks(X, Y)); title('waterfall')"),
            ("scatter3", "t = linspace(0, 6*pi, 200); plot3(cos(t), sin(t), t, 'LineWidth', 2); hold on; scatter3(cos(t(1:10:end)), sin(t(1:10:end)), t(1:10:end), 'filled'); title('plot3 and scatter3')"),
            ("slice", "[x, y, z] = meshgrid(-2:0.2:2); v = x.*exp(-x.^2 - y.^2 - z.^2); slice(x, y, z, v, [-1.2 0.8], 2, [-2 0]); title('slice')"),
        ];
        for (name, code) in scenes {
            let mut app = app_with(code);
            assert_eq!(app.session.lang().figures().len(), 1, "{name}: {code}");
            let c = egui::pos2(480.0, 400.0);
            let _ = g.frame(&mut app, vec![egui::Event::PointerMoved(c)]);
            let start = g.frame(&mut app, Vec::new());
            let bg = start[..4].to_vec();
            let ink = start.chunks(4).filter(|p| p[..3] != bg[..3]).count();
            // Surfaces cover a twentieth of the frame or more; a line plot less.
            let least = if name == "scatter3" { W * H / 100 } else { W * H / 20 };
            assert!(ink > least as usize, "{name}: only {ink} pixels drawn");
            save_shot(&format!("kind_{name}_0"), &start);
            let held = g.drag(&mut app, egui::PointerButton::Primary, false, c, egui::vec2(90.0, 30.0), 6);
            assert_eq!(changed(&held[0], &held[2]), 0, "{name}: held frames must not move");
            assert!(changed(&start, &held[2]) > 2_000, "{name}: orbit must change the picture");
            save_shot(&format!("kind_{name}_1"), &held[2]);
        }
    }

    #[test]
    fn rendered_3d_window_cuts_crossing_surfaces_cleanly() {
        let Some(mut g) = Offscreen::new() else {
            eprintln!("no GPU adapter: offscreen 3-D render skipped");
            return;
        };
        // A tilted and a flat coarse plane that cut through each other along
        // x = 0, across the middle of a row of faces: with
        // depth testing the red/blue border on screen is a straight line,
        // not the stair steps of whole faces painted in order.
        let mut app = app_with(
            "[X, Y] = meshgrid(-1:0.4:1); surf(X, Y, X, 'FaceColor', 'r', 'EdgeColor', 'none'); hold on; surf(X, Y, 0*X, 'FaceColor', 'b', 'EdgeColor', 'none');",
        );
        let _ = g.frame(&mut app, Vec::new());
        let px = g.frame(&mut app, Vec::new());
        save_shot("cut", &px);
        let at = |x: u32, y: u32| px.get(((y * W + x) * 4) as usize..((y * W + x) * 4 + 3) as usize).map(|p| (p[0], p[1], p[2]));
        let (red, blue) = (Some((255, 0, 0)), Some((0, 0, 255)));
        // The cut (x = 0, z = 0) on screen: the scene fills the frame.
        let aspect = W as f32 / H as f32;
        let screen = |n: (f64, f64, f64)| {
            let (x, y) = to_ndc(-37.5, 30.0, View3d::default(), aspect, n);
            (f64::from(W) / 2.0 * (1.0 + f64::from(x)), f64::from(H) / 2.0 * (1.0 - f64::from(y)))
        };
        let (p0, p1) = (screen((0.0, -0.9, 0.0)), screen((0.0, 0.9, 0.0)));
        let (dx, dy) = (p1.0 - p0.0, p1.1 - p0.1);
        let len = dx.hypot(dy);
        let (nx, ny) = (-dy / len, dx / len);
        // Five pixels to either side of the cut, all along it, one plane
        // shows on one side and the other on the other.
        let k = 40;
        let clean = (0..=k)
            .filter(|&i| {
                let t = f64::from(i) / f64::from(k);
                let (x, y) = (p0.0 + dx * t, p0.1 + dy * t);
                let side = |d: f64| at((x + nx * d).round() as u32, (y + ny * d).round() as u32);
                let (a, b) = (side(5.0), side(-5.0));
                (a == red && b == blue) || (a == blue && b == red)
            })
            .count();
        assert!(clean as i32 >= k, "the planes meet cleanly at only {clean} of {} points along the cut", k + 1);
    }
}
