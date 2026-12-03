//! matplot — MatCraft's plotting crate.
//!
//! Phase 3 scope: a `Figure` data model (what `plot`/`scatter`/`stem`/`bar`,
//! `text` and `imshow` build) and a headless SVG renderer. No GPU, no
//! windowing — the interactive wgpu viewer lands later and consumes the
//! same model.

/// The right-hand y axis of `yyaxis`. Series with `right` set are drawn
/// against it; everything else uses the left axis.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct YyAxes {
    /// `yyaxis right` is current: new series, `ylim` and `ylabel` go to
    /// the right axis.
    pub right_active: bool,
    /// Explicit right-axis limits; automatic when `None`.
    pub ylim_right: Option<(f64, f64)>,
    /// Right-axis name.
    pub ylabel_right: Option<String>,
}

/// One plotted data set.
#[derive(Debug, Clone)]
pub struct Series {
    pub kind: SeriesKind,
    /// Drawn against the right-hand y axis (`yyaxis right`).
    pub right: bool,
    /// Triangle mesh kinds: vertex indices (0-based) of each triangle.
    pub tris: Vec<[usize; 3]>,
    /// Polygons split into triangles: per triangle, which edges (bits 0,
    /// 1, 2 for 0-1, 1-2, 2-0) lie on the polygon's outline; empty = all.
    pub tri_edges: Vec<u8>,
    /// Point x-coords — or column coordinates for grid kinds (len `zshape.1`).
    pub x: Vec<f64>,
    /// Point y-coords — or row coordinates for grid kinds (len `zshape.0`).
    /// `pie` stores slice values here.
    pub y: Vec<f64>,
    /// `plot3` z-coords, or column-major grid data (`z[c*rows + r]`) for
    /// `imagesc`/`contour`/`surf`/`mesh`.
    pub z: Vec<f64>,
    /// Grid `(rows, cols)` for `imagesc`/`contour`/`surf`/`mesh`; `(0,0)` otherwise.
    pub zshape: (usize, usize),
    /// Explicit `contour` levels; empty = auto levels. Triangle meshes:
    /// `[z]` sorts their triangles for painting as if all at height `z`
    /// (`waterfall`'s vertical curtains, ordered by their base).
    pub levels: Vec<f64>,
    /// `pie` slice labels.
    pub labels: Vec<String>,
    /// `errorbar` half-amplitudes, one per point.
    pub err: Option<Vec<f64>>,
    /// `ImageRgb` pixel payload — row-major RGBA8, `zshape` = (rows, cols).
    /// `None` for every other kind.
    pub rgba: Option<Vec<u8>>,
    /// Per-point/per-link colours (scatter, dendrogram, graph, volcano).
    pub colors: Vec<Rgb>,
    /// `quiver`/`quiver3` vectors paired with `x`/`y`/`z` bases.
    pub vectors: Vec<(f64, f64, f64)>,
    /// `bar`/`barh` layout: grouping, stacking base and width.
    pub bar: BarLayout,
    /// `patch`/`fill` face and edge styling; marker faces for point kinds.
    pub face: FaceStyle,
    /// Per-point marker areas in points² (`scatter`'s size data); empty =
    /// the series marker size.
    pub sizes: Vec<f64>,
    /// Colour data for a surface given apart from its heights
    /// (`surf(X, Y, Z, C)`), laid out like `z`; empty = colour by `z`.
    pub cdata: Vec<f64>,
    pub spec: LineSpec,
}

/// Face and edge of a `patch`/`fill` polygon. The face takes the series
/// colour; MATLAB draws the edge black unless `EdgeColor` says otherwise.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FaceStyle {
    /// `FaceColor 'none'`: outline only.
    pub no_face: bool,
    /// `EdgeColor 'none'`: no outline.
    pub no_edge: bool,
    /// `EdgeColor` (default black).
    pub edge: Option<Rgb>,
    /// `FaceAlpha` in [0, 1] (default opaque).
    pub alpha: Option<f64>,
    /// Markers are filled with their own colour (`scatter(..., 'filled')`);
    /// MATLAB draws them hollow by default.
    pub marker_fill: bool,
}

/// How a `bar`/`barh` series sits in its slot.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BarLayout {
    /// `(series index, series count)` for the columns of one `bar(Y)` call:
    /// drawn side by side (MATLAB groups one call's columns; bars added
    /// under `hold on` overlay).
    pub group: Option<(usize, usize)>,
    /// Per-point bottom for `'stacked'` bars (empty: the zero baseline).
    pub base: Vec<f64>,
    /// `BarWidth`: the fraction of the slot a lone bar fills (default 0.8).
    pub width: Option<f64>,
}

impl Series {
    /// Colour value of grid point `i`: the separate colour data when the
    /// surface has it, else the height.
    pub fn cval(&self, i: usize) -> Option<f64> {
        if self.cdata.is_empty() {
            self.z.get(i).copied()
        } else {
            self.cdata.get(i).copied()
        }
    }

    /// True for kinds drawn by the 3-D projected path.
    pub fn is_3d(&self) -> bool {
        matches!(
            self.kind,
            SeriesKind::Line3
                | SeriesKind::Mesh
                | SeriesKind::Surf
                | SeriesKind::Contour3
                | SeriesKind::Contour3Base
                | SeriesKind::Quiver3
                | SeriesKind::TriSurf
                | SeriesKind::TriMesh
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SeriesKind {
    Line,
    Scatter,
    Stem,
    Bar,
    /// Horizontal bar: `x` carries the lengths, `y` the bar positions.
    BarH,
    /// Filled polygon from the curve down to y = 0.
    Area,
    /// Piecewise-constant step line (hold each y until the next x).
    Stairs,
    /// Points with vertical error bars (`err` carries half-lengths).
    ErrorBar,
    /// `imagesc` — grid cells coloured by `z` through the figure colormap.
    Image,
    /// `pie` — wedges sized by `y` (fractions of the sum).
    Pie,
    /// `contour` — marching-squares iso-lines over the `z` grid.
    Contour,
    /// `plot3` — a 3-D polyline (x/y/z point lists).
    Line3,
    /// `surf` — a 3-D surface: filled projected quads coloured by z.
    Surf,
    /// `mesh` — a 3-D surface wireframe coloured by z.
    Mesh,
    /// `contourf` - filled contour bands.
    ContourF,
    /// `contour3` - iso-lines at their level in 3-D.
    Contour3,
    /// `surfc` - iso-lines projected on the base plane.
    Contour3Base,
    /// `dendrogram` — hierarchical-clustering tree from a linkage matrix.
    Dendrogram,
    /// `quiver` — 2-D vector field arrows.
    Quiver,
    /// `quiver3` — 3-D vector field arrows.
    Quiver3,
    /// `venn` — 2–4 set overlap diagram.
    Venn,
    /// `graph` — node/edge network.
    Graph,
    /// `text` — a string anchored at a data point: `x[0]`/`y[0]` carry
    /// the anchor, `labels[0]` the text, `spec.color` the colour.
    Text,
    /// `imshow`-class true-color image: `zshape` = (rows, cols), `rgba`
    /// carries row-major RGBA8 pixels.
    ImageRgb,
    /// `patch`/`fill` — a closed polygon through the points, filled with
    /// the series colour and styled by `face`.
    Patch,
    /// `trisurf`, `isosurface`, 3-D `patch`: triangles (`tris`) over the
    /// vertices `x`/`y`/`z`, coloured like `surf`.
    TriSurf,
    /// `trimesh`: the triangles' edges over white faces, like `mesh`.
    TriMesh,
}

/// `shading` mode for `surf`: MATLAB's default `faceted` draws dark edges
/// around flat-coloured faces, `flat` drops the edges, `interp` blends the
/// colour across each face from its corners.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Shading {
    #[default]
    Faceted,
    Flat,
    Interp,
}

/// Dash pattern from a line spec like `'r--o'`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DashStyle {
    Solid,
    Dashed,
    Dotted,
    DashDot,
    /// Specified a marker with no line (`'o'`), or scatter series.
    None,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Marker {
    Circle,
    Plus,
    Star,
    Point,
    Cross,
    Square,
    Diamond,
    TriUp,
    TriDown,
    TriLeft,
    TriRight,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rgb(pub u8, pub u8, pub u8);

impl Rgb {
    pub fn scale(self, f: f64) -> Self {
        let f = f.clamp(0.0, 2.0);
        Rgb(
            (self.0 as f64 * f).round().clamp(0.0, 255.0) as u8,
            (self.1 as f64 * f).round().clamp(0.0, 255.0) as u8,
            (self.2 as f64 * f).round().clamp(0.0, 255.0) as u8,
        )
    }

    fn hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.0, self.1, self.2)
    }
}

/// The default axis colour order (MATLAB-style seven-colour cycle).
pub const CYCLE: [Rgb; 7] = [
    Rgb(0x00, 0x72, 0xBD),
    Rgb(0xD9, 0x53, 0x19),
    Rgb(0xED, 0xB1, 0x20),
    Rgb(0x7E, 0x2F, 0x8E),
    Rgb(0x77, 0xAC, 0x30),
    Rgb(0x4D, 0xBE, 0xEE),
    Rgb(0xA2, 0x14, 0x2F),
];

/// Line/marker/colour spec parsed from strings like `"r--o"`, `"k:"`, `"b"`.
#[derive(Debug, Clone)]
pub struct LineSpec {
    pub color: Option<Rgb>,
    pub dash: DashStyle,
    pub marker: Option<Marker>,
    /// `'FontSize'` value in px — consumed by `Text` series today;
    /// reserved as the `'MarkerSize'` carrier for point kinds.
    pub size: Option<f64>,
    /// `'MarkerFaceColor'`: fills the markers (MATLAB draws them hollow).
    pub marker_face: Option<Rgb>,
    /// `text`'s `'HorizontalAlignment'` (default left, i.e. `Start`).
    pub align: Option<Anchor>,
    /// `'LineWidth'` in points (MATLAB's default is 0.5).
    pub width: Option<f64>,
}

impl Default for LineSpec {
    fn default() -> Self {
        Self::new()
    }
}

impl LineSpec {
    pub fn new() -> Self {
        LineSpec { color: None, dash: DashStyle::Solid, marker: None, size: None, marker_face: None, align: None, width: None }
    }

    /// Parse a MATLAB-style spec string. Unknown characters are ignored.
    pub fn parse(s: &str) -> Self {
        let mut out = LineSpec { color: None, dash: DashStyle::Solid, marker: None, size: None, marker_face: None, align: None, width: None };
        let mut saw_dash = false;
        let cs: Vec<char> = s.chars().collect();
        let mut i = 0;
        while let Some(&c) = cs.get(i) {
            match c {
                // The documented ColorSpec letters are the pure RGB colours.
                'b' => out.color = Some(Rgb(0x00, 0x00, 0xFF)),
                'r' => out.color = Some(Rgb(0xFF, 0x00, 0x00)),
                'g' => out.color = Some(Rgb(0x00, 0xFF, 0x00)),
                'c' => out.color = Some(Rgb(0x00, 0xFF, 0xFF)),
                'm' => out.color = Some(Rgb(0xFF, 0x00, 0xFF)),
                'y' => out.color = Some(Rgb(0xFF, 0xFF, 0x00)),
                'k' => out.color = Some(Rgb(0x00, 0x00, 0x00)),
                'w' => out.color = Some(Rgb(0xFF, 0xFF, 0xFF)),
                '-' => {
                    saw_dash = true;
                    out.dash = match cs.get(i + 1) {
                        Some('-') => {
                            i += 1;
                            DashStyle::Dashed
                        }
                        Some('.') => {
                            i += 1;
                            DashStyle::DashDot
                        }
                        _ => DashStyle::Solid,
                    };
                }
                ':' => {
                    saw_dash = true;
                    out.dash = DashStyle::Dotted;
                }
                'o' => out.marker = Some(Marker::Circle),
                '+' => out.marker = Some(Marker::Plus),
                '*' | 'p' | 'h' => out.marker = Some(Marker::Star),
                '.' => out.marker = Some(Marker::Point),
                'x' => out.marker = Some(Marker::Cross),
                's' => out.marker = Some(Marker::Square),
                'd' => out.marker = Some(Marker::Diamond),
                '^' => out.marker = Some(Marker::TriUp),
                'v' => out.marker = Some(Marker::TriDown),
                '<' => out.marker = Some(Marker::TriLeft),
                '>' => out.marker = Some(Marker::TriRight),
                _ => {}
            }
            i += 1;
        }
        // Marker given without a line style ⇒ markers only ('o', 'x').
        if out.marker.is_some() && !saw_dash {
            out.dash = DashStyle::None;
        }
        out
    }
}

/// A snapshot of one axes' drawing state — the per-axes half of `Figure`,
/// used to stash subplot tiles that are not currently selected.
#[derive(Debug, Clone)]
pub struct Axes {
    pub series: Vec<Series>,
    pub title: Option<String>,
    pub xlabel: Option<String>,
    pub ylabel: Option<String>,
    pub legend: Vec<String>,
    pub grid: bool,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub zlim: Option<(f64, f64)>,
    pub zlabel: Option<String>,
    pub hold: bool,
    pub xlog: bool,
    pub ylog: bool,
    /// `view(az, el)` camera for 3-D series, in degrees.
    pub view: (f64, f64),
    /// Colour scale for Image/Contour/Surf/Mesh series.
    pub cmap: Colormap,
    /// `clim`/`caxis` colour limits; `None` = auto from data.
    pub clim: Option<(f64, f64)>,
    /// `colorbar` — draw the colour scale beside the axes.
    pub colorbar: bool,
    /// `lighting flat|gouraud` — Lambert-shade surf faces.
    pub lighting: bool,
    /// `shading faceted|flat|interp` — how surf faces and edges are coloured.
    pub shading: Shading,
    /// `axis off` (and `imshow`): no ticks, box or axis labels; the title stays.
    pub axis_off: bool,
    /// Polar axes (`polarplot`, `compass`): `(outer radius, ring step)` of
    /// the circular grid drawn under the data.
    pub polar: Option<(f64, f64)>,
    /// `yyaxis`: a second y axis on the right.
    pub yy: Option<YyAxes>,
    /// `axis equal`/`axis image` (and `imshow`): one data unit is as long on
    /// x as on y — the axes box shrinks to the data's aspect ratio.
    pub equal_aspect: bool,
    /// `axis ij`/`imagesc`/`ylim([hi lo])` — y axis increases downward.
    pub yrev: bool,
    /// `xlim([hi lo])` — x axis increases leftward.
    pub xrev: bool,
    /// `box on` (default) — draw the axes frame; `box off` hides it.
    pub boxed: bool,
    /// Explicit tick positions and labels (`xticks`/`xticklabels`).
    pub xticks: Option<Vec<f64>>,
    pub yticks: Option<Vec<f64>>,
    pub xticklabels: Option<Vec<String>>,
    pub yticklabels: Option<Vec<String>>,
    pub xtickangle: Option<f64>,
    pub ytickangle: Option<f64>,
    /// `colororder` palette; `None` = the default seven-colour cycle.
    pub palette: Option<Vec<Rgb>>,
    pub drawn: usize,
}

impl Axes {
    /// Rehydrate into a standalone `Figure` so the renderer can treat stashed
    /// tiles uniformly.
    fn to_figure(&self) -> Figure {
        let mut f = Figure::new();
        f.series = self.series.clone();
        f.title = self.title.clone();
        f.xlabel = self.xlabel.clone();
        f.ylabel = self.ylabel.clone();
        f.legend = self.legend.clone();
        f.grid = self.grid;
        f.xlim = self.xlim;
        f.ylim = self.ylim;
        f.zlim = self.zlim;
        f.zlabel = self.zlabel.clone();
        f.hold = self.hold;
        f.xlog = self.xlog;
        f.ylog = self.ylog;
        f.view = self.view;
        f.cmap = self.cmap.clone();
        f.clim = self.clim;
        f.colorbar = self.colorbar;
        f.lighting = self.lighting;
        f.shading = self.shading;
        f.axis_off = self.axis_off;
        f.polar = self.polar;
        f.yy = self.yy.clone();
        f.equal_aspect = self.equal_aspect;
        f.yrev = self.yrev;
        f.xrev = self.xrev;
        f.boxed = self.boxed;
        f.xticks = self.xticks.clone();
        f.yticks = self.yticks.clone();
        f.xticklabels = self.xticklabels.clone();
        f.yticklabels = self.yticklabels.clone();
        f.xtickangle = self.xtickangle;
        f.ytickangle = self.ytickangle;
        f.palette = self.palette.clone();
        f.drawn = self.drawn;
        f
    }
}

impl Default for Axes {
    fn default() -> Self {
        // `boxed` defaults to true (`box on`); everything else zero/none.
        Axes {
            series: Vec::new(),
            title: None,
            xlabel: None,
            ylabel: None,
            legend: Vec::new(),
            grid: false,
            xlim: None,
            ylim: None,
            zlim: None,
            zlabel: None,
            hold: false,
            xlog: false,
            ylog: false,
            view: (-37.5, 30.0),
            cmap: Colormap::Parula,
            clim: None,
            colorbar: false,
            lighting: false,
            shading: Shading::Faceted,
            axis_off: false,
            polar: None,
            yy: None,
            equal_aspect: false,
            yrev: false,
            xrev: false,
            boxed: true,
            xticks: None,
            yticks: None,
            xticklabels: None,
            yticklabels: None,
            xtickangle: None,
            ytickangle: None,
            palette: None,
            drawn: 0,
        }
    }
}

/// One occupied subplot tile — a 0-based inclusive cell span.
#[derive(Debug, Clone)]
pub struct Tile {
    pub r0: usize,
    pub c0: usize,
    pub r1: usize,
    pub c1: usize,
    pub axes: Axes,
}

/// `subplot(m,n,p)` state: an m×n grid of tiles; the currently selected tile
/// lives in the figure's flat fields (`cur`/`cur_rect` say where it goes).
#[derive(Debug, Clone)]
pub struct Subplot {
    pub rows: usize,
    pub cols: usize,
    /// Cell span of the current axes: (r0, c0, r1, c1).
    pub cur_rect: (usize, usize, usize, usize),
    /// Stashed non-current tiles.
    pub tiles: Vec<Tile>,
}

/// A figure: axes plus the series to draw.
#[derive(Debug, Clone)]
pub struct Figure {
    pub series: Vec<Series>,
    pub title: Option<String>,
    pub xlabel: Option<String>,
    pub ylabel: Option<String>,
    pub legend: Vec<String>,
    pub grid: bool,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub zlim: Option<(f64, f64)>,
    pub zlabel: Option<String>,
    /// `hold on` — new `plot` calls append instead of replacing.
    pub hold: bool,
    /// Log-scaled axes (`semilogx`/`semilogy`/`loglog`, `xscale`/`yscale`).
    pub xlog: bool,
    pub ylog: bool,
    /// `view(az, el)` camera for 3-D series, in degrees.
    pub view: (f64, f64),
    /// Colour scale for Image/Contour/Surf/Mesh series.
    pub cmap: Colormap,
    /// `clim`/`caxis` colour limits; `None` = auto from data.
    pub clim: Option<(f64, f64)>,
    /// `colorbar` — draw the colour scale beside the axes.
    pub colorbar: bool,
    /// `lighting flat|gouraud` — Lambert-shade surf faces.
    pub lighting: bool,
    /// `shading faceted|flat|interp` — how surf faces and edges are coloured.
    pub shading: Shading,
    /// `axis off` (and `imshow`): no ticks, box or axis labels; the title stays.
    pub axis_off: bool,
    /// Polar axes (`polarplot`, `compass`): `(outer radius, ring step)` of
    /// the circular grid drawn under the data.
    pub polar: Option<(f64, f64)>,
    /// `yyaxis`: a second y axis on the right.
    pub yy: Option<YyAxes>,
    /// `axis equal`/`axis image` (and `imshow`): one data unit is as long on
    /// x as on y — the axes box shrinks to the data's aspect ratio.
    pub equal_aspect: bool,
    /// `imagesc`/`axis ij`/`ylim([hi lo])` — y axis increases downward.
    pub yrev: bool,
    /// `xlim([hi lo])` — x axis increases leftward.
    pub xrev: bool,
    /// `box on` (default) — draw the axes frame; `box off` hides it.
    pub boxed: bool,
    /// `subplot` tiling; when set, `to_svg` renders one axes per tile.
    pub sub: Option<Subplot>,
    /// `sgtitle` — a figure-wide title drawn above the axes/tiles.
    pub sgtitle: Option<String>,
    /// Explicit tick positions and labels.
    pub xticks: Option<Vec<f64>>,
    pub yticks: Option<Vec<f64>>,
    pub xticklabels: Option<Vec<String>>,
    pub yticklabels: Option<Vec<String>>,
    pub xtickangle: Option<f64>,
    pub ytickangle: Option<f64>,
    /// `colororder` palette; `None` = the default seven-colour cycle.
    pub palette: Option<Vec<Rgb>>,
    /// Series drawn so far; drives the default colour cycle.
    drawn: usize,
}

/// Pseudocolour map for Image/Contour/Surf/Mesh data.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Colormap {
    /// Blue→teal→yellow ramp (parula-like default).
    #[default]
    Parula,
    /// Blue→cyan→yellow→red ramp.
    Jet,
    /// White→red→black ramp.
    Hot,
    /// Black→white.
    Gray,
    /// An explicit table (`colormap(M)`, `colormap(cool)`, `colormap
    /// summer`): data picks the row it falls in, as MATLAB indexes a
    /// colormap, so a short table gives visible bands.
    Custom(std::sync::Arc<[Rgb]>),
}

impl Colormap {
    /// Map `t ∈ [0,1]` to a colour.
    pub fn map(&self, t: f64) -> Rgb {
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        let (r, g, b) = match self {
            Colormap::Custom(tab) => {
                let n = tab.len();
                let i = ((t * n as f64).floor() as usize).min(n.saturating_sub(1));
                return tab.get(i).copied().unwrap_or(Rgb(0, 0, 0));
            }
            // Anchor rows are coarse approximations of the classic ramps.
            Colormap::Parula => {
                lerp_stops(t, &[(0.208, 0.166, 0.529), (0.0, 0.47, 0.68), (0.06, 0.72, 0.66), (0.66, 0.79, 0.25), (0.98, 0.96, 0.13)])
            }
            Colormap::Jet => lerp_stops(t, &[(0.0, 0.0, 0.5), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.0, 0.0)]),
            Colormap::Hot => lerp_stops(t, &[(0.0, 0.0, 0.0), (0.9, 0.0, 0.0), (1.0, 0.85, 0.0), (1.0, 1.0, 1.0)]),
            Colormap::Gray => lerp_stops(t, &[(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]),
        };
        Rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
    }

    /// Builtin name lookup for `colormap(name)` — every name
    /// [`colormap_table`] knows.
    pub fn named(name: &str) -> Option<Colormap> {
        match name.to_ascii_lowercase().as_str() {
            "parula" => Some(Colormap::Parula),
            "jet" => Some(Colormap::Jet),
            "hot" => Some(Colormap::Hot),
            "gray" | "grey" => Some(Colormap::Gray),
            other => colormap_table(other, 256).map(|t| Colormap::Custom(t.into())),
        }
    }

    /// Name used by `colormap` when read back (`custom` for a table).
    pub fn name(&self) -> &'static str {
        match self {
            Colormap::Parula => "parula",
            Colormap::Jet => "jet",
            Colormap::Hot => "hot",
            Colormap::Gray => "gray",
            Colormap::Custom(_) => "custom",
        }
    }

    /// The map as an `n`-row table (a custom table keeps its own rows).
    pub fn table(&self, n: usize) -> Vec<Rgb> {
        match self {
            Colormap::Custom(tab) => tab.to_vec(),
            other => (0..n).map(|i| other.map(if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 })).collect(),
        }
    }
}

/// The `n`-row table of a named colormap, from the documented MATLAB
/// definitions (`cool` = [t, 1-t, 1], `bone` = (7 gray + hot with R/B
/// swapped)/8, `pink` = sqrt((2 gray + hot)/3), …). `None` for an unknown
/// name.
pub fn colormap_table(name: &str, n: usize) -> Option<Vec<Rgb>> {
    let t_of = |i: usize| if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
    let rgb = |r: f64, g: f64, b: f64| {
        Rgb((r.clamp(0.0, 1.0) * 255.0).round() as u8, (g.clamp(0.0, 1.0) * 255.0).round() as u8, (b.clamp(0.0, 1.0) * 255.0).round() as u8)
    };
    let unit = |c: Rgb| (f64::from(c.0) / 255.0, f64::from(c.1) / 255.0, f64::from(c.2) / 255.0);
    let f: Box<dyn Fn(f64) -> Rgb> = match name.to_ascii_lowercase().as_str() {
        "parula" => Box::new(|t| Colormap::Parula.map(t)),
        "jet" => Box::new(|t| Colormap::Jet.map(t)),
        "hot" => Box::new(|t| Colormap::Hot.map(t)),
        "gray" | "grey" => Box::new(|t| Colormap::Gray.map(t)),
        "cool" => Box::new(move |t| rgb(t, 1.0 - t, 1.0)),
        "spring" => Box::new(move |t| rgb(1.0, t, 1.0 - t)),
        "summer" => Box::new(move |t| rgb(t, 0.5 + 0.5 * t, 0.4)),
        "autumn" => Box::new(move |t| rgb(1.0, t, 0.0)),
        "winter" => Box::new(move |t| rgb(0.0, t, 1.0 - 0.5 * t)),
        "copper" => Box::new(move |t| rgb((1.25 * t).min(1.0), 0.7812 * t, 0.4975 * t)),
        "bone" => Box::new(move |t| {
            let (hr, hg, hb) = unit(Colormap::Hot.map(t));
            rgb((7.0 * t + hb) / 8.0, (7.0 * t + hg) / 8.0, (7.0 * t + hr) / 8.0)
        }),
        "pink" => Box::new(move |t| {
            let (hr, hg, hb) = unit(Colormap::Hot.map(t));
            rgb(((2.0 * t + hr) / 3.0).sqrt(), ((2.0 * t + hg) / 3.0).sqrt(), ((2.0 * t + hb) / 3.0).sqrt())
        }),
        "hsv" => Box::new(move |t| {
            let h = (t * 6.0).min(5.999_999);
            let x = 1.0 - (h % 2.0 - 1.0).abs();
            let (r, g, b) = match h as usize {
                0 => (1.0, x, 0.0),
                1 => (x, 1.0, 0.0),
                2 => (0.0, 1.0, x),
                3 => (0.0, x, 1.0),
                4 => (x, 0.0, 1.0),
                _ => (1.0, 0.0, x),
            };
            rgb(r, g, b)
        }),
        "white" => Box::new(move |_| rgb(1.0, 1.0, 1.0)),
        "lines" => return Some((0..n).map(|i| CYCLE[i % CYCLE.len()]).collect()),
        _ => return None,
    };
    Some((0..n).map(|i| f(t_of(i))).collect())
}

/// Piecewise-linear RGB ramp through `stops` (positions evenly spaced).
fn lerp_stops(t: f64, stops: &[(f64, f64, f64)]) -> (f64, f64, f64) {
    let n = stops.len();
    if n < 2 {
        return stops.first().copied().unwrap_or((0.0, 0.0, 0.0));
    }
    let f = t * (n - 1) as f64;
    let i = (f.floor() as usize).min(n - 2);
    let f = f - i as f64;
    let (a, b) = (stops[i], stops[i + 1]);
    (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f, a.2 + (b.2 - a.2) * f)
}

impl Figure {
    pub fn new() -> Self {
        Figure {
            series: Vec::new(),
            title: None,
            xlabel: None,
            ylabel: None,
            legend: Vec::new(),
            grid: false,
            xlim: None,
            ylim: None,
            zlim: None,
            zlabel: None,
            hold: false,
            xlog: false,
            ylog: false,
            view: (-37.5, 30.0),
            cmap: Colormap::Parula,
            clim: None,
            colorbar: false,
            lighting: false,
            shading: Shading::Faceted,
            axis_off: false,
            polar: None,
            yy: None,
            equal_aspect: false,
            yrev: false,
            xrev: false,
            boxed: true,
            sub: None,
            sgtitle: None,
            xticks: None,
            yticks: None,
            xticklabels: None,
            yticklabels: None,
            xtickangle: None,
            ytickangle: None,
            palette: None,
            drawn: 0,
        }
    }

    /// `clf` — empty the figure, keep the window/number.
    pub fn clear(&mut self) {
        *self = Figure::new();
    }

    /// `cla`-level reset used when a plotting call replaces (hold off):
    /// series and per-axes display state return to defaults — limits,
    /// log/direction flags, labels and the colour cycle — while
    /// figure-level choices (`hold`, `subplot`, `colormap`, `box`)
    /// survive, matching how a fresh axes behaves.
    pub fn reset_axes(&mut self) {
        // Two y axes: only the current side's series and limits go.
        if let Some(yy) = self.yy.as_mut() {
            let right = yy.right_active;
            if right {
                yy.ylim_right = None;
            } else {
                self.ylim = None;
            }
            self.series.retain(|s| s.right != right);
            self.xlim = None;
            return;
        }
        let (hold, sub, cmap, boxed) = (self.hold, self.sub.clone(), self.cmap.clone(), self.boxed);
        *self = Figure::new();
        self.hold = hold;
        self.sub = sub;
        self.cmap = cmap;
        self.boxed = boxed;
    }

    /// Snapshot the flat axes-level fields into an `Axes`.
    fn axes_snapshot(&self) -> Axes {
        Axes {
            series: self.series.clone(),
            title: self.title.clone(),
            xlabel: self.xlabel.clone(),
            ylabel: self.ylabel.clone(),
            legend: self.legend.clone(),
            grid: self.grid,
            xlim: self.xlim,
            ylim: self.ylim,
            zlim: self.zlim,
            zlabel: self.zlabel.clone(),
            hold: self.hold,
            xlog: self.xlog,
            ylog: self.ylog,
            view: self.view,
            cmap: self.cmap.clone(),
            clim: self.clim,
            colorbar: self.colorbar,
            lighting: self.lighting,
            shading: self.shading,
            axis_off: self.axis_off,
            polar: self.polar,
            yy: self.yy.clone(),
            equal_aspect: self.equal_aspect,
            yrev: self.yrev,
            xrev: self.xrev,
            boxed: self.boxed,
            xticks: self.xticks.clone(),
            yticks: self.yticks.clone(),
            xticklabels: self.xticklabels.clone(),
            yticklabels: self.yticklabels.clone(),
            xtickangle: self.xtickangle,
            ytickangle: self.ytickangle,
            palette: self.palette.clone(),
            drawn: self.drawn,
        }
    }

    /// Restore `a` into the flat fields.
    fn axes_restore(&mut self, a: &Axes) {
        self.series = a.series.clone();
        self.title = a.title.clone();
        self.xlabel = a.xlabel.clone();
        self.ylabel = a.ylabel.clone();
        self.legend = a.legend.clone();
        self.grid = a.grid;
        self.xlim = a.xlim;
        self.ylim = a.ylim;
        self.zlim = a.zlim;
        self.zlabel = a.zlabel.clone();
        self.hold = a.hold;
        self.xlog = a.xlog;
        self.ylog = a.ylog;
        self.view = a.view;
        self.cmap = a.cmap.clone();
        self.clim = a.clim;
        self.colorbar = a.colorbar;
        self.yrev = a.yrev;
        self.xrev = a.xrev;
        self.boxed = a.boxed;
        self.xticks = a.xticks.clone();
        self.yticks = a.yticks.clone();
        self.xticklabels = a.xticklabels.clone();
        self.yticklabels = a.yticklabels.clone();
        self.xtickangle = a.xtickangle;
        self.ytickangle = a.ytickangle;
        self.palette = a.palette.clone();
        self.drawn = a.drawn;
    }

    /// `subplot(rows, cols, pos)` — `pos` is a list of 1-based cell numbers
    /// (row-major); a multi-cell pos makes one axes spanning the bounding box.
    /// `subplot(311)`-style packing is decoded by the caller.
    pub fn subplot(&mut self, rows: usize, cols: usize, pos: &[usize]) {
        if rows == 0 || cols == 0 || pos.is_empty() {
            return;
        }
        let cells = rows * cols;
        // Row-major positions → cell coords; bounding box of the selection.
        let mut r0 = usize::MAX;
        let mut c0 = usize::MAX;
        let mut r1 = 0;
        let mut c1 = 0;
        let mut any = false;
        for &p in pos {
            if p == 0 || p > cells {
                continue;
            }
            let (r, c) = ((p - 1) / cols, (p - 1) % cols);
            r0 = r0.min(r);
            c0 = c0.min(c);
            r1 = r1.max(r);
            c1 = c1.max(c);
            any = true;
        }
        if !any {
            return;
        }
        let rect = (r0, c0, r1, c1);
        // New grid (or first use): the outgoing flat axes is treated as cell 1.
        if self.sub.as_ref().map(|s| (s.rows, s.cols)) != Some((rows, cols)) {
            self.sub = Some(Subplot { rows, cols, cur_rect: (0, 0, 0, 0), tiles: Vec::new() });
        }
        // Snapshot before borrowing `sub` mutably.
        let had_content = self.axes_has_content();
        let outgoing_snap = self.axes_snapshot();
        let mut incoming: Option<Axes> = None;
        {
            let Some(sub) = self.sub.as_mut() else { return };
            let outgoing = sub.cur_rect;
            // Stash the outgoing axes if it carries anything worth keeping.
            if had_content {
                sub.tiles.retain(|t| (t.r0, t.c0, t.r1, t.c1) != outgoing);
                sub.tiles.push(Tile { r0: outgoing.0, c0: outgoing.1, r1: outgoing.2, c1: outgoing.3, axes: outgoing_snap });
            }
            // Reuse a stashed tile that covers the requested cells (selecting
            // cell 3 reactivates an axes created with `p = [3 4]`); otherwise
            // the position gets a fresh axes.
            let idx = sub.tiles.iter().position(|t| t.r0 <= rect.0 && t.c0 <= rect.1 && t.r1 >= rect.2 && t.c1 >= rect.3);
            match idx {
                Some(i) => {
                    let t = sub.tiles.remove(i);
                    sub.cur_rect = (t.r0, t.c0, t.r1, t.c1);
                    incoming = Some(t.axes);
                }
                None => sub.cur_rect = rect,
            }
        }
        self.axes_restore(&incoming.unwrap_or_default());
    }

    /// True if the flat axes holds anything beyond defaults.
    fn axes_has_content(&self) -> bool {
        !self.series.is_empty()
            || self.title.is_some()
            || self.xlabel.is_some()
            || self.ylabel.is_some()
            || !self.legend.is_empty()
            || self.xlim.is_some()
            || self.ylim.is_some()
            || self.grid
            || self.xlog
            || self.ylog
            || self.xticks.is_some()
            || self.yticks.is_some()
            || self.xticklabels.is_some()
            || self.yticklabels.is_some()
            || self.palette.is_some()
    }

    /// Add a series to the current y axis (the right one after
    /// `yyaxis right`).
    fn add_series(&mut self, mut s: Series) {
        if let Some(y) = &self.yy {
            s.right = y.right_active;
            // Lines on one side share its colour, so they take turns at
            // line styles instead: solid, dashed, dotted, dash-dot.
            let side = if s.right { CYCLE[1] } else { CYCLE[0] };
            if s.kind == SeriesKind::Line && s.spec.dash == DashStyle::Solid && s.spec.color == Some(side) {
                let k = self.series.iter().filter(|o| o.right == s.right && o.kind == SeriesKind::Line && o.spec.color == Some(side)).count();
                s.spec.dash = [DashStyle::Solid, DashStyle::Dashed, DashStyle::Dotted, DashStyle::DashDot][k % 4];
            }
        }
        self.series.push(s);
    }

    /// Colour for the next series when no explicit spec colour was given.
    /// With two y axes each side has one colour: the first and second of
    /// the colour order.
    pub fn next_color(&mut self) -> Rgb {
        if let Some(y) = &self.yy {
            return if y.right_active { CYCLE[1] } else { CYCLE[0] };
        }
        let c = match &self.palette {
            Some(p) if !p.is_empty() => p[self.drawn % p.len()],
            _ => CYCLE[self.drawn % CYCLE.len()],
        };
        self.drawn += 1;
        c
    }

    /// Add a series; assigns a cycle colour when the spec has none.
    pub fn push(&mut self, kind: SeriesKind, x: Vec<f64>, y: Vec<f64>, spec: LineSpec) {
        self.push_err(kind, x, y, None, spec);
    }

    /// Add a series with error-bar data (`errorbar`).
    pub fn push_err(&mut self, kind: SeriesKind, x: Vec<f64>, y: Vec<f64>, err: Option<Vec<f64>>, mut spec: LineSpec) {
        if spec.color.is_none() {
            spec.color = Some(self.next_color());
        }
        // Non-line kinds default to no connecting dash; stairs and area do
        // draw their outline so they keep the solid default.
        if matches!(kind, SeriesKind::Scatter | SeriesKind::Stem | SeriesKind::Bar | SeriesKind::BarH) && spec.dash == DashStyle::Solid {
            spec.dash = DashStyle::None;
        }
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x,
            y,
            z: Vec::new(),
            zshape: (0, 0),
            levels: Vec::new(),
            labels: Vec::new(),
            err,
            rgba: None,
            colors: Vec::new(),
            vectors: Vec::new(),
            spec,
        });
    }

    /// `plot3` — a 3-D point-list series.
    pub fn push_xyz(&mut self, x: Vec<f64>, y: Vec<f64>, z: Vec<f64>, mut spec: LineSpec) {
        if spec.color.is_none() {
            spec.color = Some(self.next_color());
        }
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind: SeriesKind::Line3,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x,
            y,
            z,
            zshape: (0, 0),
            levels: Vec::new(),
            labels: Vec::new(),
            err: None,
            rgba: None,
            colors: Vec::new(),
            vectors: Vec::new(),
            spec,
        });
    }

    /// `imagesc`/`contour`/`surf`/`mesh` — grid data with column-major `z`,
    /// `x` = column coords (len `cols`), `y` = row coords (len `rows`).
    /// (`surf`/`mesh` store per-vertex x/y flattened to `rows*cols`.)
    #[allow(clippy::too_many_arguments)]
    pub fn push_grid(
        &mut self,
        kind: SeriesKind,
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        rows: usize,
        cols: usize,
        levels: Vec<f64>,
        mut spec: LineSpec,
    ) {
        if spec.color.is_none() {
            spec.color = Some(self.next_color());
        }
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x,
            y,
            z,
            zshape: (rows, cols),
            levels,
            labels: Vec::new(),
            err: None,
            rgba: None,
            colors: Vec::new(),
            vectors: Vec::new(),
            spec,
        });
    }

    /// `dendrogram` — a linkage tree. `z` is the column-major n-1×3
    /// linkage matrix; `labels` are leaf labels and `colors` optionally
    /// colour each merge.
    /// A dendrogram from a linkage matrix `z` stored row by row (`[a b h]`
    /// per merge), drawn with leaf `k` (1-based) at x = `leaf_x[k - 1]`.
    pub fn push_dendrogram(&mut self, z: Vec<f64>, rows: usize, labels: Vec<String>, colors: Vec<Rgb>, leaf_x: Vec<f64>) {
        let mut spec = LineSpec::new();
        spec.color = Some(self.next_color());
        let x = leaf_x;
        let mut y: Vec<f64> = vec![0.0];
        for r in 0..rows {
            y.push(z.get(r.saturating_mul(3).saturating_add(2)).copied().unwrap_or(0.0));
        }
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind: SeriesKind::Dendrogram,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x,
            y,
            z,
            zshape: (rows, 3),
            levels: Vec::new(),
            labels,
            err: None,
            rgba: None,
            colors,
            vectors: Vec::new(),
            spec,
        });
    }

    /// `quiver`/`quiver3` — base points and vectors.
    pub fn push_quiver(&mut self, kind: SeriesKind, x: Vec<f64>, y: Vec<f64>, z: Vec<f64>, vectors: Vec<(f64, f64, f64)>, mut spec: LineSpec) {
        if spec.color.is_none() {
            spec.color = Some(self.next_color());
        }
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x,
            y,
            z,
            zshape: (0, 0),
            levels: Vec::new(),
            labels: Vec::new(),
            err: None,
            rgba: None,
            colors: Vec::new(),
            vectors,
            spec,
        });
    }

    /// `venn` — 2–4 sets. `z` holds intersection counts indexed by bitmask.
    pub fn push_venn(&mut self, labels: Vec<String>, counts: Vec<f64>, colors: Vec<Rgb>) {
        let mut spec = LineSpec::new();
        spec.color = Some(CYCLE[0]);
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind: SeriesKind::Venn,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            // Room for the circles and the set names outside them.
            x: vec![-1.45, 1.45],
            y: vec![-1.45, 1.45],
            z: counts,
            zshape: (labels.len(), 0),
            levels: Vec::new(),
            labels,
            err: None,
            rgba: None,
            colors,
            vectors: Vec::new(),
            spec,
        });
    }

    /// `graph`/`digraph` — node positions plus a column-major adjacency matrix.
    /// `trisurf`/`trimesh`/`isosurface`: triangles over 3-D vertices. The
    /// colour values are the heights unless `cdata` is set afterwards.
    pub fn push_trimesh(&mut self, kind: SeriesKind, x: Vec<f64>, y: Vec<f64>, z: Vec<f64>, tris: Vec<[usize; 3]>, mut spec: LineSpec) {
        if spec.color.is_none() {
            spec.color = Some(self.next_color());
        }
        let n = x.len();
        self.push_grid(kind, x, y, z, n, 1, Vec::new(), spec);
        if let Some(s) = self.series.last_mut() {
            s.tris = tris.into_iter().filter(|t| t.iter().all(|&i| i < n)).collect();
        }
    }

    pub fn push_graph(&mut self, x: Vec<f64>, y: Vec<f64>, adjacency: Vec<f64>, labels: Vec<String>, directed: bool, colors: Vec<Rgb>) {
        let n = x.len();
        let mut spec = LineSpec::new();
        spec.color = Some(CYCLE[0]);
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind: SeriesKind::Graph,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x,
            y,
            z: adjacency,
            zshape: (n, n),
            levels: vec![if directed { 1.0 } else { 0.0 }],
            labels,
            err: None,
            rgba: None,
            colors,
            vectors: Vec::new(),
            spec,
        });
    }

    /// `pie` — slice values and labels.
    pub fn push_pie(&mut self, values: Vec<f64>, labels: Vec<String>) {
        let mut spec = LineSpec::new();
        spec.color = Some(self.next_color());
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind: SeriesKind::Pie,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x: Vec::new(),
            y: values,
            z: Vec::new(),
            zshape: (0, 0),
            levels: Vec::new(),
            labels,
            err: None,
            rgba: None,
            colors: Vec::new(),
            vectors: Vec::new(),
            spec,
        });
    }

    /// `text` — a string anchored at the data point (`x`, `y`). The text
    /// colour defaults to black rather than consuming the line cycle;
    /// `spec.size` is the font size in px when set.
    pub fn push_text(&mut self, x: f64, y: f64, label: String, mut spec: LineSpec) {
        if spec.color.is_none() {
            spec.color = Some(Rgb(0x00, 0x00, 0x00));
        }
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind: SeriesKind::Text,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x: vec![x],
            y: vec![y],
            z: Vec::new(),
            zshape: (0, 0),
            levels: Vec::new(),
            labels: vec![label],
            err: None,
            rgba: None,
            colors: Vec::new(),
            vectors: Vec::new(),
            spec,
        });
    }

    /// `imshow` — a true-colour raster: `rgba` is row-major RGBA8 over a
    /// `rows`×`cols` pixel grid; `x`/`y` hold the column/row cell-centre
    /// coordinates (same convention as `Image`).
    pub fn push_rgba(&mut self, x: Vec<f64>, y: Vec<f64>, rows: usize, cols: usize, rgba: Vec<u8>) {
        self.add_series(Series {
            right: false,
            tris: Vec::new(),
            tri_edges: Vec::new(),
            kind: SeriesKind::ImageRgb,
            bar: BarLayout::default(),
            face: FaceStyle::default(),
            sizes: Vec::new(),
            cdata: Vec::new(),
            x,
            y,
            z: Vec::new(),
            zshape: (rows, cols),
            levels: Vec::new(),
            labels: Vec::new(),
            err: None,
            rgba: Some(rgba),
            colors: Vec::new(),
            vectors: Vec::new(),
            spec: LineSpec::new(),
        });
    }
}

impl Default for Figure {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// SVG rendering
// ---------------------------------------------------------------------------

const W: f64 = 680.0;
const H: f64 = 460.0;
const ML: f64 = 74.0;
const MR: f64 = 26.0;
const MT: f64 = 46.0;
const MB: f64 = 66.0;
const TICKS: usize = 6;

fn axes() -> (f64, f64, f64, f64) {
    (ML, MT, W - ML - MR, H - MT - MB)
}

/// The fixed SVG canvas size (width, height) `to_svg` emits, in px.
pub fn svg_size() -> (f64, f64) {
    (W, H)
}

/// The axes rectangle (x, y, w, h) in SVG pixels for the single-axes
/// layout of `fig` — interactive viewers map screen positions through it.
/// A colorbar narrows it, exactly as `to_svg` draws it.
pub fn axes_rect(fig: &Figure) -> (f64, f64, f64, f64) {
    let (ax, ay, aw, ah) = axes();
    fit_axes(fig, ax, ay, aw - colorbar_room(fig) - yy_room(fig), ah)
}

/// Width the right-hand y axis's ticks and name take from the axes.
fn yy_room(fig: &Figure) -> f64 {
    if fig.yy.is_some() && !fig.axis_off {
        56.0
    } else {
        0.0
    }
}

/// The right-hand y axis limits of a `yyaxis` axes: explicit, or the
/// padded extent of its series.
pub fn right_limits(fig: &Figure) -> Option<(f64, f64)> {
    fig.yy.as_ref()?;
    Some(view2d_sides(fig).1)
}

/// The 2-D axes box inside `(ax, ay, aw, ah)`: the whole rectangle, or
/// for `axis equal`/`image` the largest centred box in which one x unit
/// and one y unit have the same length on screen.
fn fit_axes(fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64) -> (f64, f64, f64, f64) {
    if !fig.equal_aspect || fig.xlog || fig.ylog || !is_xy_view(fig) {
        return (ax, ay, aw, ah);
    }
    let (x0, x1, y0, y1) = view2d(fig);
    let (xs, ys) = ((x1 - x0).abs(), (y1 - y0).abs());
    if !(xs > 0.0 && ys > 0.0 && xs.is_finite() && ys.is_finite()) {
        return (ax, ay, aw, ah);
    }
    let k = (aw / xs).min(ah / ys);
    let (w, h) = (xs * k, ys * k);
    (ax + (aw - w) / 2.0, ay + (ah - h) / 2.0, w, h)
}

/// Whether `colorbar` is on and something is colour-mapped (true-colour
/// rasters have a grid but no mapped data).
pub fn has_colorbar(fig: &Figure) -> bool {
    fig.colorbar && fig.series.iter().any(|s| s.zshape != (0, 0) && s.kind != SeriesKind::ImageRgb)
}

/// Width the colorbar strip, its gap and its tick labels take from the axes.
fn colorbar_room(fig: &Figure) -> f64 {
    if has_colorbar(fig) {
        62.0
    } else {
        0.0
    }
}

/// Whether the figure is a single 2-D axes that supports x/y view
/// interaction — no subplot tiling, no pie-only or 3-D series.
pub fn is_xy_view(fig: &Figure) -> bool {
    fig.sub.is_none() && !fig.series.iter().any(Series::is_3d) && (fig.series.is_empty() || !fig.series.iter().all(|s| s.kind == SeriesKind::Pie))
}

/// Whether the figure is a single axes holding 3-D content — the GPU
/// viewport's criterion; subplots and pie-only figures are excluded.
pub fn is_3d_view(fig: &Figure) -> bool {
    fig.sub.is_none() && fig.series.iter().any(Series::is_3d)
}

/// The x/y/z limits of a 3-D axes: explicit limits, else the padded
/// extent of every 3-D series (grid kinds store per-vertex x/y/z).
pub fn limits3d(fig: &Figure) -> [(f64, f64); 3] {
    let mut b = [f64::INFINITY; 3];
    let mut t = [f64::NEG_INFINITY; 3];
    for s in fig.series.iter().filter(|s| s.is_3d()) {
        for (i, src) in [&s.x, &s.y, &s.z].iter().enumerate() {
            for &v in src.iter().filter(|v| v.is_finite()) {
                b[i] = b[i].min(v);
                t[i] = t[i].max(v);
            }
        }
    }
    [limits(b[0], t[0], fig.xlim), limits(b[1], t[1], fig.ylim), limits(b[2], t[2], fig.zlim)]
}

/// The limits the axes currently show, in data units, as `xlim`, `ylim`
/// and `zlim` report them: explicit or automatic. A 2-D axes reports
/// `zlim` `[-1 1]` unless set, as MATLAB does.
pub fn axis_limits(fig: &Figure) -> [(f64, f64); 3] {
    if is_3d_view(fig) {
        return limits3d(fig);
    }
    let (x0, x1, y0, y1) = view2d(fig);
    let un = |v: f64, log: bool| if log { 10f64.powf(v) } else { v };
    [(un(x0, fig.xlog), un(x1, fig.xlog)), (un(y0, fig.ylog), un(y1, fig.ylog)), fig.zlim.unwrap_or((-1.0, 1.0))]
}

/// Resolved 2-D view limits `(x0, x1, y0, y1)` in *drawn* (axis) space —
/// log axes are already log10-transformed; explicit `xlim`/`ylim` win over
/// the padded data extent. This is exactly what `draw_axes` maps through.
pub fn view_limits(fig: &Figure) -> (f64, f64, f64, f64) {
    view2d(fig)
}

/// The limit computation shared by `draw_axes` and [`view_limits`]: data
/// extent (image cells padded a half-step, error bars, zero-baseline
/// anchors) resolved through [`limits`], in transformed space.
fn view2d(fig: &Figure) -> (f64, f64, f64, f64) {
    view2d_sides(fig).0
}

/// [`view2d`], plus the right-hand y axis limits (linear) when the axes has
/// two y axes: right-axis series count toward x but not the left y range.
fn view2d_sides(fig: &Figure) -> ((f64, f64, f64, f64), (f64, f64)) {
    let tx = |v: f64| if fig.xlog { v.log10() } else { v };
    let ty = |v: f64| if fig.ylog { v.log10() } else { v };

    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut lymin = f64::INFINITY;
    let mut lymax = f64::NEG_INFINITY;
    let (mut rymin, mut rymax) = (f64::INFINITY, f64::NEG_INFINITY);
    let two_y = fig.yy.is_some();
    for s in &fig.series {
        let (ymin, ymax) = if two_y && s.right { (&mut rymin, &mut rymax) } else { (&mut lymin, &mut lymax) };
        // Image grids: coordinate vectors hold cell centres — extend the
        // range by half a cell so the image edge lands on the axis limit.
        // (`pcolor` grids already hold cell edges.)
        let (xpad, ypad) = if matches!(s.kind, SeriesKind::Image | SeriesKind::ImageRgb) && !image_has_edges(s) {
            (half_step(&s.x), half_step(&s.y))
        } else {
            (0.0, 0.0)
        };
        for &v in &s.x {
            let t = tx(v);
            if t.is_finite() {
                xmin = xmin.min(t - xpad);
                xmax = xmax.max(t + xpad);
            }
        }
        let n = s.y.len();
        for i in 0..n {
            if let Some(&v) = s.y.get(i) {
                let t = ty(v);
                if t.is_finite() {
                    *ymin = ymin.min(t - ypad);
                    *ymax = ymax.max(t + ypad);
                }
                if let Some(err) = &s.err {
                    if let Some(&e) = err.get(i) {
                        for cand in [ty(v - e), ty(v + e)] {
                            if cand.is_finite() {
                                *ymin = ymin.min(cand);
                                *ymax = ymax.max(cand);
                            }
                        }
                    }
                }
            }
        }
        // Arrows reach past their bases: the limits take in the tips.
        if s.kind == SeriesKind::Quiver {
            for (i, &(u, v, _)) in s.vectors.iter().enumerate() {
                let (Some(&x), Some(&y)) = (s.x.get(i), s.y.get(i)) else { continue };
                let (tx_, ty_) = (tx(x + u), ty(y + v));
                if tx_.is_finite() && ty_.is_finite() {
                    xmin = xmin.min(tx_);
                    xmax = xmax.max(tx_);
                    *ymin = ymin.min(ty_);
                    *ymax = ymax.max(ty_);
                }
            }
        }
        // Stems, bars and areas anchor to the zero baseline (linear axes
        // only — zero is unreachable on a log axis).
        if !fig.ylog && matches!(s.kind, SeriesKind::Stem | SeriesKind::Bar | SeriesKind::Area) {
            *ymin = ymin.min(0.0);
            *ymax = ymax.max(0.0);
        }
        if !fig.xlog && s.kind == SeriesKind::BarH {
            xmin = xmin.min(0.0);
            xmax = xmax.max(0.0);
        }
        // Bars are as wide as most of their slot: half a slot past the end
        // positions keeps the first and last bars inside the axes.
        let span_of = |v: &[f64]| v.iter().filter(|t| t.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
        if !fig.xlog && s.kind == SeriesKind::Bar {
            let (lo, hi) = span_of(&s.x);
            let h = bar_slot(&s.x) / 2.0;
            xmin = xmin.min(lo - h);
            xmax = xmax.max(hi + h);
        }
        if !fig.ylog && s.kind == SeriesKind::BarH {
            let (lo, hi) = span_of(&s.y);
            let h = bar_slot(&s.y) / 2.0;
            *ymin = ymin.min(lo - h);
            *ymax = ymax.max(hi + h);
        }
    }
    // Images fit the axes exactly (their edges are the limits, as MATLAB's
    // `image`/`imagesc` set them); anything else gets the padded extent.
    // (Text labels on an image, such as heatmap values, keep it tight.)
    let images_only = fig.series.iter().any(|s| matches!(s.kind, SeriesKind::Image | SeriesKind::ImageRgb))
        && fig.series.iter().all(|s| matches!(s.kind, SeriesKind::Image | SeriesKind::ImageRgb | SeriesKind::Text));
    let fit = |lo: f64, hi: f64, set: Option<(f64, f64)>| match set {
        None if images_only && lo.is_finite() && hi > lo => (lo, hi),
        _ => limits(lo, hi, set),
    };
    let (x0, x1) = fit(xmin, xmax, fig.xlim.map(|(a, b)| (tx(a), tx(b))));
    let (y0, y1) = fit(lymin, lymax, fig.ylim.map(|(a, b)| (ty(a), ty(b))));
    let right = limits(rymin, rymax, fig.yy.as_ref().and_then(|y| y.ylim_right));
    ((x0, x1, y0, y1), right)
}

/// A `yyaxis` axes redrawn in left-axis units: the right-hand series
/// mapped onto the left axis range (which, with the x range, is pinned so
/// the mapping holds), ready for the ordinary 2-D renderer.
fn yy_left_units(fig: &Figure) -> Option<Figure> {
    fig.yy.as_ref()?;
    let ((x0, x1, y0, y1), (r0, r1)) = view2d_sides(fig);
    let un_x = |v: f64| if fig.xlog { 10f64.powf(v) } else { v };
    let un_y = |v: f64| if fig.ylog { 10f64.powf(v) } else { v };
    let k = if r1 > r0 { (y1 - y0) / (r1 - r0) } else { 1.0 };
    let mut f = fig.clone();
    f.xlim = Some((un_x(x0), un_x(x1)));
    f.ylim = Some((un_y(y0), un_y(y1)));
    for s in f.series.iter_mut().filter(|s| s.right) {
        for v in s.y.iter_mut() {
            *v = un_y(y0 + (*v - r0) * k);
        }
        if let Some(e) = s.err.as_mut() {
            for d in e.iter_mut() {
                *d *= k;
            }
        }
        s.right = false;
    }
    Some(f)
}

/// The two y axis lines in their colours, and the right axis's ticks,
/// tick labels and name, outside the right edge of the axes box.
fn draw_right_axis(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64) {
    let Some((r0, r1)) = right_limits(fig).filter(|_| !fig.axis_off) else { return };
    let (lcol, rcol) = (CYCLE[0].hex(), CYCLE[1].hex());
    let x = ax + aw;
    o.push_str(&format!("<line x1=\"{ax:.2}\" y1=\"{ay:.2}\" x2=\"{ax:.2}\" y2=\"{:.2}\" stroke=\"{lcol}\" stroke-width=\"1\"/>\n", ay + ah));
    o.push_str(&format!("<line x1=\"{x:.2}\" y1=\"{ay:.2}\" x2=\"{x:.2}\" y2=\"{:.2}\" stroke=\"{rcol}\" stroke-width=\"1\"/>\n", ay + ah));
    let span = (r1 - r0).max(f64::EPSILON);
    for t in ticks(r0, r1, TICKS) {
        if !(t >= r0 - 1e-9 * span && t <= r1 + 1e-9 * span) {
            continue;
        }
        let p = ay + ah - (t - r0) / span * ah;
        o.push_str(&format!("<line x1=\"{x:.2}\" y1=\"{p:.2}\" x2=\"{:.2}\" y2=\"{p:.2}\" stroke=\"{rcol}\" stroke-width=\"1\"/>\n", x + 5.0));
        o.push_str(&format!(
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"11\" fill=\"{rcol}\" text-anchor=\"start\">{}</text>\n",
            x + 8.0,
            p + 4.0,
            esc(&tick_label(t))
        ));
    }
    if let Some(t) = fig.yy.as_ref().and_then(|y| y.ylabel_right.as_ref()) {
        let (lx, ly) = (x + 50.0, ay + ah / 2.0);
        o.push_str(&format!(
            "<text transform=\"rotate(-90 {lx:.2} {ly:.2})\" x=\"{lx:.2}\" y=\"{ly:.2}\" font-size=\"13\" fill=\"{rcol}\" text-anchor=\"middle\">{}</text>\n",
            esc(t)
        ));
    }
}

/// Escape text for XML.
fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Standard base64 (no line breaks) for SVG `data:` URIs.
fn b64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for ch in data.chunks(3) {
        let (b0, b1, b2) = (ch.first().copied().unwrap_or(0) as u32, ch.get(1).copied().unwrap_or(0) as u32, ch.get(2).copied().unwrap_or(0) as u32);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(A[(n >> 18) as usize & 63] as char);
        out.push(A[(n >> 12) as usize & 63] as char);
        out.push(if ch.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if ch.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    out
}

/// Row-major RGBA8 → PNG bytes for an `<image>` data URI. A `None`
/// return skips the series rather than failing the whole render.
fn encode_rgba_png(w: usize, h: usize, rgba: &[u8]) -> Option<Vec<u8>> {
    let (w, h) = (u32::try_from(w).ok()?, u32::try_from(h).ok()?);
    let need = w.checked_mul(h)?.checked_mul(4)? as usize;
    if w == 0 || h == 0 || rgba.len() < need {
        return None;
    }
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().ok()?;
        writer.write_image_data(rgba.get(..need)?).ok()?;
    }
    Some(out)
}

/// Compact tick label: `3`, `0.5`, `1e-06`.
/// Compact tick label (`0.5`, `1e-3`).
pub fn tick_label(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if v.abs() >= 1e-4 && v.abs() < 1e6 {
        let s = format!("{v:.4}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        return if s.is_empty() { "0".to_string() } else { s.to_string() };
    }
    format!("{v:e}")
}

/// A "nice" tick step ≥ `raw` from the 1/2/2.5/5/10 family.
fn nice_step(raw: f64) -> f64 {
    if raw <= 0.0 || !raw.is_finite() {
        return 1.0;
    }
    let k = raw.log10().floor();
    let base = 10f64.powf(k);
    for m in [1.0, 2.0, 2.5, 5.0, 10.0] {
        let s = m * base;
        if s >= raw * (1.0 - 1e-12) {
            return s;
        }
    }
    10.0 * base
}

/// `count` nicely-rounded tick positions spanning `[lo, hi]`.
pub fn ticks(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return vec![lo];
    }
    let step = nice_step((hi - lo) / count.max(1) as f64);
    let mut out = Vec::new();
    let mut v = (lo / step).ceil() * step;
    let mut guard = 0;
    while v <= hi + step * 1e-9 && guard < 100 {
        out.push(v);
        v += step;
        guard += 1;
    }
    out
}

/// Axis limits: explicit override, else data min/max padded by 4%.
/// Reversed explicit pairs are normalised — the *direction* lives in
/// `xrev`/`yrev`, never in a negative span.
/// Resolve `(lo, hi)` for an axis — explicit limits win, else the
/// padded data extent.
pub fn limits(data_min: f64, data_max: f64, explicit: Option<(f64, f64)>) -> (f64, f64) {
    if let Some((a, b)) = explicit {
        return if a <= b { (a, b) } else { (b, a) };
    }
    if !data_min.is_finite() || !data_max.is_finite() {
        return (0.0, 1.0);
    }
    if (data_max - data_min).abs() < 1e-15 {
        let d = if data_min == 0.0 { 1.0 } else { data_min.abs() * 0.5 };
        return (data_min - d, data_max + d);
    }
    let pad = (data_max - data_min) * 0.04;
    (data_min - pad, data_max + pad)
}

/// Log ticks for an axis spanning transformed `[lo, hi]` (which is already
/// log10 of the data): one tick per integer decade, labelled `1e{k}`.
fn log_ticks(lo: f64, hi: f64) -> Vec<(f64, String)> {
    let mut out = Vec::new();
    // Integer decade exponents: `ceil` of a small negative gives -0.0,
    // which used to print as "1e-0".
    let label = |k: f64| format!("1e{}", k.round() as i64);
    let mut k = lo.ceil();
    let mut guard = 0;
    while k <= hi + 1e-9 && guard < 40 {
        out.push((k, label(k)));
        k += 1.0;
        guard += 1;
    }
    if out.is_empty() {
        out.push((lo, label(lo)));
    }
    out
}

/// Render the figure to an SVG document.
pub fn to_svg(fig: &Figure) -> String {
    let mut o = String::with_capacity(4096);
    o.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{W:.0}\" height=\"{H:.0}\" \
viewBox=\"0 0 {W:.0} {H:.0}\" font-family=\"Helvetica, Arial, sans-serif\">\n"
    ));
    o.push_str(&format!("<rect width=\"{W:.0}\" height=\"{H:.0}\" fill=\"#ffffff\"/>\n"));

    match &fig.sub {
        None => {
            let (ax, ay, aw, ah) = axes();
            draw_axes(&mut o, fig, ax, ay, aw, ah, "ax");
        }
        Some(sub) => {
            let cw = W / sub.cols as f64;
            let ch = H / sub.rows as f64;
            for (i, t) in sub.tiles.iter().enumerate() {
                let (ax, ay, aw, ah) = tile_rect(cw, ch, (t.r0, t.c0, t.r1, t.c1));
                let fv = t.axes.to_figure();
                draw_axes(&mut o, &fv, ax, ay, aw, ah, &format!("ax{i}"));
            }
            // The live axes is held in the flat fields at `cur_rect`.
            let live = fig.axes_snapshot();
            let (ax, ay, aw, ah) = tile_rect(cw, ch, sub.cur_rect);
            let fv = live.to_figure();
            draw_axes(&mut o, &fv, ax, ay, aw, ah, &format!("ax{}", sub.tiles.len()));
        }
    }
    if let Some(t) = &fig.sgtitle {
        o.push_str(&format!(
            "<text x=\"{:.2}\" y=\"18\" font-size=\"14\" font-weight=\"bold\" fill=\"#1a1a1a\" text-anchor=\"middle\">{}</text>\n",
            W / 2.0,
            esc(t)
        ));
    }
    o.push_str("</svg>\n");
    o
}

/// Axes rect inside a subplot cell span — proportional margins leave room for
/// ticks, labels and the title.
fn tile_rect(cw: f64, ch: f64, rect: (usize, usize, usize, usize)) -> (f64, f64, f64, f64) {
    let tx = rect.1 as f64 * cw;
    let ty = rect.0 as f64 * ch;
    let tw = (rect.3 - rect.1 + 1) as f64 * cw;
    let th = (rect.2 - rect.0 + 1) as f64 * ch;
    (tx + tw * 0.14, ty + th * 0.16, tw * 0.82, th * 0.65)
}

/// Tick positions (in drawn space: log10 on a log axis) and labels for an
/// axis spanning `[lo, hi]`: explicit ticks and labels, else automatic.
fn tick_list(explicit: &Option<Vec<f64>>, labels: &Option<Vec<String>>, lo: f64, hi: f64, log: bool) -> Vec<(f64, String)> {
    let mut out: Vec<(f64, String)> = if let Some(vals) = explicit {
        vals.iter()
            .enumerate()
            .map(|(i, &v)| {
                let p = if log { v.log10() } else { v };
                let lab = labels.as_ref().and_then(|l| l.get(i)).cloned().unwrap_or_else(|| if log { format!("1e{p:.0}") } else { tick_label(v) });
                (p, lab)
            })
            .collect()
    } else if log {
        log_ticks(lo, hi)
    } else {
        ticks(lo, hi, TICKS).into_iter().map(|t| (t, tick_label(t))).collect()
    };
    out.retain(|(p, _)| p.is_finite() && *p >= lo - 1e-9 && *p <= hi + 1e-9);
    if explicit.is_none() {
        if let Some(labels) = labels {
            for (i, (_, lab)) in out.iter_mut().enumerate() {
                if let Some(repl) = labels.get(i) {
                    *lab = repl.clone();
                }
            }
        }
    }
    out
}

/// The ticks a 2-D axes shows on x (`y` false) or y, in data units, with
/// their labels — what `xticks`/`xticklabels` report.
pub fn shown_ticks(fig: &Figure, y: bool) -> Vec<(f64, String)> {
    let (x0, x1, y0, y1) = view2d(fig);
    let (lo, hi, log) = if y { (y0, y1, fig.ylog) } else { (x0, x1, fig.xlog) };
    let (vals, labels) = if y { (&fig.yticks, &fig.yticklabels) } else { (&fig.xticks, &fig.xticklabels) };
    tick_list(vals, labels, lo, hi, log).into_iter().map(|(p, l)| (if log { 10f64.powf(p) } else { p }, l)).collect()
}

/// Draw one axes (ticks, frame, series, labels, legend) into `o` at the given
/// pixel rect. `clip_id` must be unique per axes in the document.
fn draw_axes(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64, clip_id: &str) {
    // A colorbar takes its strip and labels out of the axes width, and so
    // does a right-hand y axis.
    let aw = aw - colorbar_room(fig) - yy_room(fig);
    // Specialised paths: all-pie axes draw a centred chart; any 3-D series
    // switches to the projected-axes renderer.
    if !fig.series.is_empty() && fig.series.iter().all(|s| s.kind == SeriesKind::Pie) {
        draw_pie_axes(o, fig, ax, ay, aw, ah);
        return;
    }
    if fig.series.iter().any(Series::is_3d) {
        draw_axes3d(o, fig, ax, ay, aw, ah, clip_id);
        return;
    }
    // Two y axes: everything drawn in left-axis units, then the right axis.
    if let Some(left) = yy_left_units(fig) {
        draw_axes2d(o, &left, ax, ay, aw, ah, clip_id);
        let (bx, by, bw, bh) = fit_axes(fig, ax, ay, aw, ah);
        draw_right_axis(o, fig, bx, by, bw, bh);
        return;
    }
    draw_axes2d(o, fig, ax, ay, aw, ah, clip_id);
}

/// The ordinary 2-D axes: ticks, grid, frame, series, labels and legend.
fn draw_axes2d(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64, clip_id: &str) {
    let (ax, ay, aw, ah) = fit_axes(fig, ax, ay, aw, ah);
    // Axis transforms: identity or log10. Points that are non-positive under
    // a log axis are dropped when drawing.
    let tx = |v: f64| if fig.xlog { v.log10() } else { v };
    let ty = |v: f64| if fig.ylog { v.log10() } else { v };

    let (x0, x1, y0, y1) = view2d(fig);
    let xspan = (x1 - x0).max(f64::EPSILON);
    let yspan = (y1 - y0).max(f64::EPSILON);
    // `xrev` (`xlim([hi lo])`) puts the largest x at the left; `yrev`
    // (imagesc / `axis ij` / `ylim([hi lo])`) puts the lowest y at the top.
    let sx = |v: f64| if fig.xrev { ax + aw - (tx(v) - x0) / xspan * aw } else { ax + (tx(v) - x0) / xspan * aw };
    let sy = |v: f64| if fig.yrev { ay + (ty(v) - y0) / yspan * ah } else { ay + ah - (ty(v) - y0) / yspan * ah };

    // Grid + ticks. Positions are in transformed space; log axes get one
    // decade per tick with a `1e{k}` label.
    let tick_col = "#1a1a1a";
    // With two y axes the left one takes the first colour of the order.
    let ytick_col = if fig.yy.is_some() { CYCLE[0].hex() } else { tick_col.to_string() };
    let auto_ticks = tick_list;
    // `axis off` hides ticks, tick labels, grid and box.
    let (xticks, yticks) = if fig.axis_off {
        (Vec::new(), Vec::new())
    } else {
        (auto_ticks(&fig.xticks, &fig.xticklabels, x0, x1, fig.xlog), auto_ticks(&fig.yticks, &fig.yticklabels, y0, y1, fig.ylog))
    };
    for (t, lab) in &xticks {
        let p = if fig.xrev { ax + aw - (t - x0) / xspan * aw } else { ax + (t - x0) / xspan * aw };
        if fig.grid {
            o.push_str(&format!("<line x1=\"{p:.2}\" y1=\"{ay:.2}\" x2=\"{p:.2}\" y2=\"{:.2}\" stroke=\"#e0e0e0\" stroke-width=\"1\"/>\n", ay + ah));
        }
        o.push_str(&format!(
            "<line x1=\"{p:.2}\" y1=\"{:.2}\" x2=\"{p:.2}\" y2=\"{:.2}\" stroke=\"{tick_col}\" stroke-width=\"1\"/>\n",
            ay + ah,
            ay + ah + 5.0
        ));
        let tf = fig.xtickangle.map(|a| format!(" transform=\"rotate({} {p:.2} {:.2})\"", -a, ay + ah + 18.0)).unwrap_or_default();
        o.push_str(&format!(
            "<text x=\"{p:.2}\" y=\"{:.2}\" font-size=\"11\" fill=\"{tick_col}\" text-anchor=\"middle\"{tf}>{}</text>\n",
            ay + ah + 18.0,
            esc(lab)
        ));
    }
    for (t, lab) in &yticks {
        // Same mapping as `sy` on already-transformed tick values.
        let p = if fig.yrev { ay + (t - y0) / yspan * ah } else { ay + ah - (t - y0) / yspan * ah };
        if fig.grid {
            o.push_str(&format!("<line x1=\"{ax:.2}\" y1=\"{p:.2}\" x2=\"{:.2}\" y2=\"{p:.2}\" stroke=\"#e0e0e0\" stroke-width=\"1\"/>\n", ax + aw));
        }
        o.push_str(&format!("<line x1=\"{:.2}\" y1=\"{p:.2}\" x2=\"{ax:.2}\" y2=\"{p:.2}\" stroke=\"{ytick_col}\" stroke-width=\"1\"/>\n", ax - 5.0));
        let tf = fig.ytickangle.map(|a| format!(" transform=\"rotate({} {:.2} {:.2})\"", -a, ax - 8.0, p + 4.0)).unwrap_or_default();
        o.push_str(&format!(
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"11\" fill=\"{ytick_col}\" text-anchor=\"end\"{tf}>{}</text>\n",
            ax - 8.0,
            p + 4.0,
            esc(lab)
        ));
    }

    // Polar axes: rings with their radius along 80 degrees, spokes every
    // 30 degrees with angle labels outside, the outer ring dark.
    if let Some((outer, step)) = fig.polar.filter(|(r, st)| r.is_finite() && *r > 0.0 && st.is_finite() && *st > 0.0) {
        let (cx, cy) = (sx(0.0), sy(0.0));
        let rings = (outer / step).round().clamp(1.0, 50.0) as usize;
        for k in 1..=rings {
            let r = step * k as f64;
            let (rx, ry) = ((sx(r) - cx).abs(), (sy(r) - cy).abs());
            let stroke = if k == rings { "#262626\" stroke-width=\"1" } else { "#d9d9d9\" stroke-width=\"0.8" };
            o.push_str(&format!("<ellipse cx=\"{cx:.2}\" cy=\"{cy:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\" fill=\"none\" stroke=\"{stroke}\"/>\n"));
            let a = 80f64.to_radians();
            if k < rings || rings == 1 {
                o.push_str(&format!(
                    "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"10\" fill=\"#595959\">{}</text>\n",
                    sx(r * a.cos()) + 2.0,
                    sy(r * a.sin()) - 2.0,
                    esc(&tick_label(r))
                ));
            }
        }
        for k in 0..12 {
            let a = (k as f64 * 30.0).to_radians();
            let (ex, ey) = (sx(outer * a.cos()), sy(outer * a.sin()));
            o.push_str(&format!("<line x1=\"{cx:.2}\" y1=\"{cy:.2}\" x2=\"{ex:.2}\" y2=\"{ey:.2}\" stroke=\"#d9d9d9\" stroke-width=\"0.8\"/>\n"));
            o.push_str(&format!(
                "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"11\" fill=\"#262626\" text-anchor=\"middle\">{}&#176;</text>\n",
                sx(1.1 * outer * a.cos()),
                sy(1.1 * outer * a.sin()) + 4.0,
                k * 30
            ));
        }
    }

    // Axes box (`box off` and `axis off` hide the frame).
    if fig.boxed && !fig.axis_off {
        o.push_str(&format!(
            "<rect x=\"{ax:.2}\" y=\"{ay:.2}\" width=\"{aw:.2}\" height=\"{ah:.2}\" \
fill=\"none\" stroke=\"{tick_col}\" stroke-width=\"1.2\"/>\n"
        ));
    }
    // Clip subsequent drawing to the axes box.
    o.push_str(&format!("<clipPath id=\"{clip_id}\"><rect x=\"{ax:.2}\" y=\"{ay:.2}\" width=\"{aw:.2}\" height=\"{ah:.2}\"/></clipPath>\n"));
    o.push_str(&format!("<g clip-path=\"url(#{clip_id})\">\n"));

    for s in &fig.series {
        let col = s.spec.color.unwrap_or(CYCLE[0]).hex();
        let n = s.x.len().min(s.y.len());
        // Transformed pixel positions; `None` = dropped (non-finite, e.g. a
        // non-positive coordinate on a log axis).
        let px: Vec<f64> = s.x.iter().take(n).map(|&v| sx(v)).collect();
        let py: Vec<f64> = s.y.iter().take(n).map(|&v| sy(v)).collect();
        let pt = |i: usize| -> Option<(f64, f64)> {
            match (px.get(i), py.get(i)) {
                (Some(&x), Some(&y)) if x.is_finite() && y.is_finite() => Some((x, y)),
                _ => None,
            }
        };
        match s.kind {
            SeriesKind::Bar => {
                let (bw, off) = bar_geom(s, &s.x);
                let bw_px = (bw / xspan * aw).abs().max(1.0);
                let off_px = off / xspan * aw * if fig.xrev { -1.0 } else { 1.0 };
                let base0 = sy(0.0);
                let paint = bar_paint(s, &col);
                for i in 0..n {
                    if let Some((cx, top)) = pt(i) {
                        // Stacked bars start where the previous series ended.
                        let base = s.bar.base.get(i).map(|&b| sy(b)).filter(|b| b.is_finite()).unwrap_or(base0).clamp(ay, ay + ah);
                        let (yt, hh) = if top <= base { (top, base - top) } else { (base, top - base) };
                        o.push_str(&format!(
                            "<rect x=\"{:.2}\" y=\"{yt:.2}\" width=\"{bw_px:.2}\" height=\"{hh:.2}\" {paint}/>\n",
                            cx + off_px - bw_px / 2.0
                        ));
                    }
                }
            }
            SeriesKind::BarH => {
                let (bh, off) = bar_geom(s, &s.y);
                let bh_px = (bh / yspan * ah).abs().max(1.0);
                // Screen y grows downward unless the axis is reversed.
                let off_px = -off / yspan * ah * if fig.yrev { -1.0 } else { 1.0 };
                let base0 = sx(0.0);
                let paint = bar_paint(s, &col);
                for i in 0..n {
                    if let Some((val, pos)) = pt(i) {
                        let base = s.bar.base.get(i).map(|&b| sx(b)).filter(|b| b.is_finite()).unwrap_or(base0).clamp(ax, ax + aw);
                        let (xl, w) = if val <= base { (val, base - val) } else { (base, val - base) };
                        o.push_str(&format!(
                            "<rect x=\"{xl:.2}\" y=\"{:.2}\" width=\"{w:.2}\" height=\"{bh_px:.2}\" {paint}/>\n",
                            pos + off_px - bh_px / 2.0
                        ));
                    }
                }
            }
            SeriesKind::Stem => {
                let base = sy(0.0).clamp(ay, ay + ah);
                for i in 0..n {
                    if let Some((px_, py_)) = pt(i) {
                        o.push_str(&format!(
                            "<line x1=\"{px_:.2}\" y1=\"{base:.2}\" x2=\"{px_:.2}\" y2=\"{py_:.2}\" stroke=\"{col}\" stroke-width=\"1.2\"/>\n"
                        ));
                    }
                }
            }
            SeriesKind::Area => {
                // Filled polygon: along the curve, then back to baseline.
                if n >= 1 {
                    let base = sy(0.0).clamp(ay, ay + ah);
                    let mut d = String::new();
                    let mut first: Option<(f64, f64)> = None;
                    let mut last: Option<(f64, f64)> = None;
                    for i in 0..n {
                        if let Some((x, y)) = pt(i) {
                            if first.is_none() {
                                d.push_str(&format!("M{x:.2},{base:.2}"));
                            }
                            d.push_str(&format!("L{x:.2},{y:.2}"));
                            if first.is_none() {
                                first = Some((x, y));
                            }
                            last = Some((x, y));
                        }
                    }
                    if let Some((lx, _)) = last {
                        d.push_str(&format!("L{lx:.2},{base:.2}Z"));
                        o.push_str(&format!("<path d=\"{d}\" fill=\"{col}\" fill-opacity=\"0.35\" stroke=\"{col}\" stroke-width=\"1.4\"/>\n"));
                    }
                }
            }
            SeriesKind::ErrorBar => {
                // Vertical bar y±e with caps; the connecting line and any
                // markers come from the common line/marker pass below.
                let cap = 4.0;
                for i in 0..n {
                    if let Some((x, _)) = pt(i) {
                        if let Some(err) = &s.err {
                            if let Some(&e) = err.get(i) {
                                let (lo, hi) = (sy(s.y[i] - e), sy(s.y[i] + e));
                                if lo.is_finite() && hi.is_finite() {
                                    o.push_str(&format!(
                                        "<line x1=\"{x:.2}\" y1=\"{lo:.2}\" x2=\"{x:.2}\" y2=\"{hi:.2}\" stroke=\"{col}\" stroke-width=\"1.2\"/>\n\
                                         <line x1=\"{:.2}\" y1=\"{lo:.2}\" x2=\"{:.2}\" y2=\"{lo:.2}\" stroke=\"{col}\" stroke-width=\"1.2\"/>\n\
                                         <line x1=\"{:.2}\" y1=\"{hi:.2}\" x2=\"{:.2}\" y2=\"{hi:.2}\" stroke=\"{col}\" stroke-width=\"1.2\"/>\n",
                                        x - cap,
                                        x + cap,
                                        x - cap,
                                        x + cap
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            SeriesKind::Image if image_is_curved(s) => {
                // Curved pcolor grid: each cell a quadrilateral through its
                // four grid points, black-edged when shading is faceted.
                let (rows, cols) = s.zshape;
                let (cl, ch) = caxis(fig);
                let cspan = (ch - cl).abs().max(f64::EPSILON);
                let at = |r: usize, c: usize| (s.x[c * (rows + 1) + r], s.y[c * (rows + 1) + r]);
                for c in 0..cols {
                    for r in 0..rows {
                        let Some(&zv) = s.z.get(c * rows + r).filter(|v| v.is_finite()) else { continue };
                        let corners = [at(r, c), at(r + 1, c), at(r + 1, c + 1), at(r, c + 1)];
                        if !corners.iter().all(|p| p.0.is_finite() && p.1.is_finite()) {
                            continue;
                        }
                        let fill = fig.cmap.map((zv - cl) / cspan).hex();
                        let edge = if fig.shading == Shading::Faceted { "#000000".to_string() } else { fill.clone() };
                        let mut d = String::new();
                        for (k, p) in corners.iter().enumerate() {
                            d.push_str(&format!("{}{:.2},{:.2}", if k == 0 { "M" } else { "L" }, sx(p.0), sy(p.1)));
                        }
                        o.push_str(&format!("<path d=\"{d}Z\" fill=\"{fill}\" stroke=\"{edge}\" stroke-width=\"0.5\"/>\n"));
                    }
                }
            }
            SeriesKind::Image => {
                let (rows, cols) = s.zshape;
                let (cl, ch) = caxis(fig);
                let cspan = (ch - cl).abs().max(f64::EPSILON);
                // Subsample stride so the SVG stays a reasonable size.
                let stride = ((rows.saturating_mul(cols)) as f64 / 40_000.0).sqrt().ceil().max(1.0) as usize;
                let (dx, dy) = (half_step(&s.x), half_step(&s.y));
                // `pcolor` cells run between given edges and, shaded
                // faceted (the default), show black grid lines.
                let edged = image_has_edges(s);
                let grid = edged && fig.shading == Shading::Faceted;
                for r in (0..rows).step_by(stride) {
                    for c in (0..cols).step_by(stride) {
                        let Some(&zv) = s.z.get(c * rows + r) else { continue };
                        if !zv.is_finite() {
                            continue;
                        }
                        let (Some(&xc), Some(&yc)) = (s.x.get(c), s.y.get(r)) else { continue };
                        let fill = fig.cmap.map((zv - cl) / cspan).hex();
                        // Cell spans `stride` cells on each side (subsampling merges them).
                        let (xa, xb, ya, yb) = if edged {
                            let xe = s.x.get((c + stride).min(cols)).copied().unwrap_or(xc);
                            let ye = s.y.get((r + stride).min(rows)).copied().unwrap_or(yc);
                            (xc, xe, yc, ye)
                        } else {
                            (xc - dx * stride as f64, xc + dx * stride as f64, yc - dy * stride as f64, yc + dy * stride as f64)
                        };
                        let (px0, px1) = (sx(xa), sx(xb));
                        let (py0, py1) = (sy(ya), sy(yb));
                        let (rx, rw) = (px0.min(px1), (px1 - px0).abs());
                        let (ry, rh) = (py0.min(py1), (py1 - py0).abs());
                        // A same-colour hairline closes the anti-aliasing
                        // seams that otherwise show as a faint grid.
                        let edge = if grid { "#000000".to_string() } else { fill.clone() };
                        o.push_str(&format!(
                            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{fill}\" stroke=\"{edge}\" stroke-width=\"0.5\"/>\n"
                        ));
                    }
                }
            }
            SeriesKind::Text => {
                // `<text>` anchored at the data point; y offset lifts the
                // baseline so the glyph box sits centred on the anchor.
                if let Some((x, y)) = pt(0) {
                    let size = s.spec.size.unwrap_or(12.0).clamp(1.0, 400.0);
                    let label = s.labels.first().map(String::as_str).unwrap_or("");
                    let anchor = match s.spec.align {
                        Some(Anchor::Middle) => " text-anchor=\"middle\"",
                        Some(Anchor::End) => " text-anchor=\"end\"",
                        _ => "",
                    };
                    o.push_str(&format!(
                        "<text x=\"{x:.2}\" y=\"{:.2}\" font-size=\"{size:.1}\" fill=\"{col}\"{anchor}>{}</text>\n",
                        y + size * 0.35,
                        esc(label)
                    ));
                }
            }
            SeriesKind::ImageRgb => {
                // True-colour raster: encode the RGBA payload to PNG and
                // embed it as a data-URI `<image>` spanning the cell edges.
                let (rows, cols) = s.zshape;
                if let (Some(rgba), Some(&xa), Some(&xb), Some(&ya), Some(&yb)) = (s.rgba.as_ref(), s.x.first(), s.x.last(), s.y.first(), s.y.last())
                {
                    if let Some(png) = encode_rgba_png(cols, rows, rgba) {
                        let (dx, dy) = (half_step(&s.x), half_step(&s.y));
                        let (px0, px1) = (sx(xa - dx), sx(xb + dx));
                        let (py0, py1) = (sy(ya - dy), sy(yb + dy));
                        let (rx, rw) = (px0.min(px1), (px1 - px0).abs());
                        let (ry, rh) = (py0.min(py1), (py1 - py0).abs());
                        if rx.is_finite() && ry.is_finite() && rw > 0.0 && rh > 0.0 {
                            // Scaled up, pixels stay crisp squares (MATLAB
                            // shows image pixels unsmoothed); scaled down,
                            // smoothing avoids aliasing.
                            let crisp = rw >= cols as f64 && rh >= rows as f64;
                            let render = if crisp { " image-rendering=\"optimizeSpeed\" style=\"image-rendering:pixelated\"" } else { "" };
                            o.push_str(&format!(
                                "<image x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" \
preserveAspectRatio=\"none\"{render} href=\"data:image/png;base64,{}\"/>\n",
                                b64(&png)
                            ));
                        }
                    }
                }
            }
            SeriesKind::Dendrogram => {
                let rows = s.zshape.0;
                if rows == 0 {
                    continue;
                }
                let n = rows + 1;
                // Node x: leaves at their display slots, each merge midway
                // between its two children (MATLAB's layout).
                let mut xpos = vec![0.0f64; 2 * n + 2];
                let mut height = vec![0.0f64; 2 * n + 2];
                for (i, slot) in xpos.iter_mut().enumerate().take(n + 1).skip(1) {
                    *slot = s.x.get(i - 1).copied().unwrap_or(i as f64);
                }
                for r in 0..rows {
                    let a = s.z.get(r * 3).copied().unwrap_or(0.0).round() as usize;
                    let b = s.z.get(r * 3 + 1).copied().unwrap_or(0.0).round() as usize;
                    let h = s.z.get(r * 3 + 2).copied().unwrap_or(0.0);
                    let new = n + r + 1;
                    let xa = xpos.get(a).copied().unwrap_or(0.0);
                    let xb = xpos.get(b).copied().unwrap_or(0.0);
                    let ya = height.get(a).copied().unwrap_or(0.0);
                    let yb = height.get(b).copied().unwrap_or(0.0);
                    let color = s.colors.get(r).copied().or(s.spec.color).unwrap_or(CYCLE[0]).hex();
                    let (p1, p2) = (sx(xa), sy(ya));
                    let (p3, p4) = (sx(xa), sy(h));
                    let (p5, p6) = (sx(xb), sy(yb));
                    let (p7, p8) = (sx(xb), sy(h));
                    if [p1, p2, p3, p4, p5, p6, p7, p8].iter().all(|v| v.is_finite()) {
                        o.push_str(&format!("<path d=\"M{:.2},{:.2}L{:.2},{:.2}M{:.2},{:.2}L{:.2},{:.2}M{:.2},{:.2}L{:.2},{:.2}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"1.4\"/>\n", p1,p2,p3,p4,p5,p6,p7,p8,p3,p4,p7,p8));
                    }
                    if let Some(slot) = xpos.get_mut(new) {
                        *slot = (xa + xb) / 2.0;
                    }
                    if let Some(slot) = height.get_mut(new) {
                        *slot = h;
                    }
                }
                // Leaf labels are the x tick labels (set by `dendrogram`).
            }
            SeriesKind::Quiver => {
                let color = s.spec.color.unwrap_or(CYCLE[0]).hex();
                for i in 0..s.x.len().min(s.y.len()).min(s.vectors.len()) {
                    let (x0, y0) = (sx(s.x[i]), sy(s.y[i]));
                    let (u, v, _) = s.vectors[i];
                    let (x1, y1) = (sx(s.x[i] + u), sy(s.y[i] + v));
                    if ![x0, y0, x1, y1].iter().all(|z| z.is_finite()) {
                        continue;
                    }
                    let (dx, dy) = (x1 - x0, y1 - y0);
                    let len = (dx * dx + dy * dy).sqrt().max(1e-9);
                    let (ux, uy) = (dx / len, dy / len);
                    let (px, py) = (-uy, ux);
                    // The head scales with the arrow (at most 7 px) so short
                    // arrows stay arrows.
                    let head = (0.3 * len).min(7.0);
                    let (ax, ay) = (x1 - head * ux, y1 - head * uy);
                    let hw = head * 3.0 / 7.0;
                    o.push_str(&format!(
                        "<path d=\"M{:.2},{:.2}L{:.2},{:.2}M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"1.2\"/>\n",
                        x0,
                        y0,
                        x1,
                        y1,
                        ax + hw * px,
                        ay + hw * py,
                        x1,
                        y1,
                        ax - hw * px,
                        ay - hw * py
                    ));
                }
            }
            SeriesKind::Venn => {
                let n = s.zshape.0;
                if !(2..=4).contains(&n) {
                    continue;
                }
                let centers: Vec<(f64, f64)> = match n {
                    2 => vec![(-0.55, 0.0), (0.55, 0.0)],
                    3 => vec![(0.0, 0.55), (-0.48, -0.32), (0.48, -0.32)],
                    _ => vec![(-0.45, -0.45), (0.45, -0.45), (-0.45, 0.45), (0.45, 0.45)],
                };
                let radius = if n == 4 { 0.62 } else { 0.72 };
                // The radius is in data units like the centres, so the
                // overlaps hold at any figure size.
                for (i, (cx, cy)) in centers.iter().enumerate() {
                    let color = s.colors.get(i).copied().unwrap_or(CYCLE[i % CYCLE.len()]).hex();
                    let (rx, ry) = ((sx(cx + radius) - sx(*cx)).abs(), (sy(cy + radius) - sy(*cy)).abs());
                    o.push_str(&format!(
                        "<ellipse cx=\"{:.2}\" cy=\"{:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\" fill=\"{}\" fill-opacity=\"0.20\" stroke=\"{}\" stroke-width=\"1.5\"/>\n",
                        sx(*cx),
                        sy(*cy),
                        color,
                        color
                    ));
                }
                // Set names just outside their circle: above for the upper
                // circles, below for the lower ones.
                for (i, label) in s.labels.iter().enumerate().take(n) {
                    let (cx, cy) = centers[i];
                    let ly = if cy >= 0.0 { cy + radius + 0.1 } else { cy - radius - 0.16 };
                    o.push_str(&format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"12\" font-weight=\"bold\" fill=\"#1a1a1a\" text-anchor=\"middle\">{}</text>\n",
                        sx(cx),
                        sy(ly),
                        esc(label)
                    ));
                }
                for mask in 1..(1usize << n) {
                    let inc: Vec<(f64, f64)> = (0..n).filter(|k| mask & (1 << k) != 0).map(|k| centers[k]).collect();
                    if inc.is_empty() {
                        continue;
                    }
                    let (mut px, mut py) = (0.0, 0.0);
                    for (x, y) in &inc {
                        px += x;
                        py += y;
                    }
                    px /= inc.len() as f64;
                    py /= inc.len() as f64;
                    // A set's own region: pushed out from the overlaps.
                    if inc.len() == 1 {
                        let d = (px * px + py * py).sqrt();
                        if d > 0.0 {
                            px += px / d * 0.3 * radius;
                            py += py / d * 0.3 * radius;
                        }
                    }
                    let count = s.z.get(mask).copied().unwrap_or(0.0);
                    if count > 0.0 {
                        o.push_str(&format!(
                            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"9\" fill=\"#1a1a1a\" text-anchor=\"middle\">{}</text>\n",
                            sx(px),
                            sy(py),
                            count
                        ));
                    }
                }
            }
            SeriesKind::Graph => {
                let n = s.zshape.0;
                let directed = s.levels.first().copied().unwrap_or(0.0) != 0.0;
                // MATLAB's graph plot: thin half-transparent edges, arrows
                // midway along directed edges, small filled nodes, labels to
                // the upper right.
                let edge_color = s.spec.color.unwrap_or(CYCLE[0]).hex();
                // Edge labels follow the node labels, one per edge in the
                // order of the graph's edge table (self-loops count).
                let mut edge_no = 0usize;
                for i in 0..n {
                    for j in 0..n {
                        let w = s.z.get(j * n + i).copied().unwrap_or(0.0);
                        if w == 0.0 || (!directed && j < i) {
                            continue;
                        }
                        let label = s.labels.get(n + edge_no);
                        edge_no += 1;
                        if i == j {
                            continue;
                        }
                        let (x0, y0) = (sx(s.x.get(i).copied().unwrap_or(0.0)), sy(s.y.get(i).copied().unwrap_or(0.0)));
                        let (x1, y1) = (sx(s.x.get(j).copied().unwrap_or(0.0)), sy(s.y.get(j).copied().unwrap_or(0.0)));
                        if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
                            continue;
                        }
                        o.push_str(&format!(
                            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{edge_color}\" stroke-opacity=\"0.5\" stroke-width=\"1\"/>\n",
                            x0, y0, x1, y1
                        ));
                        if let Some(l) = label.filter(|l| !l.is_empty()) {
                            o.push_str(&format!(
                                "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"9\" fill=\"#262626\" text-anchor=\"middle\">{}</text>\n",
                                (x0 + x1) / 2.0,
                                (y0 + y1) / 2.0 - 3.0,
                                esc(l)
                            ));
                        }
                        if directed {
                            let dx = x1 - x0;
                            let dy = y1 - y0;
                            let len = (dx * dx + dy * dy).sqrt().max(1e-9);
                            let (ux, uy) = (dx / len, dy / len);
                            // Arrow tip a little past the edge's midpoint.
                            let (ax, ay) = ((x0 + x1) / 2.0 + 4.0 * ux, (y0 + y1) / 2.0 + 4.0 * uy);
                            o.push_str(&format!(
                                "<path d=\"M{ax:.2},{ay:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{edge_color}\"/>\n",
                                ax - 4.0 * ux - 3.0 * uy,
                                ay - 4.0 * uy + 3.0 * ux,
                                ax - 4.0 * ux + 3.0 * uy,
                                ay - 4.0 * uy - 3.0 * ux
                            ));
                        }
                    }
                }
                for i in 0..n {
                    let p = (sx(s.x.get(i).copied().unwrap_or(0.0)), sy(s.y.get(i).copied().unwrap_or(0.0)));
                    if !p.0.is_finite() || !p.1.is_finite() {
                        continue;
                    }
                    let color = s.colors.get(i).copied().or(s.spec.color).unwrap_or(CYCLE[0]).hex();
                    o.push_str(&format!("<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"3\" fill=\"{}\"/>\n", p.0, p.1, color));
                    if let Some(label) = s.labels.get(i).filter(|l| !l.is_empty()) {
                        o.push_str(&format!(
                            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"10\" fill=\"#262626\">{}</text>\n",
                            p.0 + 4.0,
                            p.1 - 4.0,
                            esc(label)
                        ));
                    }
                }
            }
            SeriesKind::ContourF => {
                // Filled bands between consecutive levels, each one flat
                // colour, then the level lines on top (MATLAB's black edges).
                let (cl, ch) = caxis(fig);
                let span = (ch - cl).abs().max(f64::EPSILON);
                let levels = contour_levels(s, cl, ch);
                for (poly, v) in contour_fill_polys(s, &levels) {
                    let col = fig.cmap.map(((v - cl) / span).clamp(0.0, 1.0)).hex();
                    let mut d = String::new();
                    for (k, p) in poly.iter().enumerate() {
                        let (px_, py_) = (sx(p.0), sy(p.1));
                        if !(px_.is_finite() && py_.is_finite()) {
                            d.clear();
                            break;
                        }
                        d.push_str(&format!("{}{px_:.2},{py_:.2}", if k == 0 { "M" } else { "L" }));
                    }
                    if !d.is_empty() {
                        // A same-colour hairline stroke hides anti-aliasing
                        // seams between neighbouring pieces.
                        o.push_str(&format!("<path d=\"{d}Z\" fill=\"{col}\" stroke=\"{col}\" stroke-width=\"0.5\"/>\n"));
                    }
                }
                let mut d = String::new();
                for lv in &levels {
                    for (a, b) in contour_segments(s, *lv) {
                        let (pa, pb) = ((sx(a.0), sy(a.1)), (sx(b.0), sy(b.1)));
                        if pa.0.is_finite() && pa.1.is_finite() && pb.0.is_finite() && pb.1.is_finite() {
                            d.push_str(&format!("M{:.2},{:.2}L{:.2},{:.2}", pa.0, pa.1, pb.0, pb.1));
                        }
                    }
                }
                if !d.is_empty() {
                    o.push_str(&format!("<path d=\"{d}\" fill=\"none\" stroke=\"#1a1a1a\" stroke-width=\"0.6\"/>\n"));
                }
            }
            SeriesKind::Contour => {
                let (cl, ch) = caxis(fig);
                let cspan = (ch - cl).abs().max(f64::EPSILON);
                for lv in contour_levels(s, cl, ch) {
                    let col = fig.cmap.map((lv - cl) / cspan).hex();
                    let mut d = String::new();
                    for (a, b) in contour_segments(s, lv) {
                        let (pa, pb) = ((sx(a.0), sy(a.1)), (sx(b.0), sy(b.1)));
                        if pa.0.is_finite() && pa.1.is_finite() && pb.0.is_finite() && pb.1.is_finite() {
                            d.push_str(&format!("M{:.2},{:.2}L{:.2},{:.2}", pa.0, pa.1, pb.0, pb.1));
                        }
                    }
                    o.push_str(&format!("<path d=\"{d}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"1.2\"/>\n"));
                }
            }
            SeriesKind::Patch => {
                let mut d = String::new();
                for (x, y) in (0..n).filter_map(&pt) {
                    d.push_str(&format!("{}{x:.2},{y:.2}", if d.is_empty() { 'M' } else { 'L' }));
                }
                if !d.is_empty() {
                    d.push('Z');
                    let fill = if s.face.no_face {
                        "none".to_string()
                    } else {
                        let a = s.face.alpha.unwrap_or(1.0).clamp(0.0, 1.0);
                        format!("{col}\" fill-opacity=\"{a:.3}")
                    };
                    let stroke = if s.face.no_edge { "none".to_string() } else { s.face.edge.unwrap_or(Rgb(0, 0, 0)).hex() };
                    o.push_str(&format!("<path d=\"{d}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1\" stroke-linejoin=\"round\"/>\n"));
                }
            }
            _ => {}
        }
        // The line itself — Line and Stairs both draw a polyline (stairs
        // inserts the horizontal-then-vertical elbow at each step).
        let draw_line = matches!(s.kind, SeriesKind::Line | SeriesKind::Stairs | SeriesKind::ErrorBar) && s.spec.dash != DashStyle::None;
        if draw_line && n > 1 {
            let dash = dash_attr(s.spec.dash);
            let mut d = String::new();
            let mut started = false;
            let mut prev: Option<(f64, f64)> = None;
            for i in 0..n {
                let (cx, cy) = match pt(i) {
                    Some(p) => p,
                    None => continue,
                };
                if !started {
                    d.push_str(&format!("M{cx:.2},{cy:.2}"));
                    started = true;
                } else if s.kind == SeriesKind::Stairs {
                    if let Some((_, pyp)) = prev {
                        d.push_str(&format!("L{cx:.2},{pyp:.2}L{cx:.2},{cy:.2}"));
                    } else {
                        d.push_str(&format!("L{cx:.2},{cy:.2}"));
                    }
                } else {
                    d.push_str(&format!("L{cx:.2},{cy:.2}"));
                }
                prev = Some((cx, cy));
            }
            let w = num_attr(line_px(s.spec.width, 1.6));
            o.push_str(&format!("<path d=\"{d}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"{w}\"{dash}/>\n"));
        }
        // Markers.
        let marker = match s.kind {
            SeriesKind::Scatter | SeriesKind::Stem => Some(s.spec.marker.unwrap_or(Marker::Circle)),
            _ => s.spec.marker,
        };
        if let Some(mk) = marker {
            for i in 0..n {
                if let Some((x, y)) = pt(i) {
                    draw_marker(o, mk, x, y, &marker_style(s, i));
                }
            }
        }
    }
    o.push_str("</g>\n");

    draw_title_legend(o, fig, ax, ay, aw, ah, !fig.axis_off);
    draw_colorbar(o, fig, ax, ay, aw, ah);
}

/// Title, axis labels and the legend box — shared by the 2-D, 3-D and pie
/// renderers.
fn draw_labels(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64) {
    draw_title_legend(o, fig, ax, ay, aw, ah, true);
}

/// Title and legend, plus the 2-D x/y axis names when `axis_names` (3-D
/// axes place theirs along the box edges instead — see [`labels3d`]).
fn draw_title_legend(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64, axis_names: bool) {
    if let Some(t) = &fig.title {
        o.push_str(&format!(
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"15\" font-weight=\"bold\" text-anchor=\"middle\">{}</text>\n",
            ax + aw / 2.0,
            ay - 16.0,
            esc(t)
        ));
    }
    if !axis_names {
        draw_legend(o, fig, ax, ay, aw);
        return;
    }
    if let Some(t) = &fig.xlabel {
        o.push_str(&format!(
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"13\" text-anchor=\"middle\">{}</text>\n",
            ax + aw / 2.0,
            ay + ah + 40.0,
            esc(t)
        ));
    }
    if let Some(t) = &fig.ylabel {
        let fill = if fig.yy.is_some() { format!(" fill=\"{}\"", CYCLE[0].hex()) } else { String::new() };
        o.push_str(&format!(
            "<text transform=\"rotate(-90 {:.2} {:.2})\" x=\"{:.2}\" y=\"{:.2}\" font-size=\"13\"{fill} text-anchor=\"middle\">{}</text>\n",
            ax - 52.0,
            ay + ah / 2.0,
            ax - 52.0,
            ay + ah / 2.0,
            esc(t)
        ));
    }
    draw_legend(o, fig, ax, ay, aw);
}

/// The SVG dash attribute for a line style (empty for solid).
fn dash_attr(dash: DashStyle) -> &'static str {
    match dash {
        DashStyle::Dashed => " stroke-dasharray=\"8,4\"",
        DashStyle::Dotted => " stroke-dasharray=\"2,3\"",
        DashStyle::DashDot => " stroke-dasharray=\"8,4,2,4\"",
        _ => "",
    }
}

/// Legend box, top-right inside the axes.
fn draw_legend(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64) {
    if !fig.legend.is_empty() {
        let rows = fig.legend.len().min(fig.series.len().max(1));
        let lw = fig.legend.iter().take(rows).map(|s| s.chars().count()).max().unwrap_or(0) as f64 * 7.5 + 46.0;
        let lh = rows as f64 * 18.0 + 10.0;
        let lx = ax + aw - lw - 8.0;
        let ly = ay + 8.0;
        o.push_str(&format!(
            "<rect x=\"{lx:.2}\" y=\"{ly:.2}\" width=\"{lw:.2}\" height=\"{lh:.2}\" \
fill=\"#ffffff\" fill-opacity=\"0.9\" stroke=\"#cccccc\"/>\n"
        ));
        for (i, name) in fig.legend.iter().take(rows).enumerate() {
            let y = ly + 14.0 + i as f64 * 18.0;
            let col = fig.series.get(i).and_then(|s| s.spec.color).unwrap_or(CYCLE[i % CYCLE.len()]).hex();
            let filled = fig.series.get(i).filter(|s| matches!(s.kind, SeriesKind::Bar | SeriesKind::BarH | SeriesKind::Area | SeriesKind::Patch));
            if let Some(s) = filled {
                // Filled kinds show a swatch box, as MATLAB's legend does,
                // with the patch's own face and edge.
                let fill = if s.face.no_face { "none".to_string() } else { col.clone() };
                let edge = if s.face.no_edge { "none".to_string() } else { s.face.edge.unwrap_or(Rgb(0, 0, 0)).hex() };
                let alpha = s.face.alpha.filter(|a| a.is_finite()).unwrap_or(1.0).clamp(0.0, 1.0);
                o.push_str(&format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"26\" height=\"10\" fill=\"{fill}\" fill-opacity=\"{alpha:.2}\" stroke=\"{edge}\" stroke-width=\"0.8\"/>\n",
                    lx + 8.0,
                    y - 5.0
                ));
            } else {
                // A line sample, and the marker for marked series (only the
                // marker when the series has no line).
                let s = fig.series.get(i);
                let marker = s.and_then(|s| s.spec.marker);
                if s.is_none_or(|s| s.spec.dash != DashStyle::None) {
                    let dash = s.map(|s| dash_attr(s.spec.dash)).unwrap_or("");
                    o.push_str(&format!(
                        "<line x1=\"{:.2}\" y1=\"{y:.2}\" x2=\"{:.2}\" y2=\"{y:.2}\" stroke=\"{col}\" stroke-width=\"2\"{dash}/>\n",
                        lx + 8.0,
                        lx + 34.0
                    ));
                }
                if let (Some(s), Some(mk)) = (s, marker) {
                    let mut st = marker_style(s, 0);
                    st.radius = st.radius.min(6.0);
                    draw_marker(o, mk, lx + 21.0, y, &st);
                }
            }
            o.push_str(&format!("<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"11\">{}</text>\n", lx + 40.0, y + 4.0, esc(name)));
        }
    }
}

/// Half the median spacing of a coordinate vector — the cell half-width used
/// to turn `imagesc` centre coordinates into cell edges.
/// Smallest gap between bar positions — the slot one group occupies
/// (1 for a single bar, as `bar(5)` draws a 0.8-wide bar).
fn bar_slot(pos: &[f64]) -> f64 {
    let mut gap = f64::INFINITY;
    for w in pos.windows(2) {
        let d = (w[1] - w[0]).abs();
        if d > 0.0 && d.is_finite() {
            gap = gap.min(d);
        }
    }
    if gap.is_finite() {
        gap
    } else {
        1.0
    }
}

/// SVG fill and stroke for a bar: MATLAB's opaque face in the series colour
/// with a black edge, unless `FaceColor`/`EdgeColor`/`FaceAlpha` (or
/// `histogram`'s translucent face and dark-grey edge) say otherwise.
fn bar_paint(s: &Series, col: &str) -> String {
    let fill = if s.face.no_face { "none" } else { col };
    let alpha = s.face.alpha.filter(|a| a.is_finite()).unwrap_or(1.0).clamp(0.0, 1.0);
    let edge = if s.face.no_edge { "none".to_string() } else { s.face.edge.unwrap_or(Rgb(0, 0, 0)).hex() };
    format!("fill=\"{fill}\" fill-opacity=\"{alpha:.2}\" stroke=\"{edge}\" stroke-width=\"0.8\"")
}

/// Width of one bar and its offset from the group centre, in data units.
/// A lone series fills `BarWidth` (0.8) of the slot; `n` grouped series
/// share a group `min(0.8, n/(n+1.5))` of the slot wide (scaled by
/// `BarWidth / 0.8`) and sit side by side.
fn bar_geom(s: &Series, pos: &[f64]) -> (f64, f64) {
    let slot = bar_slot(pos);
    let bw = s.bar.width.filter(|w| w.is_finite() && *w > 0.0).unwrap_or(0.8);
    match s.bar.group {
        Some((k, n)) if n > 1 => {
            let nf = n as f64;
            let w = slot * 0.8f64.min(nf / (nf + 1.5)) * (bw / 0.8) / nf;
            (w, (k as f64 - (nf - 1.0) / 2.0) * w)
        }
        _ => (slot * bw, 0.0),
    }
}

/// True for a colour grid whose coordinates are cell edges (one more than
/// the cells in each direction), as `pcolor` stores them.
pub fn image_has_edges(s: &Series) -> bool {
    s.kind == SeriesKind::Image && ((s.x.len() == s.zshape.1 + 1 && s.y.len() == s.zshape.0 + 1) || image_is_curved(s))
}

/// A `pcolor` grid with every grid point's own x and y (column-major, one
/// more row and column than the cells): cells are drawn as quadrilaterals.
pub fn image_is_curved(s: &Series) -> bool {
    let n = (s.zshape.0 + 1) * (s.zshape.1 + 1);
    s.kind == SeriesKind::Image && s.zshape.0 > 0 && s.x.len() == n && s.y.len() == n
}

fn half_step(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return 0.5;
    }
    let first = match v.first() {
        Some(&f) => f,
        None => return 0.5,
    };
    let last = match v.last() {
        Some(&l) => l,
        None => return 0.5,
    };
    ((last - first) / (v.len() - 1) as f64).abs() / 2.0
}

/// Colour limits: explicit `clim`, else the min/max of all grid data.
/// Colour-axis limits `(clim)` — data `z` extent unless `clim` is set.
pub fn caxis(fig: &Figure) -> (f64, f64) {
    if let Some(l) = fig.clim {
        return l;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for s in &fig.series {
        if s.zshape != (0, 0) {
            // A `pcolor` grid also counts the colour values its cells do
            // not show (the last row and column), kept in `levels`.
            let extra = if image_has_edges(s) { s.levels.as_slice() } else { &[] };
            let values = if s.cdata.is_empty() { &s.z } else { &s.cdata };
            for &v in values.iter().chain(extra) {
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if (hi - lo).abs() < f64::EPSILON {
        return (lo, lo + 1.0);
    }
    (lo, hi)
}

/// Contour levels: explicit `series.levels`, else ~7 nice values spanning the
/// colour range.
/// Iso levels for a contour series — explicit levels, else ~10 auto.
pub fn contour_levels(s: &Series, lo: f64, hi: f64) -> Vec<f64> {
    if !s.levels.is_empty() {
        return s.levels.clone();
    }
    let span = hi - lo;
    if span <= 0.0 || !span.is_finite() {
        return Vec::new();
    }
    let step = nice_step(span / 7.0);
    let mut out = Vec::new();
    let mut v = (lo / step).ceil() * step;
    let mut guard = 0;
    while v <= hi + step * 1e-9 && guard < 200 {
        if v > lo + step * 1e-9 && v < hi - step * 1e-9 {
            out.push(v);
        }
        v += step;
        guard += 1;
    }
    out
}

/// Marching squares over the series grid at `lv` — returns line segments in
/// data coordinates. `z` is column-major `rows × cols`; `x`/`y` hold either
/// the column/row coordinates (`contour`) or one position per grid vertex,
/// column-major like `z` (`surfc`, whose X/Y may be any meshgrid).
pub fn contour_segments(s: &Series, lv: f64) -> Vec<((f64, f64), (f64, f64))> {
    let (rows, cols) = s.zshape;
    let mut out = Vec::new();
    let z = |r: usize, c: usize| s.z.get(c * rows + r).copied().unwrap_or(f64::NAN);
    let per_vertex = rows > 1 && s.x.len() == rows * cols && s.y.len() == rows * cols;
    let pos = |r: usize, c: usize| -> Option<(f64, f64)> {
        if per_vertex {
            Some((*s.x.get(c * rows + r)?, *s.y.get(c * rows + r)?))
        } else {
            Some((*s.x.get(c)?, *s.y.get(r)?))
        }
    };
    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            let (bl, br) = (z(r, c), z(r, c + 1)); // bottom-left, bottom-right
            let (tl, tr) = (z(r + 1, c), z(r + 1, c + 1)); // top-left, top-right
            if ![bl, br, tl, tr].iter().all(|v| v.is_finite()) {
                continue;
            }
            let (Some(pbl), Some(pbr), Some(ptl), Some(ptr)) = (pos(r, c), pos(r, c + 1), pos(r + 1, c), pos(r + 1, c + 1)) else { continue };
            // Edge crossing points (data coords): 0 = top, 1 = right, 2 = bottom, 3 = left.
            let lerp = |va: f64, vb: f64| if (vb - va).abs() < f64::EPSILON { 0.5 } else { (lv - va) / (vb - va) };
            let at = |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
            let top = at(ptl, ptr, lerp(tl, tr));
            let right = at(pbr, ptr, lerp(br, tr));
            let bottom = at(pbl, pbr, lerp(bl, br));
            let left = at(pbl, ptl, lerp(bl, tl));
            // Corner bits: bit0 = tl, bit1 = tr, bit2 = br, bit3 = bl.
            let idx = (usize::from(tl > lv)) | (usize::from(tr > lv) << 1) | (usize::from(br > lv) << 2) | (usize::from(bl > lv) << 3);
            match idx {
                1 | 14 => out.push((top, left)),
                2 | 13 => out.push((top, right)),
                3 | 12 => out.push((left, right)),
                4 | 11 => out.push((right, bottom)),
                5 => {
                    // Saddle: the cell centre decides which pair joins.
                    let mid = (bl + br + tl + tr) / 4.0;
                    if mid > lv {
                        out.push((top, right));
                        out.push((left, bottom));
                    } else {
                        out.push((top, left));
                        out.push((right, bottom));
                    }
                }
                6 | 9 => out.push((top, bottom)),
                7 | 8 => out.push((left, bottom)),
                10 => {
                    let mid = (bl + br + tl + tr) / 4.0;
                    if mid > lv {
                        out.push((top, left));
                        out.push((right, bottom));
                    } else {
                        out.push((top, right));
                        out.push((left, bottom));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Filled-contour pieces: every grid cell is split into two triangles and
/// each triangle is clipped to the bands between consecutive `levels`
/// (z interpolated linearly), so band edges follow the same iso-lines as
/// [`contour_segments`]. Returns each polygon (data coordinates) with the
/// value its band is coloured by: the middle of the band, clamped to the
/// data range for the open bands below the first and above the last level.
pub fn contour_fill_polys(s: &Series, levels: &[f64]) -> Vec<(Vec<(f64, f64)>, f64)> {
    type P = (f64, f64, f64);
    let (rows, cols) = s.zshape;
    let z = |r: usize, c: usize| s.z.get(c.saturating_mul(rows).saturating_add(r)).copied().unwrap_or(f64::NAN);
    let (mut zmin, mut zmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &s.z {
        if v.is_finite() {
            zmin = zmin.min(v);
            zmax = zmax.max(v);
        }
    }
    if !(zmin.is_finite() && zmax.is_finite()) {
        return Vec::new();
    }
    let mut lv: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    lv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    lv.dedup();
    // Band k spans [edges[k], edges[k+1]).
    let mut edges = vec![f64::NEG_INFINITY];
    edges.extend(lv.iter().copied());
    edges.push(f64::INFINITY);
    let band_value = |k: usize| {
        let lo = edges.get(k).copied().unwrap_or(zmin).max(zmin);
        let hi = edges.get(k + 1).copied().unwrap_or(zmax).min(zmax);
        (lo + hi) / 2.0
    };
    let band_of = |v: f64| edges.windows(2).position(|w| v >= w[0] && v < w[1]).unwrap_or(edges.len().saturating_sub(2));
    // Sutherland–Hodgman against `keep(z)`, cutting edges where z = t.
    let clip = |poly: &[P], t: f64, above: bool| -> Vec<P> {
        let inside = |p: &P| if above { p.2 >= t } else { p.2 <= t };
        let mut out = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (Some(a), Some(b)) = (poly.get(i), poly.get((i + 1) % poly.len())) else { continue };
            let (ia, ib) = (inside(a), inside(b));
            if ia {
                out.push(*a);
            }
            if ia != ib {
                let f = if (b.2 - a.2).abs() < f64::EPSILON { 0.5 } else { (t - a.2) / (b.2 - a.2) };
                out.push((a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1), t));
            }
        }
        out
    };
    let mut out = Vec::new();
    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) = (s.x.get(c), s.x.get(c + 1), s.y.get(r), s.y.get(r + 1)) else { continue };
            let (bl, br, tl, tr) = ((x0, y0, z(r, c)), (x1, y0, z(r, c + 1)), (x0, y1, z(r + 1, c)), (x1, y1, z(r + 1, c + 1)));
            for tri in [[bl, br, tr], [bl, tr, tl]] {
                if !tri.iter().all(|p| p.2.is_finite()) {
                    continue;
                }
                let tlo = tri.iter().map(|p| p.2).fold(f64::INFINITY, f64::min);
                let thi = tri.iter().map(|p| p.2).fold(f64::NEG_INFINITY, f64::max);
                let (k0, k1) = (band_of(tlo), band_of(thi));
                for k in k0..=k1 {
                    let poly = if k0 == k1 {
                        tri.to_vec()
                    } else {
                        let lo = edges.get(k).copied().unwrap_or(f64::NEG_INFINITY);
                        let hi = edges.get(k + 1).copied().unwrap_or(f64::INFINITY);
                        let p = if lo.is_finite() { clip(&tri, lo, true) } else { tri.to_vec() };
                        if hi.is_finite() {
                            clip(&p, hi, false)
                        } else {
                            p
                        }
                    };
                    if poly.len() >= 3 {
                        out.push((poly.iter().map(|p| (p.0, p.1)).collect(), band_value(k)));
                    }
                }
            }
        }
    }
    out
}

/// The `colorbar` strip — a vertical colormap gradient with ticks and
/// labels, drawn in the room [`colorbar_room`] keeps right of the axes
/// (`aw` is the already-narrowed axes width).
fn draw_colorbar(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64) {
    if !has_colorbar(fig) {
        return;
    }
    let (cl, ch) = caxis(fig);
    let span = (ch - cl).abs().max(f64::EPSILON);
    let bx = ax + aw + 10.0;
    let bw = 14.0;
    // Gradient: top of the bar is the high end of the scale. The id is
    // unique per axes so subplots with colorbars don't share one.
    let id = format!("cb{}_{}", ax.round() as i64, ay.round() as i64);
    let mut defs = format!("<linearGradient id=\"{id}\" x1=\"0\" y1=\"1\" x2=\"0\" y2=\"0\">");
    for i in 0..=20 {
        let t = i as f64 / 20.0;
        defs.push_str(&format!("<stop offset=\"{t:.2}\" stop-color=\"{}\"/>", fig.cmap.map(t).hex()));
    }
    defs.push_str("</linearGradient>");
    o.push_str(&format!("<defs>{defs}</defs>\n"));
    o.push_str(&format!(
        "<rect x=\"{bx:.2}\" y=\"{ay:.2}\" width=\"{bw:.2}\" height=\"{ah:.2}\" fill=\"url(#{id})\" stroke=\"#1a1a1a\" stroke-width=\"0.6\"/>\n"
    ));
    for tv in ticks(cl, ch, 6) {
        let y = ay + ah - (tv - cl) / span * ah;
        o.push_str(&format!(
            "<line x1=\"{:.2}\" y1=\"{y:.2}\" x2=\"{:.2}\" y2=\"{y:.2}\" stroke=\"#1a1a1a\" stroke-width=\"0.6\"/>\n",
            bx + bw - 3.0,
            bx + bw
        ));
        o.push_str(&format!("<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"10\" fill=\"#1a1a1a\">{}</text>\n", bx + bw + 4.0, y + 3.5, tick_label(tv)));
    }
}

/// Pie chart: wedges proportional to `series.y`, CYCLE colours, labels from
/// `series.labels` (or the legend).
fn draw_pie_axes(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64) {
    let cx = ax + aw / 2.0;
    let cy = ay + ah / 2.0;
    let r = aw.min(ah) * 0.38;
    for s in &fig.series {
        let total: f64 = s.y.iter().map(|v| v.abs()).sum();
        if total <= 0.0 {
            continue;
        }
        let mut a0 = std::f64::consts::FRAC_PI_2; // MATLAB starts at 12 o'clock.
        for (i, &v) in s.y.iter().enumerate() {
            let frac = v.abs() / total;
            let a1 = a0 - frac * std::f64::consts::TAU;
            let (x0, y0) = (cx + r * a0.cos(), cy - r * a0.sin());
            let (x1, y1) = (cx + r * a1.cos(), cy - r * a1.sin());
            let large = usize::from(frac > 0.5);
            let col = CYCLE[i % CYCLE.len()].hex();
            if frac >= 1.0 {
                // A single slice fills the circle — an arc can't express 360°.
                o.push_str(&format!("<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r:.2}\" fill=\"{col}\" stroke=\"#ffffff\" stroke-width=\"1\"/>\n"));
            } else {
                o.push_str(&format!(
                    "<path d=\"M{cx:.2},{cy:.2}L{x0:.2},{y0:.2}A{r:.2},{r:.2} 0 {large} 1 {x1:.2},{y1:.2}Z\" \
fill=\"{col}\" stroke=\"#ffffff\" stroke-width=\"1\"/>\n"
                ));
            }
            // Slice label at the wedge's mid-angle, just outside the circle.
            let mid = (a0 + a1) / 2.0;
            if let Some(lab) = s.labels.get(i) {
                let (lx, ly) = (cx + r * 1.18 * mid.cos(), cy - r * 1.18 * mid.sin());
                let anchor = if mid.cos() > 0.25 {
                    "start"
                } else if mid.cos() < -0.25 {
                    "end"
                } else {
                    "middle"
                };
                o.push_str(&format!("<text x=\"{lx:.2}\" y=\"{ly:.2}\" font-size=\"11\" text-anchor=\"{anchor}\">{}</text>\n", esc(lab)));
            }
            a0 = a1;
        }
    }
    draw_labels(o, fig, ax, ay, aw, ah);
}

/// The 8 corners of the data box, indexed `x*4 + y*2 + z` (lo=0/hi=1 each).
/// The 8 corners of the 3-D axes box, indexed `x*4 + y*2 + z`.
/// Horizontal anchoring of a [`Label3d`] at its position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    Start,
    Middle,
    End,
}

/// One text item of a 3-D axes: a tick value or an axis name, positioned in
/// the caller's screen space (y down).
#[derive(Debug, Clone, PartialEq)]
pub struct Label3d {
    pub x: f64,
    pub y: f64,
    pub text: String,
    pub anchor: Anchor,
    /// Rotated to read bottom-to-top (the z-axis name).
    pub vertical: bool,
    /// An axis name rather than a tick value.
    pub name: bool,
}

/// Tick values and axis names for a 3-D box with data `bounds`
/// `[x0, x1, y0, y1, z0, z1]` under `fig.view`, laid out through `px`
/// (data point → screen, y down) — shared by the SVG export and the
/// Studio's GPU viewport so both place them alike. x/y ticks sit along the
/// bottom edges nearest the camera, pushed away from the box centre; z
/// ticks sit left of the leftmost vertical edge, clear of the plotted data;
/// each axis name sits beyond the middle of its tick edge.
pub fn labels3d(fig: &Figure, bounds: [f64; 6], px: &dyn Fn(f64, f64, f64) -> (f64, f64)) -> Vec<Label3d> {
    let [x0, x1, y0, y1, z0, z1] = bounds;
    let (az, el) = (fig.view.0.to_radians(), fig.view.1.to_radians());
    let (cx, cy) = (el.cos() * az.sin(), -el.cos() * az.cos());
    let (xn, yn) = (if cx > 0.0 { x1 } else { x0 }, if cy > 0.0 { y1 } else { y0 });
    let centre = px((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0);
    // Unit screen direction from the box centre to `p` (down if degenerate).
    let away = |p: (f64, f64)| {
        let (dx, dy) = (p.0 - centre.0, p.1 - centre.1);
        let len = (dx * dx + dy * dy).sqrt();
        if len > 1e-6 && len.is_finite() {
            (dx / len, dy / len)
        } else {
            (0.0, 1.0)
        }
    };
    let mut out = Vec::new();
    let mut edge = |name: &Option<String>, tick_pts: Vec<(f64, (f64, f64))>, mid: (f64, f64)| {
        let d = away(mid);
        for (v, p) in tick_pts {
            out.push(Label3d {
                x: p.0 + d.0 * 14.0,
                y: p.1 + d.1 * 14.0 + 3.5,
                text: tick_label(v),
                anchor: Anchor::Middle,
                vertical: false,
                name: false,
            });
        }
        if let Some(t) = name {
            out.push(Label3d {
                x: mid.0 + d.0 * 36.0,
                y: mid.1 + d.1 * 36.0 + 4.0,
                text: t.clone(),
                anchor: Anchor::Middle,
                vertical: false,
                name: true,
            });
        }
    };
    let xt: Vec<_> = ticks(x0, x1, 4).into_iter().map(|v| (v, px(v, yn, z0))).collect();
    edge(&fig.xlabel, xt, px((x0 + x1) / 2.0, yn, z0));
    let yt: Vec<_> = ticks(y0, y1, 4).into_iter().map(|v| (v, px(xn, v, z0))).collect();
    edge(&fig.ylabel, yt, px(xn, (y0 + y1) / 2.0, z0));
    // z: the vertical edge furthest left on screen.
    let corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)];
    let zmid = (z0 + z1) / 2.0;
    let (zx, zy) = corners
        .iter()
        .copied()
        .min_by(|a, b| px(a.0, a.1, zmid).0.partial_cmp(&px(b.0, b.1, zmid).0).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((x0, y0));
    let mut zleft = f64::INFINITY;
    for v in ticks(z0, z1, 5) {
        let p = px(zx, zy, v);
        zleft = zleft.min(p.0);
        out.push(Label3d { x: p.0 - 8.0, y: p.1 + 3.5, text: tick_label(v), anchor: Anchor::End, vertical: false, name: false });
    }
    if let Some(t) = &fig.zlabel {
        let m = px(zx, zy, zmid);
        let x = if zleft.is_finite() { zleft } else { m.0 } - 44.0;
        out.push(Label3d { x, y: m.1, text: t.clone(), anchor: Anchor::Middle, vertical: true, name: true });
    }
    out
}

pub fn box_corners(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> Vec<(f64, f64, f64)> {
    let mut out = Vec::with_capacity(8);
    for &x in &[x0, x1] {
        for &y in &[y0, y1] {
            for &z in &[z0, z1] {
                out.push((x, y, z));
            }
        }
    }
    out
}

/// Projected 3-D axes: data box wireframe, ticks on the three edges nearest
/// the camera, and `plot3`/`mesh`/`surf` content projected orthographically
/// by `fig.view` (azimuth/elevation degrees).
fn draw_axes3d(o: &mut String, fig: &Figure, ax: f64, ay: f64, aw: f64, ah: f64, clip_id: &str) {
    let [(x0, x1), (y0, y1), (z0, z1)] = limits3d(fig);

    // Orthographic view: camera dir from (az, el), screen basis r/s.
    let (az, el) = (fig.view.0.to_radians(), fig.view.1.to_radians());
    let (cx, cy, cz) = (el.cos() * az.sin(), -el.cos() * az.cos(), el.sin());
    let hl = (cx * cx + cy * cy).sqrt();
    let (rx, ry) = if hl > 1e-9 { (-cy / hl, cx / hl) } else { (1.0, 0.0) };
    let (sx_, sy_, sz) = (-cz * ry, cz * rx, cx * ry - cy * rx);
    let norm = |v: f64, lo: f64, hi: f64| {
        let span = (hi - lo).abs().max(f64::EPSILON);
        (v - (lo + hi) / 2.0) / span * 2.0
    };
    // Project data point → (u, v, depth).
    let prj = |x: f64, y: f64, z: f64| {
        let (xn, yn, zn) = (norm(x, x0, x1), norm(y, y0, y1), norm(z, z0, z1));
        (rx * xn + ry * yn, sx_ * xn + sy_ * yn + sz * zn, cx * xn + cy * yn + cz * zn)
    };
    // Fit: project the 8 box corners to find the u/v extent.
    let corners: Vec<(f64, f64, f64)> = box_corners(x0, x1, y0, y1, z0, z1).into_iter().map(|(x, y, z)| prj(x, y, z)).collect();
    let umin = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let umax = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
    let vmin = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let vmax = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
    let scale = (aw / (umax - umin).max(f64::EPSILON)).min(ah / (vmax - vmin).max(f64::EPSILON)) * 0.9;
    let (umid, vmid) = ((umin + umax) / 2.0, (vmin + vmax) / 2.0);
    let px = |p: (f64, f64, f64)| (ax + aw / 2.0 + (p.0 - umid) * scale, ay + ah / 2.0 - (p.1 - vmid) * scale);

    // Box wireframe (12 edges).
    let boxc = box_corners(x0, x1, y0, y1, z0, z1);
    let edge = |o: &mut String, a: usize, bix: usize, col: &str, wdt: f64| {
        let (pa, pb) = (px(prj(boxc[a].0, boxc[a].1, boxc[a].2)), px(prj(boxc[bix].0, boxc[bix].1, boxc[bix].2)));
        o.push_str(&format!(
            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{col}\" stroke-width=\"{wdt}\"/>\n",
            pa.0, pa.1, pb.0, pb.1
        ));
    };
    // Corner index: x*4 + y*2 + z.
    for a in 0..8 {
        for &bix in &[a ^ 4, a ^ 2, a ^ 1] {
            if a < bix {
                edge(o, a, bix, "#cccccc", 1.0);
            }
        }
    }
    o.push_str(&format!("<clipPath id=\"{clip_id}\"><rect x=\"{ax:.2}\" y=\"{ay:.2}\" width=\"{aw:.2}\" height=\"{ah:.2}\"/></clipPath>\n"));
    o.push_str(&format!("<g clip-path=\"url(#{clip_id})\">\n"));
    let (cl, ch) = caxis(fig);
    let cspan = (ch - cl).abs().max(f64::EPSILON);
    let mut surfaces_done = false;
    for s in &fig.series {
        if !s.is_3d() {
            continue;
        }
        match s.kind {
            SeriesKind::Line3 => {
                let col = s.spec.color.unwrap_or(CYCLE[0]).hex();
                let mut d = String::new();
                let mut started = false;
                for i in 0..s.x.len().min(s.y.len()).min(s.z.len()) {
                    let (Some(&x), Some(&y), Some(&z)) = (s.x.get(i), s.y.get(i), s.z.get(i)) else { continue };
                    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                        continue;
                    }
                    let p = px(prj(x, y, z));
                    d.push_str(&format!("{}{:.2},{:.2}", if started { "L" } else { "M" }, p.0, p.1));
                    started = true;
                }
                if s.spec.dash != DashStyle::None {
                    let (w, dash) = (num_attr(line_px(s.spec.width, 1.6)), dash_attr(s.spec.dash));
                    o.push_str(&format!("<path d=\"{d}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"{w}\"{dash}/>\n"));
                }
                if let Some(mk) = s.spec.marker {
                    for i in 0..s.x.len().min(s.y.len()).min(s.z.len()) {
                        if let (Some(&x), Some(&y), Some(&z)) = (s.x.get(i), s.y.get(i), s.z.get(i)) {
                            if x.is_finite() && y.is_finite() && z.is_finite() {
                                let p = px(prj(x, y, z));
                                draw_marker(o, mk, p.0, p.1, &marker_style(s, i));
                            }
                        }
                    }
                }
            }
            SeriesKind::Quiver3 => {
                let color = s.spec.color.unwrap_or(CYCLE[0]).hex();
                for i in 0..s.x.len().min(s.y.len()).min(s.z.len()).min(s.vectors.len()) {
                    let (u, v, w) = s.vectors[i];
                    let p0 = px(prj(s.x[i], s.y[i], s.z[i]));
                    let p1 = px(prj(s.x[i] + u, s.y[i] + v, s.z[i] + w));
                    if [p0.0, p0.1, p1.0, p1.1].iter().all(|v| v.is_finite()) {
                        // Shaft plus a head drawn in screen space, sized to
                        // the projected arrow (at most 7 px).
                        let (dx, dy) = (p1.0 - p0.0, p1.1 - p0.1);
                        let len = (dx * dx + dy * dy).sqrt();
                        let mut d = format!("M{:.2},{:.2}L{:.2},{:.2}", p0.0, p0.1, p1.0, p1.1);
                        if len > 1e-6 {
                            let (ux, uy) = (dx / len, dy / len);
                            let head = (0.3 * len).min(7.0);
                            let hw = head * 3.0 / 7.0;
                            let (bx, by) = (p1.0 - head * ux, p1.1 - head * uy);
                            d.push_str(&format!(
                                "M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}",
                                bx - hw * uy,
                                by + hw * ux,
                                p1.0,
                                p1.1,
                                bx + hw * uy,
                                by - hw * ux
                            ));
                        }
                        o.push_str(&format!("<path d=\"{d}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"1.3\"/>\n"));
                    }
                }
            }
            SeriesKind::Contour3 | SeriesKind::Contour3Base => {
                let (rows, cols) = s.zshape;
                if rows < 2 || cols < 2 {
                    continue;
                }
                // Each level takes its colormap colour, like `contour`.
                let base = z0 + 0.01 * (z1 - z0).max(f64::EPSILON);
                for lv in contour_levels(s, cl, ch) {
                    let col = fig.cmap.map((lv - cl) / cspan).hex();
                    let z = if s.kind == SeriesKind::Contour3 { lv } else { base };
                    let mut d = String::new();
                    for (a, b) in contour_segments(s, lv) {
                        let pa = px(prj(a.0, a.1, z));
                        let pb = px(prj(b.0, b.1, z));
                        if pa.0.is_finite() && pa.1.is_finite() && pb.0.is_finite() && pb.1.is_finite() {
                            d.push_str(&format!("M{:.2},{:.2}L{:.2},{:.2}", pa.0, pa.1, pb.0, pb.1));
                        }
                    }
                    if !d.is_empty() {
                        o.push_str(&format!("<path d=\"{d}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"1.1\"/>\n"));
                    }
                }
            }
            SeriesKind::Mesh | SeriesKind::Surf | SeriesKind::TriSurf | SeriesKind::TriMesh => {
                // All surfaces paint together, far to near (painter's
                // algorithm over every quad of every surface), where the
                // first one sits in the series order: crossing planes and
                // neighbouring bars then hide each other properly.
                if surfaces_done {
                    continue;
                }
                surfaces_done = true;
                let vtx = |s: &Series, r: usize, c: usize| -> Option<(f64, f64, f64)> {
                    let i = c * s.zshape.0 + r;
                    match (s.x.get(i), s.y.get(i), s.z.get(i)) {
                        (Some(&x), Some(&y), Some(&z)) if x.is_finite() && y.is_finite() && z.is_finite() => Some((x, y, z)),
                        _ => None,
                    }
                };
                // (depth, series, row, column) of a grid quad, or
                // (depth, series, triangle, usize::MAX) of a mesh triangle.
                let mut quads: Vec<(f64, usize, usize, usize)> = Vec::new();
                let tri_vtx = |s: &Series, i: usize| -> Option<(f64, f64, f64)> {
                    match (s.x.get(i), s.y.get(i), s.z.get(i)) {
                        (Some(&x), Some(&y), Some(&z)) if x.is_finite() && y.is_finite() && z.is_finite() => Some((x, y, z)),
                        _ => None,
                    }
                };
                for (si, s) in fig.series.iter().enumerate() {
                    if matches!(s.kind, SeriesKind::TriSurf | SeriesKind::TriMesh) {
                        for (k, t) in s.tris.iter().enumerate() {
                            let vs = t.map(|i| tri_vtx(s, i));
                            if vs.iter().all(Option::is_some) {
                                let at = |v: &(f64, f64, f64)| s.levels.first().copied().unwrap_or(v.2);
                                let depth: f64 = vs.iter().flatten().map(|v| prj(v.0, v.1, at(v)).2).sum::<f64>() / 3.0;
                                quads.push((depth, si, k, usize::MAX));
                            }
                        }
                        continue;
                    }
                    if !matches!(s.kind, SeriesKind::Mesh | SeriesKind::Surf) {
                        continue;
                    }
                    let (rows, cols) = s.zshape;
                    for r in 0..rows.saturating_sub(1) {
                        for c in 0..cols.saturating_sub(1) {
                            let corners4 = [vtx(s, r, c), vtx(s, r + 1, c), vtx(s, r + 1, c + 1), vtx(s, r, c + 1)];
                            if corners4.iter().all(Option::is_some) {
                                let depth: f64 = corners4.iter().flatten().map(|v| prj(v.0, v.1, v.2).2).sum::<f64>() / 4.0;
                                quads.push((depth, si, r, c));
                            }
                        }
                    }
                }
                // Stable: quads at equal depth keep their series order.
                quads.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let looks: Vec<SurfaceLook> = fig.series.iter().map(|s| SurfaceLook::of(s, fig.shading)).collect();
                for (_, si, r, c) in quads {
                    let s = &fig.series[si];
                    let look = &looks[si];
                    let (vs, mc) = if c == usize::MAX {
                        let t = s.tris[r];
                        let vals: Vec<f64> = t.iter().filter_map(|&i| s.cval(i)).filter(|v| v.is_finite()).collect();
                        let mc = if vals.is_empty() { f64::NAN } else { vals.iter().sum::<f64>() / vals.len() as f64 };
                        (t.iter().map(|&i| tri_vtx(s, i)).collect::<Vec<_>>(), mc)
                    } else {
                        (vec![vtx(s, r, c), vtx(s, r + 1, c), vtx(s, r + 1, c + 1), vtx(s, r, c + 1)], quad_cval(s, s.zshape.0, r, c))
                    };
                    let mut d = String::new();
                    for (k, v) in vs.iter().enumerate() {
                        if let Some(v) = v {
                            let p = px(prj(v.0, v.1, v.2));
                            d.push_str(&format!("{}{:.2},{:.2}", if k == 0 { "M" } else { "L" }, p.0, p.1));
                        }
                    }
                    d.push('Z');
                    let mut shade = 1.0;
                    if fig.lighting {
                        if let (Some(a), Some(b), Some(c)) = (vs[0], vs[1], vs[2]) {
                            shade = lambert(a, b, c);
                        }
                    }
                    let (face, edge) = look.colors(fig.cmap.map((mc - cl) / cspan), shade);
                    let fill = match face {
                        Some(f) => format!("fill=\"{}\" fill-opacity=\"{:.2}\"", f.hex(), look.alpha),
                        None => "fill=\"none\"".to_string(),
                    };
                    // Edges show when faceted (or always for a mesh); flat
                    // and interpolated faces are stroked in their own colour
                    // so no seams show.
                    // Polygon pieces: only the outline edges are stroked.
                    let outline = if c == usize::MAX { s.tri_edges.get(r).copied() } else { None };
                    if let Some(mask) = outline {
                        let fill = match face {
                            Some(f) if look.alpha >= 1.0 => format!("fill=\"{}\" stroke=\"{}\" stroke-width=\"0.5\"", f.hex(), f.hex()),
                            Some(f) => format!("fill=\"{}\" fill-opacity=\"{:.2}\" stroke=\"none\"", f.hex(), look.alpha),
                            None => "fill=\"none\" stroke=\"none\"".to_string(),
                        };
                        o.push_str(&format!("<path d=\"{d}\" {fill}/>\n"));
                        if let Some(e) = edge {
                            for k in 0..3 {
                                if mask & (1 << k) != 0 {
                                    if let (Some(a), Some(b)) = (vs[k], vs[(k + 1) % 3]) {
                                        let (pa, pb) = (px(prj(a.0, a.1, a.2)), px(prj(b.0, b.1, b.2)));
                                        o.push_str(&format!(
                                            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"0.8\"/>\n",
                                            pa.0,
                                            pa.1,
                                            pb.0,
                                            pb.1,
                                            e.hex()
                                        ));
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let stroke = match (edge, face) {
                        (Some(e), _) if look.fixed_edge || look.mesh => format!("stroke=\"{}\" stroke-width=\"0.8\"", e.hex()),
                        (Some(_), _) => "stroke=\"#333333\" stroke-width=\"0.4\" stroke-opacity=\"0.5\"".to_string(),
                        (None, Some(f)) if look.alpha >= 1.0 => format!("stroke=\"{}\" stroke-width=\"0.5\"", f.hex()),
                        _ => "stroke=\"none\"".to_string(),
                    };
                    o.push_str(&format!("<path d=\"{d}\" {fill} {stroke}/>\n"));
                }
            }
            _ => {}
        }
    }
    o.push_str("</g>\n");
    // Tick values and axis names go on top of the data so nothing hides
    // them.
    let proj = |x: f64, y: f64, z: f64| px(prj(x, y, z));
    for l in labels3d(fig, [x0, x1, y0, y1, z0, z1], &proj) {
        let anchor = match l.anchor {
            Anchor::Start => "start",
            Anchor::Middle => "middle",
            Anchor::End => "end",
        };
        let size = if l.name { 13 } else { 10 };
        let rot = if l.vertical { format!(" transform=\"rotate(-90 {:.2} {:.2})\"", l.x, l.y) } else { String::new() };
        o.push_str(&format!(
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{size}\" fill=\"#1a1a1a\" text-anchor=\"{anchor}\"{rot}>{}</text>\n",
            l.x,
            l.y,
            esc(&l.text)
        ));
    }
    draw_title_legend(o, fig, ax, ay, aw, ah, false);
    draw_colorbar(o, fig, ax, ay, aw, ah);
}

/// How a surface's faces and edges are coloured, from its kind, its
/// 'FaceColor' / 'EdgeColor' / 'FaceAlpha' settings and the shading.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceLook {
    /// A mesh: white faces under colormapped edges.
    pub mesh: bool,
    /// No faces ('FaceColor', 'none'): edges only.
    pub no_face: bool,
    /// Edges drawn (faceted shading, a mesh, or a fixed 'EdgeColor').
    pub edges: bool,
    /// One face colour for every face.
    pub face: Option<Rgb>,
    /// One edge colour for every edge.
    pub edge: Option<Rgb>,
    /// The edge colour was given explicitly.
    pub fixed_edge: bool,
    /// Face opacity.
    pub alpha: f64,
    /// Faces blend their corner colours (`shading interp`).
    pub interp: bool,
}

impl SurfaceLook {
    pub fn of(s: &Series, shading: Shading) -> Self {
        let mesh = matches!(s.kind, SeriesKind::Mesh | SeriesKind::TriMesh);
        SurfaceLook {
            mesh,
            no_face: s.face.no_face,
            edges: !s.face.no_edge && (mesh || shading == Shading::Faceted || s.face.edge.is_some()),
            face: s.colors.first().copied(),
            edge: s.face.edge,
            fixed_edge: s.face.edge.is_some(),
            alpha: s.face.alpha.filter(|a| a.is_finite()).unwrap_or(1.0).clamp(0.0, 1.0),
            interp: shading == Shading::Interp && !mesh && s.colors.is_empty(),
        }
    }

    /// Face and edge colours for one face whose colormap colour is
    /// `mapped`, darkened by `shade` (lighting); `None` = not drawn.
    pub fn colors(&self, mapped: Rgb, shade: f64) -> (Option<Rgb>, Option<Rgb>) {
        let face = if self.no_face {
            None
        } else if self.mesh {
            Some(self.face.unwrap_or(Rgb(255, 255, 255)).scale(shade))
        } else {
            Some(self.face.unwrap_or(mapped).scale(shade))
        };
        let edge = if !self.edges {
            None
        } else if let Some(e) = self.edge {
            Some(e)
        } else if self.mesh {
            Some(mapped)
        } else if self.no_face {
            Some(Rgb(0x33, 0x33, 0x33))
        } else {
            Some(face.unwrap_or(mapped).scale(0.45))
        };
        (face, edge)
    }
}

/// Mean colour value of grid cell `(r, c)` (its four corners, skipping
/// missing ones).
pub fn quad_cval(s: &Series, rows: usize, r: usize, c: usize) -> f64 {
    let vals: Vec<f64> =
        [(r, c), (r + 1, c), (r + 1, c + 1), (r, c + 1)].iter().filter_map(|&(rr, cc)| s.cval(cc * rows + rr)).filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        f64::NAN
    } else {
        vals.iter().sum::<f64>() / vals.len() as f64
    }
}

/// Brightness factor for a face through corners `a`, `b`, `c` under the
/// fixed `lighting` direction.
pub fn lambert(a: (f64, f64, f64), b: (f64, f64, f64), c: (f64, f64, f64)) -> f64 {
    let u = (b.0 - a.0, b.1 - a.1, b.2 - a.2);
    let v = (c.0 - a.0, c.1 - a.1, c.2 - a.2);
    let n = (u.1 * v.2 - u.2 * v.1, u.2 * v.0 - u.0 * v.2, u.0 * v.1 - u.1 * v.0);
    let len = (n.0 * n.0 + n.1 * n.1 + n.2 * n.2).sqrt().max(1e-12);
    let light = (0.4f64, 0.4f64, 0.8f64);
    let ll = (light.0 * light.0 + light.1 * light.1 + light.2 * light.2).sqrt();
    let d = ((n.0 * light.0 + n.1 * light.1 + n.2 * light.2) / (len * ll)).abs();
    0.45 + 0.55 * d
}

/// Render the figure to PNG bytes (2× device pixels for crispness).
#[cfg(not(target_arch = "wasm32"))]
pub fn to_png(fig: &Figure, scale: f32) -> Result<Vec<u8>, String> {
    use resvg::{tiny_skia, usvg};
    let mut db = usvg::fontdb::Database::new();
    db.load_system_fonts();
    let opt = usvg::Options { fontdb: std::sync::Arc::new(db), ..Default::default() };
    let tree = usvg::Tree::from_str(&to_svg(fig), &opt).map_err(|e| e.to_string())?;
    let size = tree.size();
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let w = (size.width() * scale).ceil().max(1.0) as u32;
    let h = (size.height() * scale).ceil().max(1.0) as u32;
    if w.saturating_mul(h) > 16_000_000 {
        return Err("figure too large to rasterize".to_string());
    }
    let mut pixmap = tiny_skia::Pixmap::new(w, h).ok_or_else(|| "cannot allocate pixmap".to_string())?;
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut pixmap.as_mut());
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(pixmap.data()).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Render the figure to a single-page PDF (the rasterised PNG-resolution
/// image embedded as a FlateDecode RGB XObject — keeps the exporter tiny and
/// dependency-free beyond `flate2`, which the workspace already carries).
#[cfg(not(target_arch = "wasm32"))]
pub fn to_pdf(fig: &Figure) -> Result<Vec<u8>, String> {
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use resvg::{tiny_skia, usvg};
    use std::io::Write;
    let mut db = usvg::fontdb::Database::new();
    db.load_system_fonts();
    let opt = usvg::Options { fontdb: std::sync::Arc::new(db), ..Default::default() };
    let tree = usvg::Tree::from_str(&to_svg(fig), &opt).map_err(|e| e.to_string())?;
    let scale = 2.0_f32;
    let size = tree.size();
    let (w, h) = ((size.width() * scale).ceil().max(1.0) as u32, (size.height() * scale).ceil().max(1.0) as u32);
    if w.saturating_mul(h) > 16_000_000 {
        return Err("figure too large to rasterize".to_string());
    }
    let mut pixmap = tiny_skia::Pixmap::new(w, h).ok_or_else(|| "cannot allocate pixmap".to_string())?;
    resvg::render(&tree, tiny_skia::Transform::from_scale(scale, scale), &mut pixmap.as_mut());
    // Premultiplied RGBA → opaque RGB.
    let mut rgb = Vec::with_capacity(pixmap.data().len() / 4 * 3);
    for px_ in pixmap.data().as_chunks::<4>().0 {
        rgb.extend_from_slice(&px_[..3]);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&rgb).map_err(|e| e.to_string())?;
    let img = enc.finish().map_err(|e| e.to_string())?;
    // Page size in points = CSS pixels of the SVG.
    let (pw, ph) = (size.width() as f64, size.height() as f64);
    let content = format!("q {pw:.0} 0 0 {ph:.0} 0 0 cm /Im0 Do Q\n");
    let mut objs: Vec<String> = Vec::new();
    objs.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());
    objs.push("<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string());
    objs.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.0} {ph:.0}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"));
    objs.push(format!(
        "<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>",
        img.len()
    ));
    objs.push(format!("<< /Length {} >>", content.len()));
    let mut pdf = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, head) in objs.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.push_str(&format!("{} 0 obj\n{head}\n", i + 1));
        match i + 1 {
            4 => pdf.push_str("stream\n"),
            5 => pdf.push_str(&format!("stream\n{content}endstream\n")),
            _ => {}
        }
        if i + 1 != 4 {
            pdf.push_str("endobj\n");
        }
    }
    // Object 4's stream is binary — append raw.
    let mut bytes = pdf.into_bytes();
    bytes.extend_from_slice(&img);
    bytes.extend_from_slice(b"\nendstream\nendobj\n");
    let xref = bytes.len();
    let mut tail = format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1);
    for off in &offsets {
        tail.push_str(&format!("{off:010} 00000 n \n"));
    }
    tail.push_str(&format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%%%EOF\n", objs.len() + 1));
    bytes.extend_from_slice(tail.as_bytes());
    Ok(bytes)
}

/// How one marker is drawn: its colour, radius in px and face.
pub struct MarkerStyle {
    pub color: Rgb,
    pub radius: f64,
    /// `None` = hollow (MATLAB's default face).
    pub face: Option<Rgb>,
}

/// The marker style for point `i` of a series: per-point colour and size
/// when given (`scatter`), else the series colour and `MarkerSize`
/// (default 6 pt, about a 3.6 px radius).
/// A line's drawn width in pixels: `base` for the default 0.5 pt, growing
/// by 4/3 px per point beyond it (96 dpi), as `'LineWidth'` thickens
/// MATLAB's lines.
/// A number for an SVG attribute: two decimals, trailing zeros dropped.
fn num_attr(v: f64) -> String {
    let t = format!("{v:.2}");
    t.trim_end_matches('0').trim_end_matches('.').to_string()
}

pub fn line_px(width: Option<f64>, base: f64) -> f64 {
    match width {
        Some(w) if w.is_finite() && w > 0.0 => (base + (w - 0.5) * 4.0 / 3.0).max(0.5),
        _ => base,
    }
}

pub fn marker_style(s: &Series, i: usize) -> MarkerStyle {
    let color = s.colors.get(i).copied().or(s.spec.color).unwrap_or(CYCLE[0]);
    // MarkerSize is a diameter in points; scatter sizes are areas in points².
    let radius = match s.sizes.get(i).or(s.sizes.first()) {
        Some(&area) if area.is_finite() && area > 0.0 => 0.6 * area.sqrt(),
        _ => 0.6 * s.spec.size.filter(|m| m.is_finite() && *m > 0.0 && s.kind != SeriesKind::Text).unwrap_or(6.0),
    };
    let face = s.spec.marker_face.or((s.face.marker_fill || s.spec.marker == Some(Marker::Point)).then_some(color));
    MarkerStyle { color, radius, face }
}

fn draw_marker(o: &mut String, mk: Marker, x: f64, y: f64, st: &MarkerStyle) {
    let col = st.color.hex();
    let r = match mk {
        Marker::Point => st.radius * 0.45,
        _ => st.radius,
    };
    // Closed shapes are hollow unless filled; the outline keeps the colour.
    let paint = match st.face {
        Some(f) => format!("fill=\"{}\" stroke=\"{col}\" stroke-width=\"1\"", f.hex()),
        None => format!("fill=\"none\" stroke=\"{col}\" stroke-width=\"1.2\""),
    };
    match mk {
        Marker::Circle | Marker::Point => {
            o.push_str(&format!("<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\" {paint}/>\n"));
        }
        Marker::Square => {
            o.push_str(&format!("<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" {paint}/>\n", x - r, y - r, r * 2.0, r * 2.0));
        }
        Marker::Plus | Marker::Cross => {
            let (d1, d2) = if mk == Marker::Plus {
                (format!("M{x:.2},{:.2}L{x:.2},{:.2}M{:.2},{y:.2}L{:.2},{y:.2}", y - r, y + r, x - r, x + r), String::new())
            } else {
                (format!("M{:.2},{:.2}L{:.2},{:.2}", x - r, y - r, x + r, y + r), format!("M{:.2},{:.2}L{:.2},{:.2}", x - r, y + r, x + r, y - r))
            };
            o.push_str(&format!("<path d=\"{d1}{d2}\" stroke=\"{col}\" stroke-width=\"1.6\" fill=\"none\"/>\n"));
        }
        Marker::Star => {
            let mut d = String::new();
            for k in 0..3 {
                let a = k as f64 * std::f64::consts::PI / 3.0 - std::f64::consts::FRAC_PI_2;
                let (dx, dy) = (a.cos() * r * 1.4, a.sin() * r * 1.4);
                d.push_str(&format!("M{:.2},{:.2}L{:.2},{:.2}", x - dx, y - dy, x + dx, y + dy));
            }
            o.push_str(&format!("<path d=\"{d}\" stroke=\"{col}\" stroke-width=\"1.4\" fill=\"none\"/>\n"));
        }
        Marker::Diamond | Marker::TriUp | Marker::TriDown | Marker::TriLeft | Marker::TriRight => {
            let pts: Vec<(f64, f64)> = match mk {
                Marker::Diamond => vec![(0.0, -r), (r, 0.0), (0.0, r), (-r, 0.0)],
                Marker::TriUp => vec![(0.0, -r), (r, r), (-r, r)],
                Marker::TriDown => vec![(0.0, r), (r, -r), (-r, -r)],
                Marker::TriLeft => vec![(-r, 0.0), (r, -r), (r, r)],
                _ => vec![(r, 0.0), (-r, -r), (-r, r)],
            };
            let d: String = pts
                .iter()
                .enumerate()
                .map(|(i, (dx, dy))| format!("{}{:.2},{:.2}", if i == 0 { "M" } else { "L" }, x + dx, y + dy))
                .collect::<Vec<_>>()
                .join("");
            o.push_str(&format!("<path d=\"{d}Z\" {paint}/>\n"));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn poly_area(p: &[(f64, f64)]) -> f64 {
        let n = p.len();
        (0..n).map(|i| p[i].0 * p[(i + 1) % n].1 - p[(i + 1) % n].0 * p[i].1).sum::<f64>().abs() / 2.0
    }

    #[test]
    fn labels3d_puts_z_ticks_left_of_the_box_and_names_every_axis() {
        let mut f = Figure::new();
        f.xlabel = Some("ex".into());
        f.ylabel = Some("why".into());
        f.zlabel = Some("zed".into());
        // A plain orthographic projection with screen y down.
        for view in [(-37.5, 30.0), (60.0, 20.0), (150.0, 40.0), (-120.0, 15.0)] {
            f.view = view;
            let (az, el) = (view.0.to_radians(), view.1.to_radians());
            let c = (el.cos() * az.sin(), -el.cos() * az.cos(), el.sin());
            let hl = (c.0 * c.0 + c.1 * c.1).sqrt();
            let r = (-c.1 / hl, c.0 / hl);
            let s = (-c.2 * r.1, c.2 * r.0, c.0 * r.1 - c.1 * r.0);
            let px = |x: f64, y: f64, z: f64| (300.0 + 100.0 * (r.0 * x + r.1 * y), 200.0 - 100.0 * (s.0 * x + s.1 * y + s.2 * z));
            let ls = labels3d(&f, [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0], &px);
            let leftmost_box =
                [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].iter().map(|&(x, y)| px(x, y, 0.0).0).fold(f64::INFINITY, f64::min);
            let zticks: Vec<_> = ls.iter().filter(|l| !l.name && l.anchor == Anchor::End).collect();
            assert!(!zticks.is_empty());
            assert!(zticks.iter().all(|l| l.x < leftmost_box), "{view:?}: z ticks must sit left of the box");
            let names: Vec<_> = ls.iter().filter(|l| l.name).map(|l| (l.text.as_str(), l.vertical)).collect();
            assert_eq!(names, vec![("ex", false), ("why", false), ("zed", true)], "{view:?}");
        }
    }

    #[test]
    fn contour_fill_tiles_the_grid_by_band() {
        // z = x on a 3x3 grid over [0,2]^2 (column-major: z(r,c) = c).
        let mut f = Figure::new();
        let z: Vec<f64> = (0..3).flat_map(|c| std::iter::repeat_n(c as f64, 3)).collect();
        f.push_grid(SeriesKind::ContourF, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], z, 3, 3, vec![0.5, 1.5], LineSpec::new());
        let s = &f.series[0];
        let polys = contour_fill_polys(s, &s.levels);
        let total: f64 = polys.iter().map(|(p, _)| poly_area(p)).sum();
        assert!((total - 4.0).abs() < 1e-9, "pieces must tile the 2x2 domain, got {total}");
        // Band x<0.5 has area 0.5*2, 0.5<=x<1.5 has 2, x>=1.5 has 1.
        let area_of = |v: f64| polys.iter().filter(|(_, b)| (b - v).abs() < 1e-9).map(|(p, _)| poly_area(p)).sum::<f64>();
        assert!((area_of(0.25) - 1.0).abs() < 1e-9);
        assert!((area_of(1.0) - 2.0).abs() < 1e-9);
        assert!((area_of(1.75) - 1.0).abs() < 1e-9);
        // Every vertex of a band piece lies within that band (by x here).
        for (p, b) in &polys {
            let (lo, hi) = if *b < 0.5 {
                (0.0, 0.5)
            } else if *b < 1.5 {
                (0.5, 1.5)
            } else {
                (1.5, 2.0)
            };
            assert!(p.iter().all(|q| q.0 >= lo - 1e-9 && q.0 <= hi + 1e-9), "{p:?} outside band {b}");
        }
    }

    #[test]
    fn linespec_parses() {
        let s = LineSpec::parse("r--o");
        assert_eq!(s.dash, DashStyle::Dashed);
        assert_eq!(s.marker, Some(Marker::Circle));
        assert_eq!(s.color, Some(Rgb(0xFF, 0x00, 0x00)));
        let s2 = LineSpec::parse(":");
        assert_eq!(s2.dash, DashStyle::Dotted);
        let s3 = LineSpec::parse("x");
        assert_eq!(s3.dash, DashStyle::None);
        assert_eq!(s3.marker, Some(Marker::Cross));
    }

    #[test]
    fn surfaces_hide_each_other_across_series() {
        // A plane above another, drawn first: the view is from above, so it
        // must still paint last (on top).
        let mut f = Figure::new();
        let plane = |f: &mut Figure, z: f64, c: Rgb| {
            f.push_grid(SeriesKind::Surf, vec![0.0, 1.0, 0.0, 1.0], vec![0.0, 0.0, 1.0, 1.0], vec![z; 4], 2, 2, Vec::new(), LineSpec::new());
            f.series.last_mut().unwrap().colors = vec![c];
        };
        plane(&mut f, 1.0, Rgb(255, 0, 0));
        plane(&mut f, 0.0, Rgb(0, 0, 255));
        f.shading = Shading::Flat;
        let svg = to_svg(&f);
        let (top, bottom) = (svg.find("fill=\"#ff0000\"").unwrap(), svg.find("fill=\"#0000ff\"").unwrap());
        assert!(bottom < top, "the upper plane must paint after the lower one");
    }

    #[test]
    fn svg_renders() {
        let mut f = Figure::new();
        f.push(SeriesKind::Line, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.0], LineSpec::new());
        f.title = Some("demo".to_string());
        let svg = to_svg(&f);
        assert!(svg.contains("<svg"));
        assert!(svg.contains("demo"));
        assert!(svg.contains("<path"));
    }

    #[test]
    fn text_series_renders() {
        let mut f = Figure::new();
        f.push(SeriesKind::Line, vec![0.0, 1.0], vec![0.0, 1.0], LineSpec::new());
        let mut spec = LineSpec::new();
        spec.size = Some(14.0);
        f.push_text(0.5, 0.5, "hello <there>".to_string(), spec);
        let svg = to_svg(&f);
        assert!(svg.contains("font-size=\"14.0\""));
        assert!(svg.contains("hello &lt;there&gt;"));
    }

    #[test]
    fn rgba_series_renders() {
        let mut f = Figure::new();
        f.yrev = true;
        // 2x2: red, green / blue, white — row-major RGBA8.
        let px = vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
        f.push_rgba(vec![1.0, 2.0], vec![1.0, 2.0], 2, 2, px);
        let svg = to_svg(&f);
        assert!(svg.contains("<image"));
        assert!(svg.contains("data:image/png;base64,"));
        // The raster expands the view by a half cell on each side.
        let (x0, x1, _, _) = view_limits(&f);
        assert!((x0 - 0.5).abs() < 0.1 && (x1 - 2.5).abs() < 0.1);
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn rgba_rasterizes() {
        // The embedded PNG data URI must survive the resvg path.
        let mut f = Figure::new();
        f.push_rgba(vec![1.0], vec![1.0], 1, 1, vec![255, 0, 0, 255]);
        let png = to_png(&f, 1.0).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let pdf = to_pdf(&f).unwrap();
        assert!(pdf.starts_with(b"%PDF-1.4"));
    }

    #[test]
    fn nice_ticks() {
        let t = ticks(0.0, 1.0, 6);
        // step 0.2 → {0, 0.2, ..., 1.0} (float-accumulated: compare loosely)
        assert!(t.iter().any(|&v| (v - 0.4).abs() < 1e-9));
        assert!(t.iter().any(|&v| (v - 1.0).abs() < 1e-9));
        assert!(!t.contains(&0.5));
        assert!((nice_step(0.17) - 0.2).abs() < 1e-12);
    }
}
