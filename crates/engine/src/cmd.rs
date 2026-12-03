//! The command registry. Each command: stable id, label, params doc, and a
//! `run` over the session. Programmatic calls never block or prompt.

use std::fmt;

use serde_json::{json, Value as Json};

use matcore::Matrix;
use matlang::Value;

use crate::{EngineError, Session};

/// A registered command.
pub struct CommandSpec {
    /// Stable id, `area.verb` style: `eval.line`, `workspace.clear`.
    pub id: &'static str,
    /// One-line description.
    pub label: &'static str,
    /// JSON params documentation (for `engine.list` and MCP tool schemas).
    pub params: &'static str,
    pub run: fn(&mut Session, &Json) -> Result<Json, EngineError>,
}

/// Every command, in stable order.
pub fn command_specs() -> &'static [CommandSpec] {
    COMMANDS
}

pub fn find_command(id: &str) -> Option<&'static CommandSpec> {
    COMMANDS.iter().find(|c| c.id == id)
}

/// Builtin-library groups — shared by `functions.list` and `matcraft-cli
/// functions` so both print the same catalogue. A test in this module keeps
/// it in lock-step with `matlang::BUILTIN_NAMES`.
pub const FUNCTION_GROUPS: &[(&str, &str)] = &[
    ("construction", "zeros ones true false eye magic peaks rand randn randi randperm linspace logspace inf Inf nan NaN eps blkdiag vecnorm expm mat2cell gradient"),
    ("size/shape", "size numel length ndims reshape squeeze transpose ctranspose repmat flip permute ipermute shiftdim repelem ndgrid"),
    ("matrix ops", "diag triu tril flipud fliplr kron cat horzcat vertcat circshift rot90 meshgrid"),
    ("indexing", "ind2sub sub2ind accumarray bsxfun"),
    ("cells", "cell iscell iscellstr cell2mat num2cell celldisp cellstr"),
    ("structs", "struct isstruct fieldnames isfield rmfield orderfields getfield setfield deal"),
    ("sparse", "sparse full issparse nnz nzmax nonzeros speye spalloc spones"),
    ("linear algebra", "det inv norm dot cross eig svd qr lu chol rref pinv rank cond trace null orth"),
    ("reductions", "sum mean prod min max std var median any all cov prctile quantile wmean nanmax nanmean nanmedian nanmin nanprod nanstd nansum nanvar"),
    ("running/sorting", "cumsum cumprod diff sort sortrows unique find hist histc"),
    ("sets", "union intersect setdiff setxor ismember"),
    ("bits", "bitand bitor bitxor bitcmp bitget bitset bitshift"),
    ("casts", "int8 int16 int32 int64 uint8 uint16 uint32 uint64 single class cast intmax intmin flintmax idivide"),
    ("elementwise", "abs sqrt exp log log10 log2 expm1 log1p sin cos tan asin acos atan atan2 sind cosd tand asind acosd atand atan2d sinh cosh tanh sech csch coth floor ceil round fix sign mod rem hypot nthroot nextpow2 pow2 deg2rad rad2deg db2pow pow2db"),
    ("types/predicates", "isnan isinf isfinite isempty isscalar isvector isrow iscolumn ismatrix isnumeric ischar islogical isinteger isfloat isreal isa isequal isequaln"),
    ("complex", "complex real imag conj angle"),
    ("poly/signal", "polyval polyfit roots poly conv deconv interp1 trapz histcounts histcounts2 delaunay"),
    ("dsp", "fft ifft fft2 ifft2 fftshift ifftshift dftmtx filter xcorr freqz unwrap hamming hann blackman bartlett rectwin triang kaiser gausswin sinc rectpuls tripuls fir1"),
    (
        "solvers",
        "fzero fminbnd fminsearch fminunc fsolve lsqnonlin lsqcurvefit linprog quadprog intlinprog fmincon patternsearch ga integral quad optimset optimoptions optimget",
    ),
    (
        "control",
        "tf ss zpk tfdata ssdata zpkdata pole zero dcgain series parallel feedback tf2ss ss2tf step impulse initial lsim bode freqresp pid pidtune margin nyquist isstable damp bandwidth",
    ),
    (
        "graph objects",
        "graph digraph gplot numnodes numedges degree indegree outdegree conncomp neighbors successors predecessors shortestpath distances bfsearch dfsearch adjacency incidence isgraph",
    ),
    (
        "distances and clustering",
        "pdist pdist2 squareform jaccard jaccarddistance setmetrics confusionmat clustermetrics cluster clusterdata cophenet silhouette randindex mutualinfo evalclusters linkage optimalleaforder",
    ),
    (
        "chemistry and sequences",
        "formulaatoms formulaweight formulacheck inferformula parsereaction formatreaction canonicalreaction rxnequal rxnbalance gprparse gpreval gprgenes gprmerge fastaread fastawrite genbankread",
    ),
    (
        "statistics",
        "normpdf normcdf norminv exppdf expcdf expinv unifpdf unifcdf unifinv poisspdf poisscdf poissinv binopdf binocdf binoinv wblpdf wblcdf wblinv lognpdf logncdf logninv gampdf gamcdf gaminv betapdf betacdf betainv chi2pdf chi2cdf chi2inv tpdf tcdf tinv fpdf fcdf finv exprnd unifrnd poissrnd binornd wblrnd lognrnd fitdist pdf cdf icdf random iqr corrcoef regress kmeans ttest ttest2 kstest adtest chi2gof pca cmdscale pcoa bonferroni holm sidak benjamini_hochberg mafdr signrank ranksum kruskalwallis umap tsne corr tabulate gammaln hygecdf nchoosek partialcorr isoutlier isbetween zscore fitlm",
    ),
    ("ode", "ode45 ode15s ode23 ode23s dde23 odeset odeget deval"),
    (
        "corpus classes",
        "inputParser addRequired addOptional addParameter addParamValue addparameter parse string strings isstring table table2array isKey keys values remove count parpool maxNumCompThreads gpuArray gather canUseGPU existsOnGPU gpuDevice parfeval fetchOutputs onCleanup categorical reordercats categories countcats addcats removecats mergecats renamecats isundefined isdatetime isduration istimetable datetime duration seconds",
    ),
    ("anova", "anova1 anova2 multcompare friedman"),
    (
        "xlsx/table",
        "xlsread xlswrite readcell writecell readtable writetable height width istable rows array2table ismissing table2cell cell2table struct2table struct2cell cell2struct addvars setvartype convertvars removevars renamevars summary findgroups splitapply varfun rowfun join innerjoin outerjoin groupsummary stack unstack fillmissing rmmissing standardizeMissing fileread isfolder contains startswith endswith startsWith endsWith strsplit strjoin strlength erase replace findstr jsondecode jsonencode importdata detectImportOptions webread urlread web winopen uigetdir questdlg uimenu actxserver extractBefore extractAfter insertBefore isstrprop isletter compose splitlines readlines rethrow verLessThan inputname validateattributes validatestring mustBeNumeric mustBeNonempty mustBePositive mustBeInteger mustBeMember mustBeText mustBeA mustBeScalarOrEmpty mustBeFinite mustBeReal",
    ),
    ("hdf5/netcdf", "h5read h5write h5create h5disp ncread ncwrite ncinfo ncdisp"),
    (
        "image processing",
        "rgb2gray imresize imfilter medfilt2 edge bwlabel regionprops graythresh imbinarize imdilate imerode imopen imclose imrotate imcrop strel",
    ),
    ("function handles", "feval builtin func2str str2func functions arrayfun cellfun inline"),
    ("objects", "isobject methods properties events metaclass ismethod isprop addlistener notify addprop dynamicprops removeprop"),
    ("debugging", "dbstop dbclear dbcont dbstatus dbstep dbquit run"),
    ("strings", "num2str int2str mat2str str2double str2num str2mat strcmp strcmpi strncmp strncmpi strmatch strcat upper lower strtrim strrep strfind strtok blanks deblank double logical char regexp regexpi regexprep"),
    ("text scan", "fscanf sscanf textscan strread dlmread dlmwrite csvwrite readmatrix writematrix"),
    ("file io", "fopen fclose fread fwrite fseek ftell feof frewind ferror fgetl fgets delete copyfile movefile rmdir"),
    ("dates", "now clock datenum datestr etime"),
    ("system", "version computer ispc isunix ismac getenv setenv system dos unix ver license diary beep"),
    ("ffi", "loadlibrary unloadlibrary libisloaded libpointer calllib libfunctions libfunctionsview"),
    ("graphics objects", "get set drawnow waitbar gca ishandle findobj findall ishold"),
    ("image io", "imread imwrite im2double im2uint8 fspecial"),
    ("workspace/env", "eval evalc evalin assignin error warning lasterror exist which clc home tic toc pause nargin nargout narginchk nargoutchk nargchk disp display format fprintf sprintf input who whos clear assert rng normrnd mfilename help doc global persistent import argv"),
    (
        "files/path",
        "save load type addpath rmpath savepath path pwd cd dir ls genpath fullfile fileparts filesep isdir isfile tempdir tempname csvread mkdir",
    ),
    ("plotting", "figure gcf clf close subplot plot scatter scatter3 stem bar bar3 histogram histogram2 ribbon slice swarmchart plotmatrix scatterhist yyaxis pareto trisurf trimesh isosurface fill3 waterfall pcolor line fplot polarplot compass feather bubblechart gscatter alpha camlight material area stairs errorbar contourf contour3 semilogx semilogy loglog hold grid title xlabel ylabel zlabel legend xlim ylim zlim xscale yscale view colormap colorbar lighting light shading lines volcano dendrogram clustergram venn venncounts quiver quiver3 streamline streamslice heatmap validatecolor caxis clim axis box daspect imagesc image imshow text rectangle patch fill axes boxplot xticks yticks xticklabels yticklabels xtickangle ytickangle sgtitle tiledlayout nexttile yline barh annotation gobjects isgraphics allchild ancestor getappdata setappdata gcp cla colororder getpixelposition savefig hsv parula cool jet hot gray bone copper pink spring summer autumn winter white pie contour plot3 surf surfl surfc mesh vline xline saveas exportgraphics print"),
];

/// Every builtin name listed in [`FUNCTION_GROUPS`] — used by tests.
#[cfg(test)]
fn grouped_names() -> Vec<&'static str> {
    FUNCTION_GROUPS.iter().flat_map(|(_, names)| names.split(' ')).collect()
}

#[cfg(test)]
mod group_tests {
    use super::grouped_names;

    /// The catalogue must cover `matlang::BUILTIN_NAMES` exactly — no missing
    /// or phantom entries, no duplicates.
    #[test]
    fn function_groups_match_builtins() {
        let mut grouped = grouped_names();
        grouped.sort_unstable();
        let mut builtin = matlang::BUILTIN_NAMES.to_vec();
        builtin.sort_unstable();
        assert_eq!(grouped, builtin);
    }

    /// The published dictionary must contain exactly one row per builtin.
    #[test]
    fn function_dictionary_covers_builtins() {
        let docs = include_str!("../../../docs/functions.md");
        for name in matlang::BUILTIN_NAMES {
            let needle = format!("**`{name}`**");
            let count = docs.matches(&needle).count();
            assert_eq!(count, 1, "docs/functions.md must document `{name}` exactly once");
        }
    }
}

/// Crash-safe write: atomic replace via `craft-atomic` on native targets.
/// On wasm32 there is no filesystem — `std::fs::write` errors cleanly,
/// while `craft-atomic`'s temp-name (`std::process::id`) would panic.
fn write_file(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        craft_atomic::atomic_write(path, bytes)
    }
    #[cfg(target_arch = "wasm32")]
    {
        std::fs::write(path, bytes)
    }
}

fn need_str<'a>(p: &'a Json, key: &str, cmd: &str) -> Result<&'a str, EngineError> {
    p.get(key).and_then(Json::as_str).ok_or_else(|| EngineError::bad_params(cmd, format!("missing string `{key}`")))
}

fn opt_usize(p: &Json, key: &str) -> Option<usize> {
    p.get(key).and_then(Json::as_u64).map(|n| n as usize)
}

/// JSON → `Value` for `workspace.set`: number, string, `[1 2 3]` (row
/// vector), `[[1 2];[3 4]]` (matrix rows) or `{rows,cols,data}`.
fn json_to_value(v: &Json, cmd: &str) -> Result<Value, EngineError> {
    match v {
        Json::Number(n) => Ok(Value::Num(n.as_f64().ok_or_else(|| EngineError::bad_params(cmd, "number out of range"))?)),
        Json::String(s) => Ok(Value::Str(s.clone())),
        Json::Array(rows) => {
            if rows.is_empty() {
                return Ok(Value::Mat(Matrix::zeros(0, 0)));
            }
            if rows.iter().all(|r| r.is_number()) {
                let data: Vec<f64> =
                    rows.iter().map(|r| r.as_f64().ok_or_else(|| EngineError::bad_params(cmd, "bad number in array"))).collect::<Result<_, _>>()?;
                return Ok(Value::Mat(Matrix::row_vector(data)));
            }
            let ncols = match rows.first() {
                Some(Json::Array(r)) => r.len(),
                _ => return Err(EngineError::bad_params(cmd, "matrix rows must be arrays")),
            };
            let mut data = Vec::with_capacity(rows.len().saturating_mul(ncols));
            for r in rows {
                let Json::Array(cols) = r else {
                    return Err(EngineError::bad_params(cmd, "matrix rows must be arrays"));
                };
                if cols.len() != ncols {
                    return Err(EngineError::bad_params(cmd, "matrix rows have different lengths"));
                }
                for c in cols {
                    data.push(c.as_f64().ok_or_else(|| EngineError::bad_params(cmd, "matrix entries must be numbers"))?);
                }
            }
            let nrows = rows.len();
            // JSON rows arrive row-major; the matrix is column-major.
            let mut col_major = Vec::with_capacity(data.len());
            for c in 0..ncols {
                for r in 0..nrows {
                    col_major.push(data.get(r * ncols + c).copied().unwrap_or(0.0));
                }
            }
            Matrix::from_col_major(nrows, ncols, col_major).map(Value::Mat).map_err(|e| EngineError::bad_params(cmd, e.to_string()))
        }
        Json::Object(_) => {
            let r = opt_usize(v, "rows").ok_or_else(|| EngineError::bad_params(cmd, "object value needs `rows`"))?;
            let c = opt_usize(v, "cols").ok_or_else(|| EngineError::bad_params(cmd, "object value needs `cols`"))?;
            let data = v
                .get("data")
                .and_then(Json::as_array)
                .ok_or_else(|| EngineError::bad_params(cmd, "object value needs `data` array"))?
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| EngineError::bad_params(cmd, "`data` must be numbers")))
                .collect::<Result<Vec<f64>, _>>()?;
            // `data` is column-major, matching `Matrix::from_col_major`.
            Matrix::from_col_major(r, c, data).map(Value::Mat).map_err(|e| EngineError::bad_params(cmd, e.to_string()))
        }
        _ => Err(EngineError::bad_params(cmd, "value must be a number, string, array or {rows,cols,data}")),
    }
}

/// `(rows, cols)` of a value — shared by `workspace.list` and
/// `workspace.get` so the two can never disagree.
fn value_size(v: &Value) -> (usize, usize) {
    match v {
        Value::Num(_) => (1, 1),
        Value::Mat(m) => (m.rows(), m.cols()),
        Value::Typed(t) => (t.m.rows(), t.m.cols()),
        Value::Cplx(m) => (m.rows(), m.cols()),
        Value::Str(s) => (1, s.chars().count()),
        Value::Cell(c) => c.shape(),
        Value::Struct(s) => (s.rows(), s.cols()),
        Value::Sparse(s) => (s.rows(), s.cols()),
        Value::Object(_) => (1, 1),
        Value::Func(_) => (1, 1),
    }
}

/// `Value` → JSON: `{class, size, display, data?}` for `workspace.get`.
fn value_to_json(v: &Value, long: bool) -> Json {
    let display = matlang::fmt_value(v, long).to_string();
    let class = matlang::describe(v);
    let (r, c) = value_size(v);
    match v {
        Value::Num(n) => json!({"class": class, "size": [r, c], "display": display, "data": n}),
        Value::Str(s) => json!({"class": class, "size": [r, c], "display": display, "data": s}),
        Value::Mat(m) => {
            // Row-major nested arrays, matching `workspace.set` input.
            let rows: Vec<Json> =
                (0..m.rows()).map(|r| Json::Array((0..m.cols()).map(|c| json!(m.get(r, c).unwrap_or(f64::NAN))).collect())).collect();
            json!({"class": class, "size": [r, c], "display": display, "data": rows})
        }
        // Integer and logical arrays: their numbers, like a double array.
        Value::Typed(t) => {
            let m = &t.m;
            let rows: Vec<Json> =
                (0..m.rows()).map(|r| Json::Array((0..m.cols()).map(|c| json!(m.get(r, c).unwrap_or(f64::NAN))).collect())).collect();
            json!({"class": class, "size": [r, c], "display": display, "data": rows})
        }
        Value::Cplx(m) => {
            let rows: Vec<Json> = (0..m.rows())
                .map(|r| {
                    Json::Array(
                        (0..m.cols())
                            .map(|c| {
                                let z = m.get(r, c).unwrap_or(matcore::CNum::real(0.0));
                                json!({"re": z.re, "im": z.im})
                            })
                            .collect(),
                    )
                })
                .collect();
            json!({"class": class, "size": [r, c], "display": display, "data": rows})
        }
        Value::Cell(_) => json!({"class": class, "size": [r, c], "display": display}),
        Value::Struct(m) => json!({"class": class, "size": [r, c], "display": display, "fields": m.field_names()}),
        Value::Object(o) => json!({"class": class, "size": [r, c], "display": display, "fields": o.prop_names()}),
        // Sparse ships dense data + a sparse flag — the grid display is
        // identical, and `nnz` is in the display string.
        Value::Sparse(s) => {
            let m = s.full();
            let rows: Vec<Json> =
                (0..m.rows()).map(|r| Json::Array((0..m.cols()).map(|c| json!(m.get(r, c).unwrap_or(f64::NAN))).collect())).collect();
            json!({"class": class, "size": [r, c], "display": display, "data": rows, "sparse": true, "nnz": s.nnz()})
        }
        Value::Func(_) => json!({"class": class, "size": [r, c], "display": display}),
    }
}

fn eval_line(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let code = need_str(p, "code", "eval.line")?;
    let output = s.lang_mut().run(code)?;
    Ok(json!({"ok": true, "output": output}))
}

fn script_run(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let path = need_str(p, "path", "script.run")?;
    let src = matlang::read_m_source(std::path::Path::new(path)).map_err(|e| EngineError::Other(format!("cannot read {path}: {e}")))?;
    // The script's directory joins the search path so it can call sibling
    // `<name>.m` function files.
    if let Some(dir) = std::path::Path::new(path).parent() {
        s.lang_mut().add_path(dir.to_path_buf());
    }
    let output = s.lang_mut().run(&src)?;
    Ok(json!({"ok": true, "output": output}))
}

fn workspace_list(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    let vars: Vec<Json> = s
        .lang()
        .var_names()
        .iter()
        .filter_map(|n| s.lang().get(n).map(|v| (n, v)))
        .map(|(n, v)| {
            let (r, c) = value_size(v);
            json!({"name": n, "class": matlang::describe(v), "size": [r, c]})
        })
        .collect();
    Ok(json!({"vars": vars}))
}

fn workspace_get(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let name = need_str(p, "name", "workspace.get")?;
    match s.lang().get(name) {
        Some(v) => {
            let mut out = value_to_json(v, true);
            if let Json::Object(ref mut o) = out {
                o.insert("name".into(), json!(name));
            }
            Ok(out)
        }
        None => Err(EngineError::Other(format!("no variable `{name}`"))),
    }
}

fn workspace_set(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let name = need_str(p, "name", "workspace.set")?;
    let v = p.get("value").ok_or_else(|| EngineError::bad_params("workspace.set", "missing `value`"))?;
    let value = json_to_value(v, "workspace.set")?;
    s.lang_mut().set(name, value);
    Ok(json!({"ok": true}))
}

fn workspace_clear(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let names: Vec<String> =
        p.get("names").and_then(Json::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    s.lang_mut().clear_vars(&names);
    Ok(json!({"ok": true}))
}

fn session_reset(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    let paths = s.lang().paths().to_vec();
    let mut fresh = matlang::Session::new();
    for d in paths {
        fresh.add_path(d);
    }
    *s.lang_mut() = fresh;
    Ok(json!({"ok": true}))
}

fn path_add(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let dir = need_str(p, "dir", "path.add")?;
    s.lang_mut().add_path(dir);
    Ok(json!({"ok": true}))
}

fn path_list(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    let paths: Vec<Json> = s.lang().paths().iter().map(|d| json!(d.to_string_lossy())).collect();
    Ok(json!({"paths": paths}))
}

fn figure_list(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    // Per-figure series kinds so control-channel/MCP clients can see what
    // each figure holds (kind names are the `SeriesKind` variant names).
    // Subplot tiles stash their series in `fig.sub.tiles`, so a tiled
    // figure reports the current tile's series plus each stashed tile's.
    let kinds = |series: &[matplot::Series]| series.iter().map(|s| json!({"kind": format!("{:?}", s.kind)})).collect::<Vec<_>>();
    let figs: Vec<Json> = s
        .lang()
        .figures()
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut series = kinds(&f.series);
            if let Some(sub) = &f.sub {
                for t in &sub.tiles {
                    series.extend(kinds(&t.axes.series));
                }
            }
            json!({"n": i + 1, "series": series})
        })
        .collect();
    Ok(json!({
        "count": s.lang().figures().len(),
        "current": s.lang().current_figure(),
        "figs": figs,
    }))
}

fn figure_export(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let path = need_str(p, "path", "figure.export")?;
    let n = opt_usize(p, "figure").unwrap_or_else(|| s.lang().current_figure());
    let svg = s.lang().figure_svg(n).ok_or_else(|| EngineError::Other(format!("no figure {n}")))?;
    let bytes = svg.len();
    write_file(std::path::Path::new(path), svg.as_bytes()).map_err(|e| EngineError::Other(format!("cannot write {path}: {e}")))?;
    Ok(json!({"ok": true, "path": path, "bytes": bytes}))
}

// ---- SimCraft interconnection ----------------------------------------------
// The SimCraft session lives in `Session::sim` (lazy). `sim.run` loads a
// `.simcraft` model, runs it and publishes every sink trace into this
// session's workspace via `simcraft_engine::publish` — `out.t`, `out.y`,
// `out.<name>`, plus a `{t, y}` struct per `to_workspace` var.

/// A sim-side error (model, solver or inner command) → user-facing message.
fn sim_e(e: impl fmt::Display) -> EngineError {
    EngineError::Other(e.to_string())
}

/// `sim.run`'s `{solver?, dt?, tstop?}` overrides → `RunOpts`.
fn run_opts(p: &Json, cmd: &str) -> Result<simcraft_engine::RunOpts, EngineError> {
    let solver = match p.get("solver") {
        None | Some(Json::Null) => None,
        Some(v) => {
            let name = v.as_str().ok_or_else(|| EngineError::bad_params(cmd, "`solver` must be a string"))?;
            Some(
                simcraft_engine::Solver::parse(name)
                    .ok_or_else(|| EngineError::bad_params(cmd, format!("unknown solver `{name}` (have: euler, rk4)")))?,
            )
        }
    };
    let num = |key: &str| -> Result<Option<f64>, EngineError> {
        match p.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| EngineError::bad_params(cmd, format!("`{key}` must be a number"))),
        }
    };
    Ok(simcraft_engine::RunOpts { solver, dt: num("dt")?, tstop: num("tstop")?, rtol: None, atol: None, min_step: None, max_step: None })
}

fn sim_run(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let ov = run_opts(p, "sim.run")?;
    // `path` may be omitted once a model is loaded (e.g. after
    // `model.set_param` — reloading would discard the new params).
    if let Some(path) = p.get("path").and_then(Json::as_str) {
        s.sim().load(path).map_err(sim_e)?;
    }
    let run = s.sim().run(&ov).map_err(sim_e)?;
    simcraft_engine::publish(s.lang_mut(), &run);
    Ok(simcraft_engine::run_json(&run))
}

fn sim_check(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let path = need_str(p, "path", "sim.check")?;
    s.sim().load(path).map_err(sim_e)?;
    let info = s.sim().check().map_err(sim_e)?;
    Ok(simcraft_engine::check_json(&info))
}

/// Forward a pure-sim command into the linked SimCraft session's registry.
fn fwd(s: &mut Session, id: &str, params: Json) -> Result<Json, EngineError> {
    s.sim().execute(id, params).map_err(sim_e)
}

fn sim_blocks(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    fwd(s, "block.list", json!({}))
}

fn model_list(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    fwd(s, "model.list", json!({}))
}

fn model_get_param(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let block = need_str(p, "block", "model.get_param")?;
    fwd(s, "block.get", json!({"path": block}))
}

fn model_set_param(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let block = need_str(p, "block", "model.set_param")?;
    let param = need_str(p, "param", "model.set_param")?;
    let value = p.get("value").ok_or_else(|| EngineError::bad_params("model.set_param", "missing `value`"))?;
    fwd(s, "block.set", json!({"path": block, "params": {param: value.clone()}}))
}

fn functions_list(_s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    let groups: Vec<Json> = FUNCTION_GROUPS.iter().map(|(g, names)| json!({"group": g, "names": names})).collect();
    Ok(json!({"groups": groups}))
}

// ---- AI assistant -----------------------------------------------------------
// Native only — craft-ai's probe/fetch don't build on wasm. Slow jobs
// (handshake, download, load, ask, comment translation) run on a worker and
// report through `ai.status` / `ui.state`'s `ai` section; `ai.complete` and
// `ai.translate` are the synchronous primitives for scripts and agents.

#[cfg(not(target_arch = "wasm32"))]
fn ai_status(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    Ok(s.ai().status_json())
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_provider_set(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let ai = s.ai_mut();
    if p.get("clear").and_then(Json::as_bool) == Some(true) {
        ai.reset_provider();
        return Ok(json!({"ok": true, "ready": false}));
    }
    if let Some(v) = p.get("url").and_then(Json::as_str) {
        ai.endpoint = v.to_string();
    }
    if let Some(v) = p.get("model").and_then(Json::as_str) {
        ai.model = v.to_string();
    }
    if let Some(v) = p.get("token").and_then(Json::as_str) {
        ai.token = v.to_string();
    }
    if let Some(v) = p.get("lang").and_then(Json::as_str) {
        ai.lang = v.to_string();
    }
    if let Some(b) = p.get("remember_token").and_then(Json::as_bool) {
        ai.remember_token = b;
    }
    if let Some(v) = p.get("local_id").and_then(Json::as_str) {
        ai.local_id = v.to_string();
    }
    // Endpoint + model present → (re)build the BYO provider.
    if !ai.endpoint.trim().is_empty() && !ai.model.trim().is_empty() {
        ai.configure_api();
    }
    Ok(json!({"ok": true, "ready": ai.ready()}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_provider_test(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    s.ai_mut().test_endpoint().map_err(EngineError::Other)?;
    Ok(json!({"ok": true, "started": true}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_detect(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    let Some(c) = s.ai_mut().detect() else {
        return Err(EngineError::Other("no usable cache folder on this system".into()));
    };
    Ok(json!({
        "ok": true,
        "caps": {"ram_gb": c.ram_gb, "threads": c.threads, "disk_free_gb": c.disk_free_gb, "avx2": c.avx2},
        "suggested": craft_ai::suggest(c).map(|m| m.id),
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_models_list(s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    Ok(json!({"models": s.ai().models_json()}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_model_download(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let id = s.ai_mut().download(p.get("id").and_then(Json::as_str)).map_err(EngineError::Other)?;
    Ok(json!({"ok": true, "started": true, "id": id}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_model_load(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let id = s.ai_mut().load(p.get("id").and_then(Json::as_str)).map_err(EngineError::Other)?;
    Ok(json!({"ok": true, "started": true, "id": id}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_complete(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let prompt = need_str(p, "prompt", "ai.complete")?;
    let max_tokens = opt_usize(p, "max_tokens").map(|n| n as u32);
    let text = s.ai_mut().complete(prompt, max_tokens).map_err(|e| EngineError::Other(e.to_string()))?;
    Ok(json!({"ok": true, "text": text}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_ask(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let prompt = need_str(p, "prompt", "ai.ask")?.to_string();
    let var = p.get("var").and_then(Json::as_str).map(str::to_string);
    let max_tokens = opt_usize(p, "max_tokens").map(|n| n as u32);
    s.ai_mut().ask(prompt, var, max_tokens).map_err(EngineError::Other)?;
    Ok(json!({"ok": true, "started": true}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_translate(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let text = need_str(p, "text", "ai.translate")?.to_string();
    let lang = p.get("lang").and_then(Json::as_str).map(str::to_string).unwrap_or_else(|| s.ai().lang.clone());
    let out = s.ai_mut().translate(&text, &lang).map_err(|e| EngineError::Other(e.to_string()))?;
    Ok(json!({"ok": true, "text": out}))
}

#[cfg(not(target_arch = "wasm32"))]
fn ai_comments_translate(s: &mut Session, p: &Json) -> Result<Json, EngineError> {
    let text = need_str(p, "text", "ai.comments_translate")?.to_string();
    let lang = p.get("lang").and_then(Json::as_str).map(str::to_string);
    s.ai_mut().translate_comments(text, lang).map_err(EngineError::Other)?;
    Ok(json!({"ok": true, "started": true}))
}

fn engine_version(_s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    Ok(json!({"app": "matcraft", "version": env!("CARGO_PKG_VERSION")}))
}

fn engine_list(_s: &mut Session, _p: &Json) -> Result<Json, EngineError> {
    let cmds: Vec<Json> = COMMANDS.iter().map(|c| json!({"id": c.id, "label": c.label, "params": c.params})).collect();
    Ok(json!({"commands": cmds}))
}

static COMMANDS: &[CommandSpec] = &[
    CommandSpec { id: "engine.version", label: "App name and version", params: "{}", run: engine_version },
    CommandSpec { id: "engine.list", label: "List every command", params: "{}", run: engine_list },
    CommandSpec { id: "eval.line", label: "Evaluate M-code", params: "{code: string} → {output}", run: eval_line },
    CommandSpec { id: "script.run", label: "Run a .m script file", params: "{path: string} → {output}", run: script_run },
    CommandSpec { id: "workspace.list", label: "List workspace variables", params: "{} → {vars}", run: workspace_list },
    CommandSpec { id: "workspace.get", label: "Read one variable", params: "{name} → {class,size,display,data}", run: workspace_get },
    CommandSpec { id: "workspace.set", label: "Set a variable", params: "{name, value}", run: workspace_set },
    CommandSpec { id: "workspace.clear", label: "Clear variables", params: "{names?: [string]}", run: workspace_clear },
    CommandSpec { id: "session.reset", label: "Reset the session", params: "{}", run: session_reset },
    CommandSpec { id: "path.add", label: "Add a function search dir", params: "{dir}", run: path_add },
    CommandSpec { id: "path.list", label: "List the search path", params: "{}", run: path_list },
    CommandSpec { id: "figure.list", label: "List open figures", params: "{} → {count,current,figs}", run: figure_list },
    CommandSpec { id: "figure.export", label: "Export a figure to SVG", params: "{path, figure?}", run: figure_export },
    CommandSpec { id: "functions.list", label: "List builtin functions", params: "{}", run: functions_list },
    CommandSpec {
        id: "sim.run",
        label: "Run a .simcraft model; traces land in the workspace",
        params: "{path?, solver?, dt?, tstop?} → {t, out:{name:{t,y}}}",
        run: sim_run,
    },
    CommandSpec {
        id: "sim.check",
        label: "Load and compile-check a .simcraft model",
        params: "{path} → {blocks,wires,states,steps}",
        run: sim_check,
    },
    CommandSpec { id: "sim.blocks", label: "List the SimCraft block catalog", params: "{} → {blocks}", run: sim_blocks },
    CommandSpec { id: "model.list", label: "List the loaded SimCraft model's blocks and wires", params: "{} → {blocks,wires}", run: model_list },
    CommandSpec { id: "model.get_param", label: "Read a SimCraft block's params", params: "{block} → {path,type,params}", run: model_get_param },
    CommandSpec { id: "model.set_param", label: "Set a SimCraft block param (loaded model)", params: "{block, param, value}", run: model_set_param },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec { id: "ai.status", label: "AI provider, model and job status", params: "{} → {ready,provider,models,busy,…}", run: ai_status },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec {
        id: "ai.provider.set",
        label: "Configure the AI provider (BYO OpenAI-compatible endpoint)",
        params: "{url?, token?, model?, lang?, local_id?, remember_token?, clear?} → {ready}",
        run: ai_provider_set,
    },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec { id: "ai.provider.test", label: "Handshake-test the configured endpoint", params: "{} → {started}", run: ai_provider_test },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec { id: "ai.detect", label: "Probe this PC and suggest a local model", params: "{} → {caps, suggested?}", run: ai_detect },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec { id: "ai.models.list", label: "Curated local models with download state", params: "{} → {models}", run: ai_models_list },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec {
        id: "ai.model.download",
        label: "Download a local model (resumable, tokenizer included)",
        params: "{id?} → {started}",
        run: ai_model_download,
    },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec {
        id: "ai.model.load",
        label: "Load a downloaded local model (needs the ai-local feature)",
        params: "{id?} → {started}",
        run: ai_model_load,
    },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec { id: "ai.complete", label: "One AI completion (blocks the caller)", params: "{prompt, max_tokens?} → {text}", run: ai_complete },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec {
        id: "ai.ask",
        label: "Ask the AI (async; answer lands in ai.status, `var` gets a workspace char)",
        params: "{prompt, var?, max_tokens?} → {started}",
        run: ai_ask,
    },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec { id: "ai.translate", label: "Translate text via the AI provider", params: "{text, lang?} → {text}", run: ai_translate },
    #[cfg(not(target_arch = "wasm32"))]
    CommandSpec {
        id: "ai.comments_translate",
        label: "Translate a .m buffer's % comments only (code untouched)",
        params: "{text, lang?} → {started}; result in ai.status.translation",
        run: ai_comments_translate,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_and_workspace() {
        let mut s = Session::new();
        let r = s.execute("eval.line", json!({"code": "A = [2 1; 1 3]; det(A)"})).unwrap();
        assert!(r["output"].as_str().unwrap().contains("ans ="));
        let vars = s.execute("workspace.list", json!({})).unwrap();
        assert!(vars["vars"].as_array().unwrap().iter().any(|v| v["name"] == "A"));
        let a = s.execute("workspace.get", json!({"name": "A"})).unwrap();
        assert_eq!(a["size"], json!([2, 2]));
        assert_eq!(a["data"][0][0], json!(2.0));
    }

    #[test]
    fn workspace_list_sizes_match_get() {
        let mut s = Session::new();
        s.execute("eval.line", json!({"code": "c = {1 2; 'x' 'y'}; txt = 'hello'; st.a = 1; st.b = 2"})).unwrap();
        let vars = s.execute("workspace.list", json!({})).unwrap();
        for (name, size) in [("c", json!([2, 2])), ("txt", json!([1, 5])), ("st", json!([1, 1]))] {
            let listed = vars["vars"].as_array().unwrap().iter().find(|v| v["name"] == name).unwrap();
            assert_eq!(listed["size"], size, "workspace.list size for {name}");
            let got = s.execute("workspace.get", json!({"name": name})).unwrap();
            assert_eq!(got["size"], listed["size"], "list/get disagree for {name}");
        }
    }

    #[test]
    fn workspace_set_roundtrip() {
        let mut s = Session::new();
        s.execute("workspace.set", json!({"name": "M", "value": [[1.0, 2.0], [3.0, 4.0]]})).unwrap();
        let r = s.execute("eval.line", json!({"code": "trace = M(1,1) + M(2,2)"})).unwrap();
        assert!(r["output"].as_str().unwrap().contains("5"));
        let m = s.execute("workspace.get", json!({"name": "M"})).unwrap();
        assert_eq!(m["data"][1][1], json!(4.0));
    }

    #[test]
    fn unknown_command_and_bad_params() {
        let mut s = Session::new();
        assert!(matches!(s.execute("nope.cmd", json!({})), Err(EngineError::UnknownCommand(_))));
        assert!(matches!(s.execute("eval.line", json!({})), Err(EngineError::BadParams { .. })));
    }

    #[test]
    fn lang_error_propagates() {
        let mut s = Session::new();
        assert!(matches!(s.execute("eval.line", json!({"code": "1 +"} )), Err(EngineError::Lang(_))));
    }

    #[test]
    fn figure_export_writes_svg() {
        let mut s = Session::new();
        s.execute("eval.line", json!({"code": "plot(1:5, [1 4 9 16 25])"})).unwrap();
        let tmp = std::env::temp_dir().join("matcraft_engine_test_fig.svg");
        let path = tmp.to_string_lossy().to_string();
        let r = s.execute("figure.export", json!({"path": path})).unwrap();
        assert!(r["bytes"].as_u64().unwrap() > 100);
        let svg = std::fs::read_to_string(&tmp).unwrap();
        assert!(svg.contains("<svg"));
        let _ = std::fs::remove_file(&tmp);
    }

    // The sibling repo's example model — `<engine>/../../../simcraft`.
    fn pendulum() -> String {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../simcraft/examples/pendulum.simcraft").to_string_lossy().to_string()
    }

    #[test]
    fn sim_run_pendulum_publishes_workspace() {
        let mut s = Session::new();
        let r = s.execute("sim.run", json!({"path": pendulum()})).unwrap();
        assert_eq!(r["ok"], json!(true));
        assert_eq!(r["solver"], json!("rk4"));
        assert_eq!(r["t"].as_array().unwrap().len(), 10001);
        assert_eq!(r["out"]["theta"]["y"][0][0], json!(0.2));
        assert_eq!(r["out"]["angle_scope"]["y"][0][0], json!(0.2));
        // `theta` = {t, y} struct (to_workspace); `out.theta` indexes y.
        let r = s.execute("eval.line", json!({"code": "theta.y(1)\nout.theta(1)\nnumel(out.t)"})).unwrap();
        let out = r["output"].as_str().unwrap();
        assert!(out.contains("0.2"), "{out}");
        assert!(out.contains("10001"), "{out}");
        let r = s.execute("eval.line", json!({"code": "out.theta(1:10)"})).unwrap();
        assert!(r["output"].as_str().unwrap().contains("ans ="), "{}", r["output"]);
    }

    #[test]
    fn sim_check_and_blocks() {
        let mut s = Session::new();
        let r = s.execute("sim.check", json!({"path": pendulum()})).unwrap();
        assert_eq!(r["blocks"], json!(5));
        assert_eq!(r["states"], json!(2));
        let r = s.execute("sim.blocks", json!({})).unwrap();
        assert!(r["blocks"].as_array().unwrap().iter().any(|b| b["type"] == "integrator"));
        let r = s.execute("model.get_param", json!({"block": "gl"})).unwrap();
        assert_eq!(r["params"]["gain"], json!(-9.81));
    }

    #[test]
    fn model_set_param_then_run_loaded() {
        let mut s = Session::new();
        s.execute("sim.check", json!({"path": pendulum()})).unwrap();
        s.execute("model.set_param", json!({"block": "gl", "param": "gain", "value": -1.0})).unwrap();
        let r = s.execute("model.get_param", json!({"block": "gl"})).unwrap();
        assert_eq!(r["params"]["gain"], json!(-1.0));
        // `sim.run` without `path` runs the loaded model, keeping the param.
        let r = s.execute("sim.run", json!({"tstop": 0.5, "solver": "euler"})).unwrap();
        assert_eq!(r["solver"], json!("euler"));
        assert_eq!(r["t"].as_array().unwrap().len(), 501);
        assert_eq!(r["out"]["theta"]["y"][0][0], json!(0.2));
    }

    #[test]
    fn sim_errors_not_panics() {
        let mut s = Session::new();
        assert!(s.execute("sim.run", json!({})).is_err()); // no path, no model
        assert!(s.execute("sim.run", json!({"path": "nope.simcraft"})).is_err());
        assert!(s.execute("model.set_param", json!({"block": "x", "param": "p", "value": 1})).is_err());
    }

    #[test]
    fn reset_keeps_paths() {
        let mut s = Session::new();
        s.execute("path.add", json!({"dir": "/tmp/mymat"})).unwrap();
        s.execute("eval.line", json!({"code": "x = 42"})).unwrap();
        s.execute("session.reset", json!({})).unwrap();
        let vars = s.execute("workspace.list", json!({})).unwrap();
        assert_eq!(vars["vars"].as_array().unwrap().len(), 0);
        let paths = s.execute("path.list", json!({})).unwrap();
        assert!(paths["paths"].as_array().unwrap().iter().any(|p| p == "/tmp/mymat"));
    }

    // ---- AI commands: everything must fail cleanly with no provider and
    // make no network calls in tests. ---------------------------------

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn ai_status_reports_unconfigured() {
        let mut s = Session::new();
        let r = s.execute("ai.status", json!({})).unwrap();
        assert_eq!(r["ready"], json!(false));
        assert!(r["provider"].is_null());
        assert!(r["models"].as_array().unwrap().len() > 1);
        assert_eq!(r["models"][0]["downloaded"], json!(false));
        // The token never leaks into status.
        s.execute("ai.provider.set", json!({"url": "http://x/v1", "model": "m", "token": "secret"})).unwrap();
        assert!(!s.execute("ai.status", json!({})).unwrap().to_string().contains("secret"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn ai_commands_fail_cleanly_unconfigured() {
        let mut s = Session::new();
        // Empty endpoint: the test refuses before touching the network.
        s.execute("ai.provider.set", json!({"url": "", "model": ""})).unwrap();
        assert!(s.execute("ai.provider.test", json!({})).is_err());
        assert!(s.execute("ai.complete", json!({"prompt": "hi"})).is_err());
        assert!(s.execute("ai.ask", json!({"prompt": "hi"})).is_err());
        assert!(s.execute("ai.translate", json!({"text": "hi", "lang": "French"})).is_err());
        assert!(s.execute("ai.comments_translate", json!({"text": "% hi\nx = 1"})).is_err());
        // Bad params and unknown model ids are errors, not panics.
        assert!(matches!(s.execute("ai.complete", json!({})), Err(EngineError::BadParams { .. })));
        assert!(s.execute("ai.model.download", json!({"id": "nope"})).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn ai_provider_set_builds_and_clears() {
        let mut s = Session::new();
        let r = s.execute("ai.provider.set", json!({"url": "http://localhost:11434/v1", "model": "qwen"})).unwrap();
        assert_eq!(r["ready"], json!(true));
        assert_eq!(s.ai_status()["ready"], json!(true));
        let r = s.execute("ai.provider.set", json!({"clear": true})).unwrap();
        assert_eq!(r["ready"], json!(false));
        assert_eq!(s.ai_status()["ready"], json!(false));
    }
}
