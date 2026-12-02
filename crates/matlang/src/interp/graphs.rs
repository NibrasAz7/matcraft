//! MATLAB-style `graph`/`digraph` objects and small graph algorithms.
//!
//! A graph stores a dense adjacency matrix plus node names and a directed
//! flag. The algorithms are deliberately simple (BFS/DFS and Dijkstra), which
//! keeps them deterministic and safe for the sizes used by scripts.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use super::*;

fn vector_arg(v: Option<&Value>, what: &str) -> Result<Vec<f64>, LangError> {
    let m = v.ok_or_else(|| LangError::new(format!("{what} is required"), 0))?.to_numeric()?;
    if m.rows() > 1 && m.cols() > 1 {
        return Err(LangError::new(format!("{what} must be a vector"), 0));
    }
    Ok(m.data().to_vec())
}

/// A node argument: a 1-based index or a node name. Returns the 0-based
/// index and whether it was given by name — MATLAB answers in the same
/// form (node names for names, indices for numbers).
fn node_arg(v: Option<&Value>, names: &[String], what: &str) -> Result<(usize, bool), LangError> {
    let v = v.ok_or_else(|| LangError::new(format!("{what} is required"), 0))?;
    if let Value::Str(s) = v {
        return names.iter().position(|n| n == s).map(|i| (i, true)).ok_or_else(|| LangError::new(format!("{what}: no node named '{s}'"), 0));
    }
    let k = v.scalar()?.round();
    if k < 1.0 || k > names.len() as f64 {
        return Err(LangError::new(format!("{what}: node index out of range"), 0));
    }
    Ok((k as usize - 1, false))
}

/// Nodes as MATLAB returns them: names (a cell array) when the query used
/// names, else 1-based indices.
fn nodes_out(ids: &[usize], names: &[String], by_name: bool, column: bool) -> Value {
    if by_name {
        let items: Vec<Value> = ids.iter().map(|&i| Value::Str(names.get(i).cloned().unwrap_or_else(|| (i + 1).to_string()))).collect();
        Value::Cell(if column { CellArray::col(items) } else { CellArray::row(items) })
    } else {
        let d: Vec<f64> = ids.iter().map(|&i| (i + 1) as f64).collect();
        Value::Mat(if column { Matrix::col_vector(d) } else { Matrix::row_vector(d) })
    }
}

/// Edge end points given by node name (`graph({'a','b'}, {'b','c'})`):
/// a string or a cell array of strings, else `None`.
fn name_list(v: Option<&Value>) -> Option<Vec<String>> {
    match v? {
        Value::Str(s) => Some(vec![s.clone()]),
        Value::Cell(c) => c
            .items
            .iter()
            .map(|x| match x {
                Value::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn node_names(v: Option<&Value>, n: usize) -> Result<Vec<String>, LangError> {
    let mut out = match v {
        Some(Value::Cell(c)) => {
            let mut names = Vec::with_capacity(c.numel());
            for i in 0..c.numel() {
                match c.get_linear(i) {
                    Some(Value::Str(s)) => names.push(s.clone()),
                    _ => return Err(LangError::new("NodeNames must be strings", 0)),
                }
            }
            names
        }
        Some(Value::Str(s)) => vec![s.clone()],
        _ => Vec::new(),
    };
    if out.is_empty() {
        out = (1..=n).map(|i| i.to_string()).collect();
    }
    if out.len() != n {
        return Err(LangError::new("NodeNames must match the number of nodes", 0));
    }
    Ok(out)
}

/// How a graph was built: whether its edges carry weights and its nodes
/// names — both decide which table variables `Edges` and `Nodes` have.
struct GraphKind {
    directed: bool,
    weighted: bool,
    named: bool,
}

fn make_graph(a: Matrix, names: Vec<String>, kind: GraphKind) -> Result<Value, LangError> {
    let (edges, nodes) = graph_tables(&a, &names, &kind)?;
    let mut s = StructArray::new();
    s.set_field(0, "Edges", edges)?;
    s.set_field(0, "Nodes", nodes)?;
    s.set_field(0, "Adjacency", Value::Mat(a))?;
    s.set_field(0, "NodeNames", Value::Cell(CellArray::row(names.into_iter().map(Value::Str).collect())))?;
    s.set_field(0, "Directed", Value::Num(kind.directed as u8 as f64))?;
    Ok(Value::Object(MObject::owned(if kind.directed { "digraph".into() } else { "graph".into() }, s)))
}

/// MATLAB's `G.Edges` and `G.Nodes` tables. Edges are listed by source
/// node, then target (an undirected edge once, smaller node first), with
/// `EndNodes` as node indices (names when the nodes are named) and a
/// `Weight` column for weighted graphs; `Nodes` holds `Name` for named
/// nodes and no variables otherwise.
fn graph_tables(a: &Matrix, names: &[String], kind: &GraphKind) -> Result<(Value, Value), LangError> {
    let n = a.rows();
    let mut ends: Vec<(usize, usize)> = Vec::new();
    let mut weights = Vec::new();
    for i in 0..n {
        for j in if kind.directed { 0 } else { i }..n {
            let w = a.get(i, j).unwrap_or(0.0);
            if w != 0.0 {
                ends.push((i, j));
                weights.push(w);
            }
        }
    }
    let m = ends.len();
    let end_nodes = if kind.named {
        let mut items = vec![Value::Str(String::new()); m * 2];
        for (k, &(i, j)) in ends.iter().enumerate() {
            items[k] = Value::Str(names.get(i).cloned().unwrap_or_default());
            items[m + k] = Value::Str(names.get(j).cloned().unwrap_or_default());
        }
        Value::Cell(CellArray { rows: m, cols: 2, items })
    } else {
        let data: Vec<f64> = ends.iter().map(|e| (e.0 + 1) as f64).chain(ends.iter().map(|e| (e.1 + 1) as f64)).collect();
        Value::Mat(Matrix::from_col_major(m, 2, data).map_err(|e| LangError::new(e.to_string(), 0))?)
    };
    let mut edges = StructArray::new();
    edges.set_field(0, "EndNodes", end_nodes)?;
    let mut edge_vars = vec!["EndNodes".to_string()];
    if kind.weighted {
        edges.set_field(0, "Weight", Value::Mat(Matrix::from_col_major(m, 1, weights).map_err(|e| LangError::new(e.to_string(), 0))?))?;
        edge_vars.push("Weight".into());
    }
    edges.set_field(0, "Properties", super::xlsx::table_properties(edge_vars, m))?;
    let mut nodes = StructArray::new();
    let mut node_vars = Vec::new();
    if kind.named {
        nodes.set_field(0, "Name", Value::Cell(CellArray::col(names.iter().cloned().map(Value::Str).collect())))?;
        node_vars.push("Name".to_string());
    }
    nodes.set_field(0, "Properties", super::xlsx::table_properties(node_vars, n))?;
    Ok((Value::Object(MObject::owned("table".into(), edges)), Value::Object(MObject::owned("table".into(), nodes))))
}

fn graph_parts(v: &Value) -> Result<(Matrix, Vec<String>, bool), LangError> {
    let Value::Object(o) = v else {
        return Err(LangError::new("expected a graph or digraph object", 0));
    };
    if o.class_name != "graph" && o.class_name != "digraph" {
        return Err(LangError::new("expected a graph or digraph object", 0));
    }
    let a = o.prop("Adjacency").ok_or_else(|| LangError::new("graph has no Adjacency", 0))?.to_matrix()?;
    if a.rows() != a.cols() {
        return Err(LangError::new("graph adjacency must be square", 0));
    }
    let names = match o.prop("NodeNames") {
        Some(Value::Cell(c)) => {
            let mut v = Vec::with_capacity(c.numel());
            for i in 0..c.numel() {
                v.push(match c.get_linear(i) {
                    Some(Value::Str(s)) => s.clone(),
                    _ => (i + 1).to_string(),
                });
            }
            v
        }
        _ => (1..=a.rows()).map(|i| i.to_string()).collect(),
    };
    let directed = o.prop("Directed").and_then(|x| x.scalar().ok()).unwrap_or(0.0) != 0.0;
    Ok((a, names, directed))
}

fn adjacency_from_edges(s: &[f64], t: &[f64], w: Option<&[f64]>) -> Result<(Matrix, usize), LangError> {
    if s.len() != t.len() {
        return Err(LangError::new("graph: s and t must have the same length", 0));
    }
    let mut n = 0usize;
    for v in s.iter().chain(t) {
        if !v.is_finite() || *v < 1.0 || v.fract() != 0.0 {
            return Err(LangError::new("graph: edge endpoints must be positive integer indices", 0));
        }
        n = n.max(*v as usize);
    }
    check_elems(n.saturating_mul(n))?;
    let mut a = Matrix::zeros(n, n);
    for i in 0..s.len() {
        let si = s.get(i).copied().unwrap_or(1.0) as usize - 1;
        let ti = t.get(i).copied().unwrap_or(1.0) as usize - 1;
        let weight = w.and_then(|w| w.get(i)).copied().unwrap_or(1.0);
        let _ = a.set(si, ti, weight);
    }
    Ok((a, n))
}

fn weak_components(a: &Matrix) -> Vec<usize> {
    let n = a.rows();
    let mut labels = vec![0usize; n];
    let mut next = 1usize;
    let mut queue = VecDeque::new();
    for start in 0..n {
        if labels.get(start).copied().unwrap_or(0) != 0 {
            continue;
        }
        labels[start] = next;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for v in 0..n {
                let edge = a.get(u, v).unwrap_or(0.0) != 0.0 || a.get(v, u).unwrap_or(0.0) != 0.0;
                if edge && labels.get(v).copied().unwrap_or(0) == 0 {
                    labels[v] = next;
                    queue.push_back(v);
                }
            }
        }
        next += 1;
    }
    labels
}

/// Strongly connected components of a digraph (every node reaches every
/// other inside one), labelled 1.. in order of their smallest node.
fn strong_components(a: &Matrix) -> Vec<usize> {
    let n = a.rows();
    let edge = |u: usize, v: usize| a.get(u, v).unwrap_or(0.0) != 0.0;
    // Kosaraju: finish order on the graph, then sweep the reversed graph
    // in reverse finish order.
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for start in 0..n {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![(start, 0usize)];
        while let Some(&mut (u, ref mut next)) = stack.last_mut() {
            if let Some(v) = (*next..n).find(|&v| edge(u, v) && !seen[v]) {
                *next = v + 1;
                seen[v] = true;
                stack.push((v, 0));
            } else {
                order.push(u);
                stack.pop();
            }
        }
    }
    let mut comp = vec![usize::MAX; n];
    let mut count = 0usize;
    for &root in order.iter().rev() {
        if comp[root] != usize::MAX {
            continue;
        }
        comp[root] = count;
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            for (v, c) in comp.iter_mut().enumerate() {
                if *c == usize::MAX && edge(v, u) {
                    *c = count;
                    stack.push(v);
                }
            }
        }
        count += 1;
    }
    // Renumber by first appearance in node order.
    let mut map = vec![0usize; count];
    let mut next = 1usize;
    comp.iter()
        .map(|&c| {
            if map[c] == 0 {
                map[c] = next;
                next += 1;
            }
            map[c]
        })
        .collect()
}

fn degree(a: &Matrix, directed: bool) -> Vec<f64> {
    let n = a.rows();
    (0..n)
        .map(|i| {
            let mut d = 0usize;
            for j in 0..n {
                let out = a.get(i, j).unwrap_or(0.0) != 0.0;
                let inc = a.get(j, i).unwrap_or(0.0) != 0.0;
                if i == j {
                    // A self-loop contributes two to the degree.
                    if out || inc {
                        d += 2;
                    }
                } else if directed {
                    d += usize::from(out) + usize::from(inc);
                } else if out || inc {
                    d += 1;
                }
            }
            d as f64
        })
        .collect()
}

#[derive(Clone, Copy)]
struct HeapItem {
    dist: f64,
    node: usize,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.node == other.node
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dist.total_cmp(&self.dist).then_with(|| other.node.cmp(&self.node))
    }
}

fn dijkstra(a: &Matrix, start: usize, directed: bool) -> (Vec<f64>, Vec<usize>) {
    let n = a.rows();
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![usize::MAX; n];
    if start >= n {
        return (dist, prev);
    }
    dist[start] = 0.0;
    let mut heap = BinaryHeap::new();
    heap.push(HeapItem { dist: 0.0, node: start });
    while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
        if d > dist.get(u).copied().unwrap_or(f64::INFINITY) {
            continue;
        }
        for v in 0..n {
            let w = a.get(u, v).unwrap_or(0.0);
            let linked = w != 0.0 || (!directed && a.get(v, u).unwrap_or(0.0) != 0.0);
            if !linked {
                continue;
            }
            let weight = if w != 0.0 { w.abs() } else { a.get(v, u).unwrap_or(1.0).abs() };
            let nd = d + weight;
            if nd < dist.get(v).copied().unwrap_or(f64::INFINITY) {
                dist[v] = nd;
                prev[v] = u;
                heap.push(HeapItem { dist: nd, node: v });
            }
        }
    }
    (dist, prev)
}

impl Session {
    /// `plot(G, Name, Value)`: nodes laid out automatically (layered for a
    /// directed acyclic graph, force-directed otherwise) or by 'Layout'
    /// ('force', 'layered', 'circle'), or at 'XData'/'YData'; labelled by
    /// name or number. Takes 'NodeLabel', 'EdgeLabel' (one per edge, in the
    /// order of `G.Edges`), 'NodeColor' and 'EdgeColor'; line width, marker
    /// and font size options are accepted and ignored.
    pub(super) fn plot_graph_object(&mut self, o: &MObject, opts: &[Value]) -> Result<Option<Value>, LangError> {
        let (a, names, directed) = graph_parts(&Value::Object(o.clone()))?;
        let n = a.rows();
        let (mut x, mut y) = (Vec::new(), Vec::new());
        let mut layout = "auto".to_string();
        // Edges in the order G.Edges lists them: by source, then target
        // (each undirected edge once, self-loops included).
        let nedges =
            (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).filter(|&(i, j)| (directed || j >= i) && a.get(i, j).unwrap_or(0.0) != 0.0).count();
        let texts = |v: &Value, who: &str| -> Result<Vec<String>, LangError> {
            Ok(match v {
                Value::Cell(c) => c
                    .items
                    .iter()
                    .map(|it| match it {
                        Value::Str(t) => t.clone(),
                        other => fmt_value(other, false).to_string().trim().to_string(),
                    })
                    .collect(),
                Value::Str(t) => vec![t.clone()],
                other => other
                    .to_matrix()
                    .map_err(|_| LangError::new(format!("plot: '{who}' takes text or numbers"), 0))?
                    .data()
                    .iter()
                    .map(|&t| matplot::tick_label(t))
                    .collect(),
            })
        };
        let mut labels = names;
        let mut edge_labels: Vec<String> = Vec::new();
        let mut node_colors: Vec<matplot::Rgb> = Vec::new();
        let mut edge_color: Option<matplot::Rgb> = None;
        if !opts.len().is_multiple_of(2) {
            return Err(LangError::new("plot: graph options come in name/value pairs", 0));
        }
        for pair in opts.chunks(2) {
            let key = match &pair[0] {
                Value::Str(k) => k.to_ascii_lowercase(),
                _ => return Err(LangError::new("plot: expected an option name", 0)),
            };
            let val = &pair[1];
            match key.as_str() {
                "nodelabel" => {
                    let l = texts(val, "NodeLabel")?;
                    labels = match l.len() {
                        0 => vec![String::new(); n],
                        k if k == n => l,
                        _ => return Err(LangError::new("plot: 'NodeLabel' needs one label per node", 0)),
                    };
                }
                "edgelabel" => {
                    edge_labels = texts(val, "EdgeLabel")?;
                    if !edge_labels.is_empty() && edge_labels.len() != nedges {
                        return Err(LangError::new(format!("plot: 'EdgeLabel' needs one label per edge ({nedges})"), 0));
                    }
                }
                "xdata" | "ydata" => {
                    let m = val.to_matrix()?;
                    if m.numel() != n {
                        return Err(LangError::new(
                            format!("plot: '{}' needs one value per node", if key == "xdata" { "XData" } else { "YData" }),
                            0,
                        ));
                    }
                    if key == "xdata" {
                        x = m.data().to_vec();
                    } else {
                        y = m.data().to_vec();
                    }
                }
                "nodecolor" => {
                    let m = match val {
                        Value::Str(_) => None,
                        other => Some(other.to_matrix()?),
                    };
                    node_colors = match m {
                        Some(m) if m.cols() == 3 && m.rows() == n && n > 1 => (0..n)
                            .map(|r| {
                                color_value(&Value::Mat(Matrix::row_vector((0..3).map(|c| m.get(r, c).unwrap_or(0.0)).collect())), "plot")
                                    .map(|c| c.unwrap_or(matplot::Rgb(255, 255, 255)))
                            })
                            .collect::<Result<_, _>>()?,
                        _ => vec![color_value(val, "plot")?.unwrap_or(matplot::Rgb(255, 255, 255)); n],
                    };
                }
                "edgecolor" => edge_color = Some(color_value(val, "plot")?.unwrap_or(matplot::Rgb(255, 255, 255))),
                "layout" => match val {
                    Value::Str(t) if matches!(t.to_ascii_lowercase().as_str(), "auto" | "circle" | "force" | "layered") => {
                        layout = t.to_ascii_lowercase()
                    }
                    _ => return Err(LangError::new("plot: graph layouts are 'auto', 'force', 'layered' and 'circle'", 0)),
                },
                "linewidth" | "markersize" | "arrowsize" | "edgealpha" | "nodefontsize" | "edgefontsize" | "marker" | "linestyle"
                | "arrowposition" => {}
                other => return Err(LangError::new(format!("plot: unknown graph option '{other}'"), 0)),
            }
        }
        // Positions not given come from the layout.
        if x.is_empty() || y.is_empty() {
            let (lx, ly) = match layout.as_str() {
                "circle" => layout_circle(n),
                "layered" => layout_layered(&a, directed),
                "force" => layout_force(&a),
                _ if directed && is_acyclic(&a) => layout_layered(&a, directed),
                _ => layout_force(&a),
            };
            if x.is_empty() {
                x = lx;
            }
            if y.is_empty() {
                y = ly;
            }
        }
        if !self.figure_mut().hold {
            self.figure_mut().series.clear();
        }
        // Every node and edge in the first default colour, as MATLAB's
        // graph plot draws them; edge labels follow the node labels.
        labels.resize(n, String::new());
        labels.extend(edge_labels);
        self.figure_mut().push_graph(x, y, a.data().to_vec(), labels, directed, node_colors);
        if let (Some(c), Some(s)) = (edge_color, self.figure_mut().series.last_mut()) {
            s.spec.color = Some(c);
        }
        Ok(Some(Value::Num(self.cur_fig as f64)))
    }

    pub(super) fn graph_builtin(&mut self, name: &str, argv: Vec<Value>, nout: usize) -> Result<Vec<Value>, LangError> {
        match name {
            "graph" | "digraph" => {
                let directed = name == "digraph";
                let selfloops = argv.iter().any(|v| matches!(v, Value::Str(s) if s.eq_ignore_ascii_case("omitselfloops")));
                let first_matrix = argv.first().and_then(|v| v.to_numeric().ok());
                let names_after_adjacency = matches!(argv.get(1), Some(Value::Str(_)) | Some(Value::Cell(_)))
                    && !matches!(argv.get(1), Some(Value::Str(s)) if s.eq_ignore_ascii_case("omitselfloops"));
                let option_after_adjacency = matches!(argv.get(1), Some(Value::Str(s)) if s.eq_ignore_ascii_case("omitselfloops"));
                let adjacency_mode = first_matrix.as_ref().is_some_and(|m| m.rows() == m.cols())
                    && (argv.len() == 1 || names_after_adjacency || option_after_adjacency);
                let mut end_names: Option<Vec<String>> = None;
                let (mut a, names_at) = if adjacency_mode {
                    let m = first_matrix.ok_or_else(|| LangError::new(format!("{name}: adjacency matrix must be square"), 0))?;
                    (m, if names_after_adjacency { 1 } else { usize::MAX })
                } else {
                    // End points by name: the nodes are the names in order
                    // of first appearance (sources, then targets).
                    let (s, t) = match (name_list(argv.first()), name_list(argv.get(1))) {
                        (Some(sn), Some(tn)) => {
                            let mut order: Vec<String> = Vec::new();
                            for nm in sn.iter().chain(&tn) {
                                if !order.contains(nm) {
                                    order.push(nm.clone());
                                }
                            }
                            let idx = |v: &[String]| {
                                v.iter().map(|nm| order.iter().position(|o| o == nm).map_or(0.0, |p| (p + 1) as f64)).collect::<Vec<f64>>()
                            };
                            let st = (idx(&sn), idx(&tn));
                            end_names = Some(order);
                            st
                        }
                        _ => (vector_arg(argv.first(), "s")?, vector_arg(argv.get(1), "t")?),
                    };
                    let weights = argv.get(2).and_then(|v| v.to_numeric().ok()).map(|m| m.data().to_vec());
                    let (mut a, _) = adjacency_from_edges(&s, &t, weights.as_deref())?;
                    if !directed {
                        let n = a.rows();
                        for i in 0..n {
                            for j in 0..n {
                                if a.get(i, j).unwrap_or(0.0) != 0.0 {
                                    let _ = a.set(j, i, a.get(i, j).unwrap_or(0.0));
                                }
                            }
                        }
                    }
                    let is_option = |v: Option<&Value>| matches!(v, Some(Value::Str(s)) if s.eq_ignore_ascii_case("omitselfloops"));
                    let name_index = if weights.is_some() {
                        if matches!(argv.get(3), Some(Value::Str(_)) | Some(Value::Cell(_))) && !is_option(argv.get(3)) {
                            3
                        } else {
                            usize::MAX
                        }
                    } else if matches!(argv.get(2), Some(Value::Str(_)) | Some(Value::Cell(_))) && !is_option(argv.get(2)) {
                        2
                    } else {
                        usize::MAX
                    };
                    (a, name_index)
                };
                if selfloops {
                    for i in 0..a.rows() {
                        let _ = a.set(i, i, 0.0);
                    }
                }
                if !directed {
                    let n = a.rows();
                    for i in 0..n {
                        for j in 0..n {
                            if a.get(i, j).unwrap_or(0.0) != 0.0 {
                                let _ = a.set(j, i, a.get(i, j).unwrap_or(0.0));
                            }
                        }
                    }
                }
                // An adjacency matrix and an explicit weight vector both
                // give weighted edges; bare s/t lists do not.
                let weighted = adjacency_mode || argv.get(2).is_some_and(|v| matches!(v, Value::Mat(_) | Value::Num(_)));
                let named = names_at != usize::MAX || end_names.is_some();
                let names = match end_names {
                    Some(n) => n,
                    None => node_names(argv.get(names_at), a.rows())?,
                };
                Ok(vec![make_graph(a, names, GraphKind { directed, weighted, named })?])
            }
            "numnodes" | "numedges" | "degree" | "conncomp" | "neighbors" | "shortestpath" | "distances" | "bfsearch" | "dfsearch" | "adjacency"
            | "incidence" | "indegree" | "outdegree" | "successors" | "predecessors" => {
                let (a, names, directed) = graph_parts(argv.first().ok_or_else(|| LangError::new(format!("{name} needs a graph"), 0))?)?;
                let n = a.rows();
                match name {
                    "numnodes" => Ok(vec![Value::Num(n as f64)]),
                    "numedges" => {
                        let mut count = 0usize;
                        for i in 0..n {
                            for j in 0..n {
                                if a.get(i, j).unwrap_or(0.0) != 0.0 && (directed || j >= i) {
                                    count += 1;
                                }
                            }
                        }
                        Ok(vec![Value::Num(count as f64)])
                    }
                    "degree" => Ok(vec![Value::Mat(Matrix::col_vector(degree(&a, directed)))]),
                    "indegree" | "outdegree" | "successors" | "predecessors" if !directed => {
                        Err(LangError::new(format!("{name} needs a digraph; use degree or neighbors for a graph"), 0))
                    }
                    "indegree" | "outdegree" => {
                        // Edges into (or out of) each node, a column; or for
                        // the nodes asked about.
                        let incoming = name == "indegree";
                        let count = |u: usize| -> f64 {
                            (0..n).filter(|&v| if incoming { a.get(v, u) } else { a.get(u, v) }.unwrap_or(0.0) != 0.0).count() as f64
                        };
                        let ids: Vec<usize> = match argv.get(1) {
                            None => (0..n).collect(),
                            Some(Value::Cell(c)) => c.items.iter().map(|v| node_arg(Some(v), &names, name).map(|x| x.0)).collect::<Result<_, _>>()?,
                            Some(Value::Str(_)) => vec![node_arg(argv.get(1), &names, name)?.0],
                            Some(v) => v
                                .to_numeric()?
                                .data()
                                .iter()
                                .map(|&k| node_arg(Some(&Value::Num(k)), &names, name).map(|x| x.0))
                                .collect::<Result<_, _>>()?,
                        };
                        Ok(vec![Value::Mat(Matrix::col_vector(ids.iter().map(|&u| count(u)).collect()))])
                    }
                    "successors" | "predecessors" => {
                        // Nodes an edge leads to (or comes from), a column in
                        // node order.
                        let (u, by_name) = node_arg(argv.get(1), &names, name)?;
                        let after = name == "successors";
                        let ids: Vec<usize> = (0..n).filter(|&v| if after { a.get(u, v) } else { a.get(v, u) }.unwrap_or(0.0) != 0.0).collect();
                        Ok(vec![nodes_out(&ids, &names, by_name, true)])
                    }
                    "adjacency" => Ok(vec![Value::Mat(a)]),
                    "incidence" => {
                        let mut edges = Vec::new();
                        for i in 0..n {
                            for j in 0..n {
                                if a.get(i, j).unwrap_or(0.0) != 0.0 && (directed || j >= i) {
                                    edges.push((i, j));
                                }
                            }
                        }
                        let mut out = Matrix::zeros(n, edges.len());
                        for (e, (i, j)) in edges.iter().enumerate() {
                            if directed {
                                let _ = out.set(*i, e, -1.0);
                                let _ = out.set(*j, e, 1.0);
                            } else {
                                let _ = out.set(*i, e, 1.0);
                                if i != j {
                                    let _ = out.set(*j, e, 1.0);
                                }
                            }
                        }
                        Ok(vec![Value::Mat(out)])
                    }
                    "conncomp" => {
                        // A row of component numbers and a row of component
                        // sizes. Digraphs use strong components unless
                        // 'Type', 'weak' is given.
                        let weak = argv.windows(2).any(|w| {
                            matches!(&w[0], Value::Str(k) if k.eq_ignore_ascii_case("type"))
                                && matches!(&w[1], Value::Str(t) if t.eq_ignore_ascii_case("weak"))
                        });
                        let labels = if directed && !weak { strong_components(&a) } else { weak_components(&a) };
                        let k = labels.iter().copied().max().unwrap_or(0);
                        let mut sizes = vec![0.0; k];
                        for &l in &labels {
                            if let Some(slot) = sizes.get_mut(l.wrapping_sub(1)) {
                                *slot += 1.0;
                            }
                        }
                        Ok(vec![
                            Value::Mat(Matrix::row_vector(labels.into_iter().map(|v| v as f64).collect())),
                            Value::Mat(Matrix::row_vector(sizes)),
                        ])
                    }
                    "neighbors" => {
                        // A column of neighbouring nodes (successors and
                        // predecessors for a digraph), in node order.
                        let (u, by_name) = node_arg(argv.get(1), &names, "neighbors")?;
                        let ids: Vec<usize> = (0..n).filter(|&v| a.get(u, v).unwrap_or(0.0) != 0.0 || a.get(v, u).unwrap_or(0.0) != 0.0).collect();
                        Ok(vec![nodes_out(&ids, &names, by_name, true)])
                    }
                    "shortestpath" => {
                        let (src, by_name) = node_arg(argv.get(1), &names, "shortestpath")?;
                        let (target, _) = node_arg(argv.get(2), &names, "shortestpath")?;
                        let (dist, prev) = dijkstra(&a, src, directed);
                        let d = dist.get(target).copied().unwrap_or(f64::INFINITY);
                        if !d.is_finite() {
                            return Ok(vec![nodes_out(&[], &names, by_name, false), Value::Num(f64::INFINITY)]);
                        }
                        let mut path = Vec::new();
                        let mut cur = target;
                        while cur != usize::MAX {
                            path.push(cur);
                            if cur == src {
                                break;
                            }
                            cur = prev.get(cur).copied().unwrap_or(usize::MAX);
                        }
                        path.reverse();
                        Ok(vec![nodes_out(&path, &names, by_name, false), Value::Num(d)])
                    }
                    "distances" => {
                        let s = match argv.get(1) {
                            Some(v) => node_arg(Some(v), &names, "distances")?.0 + 1,
                            None => 0,
                        };
                        if s == 0 {
                            let mut out = Matrix::zeros(n, n);
                            for i in 0..n {
                                let (d, _) = dijkstra(&a, i, directed);
                                for j in 0..n {
                                    let _ = out.set(i, j, d.get(j).copied().unwrap_or(f64::INFINITY));
                                }
                            }
                            Ok(vec![Value::Mat(out)])
                        } else {
                            if s > n {
                                return Err(LangError::new("distances: source out of range", 0));
                            }
                            let (d, _) = dijkstra(&a, s - 1, directed);
                            Ok(vec![Value::Mat(Matrix::row_vector(d))])
                        }
                    }
                    "bfsearch" | "dfsearch" => {
                        let (s0, by_name) = match argv.get(1) {
                            Some(v) => node_arg(Some(v), &names, name)?,
                            None => (0, false),
                        };
                        let s = s0 + 1;
                        if n == 0 {
                            return Err(LangError::new("search: the graph has no nodes", 0));
                        }
                        let mut seen = vec![false; n];
                        let mut order = Vec::new();
                        if name == "bfsearch" {
                            let mut q = VecDeque::new();
                            q.push_back(s - 1);
                            seen[s - 1] = true;
                            while let Some(u) = q.pop_front() {
                                order.push((u + 1) as f64);
                                for (v, seen_v) in seen.iter_mut().enumerate() {
                                    if !*seen_v && (a.get(u, v).unwrap_or(0.0) != 0.0 || (!directed && a.get(v, u).unwrap_or(0.0) != 0.0)) {
                                        *seen_v = true;
                                        q.push_back(v);
                                    }
                                }
                            }
                        } else {
                            fn dfs(u: usize, a: &Matrix, directed: bool, seen: &mut [bool], order: &mut Vec<f64>) {
                                seen[u] = true;
                                order.push((u + 1) as f64);
                                for v in 0..a.rows() {
                                    if !seen[v] && (a.get(u, v).unwrap_or(0.0) != 0.0 || (!directed && a.get(v, u).unwrap_or(0.0) != 0.0)) {
                                        dfs(v, a, directed, seen, order);
                                    }
                                }
                            }
                            dfs(s - 1, &a, directed, &mut seen, &mut order);
                        }
                        let _ = nout;
                        // A column of the nodes in visit order.
                        let ids: Vec<usize> = order.iter().map(|&k| k as usize - 1).collect();
                        Ok(vec![nodes_out(&ids, &names, by_name, true)])
                    }
                    _ => Err(LangError::new(format!("{name}: unsupported graph operation"), 0)),
                }
            }
            "gplot" => {
                let a = argv.first().ok_or_else(|| LangError::new("gplot needs an adjacency matrix", 0))?.to_numeric()?;
                let xy = argv.get(1).ok_or_else(|| LangError::new("gplot needs node coordinates", 0))?.to_numeric()?;
                if xy.rows() < a.rows() || xy.cols() < 2 {
                    return Err(LangError::new("gplot: XY must be an n-by-2 matrix", 0));
                }
                // One line segment per nonzero of A, NaN-separated, as
                // MATLAB's gplot draws it: lines only, no node markers.
                let (mut gx, mut gy) = (Vec::new(), Vec::new());
                for j in 0..a.cols() {
                    for i in 0..a.rows() {
                        if a.get(i, j).unwrap_or(0.0) != 0.0 {
                            gx.extend([xy.get(i, 0).unwrap_or(0.0), xy.get(j, 0).unwrap_or(0.0), f64::NAN]);
                            gy.extend([xy.get(i, 1).unwrap_or(0.0), xy.get(j, 1).unwrap_or(0.0), f64::NAN]);
                        }
                    }
                }
                if nout >= 2 {
                    // `[X, Y] = gplot(A, xy)` returns the segments unplotted.
                    return Ok(vec![Value::Mat(Matrix::col_vector(gx)), Value::Mat(Matrix::col_vector(gy))]);
                }
                let spec = match argv.get(2) {
                    Some(Value::Str(s)) => matplot::LineSpec::parse(s),
                    _ => matplot::LineSpec::new(),
                };
                if !self.figure_mut().hold {
                    self.figure_mut().reset_axes();
                }
                self.figure_mut().push(matplot::SeriesKind::Line, gx, gy, spec);
                Ok(vec![Value::Num(self.cur_fig as f64)])
            }
            "isgraph" => {
                let ok = matches!(argv.first(), Some(Value::Object(o)) if o.class_name == "graph" || o.class_name == "digraph");
                Ok(vec![Value::Num(ok as u8 as f64)])
            }
            _ => Err(LangError::new(format!("{name}: not a graph builtin"), 0)),
        }
    }
}

/// Nodes evenly on the unit circle, counter-clockwise from (1, 0).
fn layout_circle(n: usize) -> (Vec<f64>, Vec<f64>) {
    (0..n).map(|i| std::f64::consts::TAU * i as f64 / n.max(1) as f64).map(|t| (t.cos(), t.sin())).unzip()
}

/// Each node's neighbours, ignoring direction, weights and self-loops.
fn undirected_neighbours(a: &Matrix) -> Vec<Vec<usize>> {
    let n = a.rows();
    (0..n).map(|i| (0..n).filter(|&j| j != i && (a.get(i, j).unwrap_or(0.0) != 0.0 || a.get(j, i).unwrap_or(0.0) != 0.0)).collect()).collect()
}

/// A spectral starting layout: the two lowest non-trivial eigenvectors of
/// the graph Laplacian, which lay out meshes and rings without folds.
/// Up to 200 nodes; `None` when the graph gives no two such vectors.
fn spectral_start(nb: &[Vec<usize>]) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = nb.len();
    if !(3..=200).contains(&n) {
        return None;
    }
    let mut lap = Matrix::zeros(n, n);
    for (i, row) in nb.iter().enumerate() {
        let _ = lap.set(i, i, row.len() as f64);
        for &j in row {
            let _ = lap.set(i, j, -1.0);
        }
    }
    let (vals, vecs) = matcore::eig_symmetric(&lap).ok()?;
    let mut cols = (0..n).filter(|&k| vals[k] > 1e-9);
    let (c1, c2) = (cols.next()?, cols.next()?);
    let column = |c: usize| {
        let v: Vec<f64> = (0..n).map(|r| vecs.get(r, c).unwrap_or(0.0)).collect();
        let m = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        (m > 1e-12).then(|| v.iter().map(|x| x / m).collect::<Vec<f64>>())
    };
    Some((column(c1)?, column(c2)?))
}

/// Force-directed layout (Fruchterman-Reingold): connected nodes pull
/// together, all nodes push apart, a weak pull to the centre keeps
/// separate components near. Deterministic: starts from the spectral
/// layout (or the circle) and cools step by step.
fn layout_force(a: &Matrix) -> (Vec<f64>, Vec<f64>) {
    let n = a.rows();
    let nb = undirected_neighbours(a);
    let (mut x, mut y) = spectral_start(&nb).unwrap_or_else(|| layout_circle(n));
    if n < 2 {
        return (x, y);
    }
    let k = (1.0 / n as f64).sqrt();
    let iters = if n > 400 { 60 } else { 300 };
    for it in 0..iters {
        let temp = 0.1 * (1.0 - it as f64 / iters as f64) + 1e-3;
        let (mut dx, mut dy) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            for j in i + 1..n {
                let (ex, ey) = (x[i] - x[j], y[i] - y[j]);
                let f = k * k / (ex * ex + ey * ey).max(1e-9);
                dx[i] += ex * f;
                dy[i] += ey * f;
                dx[j] -= ex * f;
                dy[j] -= ey * f;
            }
            for &j in nb[i].iter().filter(|&&j| j > i) {
                let (ex, ey) = (x[i] - x[j], y[i] - y[j]);
                let f = (ex * ex + ey * ey).sqrt() / k;
                dx[i] -= ex * f;
                dy[i] -= ey * f;
                dx[j] += ex * f;
                dy[j] += ey * f;
            }
            dx[i] -= x[i] * k;
            dy[i] -= y[i] * k;
        }
        for i in 0..n {
            let len = (dx[i] * dx[i] + dy[i] * dy[i]).sqrt();
            if len > 0.0 {
                let step = len.min(temp) / len;
                x[i] += dx[i] * step;
                y[i] += dy[i] * step;
            }
        }
    }
    (x, y)
}

/// Whether a directed graph has no cycles (self-loops aside).
fn is_acyclic(a: &Matrix) -> bool {
    let n = a.rows();
    let edge = |i: usize, j: usize| i != j && a.get(i, j).unwrap_or(0.0) != 0.0;
    let mut indeg: Vec<usize> = (0..n).map(|j| (0..n).filter(|&i| edge(i, j)).count()).collect();
    let mut queue: Vec<usize> = (0..n).filter(|&v| indeg[v] == 0).collect();
    let mut seen = 0;
    while let Some(v) = queue.pop() {
        seen += 1;
        for (j, d) in indeg.iter_mut().enumerate() {
            if edge(v, j) {
                *d -= 1;
                if *d == 0 {
                    queue.push(j);
                }
            }
        }
    }
    seen == n
}

/// Layered layout: sources on top and each node one layer below its
/// furthest predecessor (directed; edges closing a cycle are set aside),
/// or by distance from the lowest-numbered node of its component
/// (undirected). Within a layer, nodes move toward the mean position of
/// their neighbours in the layer above, then below, a few times over.
fn layout_layered(a: &Matrix, directed: bool) -> (Vec<f64>, Vec<f64>) {
    let n = a.rows();
    let nb = undirected_neighbours(a);
    let mut layer = vec![0usize; n];
    if directed {
        // Depth-first search marks the edges that close cycles.
        let mut state = vec![0u8; n];
        let mut keep = vec![Vec::new(); n];
        for root in 0..n {
            if state[root] != 0 {
                continue;
            }
            let mut stack = vec![(root, 0usize)];
            state[root] = 1;
            while let Some(&mut (v, ref mut next)) = stack.last_mut() {
                let mut pushed = false;
                while *next < n {
                    let j = *next;
                    *next += 1;
                    if j == v || a.get(v, j).unwrap_or(0.0) == 0.0 {
                        continue;
                    }
                    if state[j] == 1 {
                        continue; // closes a cycle
                    }
                    keep[v].push(j);
                    if state[j] == 0 {
                        state[j] = 1;
                        stack.push((j, 0));
                        pushed = true;
                        break;
                    }
                }
                if !pushed {
                    state[v] = 2;
                    stack.pop();
                }
            }
        }
        // Longest path over the kept edges, in topological order.
        let mut indeg = vec![0usize; n];
        for &j in keep.iter().flatten() {
            indeg[j] += 1;
        }
        let mut queue: std::collections::VecDeque<usize> = (0..n).filter(|&v| indeg[v] == 0).collect();
        while let Some(v) = queue.pop_front() {
            for &j in &keep[v] {
                layer[j] = layer[j].max(layer[v] + 1);
                indeg[j] -= 1;
                if indeg[j] == 0 {
                    queue.push_back(j);
                }
            }
        }
    } else {
        let mut seen = vec![false; n];
        for root in 0..n {
            if seen[root] {
                continue;
            }
            seen[root] = true;
            let mut queue = std::collections::VecDeque::from([root]);
            while let Some(v) = queue.pop_front() {
                for &j in &nb[v] {
                    if !seen[j] {
                        seen[j] = true;
                        layer[j] = layer[v] + 1;
                        queue.push_back(j);
                    }
                }
            }
        }
    }
    let depth = layer.iter().copied().max().map_or(0, |m| m + 1);
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); depth];
    for v in 0..n {
        rows[layer[v]].push(v);
    }
    let mut pos = vec![0.0; n];
    let place = |rows: &Vec<Vec<usize>>, pos: &mut Vec<f64>| {
        for row in rows {
            for (k, &v) in row.iter().enumerate() {
                pos[v] = k as f64;
            }
        }
    };
    place(&rows, &mut pos);
    for _ in 0..4 {
        for (down, range) in [(true, (1..depth).collect::<Vec<_>>()), (false, (0..depth.saturating_sub(1)).rev().collect())] {
            for l in range {
                let other = if down { l - 1 } else { l + 1 };
                let mut keyed: Vec<(f64, usize)> = rows[l]
                    .iter()
                    .map(|&v| {
                        let near: Vec<f64> = nb[v].iter().filter(|&&j| layer[j] == other).map(|&j| pos[j]).collect();
                        (if near.is_empty() { pos[v] } else { near.iter().sum::<f64>() / near.len() as f64 }, v)
                    })
                    .collect();
                keyed.sort_by(|p, q| p.0.total_cmp(&q.0));
                rows[l] = keyed.into_iter().map(|(_, v)| v).collect();
                place(&rows, &mut pos);
            }
        }
    }
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for (l, row) in rows.iter().enumerate() {
        let half = (row.len() as f64 - 1.0) / 2.0;
        for (k, &v) in row.iter().enumerate() {
            x[v] = k as f64 - half;
            y[v] = -(l as f64);
        }
    }
    (x, y)
}
