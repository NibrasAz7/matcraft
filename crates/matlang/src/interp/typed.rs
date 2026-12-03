//! MATLAB's integer and logical classes.
//!
//! An integer or logical array is a [`Typed`] value: the class plus its
//! numbers held as `f64`, exact for every integer up to 2^53 (`int64` and
//! `uint64` values beyond that round). Built-in functions receive these
//! arguments as plain doubles (`Session::eval_args` converts them and
//! notes their classes), so every numeric function works on them. The
//! classes come back through:
//!
//! - operators ([`Session::typed_binary`]): integer arithmetic is done in
//!   double, then rounded and saturated to the class; comparisons and
//!   `&`, `|`, `~` give logical;
//! - indexing, indexed assignment and concatenation, which keep or
//!   convert the class;
//! - [`retag`]: functions that keep their argument's class (`abs`, `sum`,
//!   `max`, `reshape`, `sort`, ...) or return logical (`isnan`, `any`,
//!   `strcmp`, ...) get it back on their first output.

use super::*;

/// An integer class, or logical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumClass {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Logical,
}

impl NumClass {
    pub const ALL: [NumClass; 9] = [
        NumClass::Int8,
        NumClass::UInt8,
        NumClass::Int16,
        NumClass::UInt16,
        NumClass::Int32,
        NumClass::UInt32,
        NumClass::Int64,
        NumClass::UInt64,
        NumClass::Logical,
    ];

    /// The class name `class` reports.
    pub fn name(self) -> &'static str {
        match self {
            NumClass::Int8 => "int8",
            NumClass::UInt8 => "uint8",
            NumClass::Int16 => "int16",
            NumClass::UInt16 => "uint16",
            NumClass::Int32 => "int32",
            NumClass::UInt32 => "uint32",
            NumClass::Int64 => "int64",
            NumClass::UInt64 => "uint64",
            NumClass::Logical => "logical",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        NumClass::ALL.into_iter().find(|c| c.name() == s)
    }

    pub fn is_int(self) -> bool {
        self != NumClass::Logical
    }

    /// `intmin` and `intmax` (0 and 1 for logical).
    pub fn range(self) -> (f64, f64) {
        match self {
            NumClass::Int8 => (i8::MIN as f64, i8::MAX as f64),
            NumClass::UInt8 => (0.0, u8::MAX as f64),
            NumClass::Int16 => (i16::MIN as f64, i16::MAX as f64),
            NumClass::UInt16 => (0.0, u16::MAX as f64),
            NumClass::Int32 => (i32::MIN as f64, i32::MAX as f64),
            NumClass::UInt32 => (0.0, u32::MAX as f64),
            NumClass::Int64 => (i64::MIN as f64, i64::MAX as f64),
            NumClass::UInt64 => (0.0, u64::MAX as f64),
            NumClass::Logical => (0.0, 1.0),
        }
    }

    /// A double as this class: integers round half away from zero and
    /// saturate at the class limits (NaN becomes 0); logical is "nonzero"
    /// (NaN cannot be converted).
    pub fn convert(self, x: f64) -> Result<f64, LangError> {
        if self == NumClass::Logical {
            if x.is_nan() {
                return Err(LangError::new("NaN's cannot be converted to logicals.", 0));
            }
            return Ok(if x != 0.0 { 1.0 } else { 0.0 });
        }
        let (lo, hi) = self.range();
        Ok(if x.is_nan() { 0.0 } else { x.round().clamp(lo, hi) })
    }
}

/// An integer or logical array.
#[derive(Debug, Clone, PartialEq)]
pub struct Typed {
    pub class: NumClass,
    pub m: Matrix,
}

impl Typed {
    /// `m` converted into `class`.
    pub fn convert(class: NumClass, m: &Matrix) -> Result<Typed, LangError> {
        let data = m.data().iter().map(|&x| class.convert(x)).collect::<Result<Vec<f64>, _>>()?;
        Ok(Typed { class, m: Matrix::from_col_major_nd(m.dims(), data).map_err(lang)? })
    }

    /// A scalar of `class` (already in range).
    pub fn scalar(class: NumClass, x: f64) -> Value {
        Value::Typed(Typed { class, m: Matrix::scalar(x) })
    }
}

/// The class of an integer or logical value.
pub fn class_of(v: &Value) -> Option<NumClass> {
    match v {
        Value::Typed(t) => Some(t.class),
        _ => None,
    }
}

/// An integer or logical value as a plain double; anything else unchanged.
pub fn strip(v: Value) -> Value {
    match v {
        Value::Typed(t) => mat_or_num(t.m),
        other => other,
    }
}

/// Numbers or chars converted into `class`.
pub fn to_class(class: NumClass, v: &Value) -> Result<Value, LangError> {
    let m = match v {
        Value::Cplx(c) => c.real_if_real().ok_or_else(|| LangError::new(format!("complex values cannot be converted to {}", class.name()), 0))?,
        other => other.to_numeric()?,
    };
    Ok(Value::Typed(Typed::convert(class, &m)?))
}

/// A 0/1 numeric result as logical; anything else unchanged.
pub fn as_logical(v: Value) -> Value {
    match v {
        Value::Num(x) if x == 0.0 || x == 1.0 => Typed::scalar(NumClass::Logical, x),
        Value::Mat(m) if m.data().iter().all(|&x| x == 0.0 || x == 1.0) => Value::Typed(Typed { class: NumClass::Logical, m }),
        other => other,
    }
}

pub fn logical_scalar(b: bool) -> Value {
    Typed::scalar(NumClass::Logical, if b { 1.0 } else { 0.0 })
}

/// `v` given `class` when there is one (a numeric result of an indexing
/// or reshaping step on an integer or logical array).
pub fn keep_class(class: Option<NumClass>, v: Value) -> Value {
    match (class, v) {
        (Some(class), Value::Num(x)) => Typed::scalar(class, x),
        (Some(class), Value::Mat(m)) => Value::Typed(Typed { class, m }),
        (_, v) => v,
    }
}

/// The class of a concatenation `[a, b, ...]`: the leftmost integer class;
/// logical when every nonempty part is logical; otherwise none (double, or
/// char when a char is involved, which the plain concatenation decides).
pub fn concat_class(parts: &[&Value]) -> Option<NumClass> {
    let nonempty = || parts.iter().filter(|v| v.to_numeric().map(|m| m.numel() > 0).unwrap_or(true));
    if parts.iter().any(|v| matches!(v, Value::Str(_))) {
        return None;
    }
    if let Some(c) = parts.iter().filter_map(|v| class_of(v)).find(|c| c.is_int()) {
        return Some(c);
    }
    let mut any = false;
    for v in nonempty() {
        if class_of(v) != Some(NumClass::Logical) {
            return None;
        }
        any = true;
    }
    any.then_some(NumClass::Logical)
}

/// Functions whose first output is logical (when it holds only 0 and 1).
fn returns_logical(name: &str) -> bool {
    name.starts_with("is")
        || matches!(
            name,
            "any"
                | "all"
                | "xor"
                | "not"
                | "and"
                | "or"
                | "eq"
                | "ne"
                | "lt"
                | "le"
                | "gt"
                | "ge"
                | "strcmp"
                | "strcmpi"
                | "strncmp"
                | "strncmpi"
                | "contains"
                | "startsWith"
                | "endsWith"
                | "matches"
                | "inpolygon"
                | "imbinarize"
                | "edge"
                | "signbit"
        )
}

/// Functions whose first output keeps the class of an integer argument.
fn keeps_int(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "sign"
            | "round"
            | "floor"
            | "ceil"
            | "fix"
            | "max"
            | "min"
            | "cummax"
            | "cummin"
            | "sum"
            | "prod"
            | "cumsum"
            | "cumprod"
            | "diff"
            | "mod"
            | "rem"
            | "bitand"
            | "bitor"
            | "bitxor"
            | "bitshift"
            | "bitcmp"
            | "rgb2gray"
            | "imresize"
            | "imrotate"
            | "imfilter"
            | "medfilt2"
            | "imadjust"
    )
}

/// Functions whose first output keeps the class of their first argument,
/// integer or logical.
fn keeps_class(name: &str) -> bool {
    matches!(
        name,
        "reshape"
            | "squeeze"
            | "permute"
            | "ipermute"
            | "repmat"
            | "flip"
            | "fliplr"
            | "flipud"
            | "rot90"
            | "circshift"
            | "diag"
            | "tril"
            | "triu"
            | "sort"
            | "sortrows"
            | "unique"
            | "transpose"
            | "ctranspose"
            | "imcrop"
            | "imdilate"
            | "imerode"
            | "imopen"
            | "imclose"
            | "padarray"
    )
}

/// Give a built-in function's first output the class its arguments call
/// for: `classes` holds each argument's class (`None` for double and
/// everything else).
pub fn retag(name: &str, classes: &[Option<NumClass>], outs: &mut [Value]) -> Result<(), LangError> {
    let Some(first) = outs.first_mut() else { return Ok(()) };
    if !matches!(first, Value::Num(_) | Value::Mat(_)) {
        return Ok(());
    }
    let class = if returns_logical(name) {
        *first = as_logical(std::mem::replace(first, Value::Num(0.0)));
        return Ok(());
    } else if keeps_int(name) {
        classes.iter().flatten().copied().find(|c| c.is_int())
    } else if keeps_class(name) {
        classes.first().copied().flatten()
    } else if matches!(name, "horzcat" | "vertcat" | "cat") {
        // `cat(dim, ...)`: the dimension is not a part.
        let parts = if name == "cat" { classes.get(1..).unwrap_or(&[]) } else { classes };
        parts
            .iter()
            .flatten()
            .copied()
            .find(|c| c.is_int())
            .or_else(|| (!parts.is_empty() && parts.iter().all(|c| *c == Some(NumClass::Logical))).then_some(NumClass::Logical))
    } else {
        None
    };
    if let Some(class) = class {
        let m = first.to_matrix()?;
        *first = Value::Typed(Typed::convert(class, &m)?);
    }
    Ok(())
}

/// The class of `target` after `target(i) = v`: the target's own class;
/// an integer value turns a double target into its class; a new or empty
/// target takes the value's class.
pub fn assign_class(target: Option<&Value>, v: &Value) -> Option<NumClass> {
    match (target.and_then(class_of), class_of(v)) {
        (Some(c), _) => Some(c),
        (None, Some(r)) if r.is_int() => Some(r),
        (None, Some(r)) => {
            let empty = target.is_none_or(|t| matches!(t, Value::Mat(m) if m.numel() == 0));
            empty.then_some(r)
        }
        _ => None,
    }
}

/// One element as display text. `int64`/`uint64` limits print exactly
/// (doubles hold them only approximately).
fn int_text(class: NumClass, x: f64) -> String {
    match class {
        NumClass::Int64 if x >= i64::MAX as f64 => i64::MAX.to_string(),
        NumClass::UInt64 if x >= u64::MAX as f64 => u64::MAX.to_string(),
        _ => format!("{x:.0}"),
    }
}

/// The numbers of an integer or logical array in right-aligned columns,
/// one 2-D page at a time (`disp` form, no class line).
pub fn fmt_typed_body(f: &mut fmt::Formatter<'_>, t: &Typed) -> fmt::Result {
    let m = &t.m;
    let text = |x: f64| int_text(t.class, x);
    let width = m.data().iter().map(|&x| text(x).len()).max().unwrap_or(1);
    let (rows, cols) = (m.rows(), m.cols());
    let page = rows * cols;
    let pages = m.numel().checked_div(page).unwrap_or(0);
    let page_dims = m.dims().get(2..).unwrap_or(&[]).to_vec();
    let mut subs = vec![0usize; page_dims.len()];
    for p in 0..pages {
        if !page_dims.is_empty() {
            let idx: Vec<String> = subs.iter().map(|s| (s + 1).to_string()).collect();
            write!(f, "{}(:,:,{}) =\n\n", if p == 0 { "" } else { "\n\n" }, idx.join(","))?;
        }
        for r in 0..rows {
            for c in 0..cols {
                let x = m.get_linear(p * page + r + c * rows).unwrap_or(0.0);
                write!(f, "   {:>width$}", text(x))?;
            }
            if r + 1 < rows {
                writeln!(f)?;
            }
        }
        for (d, s) in subs.iter_mut().enumerate() {
            *s += 1;
            if *s < page_dims[d] {
                break;
            }
            *s = 0;
        }
    }
    Ok(())
}

/// `disp` text of an integer or logical array.
pub fn disp_typed(t: &Typed) -> String {
    struct Body<'a>(&'a Typed);
    impl fmt::Display for Body<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt_typed_body(f, self.0)
        }
    }
    Body(t).to_string()
}

/// Display of an integer or logical value: the class line MATLAB prints
/// (`int8`, `1×3 uint8 row vector`, `2×2 logical array`), then the numbers.
pub fn fmt_typed(f: &mut fmt::Formatter<'_>, t: &Typed) -> fmt::Result {
    let m = &t.m;
    let dims = m.dims();
    let size = dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("×");
    let name = t.class.name();
    if m.numel() == 0 {
        return write!(f, "  {size} empty {name} array");
    }
    if m.numel() == 1 {
        write!(f, "  {name}\n\n")?;
    } else if t.class == NumClass::Logical || dims.len() > 2 {
        write!(f, "  {size} {name} array\n\n")?;
    } else if m.rows() == 1 {
        write!(f, "  {size} {name} row vector\n\n")?;
    } else if m.cols() == 1 {
        write!(f, "  {size} {name} column vector\n\n")?;
    } else {
        write!(f, "  {size} {name} matrix\n\n")?;
    }
    fmt_typed_body(f, t)
}

/// A value in a cell or struct display: `[5]` for a scalar, `1×3 int8`
/// otherwise.
pub fn typed_item(t: &Typed) -> String {
    match t.m.numel() {
        0 => format!("{} {}", dims_text(t.m.dims()), t.class.name()),
        1 => format!("[{}]", int_text(t.class, t.m.get_linear(0).unwrap_or(0.0))),
        _ => format!("{} {}", dims_text(t.m.dims()), t.class.name()),
    }
}

/// One built-in call's argument classes, as `Session::class_frames` keeps
/// them: `Open` until the call's `eval_args` starts, `Claimed` while it
/// evaluates (nested calls leave it alone), then `Filled`.
#[derive(Debug, Clone, PartialEq)]
pub enum ClassFrame {
    Open,
    Claimed,
    Filled(Vec<Option<NumClass>>),
    /// A call that receives its arguments with their classes (`struct`,
    /// `feval`, ... — see [`passes_values`]).
    Keep,
}

/// Built-in functions that store or pass on their arguments, so they get
/// them with their classes: `struct('a', true)` keeps a logical field,
/// `feval(f, int8(1))` hands `f` an int8.
pub fn passes_values(name: &str) -> bool {
    matches!(
        name,
        "struct" | "setfield" | "getfield" | "deal" | "feval" | "builtin" | "arrayfun" | "cellfun" | "num2cell" | "jsonencode" | "cell2struct"
    )
}

/// The class all of `vals` share, if they are integer or logical values of
/// one class.
pub fn common_class(vals: &[Value]) -> Option<NumClass> {
    let first = class_of(vals.first()?)?;
    vals.iter().all(|v| class_of(v) == Some(first)).then_some(first)
}

impl Session {
    /// The classes of the current built-in call's arguments, as its
    /// `eval_args` saw them (empty outside a built-in).
    pub(super) fn arg_classes(&self) -> &[Option<NumClass>] {
        match self.class_frames.last() {
            Some(ClassFrame::Filled(c)) => c,
            _ => &[],
        }
    }

    /// The class of the current built-in call's argument `i`.
    pub(super) fn arg_class(&self, i: usize) -> Option<NumClass> {
        self.arg_classes().get(i).copied().flatten()
    }

    /// Run `f` as a built-in call that sees its arguments with their
    /// classes ([`passes_values`]).
    pub(super) fn with_values_kept<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, LangError>) -> Result<T, LangError> {
        self.class_frames.push(ClassFrame::Keep);
        let r = f(self);
        self.class_frames.pop();
        r
    }

    /// Run `f` as a built-in call: argument classes are recorded in a frame
    /// of their own, and the result gets the classes [`retag`] gives it.
    pub(super) fn with_class_frame<T>(
        &mut self,
        name: &str,
        f: impl FnOnce(&mut Self) -> Result<T, LangError>,
        outs: impl FnOnce(&mut T) -> Option<&mut [Value]>,
    ) -> Result<T, LangError> {
        self.class_frames.push(ClassFrame::Open);
        let r = f(self);
        let classes = match self.class_frames.pop() {
            Some(ClassFrame::Filled(c)) => c,
            _ => Vec::new(),
        };
        let mut r = r?;
        if let Some(o) = outs(&mut r) {
            retag(name, &classes, o)?;
        }
        Ok(r)
    }

    /// A binary operator with an integer or logical operand. Integers mix
    /// with integers of the same class, doubles, logicals and chars, and
    /// the result has the integer class; logicals with anything else give
    /// double. Comparisons and `&`, `|` give logical.
    pub(super) fn typed_binary(&mut self, op: BinOp, a: Value, b: Value) -> Result<Value, LangError> {
        let (ca, cb) = (class_of(&a).filter(|c| c.is_int()), class_of(&b).filter(|c| c.is_int()));
        let int = match (ca, cb) {
            (Some(x), Some(y)) if x != y => {
                return Err(LangError::new("Integers can only be combined with integers of the same class, or scalar doubles.", 0));
            }
            (Some(x), _) | (_, Some(x)) => Some(x),
            _ => None,
        };
        let (a, b) = (strip(a), strip(b));
        if let Some(class) = int {
            if matches!(a, Value::Cplx(_)) || matches!(b, Value::Cplx(_)) {
                return Err(LangError::new("Complex integer arithmetic is not supported.", 0));
            }
            // Matrix products and divisions need a scalar side.
            let scalar = |v: &Value| v.to_numeric().map(|m| m.numel() == 1).unwrap_or(false);
            if matches!(op, BinOp::Mul | BinOp::Div | BinOp::Backslash | BinOp::Pow) && !scalar(&a) && !scalar(&b) {
                let what = match op {
                    BinOp::Mul => "MTIMES (*)",
                    BinOp::Div => "MRDIVIDE (/)",
                    BinOp::Backslash => "MLDIVIDE (\\)",
                    _ => "MPOWER (^)",
                };
                return Err(LangError::new(format!("{what} is not fully supported for integer classes. At least one argument must be scalar."), 0));
            }
            let r = self.binary(op, a, b)?;
            if is_logical_op(op) {
                return Ok(r);
            }
            return to_class(class, &r);
        }
        self.binary(op, a, b)
    }
}

impl Session {
    /// A trailing class name in a constructor call — `zeros(2, 'uint8')`,
    /// `ones(3, 'like', x)` — as an integer or logical class.
    pub(super) fn class_spec(&mut self, args: &[Expr]) -> Result<Option<NumClass>, LangError> {
        for (i, a) in args.iter().enumerate() {
            if let Expr::Str(s) = a {
                let s = s.to_ascii_lowercase();
                if s == "like" {
                    return match args.get(i + 1) {
                        Some(e) => Ok(class_of(&self.eval(e)?)),
                        None => Err(LangError::new("'like' needs a value", 0)),
                    };
                }
                if let Some(c) = NumClass::from_name(&s) {
                    return Ok(Some(c));
                }
            }
        }
        Ok(None)
    }

    /// `intmax`, `intmin`, `flintmax`, `cast`, `idivide`, `im2uint8`.
    pub(super) fn typed_call(&mut self, name: &str, args: &[Expr]) -> Result<Option<Value>, LangError> {
        let v = self.eval_args(args)?;
        let class_arg = |s: &Session, v: &[Value], what: &str| -> Result<NumClass, LangError> {
            match v {
                [] => Ok(NumClass::Int32),
                [Value::Str(s)] => {
                    NumClass::from_name(s).filter(|c| c.is_int()).ok_or_else(|| LangError::new(format!("{what}: '{s}' is not an integer class"), 0))
                }
                [Value::Str(l), _] if l.eq_ignore_ascii_case("like") => {
                    s.arg_class(1).filter(|c| c.is_int()).ok_or_else(|| LangError::new(format!("{what}: 'like' needs an integer value"), 0))
                }
                _ => Err(LangError::new(format!("{what} needs an integer class name"), 0)),
            }
        };
        match name {
            "intmax" | "intmin" => {
                let class = class_arg(self, &v, name)?;
                let (lo, hi) = class.range();
                Ok(Some(Typed::scalar(class, if name == "intmax" { hi } else { lo })))
            }
            "flintmax" => match v.first() {
                None => Ok(Some(Value::Num(2f64.powi(53)))),
                Some(Value::Str(s)) if s == "double" => Ok(Some(Value::Num(2f64.powi(53)))),
                Some(Value::Str(s)) if s == "single" => Ok(Some(Value::Num(2f64.powi(24)))),
                _ => Err(LangError::new("flintmax needs 'double' or 'single'", 0)),
            },
            "cast" => {
                let x = v.first().ok_or_else(|| LangError::new("cast needs a value", 0))?;
                let target = match (v.get(1), v.get(2)) {
                    (Some(Value::Str(l)), Some(p)) if l.eq_ignore_ascii_case("like") => match (self.arg_class(2), p) {
                        (Some(c), _) => c.name().to_string(),
                        (None, Value::Str(_)) => "char".into(),
                        _ => "double".into(),
                    },
                    (Some(Value::Str(s)), None) => s.clone(),
                    _ => return Err(LangError::new("cast needs a class name", 0)),
                };
                match target.as_str() {
                    "double" => Ok(Some(mat_or_num(x.to_numeric()?))),
                    "single" => Ok(Some(mat_or_num(x.to_numeric()?.map(|e| e as f32 as f64)))),
                    "char" => {
                        let m = x.to_numeric()?;
                        Ok(Some(Value::Str(m.data().iter().map(|&e| char::from_u32(e.max(0.0) as u32).unwrap_or('\u{FFFD}')).collect())))
                    }
                    other => match NumClass::from_name(other) {
                        Some(c) => to_class(c, x).map(Some),
                        None => Err(LangError::new(format!("cast: unknown class '{other}'"), 0)),
                    },
                }
            }
            "idivide" => {
                let (ca, cb) = (self.arg_class(0).filter(|c| c.is_int()), self.arg_class(1).filter(|c| c.is_int()));
                let class = match (ca, cb) {
                    (Some(x), Some(y)) if x != y => {
                        return Err(LangError::new("idivide: integers must be of the same class", 0));
                    }
                    (Some(x), _) | (_, Some(x)) => x,
                    _ => return Err(LangError::new("idivide: at least one argument must be an integer", 0)),
                };
                let a = v.first().ok_or_else(|| LangError::new("idivide needs two arguments", 0))?.to_numeric()?;
                let b = v.get(1).ok_or_else(|| LangError::new("idivide needs two arguments", 0))?.to_numeric()?;
                let opt = match v.get(2) {
                    Some(Value::Str(s)) => s.to_ascii_lowercase(),
                    None => "fix".into(),
                    _ => return Err(LangError::new("idivide: the rounding option must be 'fix', 'round', 'floor' or 'ceil'", 0)),
                };
                let f: fn(f64) -> f64 = match opt.as_str() {
                    "fix" => f64::trunc,
                    "round" => f64::round,
                    "floor" => f64::floor,
                    "ceil" => f64::ceil,
                    _ => return Err(LangError::new("idivide: the rounding option must be 'fix', 'round', 'floor' or 'ceil'", 0)),
                };
                let q = a.broadcast(&b, |x, y| f(x / y)).map_err(lang)?;
                Ok(Some(Value::Typed(Typed::convert(class, &q)?)))
            }
            "im2uint8" => {
                let m = v.first().ok_or_else(|| LangError::new("im2uint8 needs an image", 0))?.to_numeric()?;
                let out = match self.arg_class(0) {
                    Some(NumClass::UInt8) => m,
                    Some(NumClass::UInt16) => m.map(|x| x / 257.0),
                    Some(NumClass::Int16) => m.map(|x| (x + 32768.0) / 257.0),
                    Some(NumClass::Logical) => m.map(|x| x * 255.0),
                    Some(c) => return Err(LangError::new(format!("im2uint8 does not take {} images", c.name()), 0)),
                    None => m.map(|x| x.clamp(0.0, 1.0) * 255.0),
                };
                Ok(Some(Value::Typed(Typed::convert(NumClass::UInt8, &out)?)))
            }
            _ => Ok(None),
        }
    }
}

/// Operators whose result is logical.
pub fn is_logical_op(op: BinOp) -> bool {
    matches!(op, BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or)
}
