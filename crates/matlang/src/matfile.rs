//! MATLAB MAT-file v5 binary reader/writer (public format spec).
//!
//! Layout: a 128-byte header (text + endian indicator "MI"), then tagged
//! data elements `[type:u32][size:u32][payload]` padded to 8 bytes; payloads
//! of 4 bytes or fewer use the small-element form `[type:u16][size:u16][data]`.
//! Each variable is a `miMATRIX` (array flags, dimensions, name, data) wrapped
//! in a `miCOMPRESSED` (zlib) element. Matrices are stored column-major —
//! which matches `matcore::Matrix` directly.

use matcore::{CMatrix, CNum, Matrix};

use crate::interp::{CellArray, MObject, NumClass, StructArray, Typed};
use crate::Value;

// mi* data types (subset we read/write).
pub(crate) const MI_INT8: u32 = 1;
pub(crate) const MI_UINT8: u32 = 2;
const MI_INT16: u32 = 3;
const MI_UINT16: u32 = 4;
pub(crate) const MI_INT32: u32 = 5;
pub(crate) const MI_UINT32: u32 = 6;
const MI_SINGLE: u32 = 7;
pub(crate) const MI_DOUBLE: u32 = 9;
const MI_INT64: u32 = 12;
const MI_UINT64: u32 = 13;
pub(crate) const MI_MATRIX: u32 = 14;
pub(crate) const MI_COMPRESSED: u32 = 15;
pub(crate) const MI_UTF8: u32 = 16;
const MI_UTF16: u32 = 17;

// mx* array classes.
pub(crate) const MX_CELL: u32 = 1;
pub(crate) const MX_STRUCT: u32 = 2;
pub(crate) const MX_OBJECT: u32 = 3;
pub(crate) const MX_CHAR: u32 = 4;
pub(crate) const MX_SPARSE: u32 = 5;
pub(crate) const MX_DOUBLE: u32 = 6;
pub(crate) const MX_UINT8: u32 = 9;
pub(crate) const MX_INT32: u32 = 12;
pub(crate) const MX_UINT32: u32 = 13;
/// MATLAB Class Object System / opaque object reference.
pub(crate) const MX_OPAQUE: u32 = 17;

/// Cap on sub-elements read from a foreign cell/struct — corrupt dims
/// must not drive unbounded allocation.
const MAX_NESTED: usize = 10_000_000;

const FLAG_COMPLEX: u32 = 0x0800;
/// Array flag of a logical array (stored as mxUINT8).
const FLAG_LOGICAL: u32 = 0x0200;

/// The MAT class, flags and data type of an integer or logical array.
fn typed_layout(class: NumClass) -> (u32, u32, u32) {
    match class {
        NumClass::Int8 => (8, 0, MI_INT8),
        NumClass::UInt8 => (9, 0, MI_UINT8),
        NumClass::Int16 => (10, 0, MI_INT16),
        NumClass::UInt16 => (11, 0, MI_UINT16),
        NumClass::Int32 => (12, 0, MI_INT32),
        NumClass::UInt32 => (13, 0, MI_UINT32),
        NumClass::Int64 => (14, 0, MI_INT64),
        NumClass::UInt64 => (15, 0, MI_UINT64),
        NumClass::Logical => (9, FLAG_LOGICAL, MI_UINT8),
    }
}

/// The integer class a MAT class number names.
fn typed_class(class: u32, flags: u32) -> Option<NumClass> {
    Some(match class {
        8 => NumClass::Int8,
        9 if flags & FLAG_LOGICAL != 0 => NumClass::Logical,
        9 => NumClass::UInt8,
        10 => NumClass::Int16,
        11 => NumClass::UInt16,
        12 => NumClass::Int32,
        13 => NumClass::UInt32,
        14 => NumClass::Int64,
        15 => NumClass::UInt64,
        _ => return None,
    })
}

/// Numbers of a numeric data element of any storage type.
fn decode_numbers(t: u32, p: &[u8], n: usize) -> Result<Vec<f64>, String> {
    let take = |w: usize| -> Result<std::slice::Chunks<'_, u8>, String> {
        if p.len() < n * w {
            return Err("numeric payload short".into());
        }
        Ok(p[..n * w].chunks(w))
    };
    let out: Vec<f64> = match t {
        MI_INT8 => take(1)?.map(|b| f64::from(b[0] as i8)).collect(),
        MI_UINT8 => take(1)?.map(|b| f64::from(b[0])).collect(),
        MI_INT16 => take(2)?.map(|b| f64::from(i16::from_le_bytes([b[0], b[1]]))).collect(),
        MI_UINT16 => take(2)?.map(|b| f64::from(u16::from_le_bytes([b[0], b[1]]))).collect(),
        MI_INT32 => take(4)?.map(|b| f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect(),
        MI_UINT32 => take(4)?.map(|b| f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect(),
        MI_SINGLE => take(4)?.map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect(),
        MI_DOUBLE => take(8)?.map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])).collect(),
        MI_INT64 => take(8)?.map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64).collect(),
        MI_UINT64 => take(8)?.map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64).collect(),
        _ => return Err(format!("unsupported numeric storage mi{t}")),
    };
    Ok(out)
}

pub(crate) fn push_tag(out: &mut Vec<u8>, ty: u32, payload: &[u8]) {
    if payload.len() <= 4 {
        // Small data element: type+size packed in one u32, data in the next.
        out.extend_from_slice(&(ty as u16).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        let mut p = [0u8; 4];
        p[..payload.len()].copy_from_slice(payload);
        out.extend_from_slice(&p);
    } else {
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        let pad = (8 - payload.len() % 8) % 8;
        out.resize(out.len() + pad, 0);
    }
}

/// Serialize one variable as a `miMATRIX` byte blob (pre-compression).
pub(crate) fn matrix_element(name: &str, class: u32, flags: u32, dims: &[u32], data_ty: u32, data: &[u8]) -> Vec<u8> {
    matrix_element_nz(name, class, flags, 0, dims, data_ty, data)
}

/// `matrix_element` with an explicit nzmax word (mxSPARSE uses it).
fn matrix_element_nz(name: &str, class: u32, flags: u32, nzmax: u32, dims: &[u32], data_ty: u32, data: &[u8]) -> Vec<u8> {
    let mut m = Vec::new();
    let mut af = Vec::with_capacity(8);
    af.extend_from_slice(&(class | flags).to_le_bytes());
    af.extend_from_slice(&nzmax.to_le_bytes());
    push_tag(&mut m, MI_UINT32, &af);
    let mut dv = Vec::with_capacity(dims.len() * 4);
    for d in dims {
        dv.extend_from_slice(&d.to_le_bytes());
    }
    push_tag(&mut m, MI_INT32, &dv);
    push_tag(&mut m, MI_INT8, name.as_bytes());
    push_tag(&mut m, data_ty, data);
    m
}

/// mxSPARSE element: flags carry nzmax, then `ir` (0-based row indices),
/// `jc` (column pointers, len cols+1), `pr` (values) — the MAT v5
/// sparse layout.
fn sparse_element(name: &str, s: &matcore::SparseMat) -> Vec<u8> {
    let mut ir = Vec::with_capacity(s.nnz() * 4);
    let mut jc = Vec::with_capacity((s.cols() + 1) * 4);
    let mut pr = Vec::with_capacity(s.nnz() * 8);
    let mut counts = vec![0u32; s.cols() + 1];
    for ((r, c), v) in s.entries() {
        ir.extend_from_slice(&(r as u32).to_le_bytes());
        pr.extend_from_slice(&v.to_le_bytes());
        counts[c + 1] += 1;
    }
    let mut run = 0u32;
    for c in 0..=s.cols() {
        jc.extend_from_slice(&run.to_le_bytes());
        run += counts.get(c + 1).copied().unwrap_or(0);
    }
    let mut m = Vec::new();
    let mut af = Vec::with_capacity(8);
    af.extend_from_slice(&MX_SPARSE.to_le_bytes());
    af.extend_from_slice(&(s.nnz() as u32).to_le_bytes());
    push_tag(&mut m, MI_UINT32, &af);
    push_tag(&mut m, MI_INT32, &[s.rows() as u32, s.cols() as u32].iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<u8>>());
    push_tag(&mut m, MI_INT8, name.as_bytes());
    push_tag(&mut m, MI_INT32, &ir);
    push_tag(&mut m, MI_INT32, &jc);
    push_tag(&mut m, MI_DOUBLE, &pr);
    m
}

/// Serialize one value as a `miMATRIX` payload (the pre-compression body).
/// Shared by top-level variables and nested cell/struct elements — nested
/// elements carry an empty name, per the MAT v5 spec.
pub(crate) fn value_element(name: &str, val: &Value) -> Result<Vec<u8>, String> {
    match val {
        Value::Num(x) => Ok(matrix_element(name, MX_DOUBLE, 0, &[1, 1], MI_DOUBLE, &x.to_le_bytes())),
        Value::Mat(m) => {
            let dims: Vec<u32> = m.dims().iter().map(|&d| d as u32).collect();
            let mut data = Vec::with_capacity(m.numel() * 8);
            // `Matrix::data` is already column-major — direct dump.
            for x in m.data() {
                data.extend_from_slice(&x.to_le_bytes());
            }
            Ok(matrix_element(name, MX_DOUBLE, 0, &dims, MI_DOUBLE, &data))
        }
        Value::Str(s) => Ok(matrix_element(name, MX_CHAR, 0, &[1, s.chars().count() as u32], MI_UTF8, s.as_bytes())),
        Value::Cplx(m) => {
            // Complex arrays: complex flag set + two miDOUBLE elements
            // (real part, then imaginary part), per the MAT v5 spec.
            let mut pr = Vec::with_capacity(m.numel() * 8);
            let mut pi = Vec::with_capacity(m.numel() * 8);
            for z in m.data() {
                pr.extend_from_slice(&z.re.to_le_bytes());
                pi.extend_from_slice(&z.im.to_le_bytes());
            }
            let mut el = matrix_element(name, MX_DOUBLE, FLAG_COMPLEX, &[m.rows() as u32, m.cols() as u32], MI_DOUBLE, &pr);
            push_tag(&mut el, MI_DOUBLE, &pi);
            Ok(el)
        }
        Value::Sparse(s) => Ok(sparse_element(name, s)),
        Value::Cell(c) => cell_element(name, c),
        Value::Struct(s) => struct_element(name, s),
        Value::Object(o) if o.class_name == "COM" => Err(format!("cannot save '{name}' - COM objects are not serializable")),
        Value::Object(o) => object_element(name, o),
        Value::Func(_) => Err(format!("cannot save '{name}' - function handles are not supported in .mat v5")),
        Value::Typed(t) => {
            let (class, flags, ty) = typed_layout(t.class);
            let dims: Vec<u32> = t.m.dims().iter().map(|&d| d as u32).collect();
            let mut data = Vec::with_capacity(t.m.numel() * 8);
            for &x in t.m.data() {
                match ty {
                    MI_INT8 => data.extend_from_slice(&(x as i8).to_le_bytes()),
                    MI_UINT8 => data.extend_from_slice(&(x as u8).to_le_bytes()),
                    MI_INT16 => data.extend_from_slice(&(x as i16).to_le_bytes()),
                    MI_UINT16 => data.extend_from_slice(&(x as u16).to_le_bytes()),
                    MI_INT32 => data.extend_from_slice(&(x as i32).to_le_bytes()),
                    MI_UINT32 => data.extend_from_slice(&(x as u32).to_le_bytes()),
                    MI_INT64 => data.extend_from_slice(&(x as i64).to_le_bytes()),
                    _ => data.extend_from_slice(&(x as u64).to_le_bytes()),
                }
            }
            Ok(matrix_element(name, class, flags, &dims, ty, &data))
        }
    }
}

/// mxCELL element: flags/dims/name, then one nested miMATRIX per element
/// in column-major order (MAT v5 spec §mxCELL_CLASS).
fn cell_element(name: &str, c: &crate::CellArray) -> Result<Vec<u8>, String> {
    let mut m = Vec::new();
    let mut af = Vec::with_capacity(8);
    af.extend_from_slice(&MX_CELL.to_le_bytes());
    af.extend_from_slice(&0u32.to_le_bytes());
    push_tag(&mut m, MI_UINT32, &af);
    let (rows, cols) = c.shape();
    let mut dv = Vec::with_capacity(8);
    dv.extend_from_slice(&(rows as u32).to_le_bytes());
    dv.extend_from_slice(&(cols as u32).to_le_bytes());
    push_tag(&mut m, MI_INT32, &dv);
    push_tag(&mut m, MI_INT8, name.as_bytes());
    for i in 0..c.numel() {
        let v = c.get_linear(i).cloned().unwrap_or_else(|| Value::Mat(Matrix::zeros(0, 0)));
        let inner = value_element("", &v)?;
        push_tag(&mut m, MI_MATRIX, &inner);
    }
    Ok(m)
}

/// mxSTRUCT element: flags/dims/name, then the Field Name Length element
/// (miINT32 — longest field name + 1, room for the NUL terminator), the
/// Field Names element (miINT8 — each name NUL-padded to fieldnamelen),
/// then field values as nested miMATRIX elements — for each element in
/// column order, one matrix per field (MAT v5 spec §mxSTRUCT_CLASS).
fn struct_element(name: &str, s: &crate::interp::StructArray) -> Result<Vec<u8>, String> {
    let mut m = Vec::new();
    let mut af = Vec::with_capacity(8);
    af.extend_from_slice(&MX_STRUCT.to_le_bytes());
    af.extend_from_slice(&0u32.to_le_bytes());
    push_tag(&mut m, MI_UINT32, &af);
    let mut dv = Vec::with_capacity(8);
    dv.extend_from_slice(&(s.rows() as u32).to_le_bytes());
    dv.extend_from_slice(&(s.cols() as u32).to_le_bytes());
    push_tag(&mut m, MI_INT32, &dv);
    push_tag(&mut m, MI_INT8, name.as_bytes());
    let fields = s.field_names();
    // Spec: fieldnamelen = longest field name + 1 (NUL). MATLAB writes 32;
    // any consistent value is legal — keep it tight.
    let fnlen = fields.iter().map(|f| f.len() + 1).max().unwrap_or(0).max(1) as u32;
    push_tag(&mut m, MI_INT32, &fnlen.to_le_bytes());
    let mut fnb = Vec::with_capacity(fnlen as usize * fields.len());
    for f in &fields {
        let mut b = f.clone().into_bytes();
        b.resize(fnlen as usize, 0);
        fnb.extend_from_slice(&b);
    }
    push_tag(&mut m, MI_INT8, &fnb);
    for i in 0..s.numel() {
        for f in &fields {
            let v = s.field_at(i, f).cloned().unwrap_or_else(|| Value::Mat(Matrix::zeros(0, 0)));
            let inner = value_element("", &v)?;
            push_tag(&mut m, MI_MATRIX, &inner);
        }
    }
    Ok(m)
}

/// mxOBJECT element: struct layout with the class name inserted between
/// the array name and the field-name length. Object arrays store each
/// element's property set as one struct record.
fn object_element(name: &str, o: &MObject) -> Result<Vec<u8>, String> {
    let dims = o.array_dims();
    let (rows, cols) = (dims.first().copied().unwrap_or(1), dims.get(1).copied().unwrap_or(1));
    let elements = o.array_elements();
    let fields = elements.first().map(|e| e.props_map().field_names()).unwrap_or_default();
    if elements.iter().any(|e| e.props_map().field_names() != fields) {
        return Err("cannot save object array — elements have different properties".into());
    }
    let mut m = Vec::new();
    let mut af = Vec::with_capacity(8);
    af.extend_from_slice(&MX_OBJECT.to_le_bytes());
    af.extend_from_slice(&0u32.to_le_bytes());
    push_tag(&mut m, MI_UINT32, &af);
    let mut dv = Vec::with_capacity(8);
    dv.extend_from_slice(&(rows as u32).to_le_bytes());
    dv.extend_from_slice(&(cols as u32).to_le_bytes());
    push_tag(&mut m, MI_INT32, &dv);
    push_tag(&mut m, MI_INT8, name.as_bytes());
    push_tag(&mut m, MI_INT8, o.class_name.as_bytes());
    let fnlen = fields.iter().map(|f| f.len() + 1).max().unwrap_or(0).max(1) as u32;
    push_tag(&mut m, MI_INT32, &fnlen.to_le_bytes());
    let mut fnb = Vec::with_capacity(fnlen as usize * fields.len());
    for f in &fields {
        let mut b = f.clone().into_bytes();
        b.resize(fnlen as usize, 0);
        fnb.extend_from_slice(&b);
    }
    push_tag(&mut m, MI_INT8, &fnb);
    for el in &elements {
        let props = el.props_map();
        for f in &fields {
            let v = props.field_at(0, f).cloned().unwrap_or_else(|| Value::Mat(Matrix::zeros(0, 0)));
            let inner = value_element("", &v)?;
            push_tag(&mut m, MI_MATRIX, &inner);
        }
    }
    Ok(m)
}

/// Write all `vars` to `path` in MAT v5 binary form.
pub fn write(path: &str, vars: &[(String, Value)]) -> Result<usize, String> {
    write_impl(path, vars, false)
}

/// Write MAT v5 with objects encoded as MCOS opaque records and a subsystem
/// block. Non-object variables use the normal compressed representation.
pub fn write_mcos(path: &str, vars: &[(String, Value)]) -> Result<usize, String> {
    write_impl(path, vars, true)
}

fn write_impl(path: &str, vars: &[(String, Value)], mcos: bool) -> Result<usize, String> {
    let encoded = if mcos { crate::mcos::encode(vars)? } else { None };
    let records: std::collections::HashMap<&str, &[u8]> =
        encoded.as_ref().map(|e| e.records.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect()).unwrap_or_default();
    let mut out = Vec::new();
    let mut desc = format!("MATLAB 5.0 MAT-file, Platform: GLNXA64, Created by MatCraft {}", env!("CARGO_PKG_VERSION"));
    desc.truncate(116);
    desc.push_str(&" ".repeat(116 - desc.len()));
    out.extend_from_slice(desc.as_bytes());
    out.extend_from_slice(&[0u8; 8]); // subsystem data offset
    out.extend_from_slice(&[0x00, 0x01]); // version 0x0100
    out.extend_from_slice(b"MI"); // endian indicator: MI = little-endian

    for (name, val) in vars {
        if let Some(rec) = records.get(name.as_str()) {
            out.extend_from_slice(rec);
            continue;
        }
        let inner = value_element(name, val)?;
        // For miMATRIX the byte count includes its own 8-byte padding.
        let mut inner = inner;
        inner.resize(inner.len() + (8 - inner.len() % 8) % 8, 0);
        let mut elem = Vec::with_capacity(inner.len() + 8);
        push_tag(&mut elem, MI_MATRIX, &inner);
        let mut comp = Vec::new();
        {
            use std::io::Write;
            let mut enc = flate2::write::ZlibEncoder::new(&mut comp, flate2::Compression::default());
            enc.write_all(&elem).map_err(|e| format!("zlib: {e}"))?;
            enc.try_finish().map_err(|e| format!("zlib: {e}"))?;
        }
        push_tag(&mut out, MI_COMPRESSED, &comp);
    }
    if let Some(enc) = encoded {
        let offset = out.len();
        out.extend_from_slice(&enc.subsystem);
        let bytes = (offset as u64).to_le_bytes();
        if let Some(dst) = out.get_mut(116..124) {
            dst.copy_from_slice(&bytes);
        }
    }
    crate::write_file(std::path::Path::new(path), &out).map_err(|e| format!("cannot write {path}: {e}"))?;
    Ok(vars.len())
}

// ---------- reading ----------

struct Rd<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Rd<'a> {
    fn u32(&mut self) -> Option<u32> {
        let b = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let b = self.buf.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(b)
    }
    /// Read one data element; returns (type, payload). Handles the
    /// small-element form and 8-byte padding.
    fn element(&mut self) -> Option<(u32, &'a [u8])> {
        let tag = self.u32()?;
        let ty = tag & 0xFFFF;
        let small_n = tag >> 16;
        if small_n != 0 && small_n <= 4 && !matches!(ty, 0) {
            // Small data element: payload is the next 4 bytes inline.
            let p = self.bytes(4)?;
            return Some((ty, &p[..small_n as usize]));
        }
        let n = self.u32()? as usize;
        let p = self.bytes(n)?;
        let pad = (8 - n % 8) % 8;
        let _ = self.bytes(pad);
        Some((tag, p))
    }
}

/// Read the struct/object field-name table and field values that follow
/// the array name. `t`/`p` are the already-read Field Name Length element.
fn read_struct_payload(r: &mut Rd<'_>, rows: usize, cols: usize, t: u32, p: &[u8]) -> Result<StructArray, String> {
    if t != MI_INT32 || p.len() < 4 {
        return Err("bad struct field-name length".into());
    }
    let fnlen = u32::from_le_bytes([p[0], p[1], p[2], p[3]]) as usize;
    if fnlen == 0 || fnlen > 65536 {
        return Err("bad struct field-name length".into());
    }
    let (ft, fp) = r.element().ok_or("truncated struct field names")?;
    if !matches!(ft, MI_INT8 | MI_UINT8 | MI_UTF8) {
        return Err("bad struct field names".into());
    }
    let nfields = fp.len() / fnlen;
    let mut names = Vec::with_capacity(nfields);
    for i in 0..nfields {
        let chunk = fp.get(i * fnlen..(i + 1) * fnlen).unwrap_or(&[]);
        let end = chunk.iter().position(|&b| b == 0).unwrap_or(chunk.len());
        names.push(String::from_utf8_lossy(&chunk[..end]).into_owned());
    }
    let n = rows.saturating_mul(cols);
    if n.saturating_mul(nfields) > MAX_NESTED {
        return Err("struct array too large".into());
    }
    let mut vals: Vec<Vec<Value>> = (0..nfields).map(|_| Vec::with_capacity(n)).collect();
    for _el in 0..n {
        for f in 0..nfields {
            let (et, ep) = r.element().ok_or("truncated struct field data")?;
            if et != MI_MATRIX {
                return Err("struct field element is not an miMATRIX".into());
            }
            let (_, v) = read_matrix(ep)?;
            if let Some(slot) = vals.get_mut(f) {
                slot.push(v);
            }
        }
    }
    let mut sa = StructArray::with_dims(rows, cols);
    for (f, fname) in names.iter().enumerate() {
        sa.add_field(fname);
        if let Some(field_vals) = vals.get_mut(f) {
            for (i, v) in field_vals.drain(..).enumerate() {
                sa.set_field(i, fname, v).map_err(|e| e.message)?;
            }
        }
    }
    Ok(sa)
}

fn read_matrix(buf: &[u8]) -> Result<(String, Value), String> {
    let mut r = Rd { buf, pos: 0 };
    // Array flags
    let (t, p) = r.element().ok_or("truncated array flags")?;
    if t != MI_UINT32 || p.len() < 4 {
        return Err("bad array flags".into());
    }
    let flags = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
    let class = flags & 0xFF;
    let is_complex = flags & FLAG_COMPLEX != 0;
    // Dimensions
    let (t, p) = r.element().ok_or("truncated dims")?;
    if t != MI_INT32 || p.len() < 8 {
        return Err("bad dims".into());
    }
    let nd = p.len() / 4;
    let mut dims = Vec::with_capacity(nd);
    for i in 0..nd {
        dims.push(u32::from_le_bytes([p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]]) as usize);
    }
    let rows = dims.first().copied().unwrap_or(1);
    let cols = dims.get(1).copied().unwrap_or(1);
    let numel = dims.iter().fold(1usize, |a, &d| a.saturating_mul(d));
    // N-D storage exists only for dense doubles; other classes stay 2-D.
    if dims.len() > 2 && !matches!(class, MX_DOUBLE | 8..=15) {
        return Err("N-D arrays are only supported for double data".into());
    }
    if numel > MAX_NESTED {
        return Err("array too large".into());
    }
    // Name
    let (t, p) = r.element().ok_or("truncated name")?;
    if t != MI_INT8 {
        return Err("bad name".into());
    }
    let name = String::from_utf8_lossy(p).into_owned();
    // Data
    let read_doubles = |r: &mut Rd<'_>, n: usize| -> Result<(u32, Vec<f64>), String> {
        let (t, p) = r.element().ok_or("truncated data")?;
        if t != MI_DOUBLE || p.len() < n * 8 {
            return Err("double payload mismatch".into());
        }
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            let b = p.get(i * 8..i * 8 + 8).ok_or("double payload short")?;
            data.push(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]));
        }
        Ok((t, data))
    };
    let (t, p) = r.element().ok_or("truncated data")?;
    match class {
        MX_DOUBLE => {
            if t != MI_DOUBLE || p.len() < numel * 8 {
                return Err("double payload mismatch".into());
            }
            let mut data = Vec::with_capacity(numel);
            for i in 0..numel {
                let b = p.get(i * 8..i * 8 + 8).ok_or("double payload short")?;
                data.push(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]));
            }
            if is_complex {
                if dims.len() > 2 {
                    return Err("N-D complex arrays are not supported".into());
                }
                // Imaginary part follows as a second miDOUBLE element.
                let (_t2, im) = read_doubles(&mut r, numel)?;
                if im.len() != data.len() {
                    return Err("complex imag payload mismatch".into());
                }
                let cd: Vec<CNum> = data.into_iter().zip(im).map(|(re, im)| CNum::new(re, im)).collect();
                let m = CMatrix::from_col_major(rows, cols, cd).map_err(|e| format!("bad dims: {e}"))?;
                return Ok((name, Value::Cplx(m)));
            }
            let m = Matrix::from_col_major_nd(&dims, data).map_err(|e| format!("bad dims: {e}"))?;
            Ok((name, if m.is_scalar() { Value::Num(m.as_scalar().unwrap_or(0.0)) } else { Value::Mat(m) }))
        }
        MX_CHAR => {
            let s = match t {
                MI_UTF8 | MI_INT8 | MI_UINT8 => String::from_utf8_lossy(p).into_owned(),
                MI_UTF16 => {
                    let u: Vec<u16> = p.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                    String::from_utf16_lossy(&u)
                }
                _ => return Err(format!("unsupported char storage mi{t}")),
            };
            Ok((name, Value::Str(s)))
        }
        // Integer classes, and logical (uint8 with the logical flag).
        8..=15 => {
            let class = typed_class(class, flags).ok_or("bad integer class")?;
            let data = decode_numbers(t, p, numel)?;
            let m = Matrix::from_col_major_nd(&dims, data).map_err(|e| format!("bad dims: {e}"))?;
            Ok((name, Value::Typed(Typed { class, m })))
        }
        MX_SPARSE => {
            // Sparse payload: `ir` row indices, `jc` column pointers
            // (len cols+1), `pr` values. The first element read above is ir.
            if t != MI_INT32 {
                return Err("sparse ir payload mismatch".into());
            }
            let ir: Vec<u32> = p.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
            let (_t2, pj) = r.element().ok_or("truncated sparse jc")?;
            if pj.len() < (cols + 1) * 4 {
                return Err("sparse jc payload mismatch".into());
            }
            let jc: Vec<u32> = pj.as_chunks::<4>().0.iter().take(cols + 1).map(|b| u32::from_le_bytes(*b)).collect();
            let nnz = ir.len();
            let (_t3, pp) = r.element().ok_or("truncated sparse pr")?;
            if pp.len() < nnz * 8 {
                return Err("sparse pr payload mismatch".into());
            }
            let pr: Vec<f64> = pp.as_chunks::<8>().0.iter().take(nnz).map(|b| f64::from_le_bytes(*b)).collect();
            // Expand CSC back to triplets for SparseMat.
            let mut is = Vec::with_capacity(nnz);
            let mut js = Vec::with_capacity(nnz);
            let mut k = 0usize;
            for c in 0..cols {
                let end = jc.get(c + 1).copied().unwrap_or(0) as usize;
                while k < end.min(nnz) {
                    is.push(f64::from(ir.get(k).copied().unwrap_or(0)) + 1.0);
                    js.push((c + 1) as f64);
                    k += 1;
                }
            }
            let s = matcore::SparseMat::from_triplets(rows, cols, &is, &js, &pr).map_err(|e| format!("bad sparse data: {e}"))?;
            Ok((name, Value::Sparse(s)))
        }
        MX_CELL => {
            // After the name: one nested miMATRIX per cell element, in
            // column-major order. (t, p) read above is the first of them.
            let n = rows.saturating_mul(cols);
            if n > MAX_NESTED {
                return Err("cell array too large".into());
            }
            let mut items = Vec::with_capacity(n);
            let mut first = Some((t, p));
            for _ in 0..n {
                let (et, ep) = match first.take() {
                    Some(x) => x,
                    None => r.element().ok_or("truncated cell contents")?,
                };
                if et != MI_MATRIX {
                    return Err("cell element is not an miMATRIX".into());
                }
                items.push(read_matrix(ep)?.1);
            }
            Ok((name, Value::Cell(CellArray::from_col_major(rows, cols, items))))
        }
        MX_STRUCT => {
            let sa = read_struct_payload(&mut r, rows, cols, t, p)?;
            Ok((name, Value::Struct(sa)))
        }
        MX_OBJECT => {
            if !matches!(t, MI_INT8 | MI_UINT8 | MI_UTF8) {
                return Err("bad object class name".into());
            }
            let end = p.iter().position(|&b| b == 0).unwrap_or(p.len());
            let class_name = String::from_utf8_lossy(&p[..end]).into_owned();
            if class_name.is_empty() {
                return Err("empty object class name".into());
            }
            let (ft, fp) = r.element().ok_or("truncated object field-name length")?;
            let sa = read_struct_payload(&mut r, rows, cols, ft, fp)?;
            let n = rows.saturating_mul(cols);
            if n == 1 {
                return Ok((name, Value::Object(MObject::from_saved(class_name, sa))));
            }
            let fields = sa.field_names();
            let mut elements = Vec::with_capacity(n);
            for i in 0..n {
                let mut props = StructArray::new();
                for f in &fields {
                    props.add_field(f);
                    let v = sa.field_at(i, f).cloned().unwrap_or_else(|| Value::Mat(Matrix::zeros(0, 0)));
                    props.set_field(0, f, v).map_err(|e| e.message)?;
                }
                elements.push(MObject::from_saved(class_name.clone(), props));
            }
            Ok((name, Value::Object(MObject::array(class_name, elements, (rows, cols)))))
        }
        MX_OPAQUE => {
            // Opaque variables are MCOS references into the file's
            // subsystem data; the actual object fields live outside the
            // normal variable stream. Report the reference clearly rather
            // than silently dropping or misreading the object.
            let type_system =
                if matches!(t, MI_INT8 | MI_UINT8 | MI_UTF8) { String::from_utf8_lossy(p).trim_end_matches('\0').to_string() } else { String::new() };
            let class_name = match r.element() {
                Some((_, cp)) => String::from_utf8_lossy(cp).trim_end_matches('\0').to_string(),
                None => String::new(),
            };
            let class_name = if class_name.is_empty() { "<unknown>".to_string() } else { class_name };
            let kind = if type_system == "MCOS" { "mcOS" } else { "opaque" };
            Err(format!(
                "MAT v5 {kind} object '{name}' (class '{class_name}') is not supported; \
                 its fields are stored in the MAT-file subsystem, not in the variable record. \
                 Resave the object as a struct or load it in MATLAB with -v7.3"
            ))
        }
        _ => Err(format!("unsupported array class {class}")),
    }
}

fn read_variable(payload: &[u8], ctx: Option<&crate::mcos::Ctx>, parse_error: Option<&str>) -> Result<(String, Value), String> {
    let mut r = Rd { buf: payload, pos: 0 };
    let class = r
        .element()
        .and_then(|(t, p)| if t == MI_UINT32 && p.len() >= 4 { Some(u32::from_le_bytes([p[0], p[1], p[2], p[3]]) & 0xFF) } else { None })
        .ok_or("bad array flags")?;
    if class == MX_OPAQUE {
        let ctx = ctx.ok_or_else(|| match parse_error {
            Some(e) => format!("opaque MCOS object but the subsystem could not be parsed: {e}"),
            None => "opaque MCOS object but the file has no subsystem".to_string(),
        })?;
        return ctx.read_variable(payload);
    }
    read_matrix(payload)
}

/// Read a MAT v5 file; returns every variable found.
pub fn read(bytes: &[u8]) -> Result<Vec<(String, Value)>, String> {
    if bytes.len() < 128 || !bytes.starts_with(b"MATLAB 5.0 MAT-file") {
        return Err("not a MAT-file v5".into());
    }
    let mut subsystem_offset = 0usize;
    if let Some(raw) = bytes.get(116..124) {
        let mut b = [0u8; 8];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = *raw.get(i).unwrap_or(&0);
        }
        let off = u64::from_le_bytes(b) as usize;
        if off > 128 && off < bytes.len() {
            subsystem_offset = off;
        }
    }
    let ctx = if subsystem_offset != 0 { crate::mcos::Ctx::parse(bytes, subsystem_offset).ok() } else { None };
    let parse_error = if subsystem_offset != 0 && ctx.is_none() { crate::mcos::Ctx::parse(bytes, subsystem_offset).err() } else { None };
    let mut r = Rd { buf: bytes, pos: 128 };
    let mut vars = Vec::new();
    while r.pos < bytes.len() {
        let start = r.pos;
        let Some((t, p)) = r.element() else { break };
        if start == subsystem_offset {
            continue;
        }
        if t == MI_MATRIX {
            vars.push(read_variable(p, ctx.as_ref(), parse_error.as_deref())?);
        } else if t == MI_COMPRESSED {
            let mut dec = Vec::new();
            {
                use std::io::Read;
                let mut z = flate2::read::ZlibDecoder::new(p);
                z.read_to_end(&mut dec).map_err(|e| format!("zlib: {e}"))?;
            }
            let mut ir = Rd { buf: &dec, pos: 0 };
            while let Some((it, ip)) = ir.element() {
                if it == MI_MATRIX {
                    vars.push(read_variable(ip, ctx.as_ref(), parse_error.as_deref())?);
                }
            }
        }
    }
    Ok(vars)
}

/// Quick check: does `bytes` look like a MAT v5 file?
pub fn looks_like_v5(bytes: &[u8]) -> bool {
    bytes.len() >= 128 && bytes.starts_with(b"MATLAB 5.0 MAT-file")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(vars: Vec<(String, Value)>) -> Vec<(String, Value)> {
        // Unique temp path per call — tests run in parallel on one process.
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let tmp = std::env::temp_dir().join(format!(
            "matcraft_matfile_test_{}_{}.mat",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let p = tmp.to_string_lossy().to_string();
        write(&p, &vars).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        read(&bytes).unwrap()
    }

    #[test]
    fn header_is_matlab5() {
        let tmp = std::env::temp_dir().join("matcraft_hdr.mat");
        write(&tmp.to_string_lossy(), &[]).unwrap();
        let b = std::fs::read(&tmp).unwrap();
        assert_eq!(&b[126..128], b"MI");
        assert!(b.starts_with(b"MATLAB 5.0 MAT-file"));
    }

    fn opaque_file(type_system: &str, class_name: &str) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut flags = Vec::new();
        flags.extend_from_slice(&MX_OPAQUE.to_le_bytes());
        flags.extend_from_slice(&0u32.to_le_bytes());
        push_tag(&mut payload, MI_UINT32, &flags);
        let mut dims = Vec::new();
        dims.extend_from_slice(&1i32.to_le_bytes());
        dims.extend_from_slice(&1i32.to_le_bytes());
        push_tag(&mut payload, MI_INT32, &dims);
        push_tag(&mut payload, MI_INT8, b"obj");
        push_tag(&mut payload, MI_INT8, type_system.as_bytes());
        push_tag(&mut payload, MI_INT8, class_name.as_bytes());
        let mut matrix = Vec::new();
        push_tag(&mut matrix, MI_MATRIX, &payload);
        let mut out = vec![0u8; 128];
        out.get_mut(..19).unwrap().copy_from_slice(b"MATLAB 5.0 MAT-file");
        out[126] = b'M';
        out[127] = b'I';
        out.extend_from_slice(&matrix);
        out
    }

    #[test]
    fn opaque_object_without_subsystem_reports_clear_error() {
        let err = read(&opaque_file("MCOS", "MyClass")).unwrap_err();
        assert!(err.contains("opaque MCOS object"), "error = {err}");
        assert!(err.contains("no subsystem"), "error = {err}");

        let err = read(&opaque_file("OTHER", "Thing")).unwrap_err();
        assert!(err.contains("opaque MCOS object"), "error = {err}");
    }

    #[test]
    fn roundtrip_num_mat_str() {
        let vars = vec![
            ("a".to_string(), Value::Num(2.5)),
            ("m".to_string(), Value::Mat(Matrix::from_row_major(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap())),
            ("s".to_string(), Value::Str("héllo".into())),
        ];
        let got = roundtrip(vars);
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].1, Value::Num(2.5));
        match &got[1].1 {
            Value::Mat(m) => {
                assert_eq!((m.rows(), m.cols()), (2, 2));
                assert_eq!(m.get(1, 0).unwrap_or(0.0), 3.0);
            }
            v => panic!("expected Mat, got {v:?}"),
        }
        assert_eq!(got[2].1, Value::Str("héllo".into()));
    }

    #[test]
    fn roundtrip_complex() {
        let cm = CMatrix::from_col_major(2, 2, vec![CNum::new(1.0, 2.0), CNum::new(5.0, 0.5), CNum::new(3.0, -4.0), CNum::new(0.0, -2.0)]).unwrap();
        let got = roundtrip(vec![("z".to_string(), Value::Cplx(cm))]);
        assert_eq!(got.len(), 1);
        match &got[0].1 {
            Value::Cplx(m) => {
                assert_eq!((m.rows(), m.cols()), (2, 2));
                assert_eq!(m.get(1, 0).unwrap_or(CNum::real(0.0)), CNum::new(5.0, 0.5));
                assert_eq!(m.get(1, 1).unwrap_or(CNum::real(0.0)), CNum::new(0.0, -2.0));
            }
            v => panic!("expected Cplx, got {v:?}"),
        }
    }

    #[test]
    fn roundtrip_nd_double() {
        let mut data = vec![0.0; 24];
        for (i, v) in data.iter_mut().enumerate() {
            *v = (i + 1) as f64;
        }
        let m = Matrix::from_col_major_nd(&[2, 3, 4], data).unwrap();
        let got = roundtrip(vec![("x".to_string(), Value::Mat(m))]);
        assert_eq!(got.len(), 1);
        match &got[0].1 {
            Value::Mat(m) => {
                assert_eq!(m.dims(), &[2, 3, 4]);
                assert_eq!(m.get_nd(&[1, 2, 3]), Some(24.0));
            }
            v => panic!("expected Mat, got {v:?}"),
        }
    }

    #[test]
    fn reads_mcos_fixture() {
        let vars = read(include_bytes!("../tests/fixtures/mat_v5_mcos.mat")).unwrap();
        let (_, value) = vars.iter().find(|(n, _)| n == "obj").unwrap();
        let Value::Object(o) = value else { panic!("obj is not an object") };
        assert_eq!(o.class_name, "MyClass");
        let props = o.props_map();
        assert_eq!(props.field_at(0, "x"), Some(&Value::Num(42.0)));
        assert_eq!(props.field_at(0, "label"), Some(&Value::Str("hi".into())));
    }

    #[test]
    fn roundtrip_mcos_object() {
        let mut props = StructArray::new();
        props.add_field("x");
        props.set_field(0, "x", Value::Num(7.0)).unwrap();
        props.add_field("label");
        props.set_field(0, "label", Value::Str("ok".into())).unwrap();
        let obj = MObject::from_saved("RoundTrip".into(), props);
        let tmp = std::env::temp_dir().join(format!("matcraft_mcos_test_{}.mat", std::process::id()));
        let p = tmp.to_string_lossy().to_string();
        write_mcos(&p, &[("obj".to_string(), Value::Object(obj))]).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        let vars = read(&bytes).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let (_, value) = vars.iter().find(|(n, _)| n == "obj").unwrap();
        let Value::Object(o) = value else { panic!("round-tripped value is not an object") };
        assert_eq!(o.class_name, "RoundTrip");
        let props = o.props_map();
        assert_eq!(props.field_at(0, "x"), Some(&Value::Num(7.0)));
        assert_eq!(props.field_at(0, "label"), Some(&Value::Str("ok".into())));
    }

    #[test]
    fn roundtrip_mcos_object_array_and_nested() {
        let scalar = |class: &str, x: f64| {
            let mut p = StructArray::new();
            p.add_field("x");
            p.set_field(0, "x", Value::Num(x)).unwrap();
            MObject::from_saved(class.to_string(), p)
        };
        let arr = MObject::array("Pair".into(), vec![scalar("Pair", 1.0), scalar("Pair", 2.0)], (1, 2));
        let mut inner = StructArray::new();
        inner.add_field("x");
        inner.set_field(0, "x", Value::Num(9.0)).unwrap();
        let mut outer = StructArray::new();
        outer.add_field("child");
        outer.set_field(0, "child", Value::Object(MObject::from_saved("Inner".into(), inner))).unwrap();
        outer.add_field("y");
        outer.set_field(0, "y", Value::Num(3.0)).unwrap();
        let vars = vec![("a".to_string(), Value::Object(arr)), ("outer".to_string(), Value::Object(MObject::from_saved("Outer".into(), outer)))];
        let tmp = std::env::temp_dir().join(format!("matcraft_mcos_arr_{}.mat", std::process::id()));
        let p = tmp.to_string_lossy().to_string();
        write_mcos(&p, &vars).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        let got = read(&bytes).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let (_, Value::Object(a)) = got.iter().find(|(n, _)| n == "a").unwrap() else { panic!("a is not an object") };
        assert_eq!(a.array_dims(), vec![1, 2]);
        let elems = a.array_elements();
        assert_eq!(elems[0].props_map().field_at(0, "x"), Some(&Value::Num(1.0)));
        assert_eq!(elems[1].props_map().field_at(0, "x"), Some(&Value::Num(2.0)));

        let (_, Value::Object(o)) = got.iter().find(|(n, _)| n == "outer").unwrap() else { panic!("outer is not an object") };
        assert_eq!(o.class_name, "Outer");
        let props = o.props_map();
        assert_eq!(props.field_at(0, "y"), Some(&Value::Num(3.0)));
        let Some(Value::Object(child)) = props.field_at(0, "child") else { panic!("child is not an object") };
        assert_eq!(child.class_name, "Inner");
        assert_eq!(child.props_map().field_at(0, "x"), Some(&Value::Num(9.0)));
    }

    #[test]
    fn roundtrip_sparse() {
        let s = matcore::SparseMat::from_triplets(3, 3, &[1.0, 2.0, 3.0], &[1.0, 3.0, 2.0], &[10.0, 20.0, 30.0]).unwrap();
        let got = roundtrip(vec![("s".to_string(), Value::Sparse(s))]);
        assert_eq!(got.len(), 1);
        match &got[0].1 {
            Value::Sparse(m) => {
                assert_eq!((m.rows(), m.cols()), (3, 3));
                assert_eq!(m.nnz(), 3);
                assert_eq!(m.get(0, 0), 10.0);
                assert_eq!(m.get(1, 2), 20.0);
                assert_eq!(m.get(2, 1), 30.0);
            }
            v => panic!("expected Sparse, got {v:?}"),
        }
    }

    #[test]
    fn roundtrip_object_and_object_array() {
        let mut a = StructArray::new();
        a.add_field("x");
        a.set_field(0, "x", Value::Num(3.0)).unwrap();
        let scalar = MObject::from_saved("Pt".into(), a);
        let mut b = StructArray::new();
        b.add_field("x");
        b.set_field(0, "x", Value::Num(4.0)).unwrap();
        let second = MObject::from_saved("Pt".into(), b);
        let arr = MObject::array("Pt".into(), vec![scalar, second], (1, 2));
        let got = roundtrip(vec![("p".to_string(), Value::Object(arr))]);
        let Value::Object(o) = &got[0].1 else { panic!("loaded value is not an object") };
        assert_eq!(o.class_name, "Pt");
        assert_eq!(o.array_dims(), vec![1, 2]);
        let elems = o.array_elements();
        assert_eq!(elems[0].props_map().field_at(0, "x"), Some(&Value::Num(3.0)));
        assert_eq!(elems[1].props_map().field_at(0, "x"), Some(&Value::Num(4.0)));
    }
}
