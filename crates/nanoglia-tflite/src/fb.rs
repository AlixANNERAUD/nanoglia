//! Minimal flatbuffer primitives: tables, vtables, vectors, strings and unions.
//!
//! Every read is bounds-checked and returns [`Error::malformed`] with the offending offset
//! instead of panicking, so these views stay safe on unverified bytes. Scalars are decoded
//! with [`nanoglia_core::le`], without any alignment requirement.

use nanoglia_core::Error;
use nanoglia_core::le::{self, LeScalar, LeSlice};

/// A malformed flatbuffer error carrying only the byte offset, so internal results stay small
/// enough to pass in registers on 32-bit targets.
#[derive(Clone, Copy)]
pub(crate) struct Malformed(pub(crate) usize);

impl From<Malformed> for Error {
    #[inline]
    fn from(error: Malformed) -> Self {
        Error::malformed(error.0)
    }
}

pub(crate) type FbResult<T> = core::result::Result<T, Malformed>;

/// Reads a scalar at `pos`.
#[inline]
pub(crate) fn read<T: LeScalar>(buf: &[u8], pos: usize) -> FbResult<T> {
    le::read(buf, pos).ok_or(Malformed(pos))
}

/// Follows the `uoffset_t` stored at `pos` and returns the position it points to.
pub(crate) fn follow(buf: &[u8], pos: usize) -> FbResult<usize> {
    let offset: u32 = read(buf, pos)?;
    // Offsets are signed-positive in flatbuffers (buffers are limited to 2 GiB).
    if offset > i32::MAX as u32 {
        return Err(Malformed(pos));
    }
    let target = pos.checked_add(offset as usize).ok_or(Malformed(pos))?;
    if target >= buf.len() {
        return Err(Malformed(pos));
    }
    Ok(target)
}

/// A vector: a `u32` length followed by `len` elements of `elem_size` bytes.
#[derive(Clone, Copy)]
pub(crate) struct Vector<'m> {
    buf: &'m [u8],
    /// Position of the first element.
    start: usize,
    len: usize,
}

impl<'m> Vector<'m> {
    /// Checks the vector at `pos` and that its `len * elem_size` bytes are in bounds.
    pub(crate) fn at(buf: &'m [u8], pos: usize, elem_size: usize) -> FbResult<Self> {
        let len: u32 = read(buf, pos)?;
        let len = len as usize;
        let start = pos + 4; // `read` succeeded, so `pos + 4 <= buf.len()`.
        let end = len
            .checked_mul(elem_size)
            .and_then(|n| n.checked_add(start))
            .ok_or(Malformed(pos))?;
        if end > buf.len() {
            return Err(Malformed(pos));
        }
        Ok(Self { buf, start, len })
    }

    /// Position of the length prefix, for error reports.
    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.start - 4
    }

    /// The element bytes, assuming `elem_size` bytes per element.
    fn bytes(&self, elem_size: usize) -> &'m [u8] {
        // Checked in `at` with the same `elem_size`; never fails in practice.
        self.len
            .checked_mul(elem_size)
            .and_then(|n| n.checked_add(self.start))
            .and_then(|end| self.buf.get(self.start..end))
            .unwrap_or(&[])
    }
}

/// A vector of tables inside a known buffer: start offset of the first slot and element count.
#[derive(Clone, Copy)]
pub(crate) struct TableSpan {
    start: usize,
    len: usize,
}

impl TableSpan {
    /// An empty vector of tables.
    pub(crate) const EMPTY: Self = Self { start: 4, len: 0 };

    /// Number of tables.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Position of the length prefix, for error reports.
    #[inline]
    fn pos(&self) -> usize {
        self.start - 4
    }

    /// The table at `index` inside `buf`.
    pub(crate) fn get<'m>(&self, buf: &'m [u8], index: usize) -> FbResult<Table<'m>> {
        if index >= self.len {
            return Err(Malformed(self.pos()));
        }
        Table::at(buf, follow(buf, self.start + index * 4)?)
    }

    /// The table at `index` inside `buf`; every failure is a malformed model at `pos`.
    pub(crate) fn get_or<'m>(
        &self,
        buf: &'m [u8],
        index: usize,
        pos: usize,
    ) -> FbResult<Table<'m>> {
        self.get(buf, index).map_err(|_| Malformed(pos))
    }
}

/// A vector of tables (a vector of offsets to tables).
#[derive(Clone, Copy)]
pub(crate) struct Tables<'m> {
    buf: &'m [u8],
    span: TableSpan,
}

impl<'m> Tables<'m> {
    /// An empty vector.
    pub(crate) const EMPTY: Self = Self {
        buf: &[],
        span: TableSpan::EMPTY,
    };

    /// The buffer-independent span of this table vector.
    #[inline]
    pub(crate) fn span(&self) -> TableSpan {
        self.span
    }

    /// Number of tables.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.span.len()
    }

    /// The table at `index`.
    pub(crate) fn get(&self, index: usize) -> FbResult<Table<'m>> {
        self.span.get(self.buf, index)
    }

    /// The table at `index`; every failure is a malformed model at `pos`.
    pub(crate) fn get_or(&self, index: usize, pos: usize) -> FbResult<Table<'m>> {
        self.span.get_or(self.buf, index, pos)
    }
}

/// A table: an `soffset_t` to its vtable followed by its inline fields.
#[derive(Clone, Copy)]
pub(crate) struct Table<'m> {
    buf: &'m [u8],
    pos: usize,
    vtable: usize,
    vtable_len: u16,
    inline_len: u16,
}

impl<'m> Table<'m> {
    /// Checks the table at `pos`: its vtable and its inline fields must be in bounds.
    pub(crate) fn at(buf: &'m [u8], pos: usize) -> FbResult<Self> {
        let soffset: i32 = read(buf, pos)?;
        let vtable = i64::try_from(pos)
            .ok()
            .and_then(|p| p.checked_sub(i64::from(soffset)))
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Malformed(pos))?;
        let vtable_len = read::<u16>(buf, vtable)?;
        let inline_len = read::<u16>(buf, vtable + 2)?;
        if vtable_len < 4 || vtable_len % 2 != 0 || vtable + usize::from(vtable_len) > buf.len() {
            return Err(Malformed(vtable));
        }
        if inline_len < 4 || pos + usize::from(inline_len) > buf.len() {
            return Err(Malformed(vtable));
        }
        Ok(Self {
            buf,
            pos,
            vtable,
            vtable_len,
            inline_len,
        })
    }

    /// Position of the table, for error reports.
    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// The model bytes this table belongs to.
    #[inline]
    pub(crate) fn buf(&self) -> &'m [u8] {
        self.buf
    }

    /// Position of field `id`, which must hold `size` bytes, or `None` if it is absent.
    pub(crate) fn field(&self, id: u16, size: usize) -> FbResult<Option<usize>> {
        let slot = 4 + 2 * usize::from(id);
        if slot + 2 > usize::from(self.vtable_len) {
            return Ok(None);
        }
        let voffset = usize::from(read::<u16>(self.buf, self.vtable + slot)?);
        if voffset == 0 {
            return Ok(None);
        }
        if voffset + size > usize::from(self.inline_len) {
            return Err(Malformed(self.vtable + slot));
        }
        Ok(Some(self.pos + voffset))
    }

    /// The scalar field `id`, or `default` if it is absent.
    pub(crate) fn scalar<T: LeScalar>(&self, id: u16, default: T) -> FbResult<T> {
        match self.field(id, T::SIZE)? {
            Some(pos) => read(self.buf, pos),
            None => Ok(default),
        }
    }

    /// The `bool` field `id`, or `default` if it is absent.
    pub(crate) fn flag(&self, id: u16, default: bool) -> FbResult<bool> {
        Ok(self.scalar::<u8>(id, u8::from(default))? != 0)
    }

    /// Whether the offset field `id` is present.
    pub(crate) fn has(&self, id: u16) -> FbResult<bool> {
        Ok(self.field(id, 4)?.is_some())
    }

    /// Follows the offset field `id`.
    fn target(&self, id: u16) -> FbResult<Option<usize>> {
        match self.field(id, 4)? {
            Some(pos) => follow(self.buf, pos).map(Some),
            None => Ok(None),
        }
    }

    /// The table field `id`.
    pub(crate) fn table(&self, id: u16) -> FbResult<Option<Table<'m>>> {
        match self.target(id)? {
            Some(pos) => Table::at(self.buf, pos).map(Some),
            None => Ok(None),
        }
    }

    /// The vector field `id` of `elem_size`-byte elements.
    pub(crate) fn vector(&self, id: u16, elem_size: usize) -> FbResult<Option<Vector<'m>>> {
        match self.target(id)? {
            Some(pos) => Vector::at(self.buf, pos, elem_size).map(Some),
            None => Ok(None),
        }
    }

    /// The `[ubyte]` field `id`, empty if absent.
    pub(crate) fn bytes(&self, id: u16) -> FbResult<&'m [u8]> {
        Ok(self.vector(id, 1)?.map_or(&[][..], |v| v.bytes(1)))
    }

    /// The scalar vector field `id`, empty if absent.
    pub(crate) fn slice<T: LeScalar>(&self, id: u16) -> FbResult<LeSlice<'m, T>> {
        Ok(self
            .vector(id, T::SIZE)?
            .map_or(LeSlice::EMPTY, |v| LeSlice::new(v.bytes(T::SIZE))))
    }

    /// The table vector field `id`, empty if absent.
    pub(crate) fn tables(&self, id: u16) -> FbResult<Tables<'m>> {
        Ok(self.vector(id, 4)?.map_or(Tables::EMPTY, |v| Tables {
            buf: v.buf,
            span: TableSpan {
                start: v.start,
                len: v.len,
            },
        }))
    }

    /// The span of table vector field `id`, empty if absent.
    pub(crate) fn table_span(&self, id: u16) -> FbResult<TableSpan> {
        Ok(self.tables(id)?.span())
    }

    /// The string field `id`: UTF-8 and NUL-terminated.
    pub(crate) fn str(&self, id: u16) -> FbResult<Option<&'m str>> {
        let Some(vector) = self.vector(id, 1)? else {
            return Ok(None);
        };
        let end = vector.start + vector.len;
        if self.buf.get(end) != Some(&0) {
            return Err(Malformed(vector.pos()));
        }
        core::str::from_utf8(vector.bytes(1))
            .map(Some)
            .map_err(|_| Malformed(vector.pos()))
    }

    /// The union whose type is field `type_id` and value field `type_id + 1`.
    ///
    /// Returns the type and the value; the value is `None` for type `NONE` (0) or if absent.
    pub(crate) fn union(&self, type_id: u16) -> FbResult<(u8, Option<Table<'m>>)> {
        let ty: u8 = self.scalar(type_id, 0)?;
        if ty == 0 {
            return Ok((0, None));
        }
        Ok((ty, self.table(type_id + 1)?))
    }
}
