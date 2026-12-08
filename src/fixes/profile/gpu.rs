//! D3D11 timestamp queries around the passes the replay draws.
//!
//! A frame gets a timestamp-disjoint query and up to [`STAMPS`] timestamps,
//! each tagged with the pass that starts at it. Frames rotate through
//! [`SLOTS`] slots, more than DXGI's 3 queued frames plus the frame being
//! read, and are read back without a flush and without waiting: a frame the
//! GPU has not finished is tried again on the next one.

use std::ffi::c_void;

use windows::Win32::Foundation::S_OK;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_QUERY, D3D11_QUERY_DATA_TIMESTAMP_DISJOINT, D3D11_QUERY_DESC,
    D3D11_QUERY_TIMESTAMP, D3D11_QUERY_TIMESTAMP_DISJOINT, ID3D11Device, ID3D11DeviceContext, ID3D11Query,
};
use windows::core::Interface;

pub const SLOTS: usize = 8;
/// Timestamps per frame; the passes past the last but one share it.
pub const STAMPS: usize = 96;

/// A timestamp's tag: the label and the bucket of the pass that starts at it.
pub type Tag = (u8, u8);

struct Slot {
    disjoint: ID3D11Query,
    stamps: Vec<ID3D11Query>,
    tags: [Tag; STAMPS],
    len: usize,
}

#[derive(Default)]
pub struct Gpu {
    slots: Vec<Slot>,
    failed: bool,
    /// Frames ended, and frames read or given up.
    written: u64,
    read: u64,
    /// The current frame has begun and not ended.
    open: bool,
    pub disjoint: u32,
    pub lost: u32,
}

/// `GetData` without a flush; true once the result is in `out`.
fn ready<T>(ctx: &ID3D11DeviceContext, query: &ID3D11Query, out: &mut T) -> bool {
    let size = size_of::<T>() as u32;
    let flags = D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32;
    // The wrapper maps S_FALSE (not ready) to Ok like S_OK, so the vtable is called directly.
    let hr = unsafe {
        (Interface::vtable(ctx).GetData)(ctx.as_raw(), query.as_raw(), out as *mut T as *mut c_void, size, flags)
    };
    hr == S_OK
}

fn create(device: &ID3D11Device, kind: D3D11_QUERY) -> windows::core::Result<ID3D11Query> {
    let mut query = None;
    unsafe { device.CreateQuery(&D3D11_QUERY_DESC { Query: kind, MiscFlags: 0 }, Some(&mut query)) }?;
    query.ok_or_else(windows::core::Error::empty)
}

impl Gpu {
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Forgets the frames in flight, so a new run reads only its own.
    pub fn reset(&mut self) {
        self.read = self.written;
        self.disjoint = 0;
        self.lost = 0;
    }

    /// Creates the queries on the first call; `Err` once if that fails, and
    /// every later call returns `Ok(false)`.
    fn ensure(&mut self, device: &ID3D11Device) -> windows::core::Result<bool> {
        if self.failed {
            return Ok(false);
        }
        if self.slots.is_empty() {
            let slots = (0..SLOTS)
                .map(|_| {
                    Ok(Slot {
                        disjoint: create(device, D3D11_QUERY_TIMESTAMP_DISJOINT)?,
                        stamps: (0..STAMPS).map(|_| create(device, D3D11_QUERY_TIMESTAMP)).collect::<Result<_, _>>()?,
                        tags: [(0, 0); STAMPS],
                        len: 0,
                    })
                })
                .collect::<windows::core::Result<Vec<_>>>();
            match slots {
                Ok(slots) => self.slots = slots,
                Err(e) => {
                    self.failed = true;
                    return Err(e);
                }
            }
        }
        Ok(true)
    }

    /// Starts a frame: the disjoint query and its first timestamp.
    pub fn begin(&mut self, device: &ID3D11Device, ctx: &ID3D11DeviceContext, tag: Tag) -> windows::core::Result<()> {
        if !self.ensure(device)? {
            return Ok(());
        }
        if self.written - self.read >= SLOTS as u64 {
            self.read += 1;
            self.lost += 1;
        }
        let slot = &mut self.slots[(self.written % SLOTS as u64) as usize];
        unsafe {
            ctx.Begin(&slot.disjoint);
            ctx.End(&slot.stamps[0]);
        }
        slot.tags[0] = tag;
        slot.len = 1;
        self.open = true;
        Ok(())
    }

    /// A timestamp where the pass tagged `tag` starts.
    pub fn mark(&mut self, ctx: &ID3D11DeviceContext, tag: Tag) {
        if !self.open {
            return;
        }
        let slot = &mut self.slots[(self.written % SLOTS as u64) as usize];
        if slot.len < STAMPS - 1 {
            unsafe { ctx.End(&slot.stamps[slot.len]) };
            slot.tags[slot.len] = tag;
            slot.len += 1;
        }
    }

    /// Ends the frame: the last timestamp and the disjoint query.
    pub fn end(&mut self, ctx: &ID3D11DeviceContext) {
        if !self.open {
            return;
        }
        let slot = &mut self.slots[(self.written % SLOTS as u64) as usize];
        unsafe {
            ctx.End(&slot.stamps[slot.len]);
            ctx.End(&slot.disjoint);
        }
        slot.len += 1;
        self.open = false;
        self.written += 1;
    }

    /// Closes a frame that never reached its end; its slot is reused unread.
    pub fn abandon(&mut self, ctx: &ID3D11DeviceContext) {
        if self.open {
            unsafe { ctx.End(&self.slots[(self.written % SLOTS as u64) as usize].disjoint) };
            self.open = false;
            self.lost += 1;
        }
    }

    /// Hands every finished frame, oldest first, to `sink` as its timestamps,
    /// their tags and the tick frequency in Hz. Stops at the first frame the
    /// GPU has not finished.
    pub fn read_back(&mut self, ctx: &ID3D11DeviceContext, mut sink: impl FnMut(&[u64], &[Tag], u64)) {
        while self.read < self.written {
            let slot = &self.slots[(self.read % SLOTS as u64) as usize];
            let mut clock = D3D11_QUERY_DATA_TIMESTAMP_DISJOINT::default();
            if !ready(ctx, &slot.disjoint, &mut clock) {
                return;
            }
            let mut ticks = [0u64; STAMPS];
            if !slot.stamps[..slot.len].iter().zip(&mut ticks).all(|(stamp, t)| ready(ctx, stamp, t)) {
                return;
            }
            if clock.Disjoint.as_bool() || clock.Frequency == 0 {
                self.disjoint += 1;
            } else {
                sink(&ticks[..slot.len], &slot.tags[..slot.len], clock.Frequency);
            }
            self.read += 1;
        }
    }
}
