//! The engine's heap arena.

use std::ffi::c_void;

use windows::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};

use crate::utils::{ModuleInfo, SignatureHook, inject_hook, log, log_warn, read};

/// What `VirtualQuery` says of the pages at `address`; all zero if it fails.
fn query(address: usize) -> MEMORY_BASIC_INFORMATION {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    match unsafe { VirtualQuery(Some(address as *const c_void), &mut info, size) } {
        0 => MEMORY_BASIC_INFORMATION::default(),
        _ => info,
    }
}

/// Whether the `size` bytes at `block`, whose pages `info` describes, are the
/// untouched pages of a fresh private allocation: committed in one run, inside
/// an allocation that starts less than 64 KiB before `block` (the heap's
/// random start offset and its header), with a zero first and last qword.
fn untouched_allocation(block: usize, size: usize, info: &MEMORY_BASIC_INFORMATION) -> bool {
    let header = block.wrapping_sub(info.AllocationBase as usize);
    let committed_end = info.BaseAddress as usize + info.RegionSize;
    info.State == MEM_COMMIT
        && info.Type == MEM_PRIVATE
        && header < 0x10000
        && size >= 8
        && block.checked_add(size).is_some_and(|end| end <= committed_end)
        && unsafe { read::<u64>(block) == 0 && read::<u64>(block + size - 8) == 0 }
}

/// Skips the startup fill that writes zeros over the whole 2.93 GiB heap
/// arena, when the arena's pages are fresh and so read as zero already. The
/// game then starts without touching all 3 GiB, and only the pages it uses
/// become resident.
///
/// # How it was found
///
/// `WinMain` (`FUN_1401c8bb0`) first calls `FUN_1403c7f30`, which allocates
/// the arena every engine allocation comes from and fills it with zeros:
///
/// ```text
/// MOV  EBX,0xbba41800
/// MOV  ECX,EBX
/// CALL _malloc_base
/// MOV  [DAT_1406f6a30],RAX
/// TEST RAX,RAX
/// JZ   skip
/// MOV  R8D,EBX                ; size
///                             <- hook
/// XOR  EDX,EDX
/// MOV  RCX,RAX
/// CALL memset                 ; memset(arena, 0, 0xbba41800)
/// ```
///
/// A block this large is far above the Windows heap's threshold for its own
/// `VirtualAlloc` region, and the memory manager hands out fresh pages that
/// read as zero on first touch. The `memset` writes every one of those pages,
/// so the whole arena becomes resident although play uses less than a third
/// of it.
///
/// # Why it works
///
/// At the hook RAX is the arena and R8 the fill size. `VirtualQuery` must show
/// the arena committed and private, in an allocation that starts less than 64
/// KiB before it. The heap gives a block this large its own `VirtualAlloc`
/// region and starts it at a random page offset inside the first 64 KiB, after
/// a 0x40-byte header: the game's arena starts 0x4040 bytes in. Nothing else
/// fits in that space. A debug heap fills new blocks with a pattern, so a zero
/// first and last qword is required too. Then R8 is set to 0 and the `memset`
/// writes nothing; the arena reads as zero either way. Otherwise the fill runs
/// as before. The hook fires once, before the title screen. It applies at every
/// aspect ratio.
pub fn skip_arena_zero_fill(module: &ModuleInfo) -> bool {
    const ARENA_FILL_SIG: &str = "8B CB    E8 ?? ?? ?? ??    48 89 05 ?? ?? ?? ??    48 85 C0    74 ??    44 8B C3    \
         33 D2    48 8B C8    E8";
    const BEFORE_FILL: usize = 22;

    let sig = SignatureHook { tag: "heap (arena fill)", signature: ARENA_FILL_SIG, offset: BEFORE_FILL };
    inject_hook(module, &sig, |ctx| {
        let (arena, size) = (ctx.rax as usize, ctx.r8 as usize);
        let info = query(arena);
        if untouched_allocation(arena, size, &info) {
            ctx.r8 = 0;
            log(&format!("heap (arena fill): skipped, {} MB at {arena:#x} are fresh pages", size >> 20));
        } else {
            log_warn(&format!(
                "heap (arena fill): kept, {} MB at {arena:#x} are not one fresh allocation (allocation {:#x}, \
                 state {:#x}, type {:#x}, committed to {:#x}, first qword {:#x})",
                size >> 20,
                info.AllocationBase as usize,
                info.State.0,
                info.Type.0,
                info.BaseAddress as usize + info.RegionSize,
                unsafe { read::<u64>(arena) }
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use windows::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    use super::*;

    #[test]
    fn untouched_allocation_accepts_only_fresh_zero_pages() {
        const SIZE: usize = 1 << 20;
        let base = unsafe { VirtualAlloc(None, SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let untouched = |block: usize, size: usize| untouched_allocation(block, size, &query(block));
        assert!(untouched(base, SIZE));
        assert!(untouched(base + 0x40, SIZE - 0x40));
        assert!(untouched(base + 0x4040, SIZE - 0x4040));
        assert!(!untouched(base + 0x10000, SIZE - 0x10000));
        assert!(!untouched(base, SIZE + 0x1000));
        unsafe { (base as *mut u64).add(SIZE / 8 - 1).write(0xBAAD_F00D) };
        assert!(!untouched(base, SIZE));
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) }.unwrap();

        let stack = [0u64; 4];
        assert!(!untouched(stack.as_ptr() as usize, size_of_val(&stack)));
        assert!(!untouched(0x10, 0x100));
    }
}
