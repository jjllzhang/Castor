//! Hugepage-advised aligned buffers and non-temporal streaming copies for large PCS buffers.

use core::alloc::Layout;
use core::mem::{align_of, size_of};
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use core::slice;

const HUGEPAGE_THRESHOLD: usize = 2 * 1024 * 1024; // 2 MiB

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
}

/// Advise the Linux kernel to back the page-aligned interior of `[ptr, ptr + bytes)` with
/// 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE = 14`), dramatically reducing minor page
/// faults and STLB misses on large PCS codewords, Merkle arenas, and sumcheck tables.
#[inline]
pub(crate) fn advise_hugepage(ptr: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    if bytes >= HUGEPAGE_THRESHOLD {
        const MADV_HUGEPAGE: i32 = 14;
        const PAGE: usize = 4096;
        let start = (ptr as usize).next_multiple_of(PAGE);
        let end = (ptr as usize + bytes) & !(PAGE - 1);
        if end > start {
            unsafe {
                let _ = madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, bytes);
}

/// Allocate a `Vec<T>` of length `len` whose backing memory has been advised with `MADV_HUGEPAGE`,
/// bypassing single-threaded zero-fill.
///
/// # Safety
/// - `T` must be a plain-old-data type with no drop glue and where every bit pattern is valid.
/// - Caller must initialize every element before reading it (or only pass to routines that
///   overwrite every element).
#[inline]
pub(crate) unsafe fn uninit_huge_vec<T: Copy>(len: usize) -> Vec<T> {
    let mut v = Vec::<T>::with_capacity(len);
    let bytes = len.saturating_mul(size_of::<T>());
    advise_hugepage(v.as_mut_ptr().cast::<u8>(), bytes);
    // SAFETY: Caller upholds POD validity and full initialization before read.
    unsafe {
        v.set_len(len);
    }
    v
}

/// 64-byte (or 4096-byte for `>= 2 MiB`) aligned heap buffer backed by `MADV_HUGEPAGE` on Linux.
///
/// Guarantees 64-byte alignment of the base pointer so AVX-512 non-temporal streaming stores
/// (`_mm512_stream_si512`) can scatter cache-line-multiple blocks with zero Read-For-Ownership.
pub(crate) struct AlignedBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedBuf<T>` owns its allocation exclusively, like `Vec<T>`.
unsafe impl<T: Send> Send for AlignedBuf<T> {}
unsafe impl<T: Sync> Sync for AlignedBuf<T> {}

impl<T: Copy> AlignedBuf<T> {
    /// Allocate an uninitialized aligned buffer of `len` elements with `MADV_HUGEPAGE`.
    ///
    /// # Safety
    /// - `T` must be a POD type where every bit pattern is valid.
    /// - Caller must initialize every element before reading it.
    pub(crate) unsafe fn new_uninit(len: usize) -> Self {
        if len == 0 || size_of::<T>() == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len,
                align: align_of::<T>().max(64),
            };
        }
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("AlignedBuf allocation size overflow");
        let align = if bytes >= HUGEPAGE_THRESHOLD {
            4096.max(align_of::<T>())
        } else {
            64.max(align_of::<T>())
        };
        let layout = Layout::from_size_align(bytes, align).expect("invalid AlignedBuf layout");
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw.cast::<T>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        advise_hugepage(raw, bytes);
        Self { ptr, len, align }
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }
}

impl<T> Deref for AlignedBuf<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for AlignedBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        if self.len > 0 && size_of::<T>() > 0 {
            let bytes = self.len * size_of::<T>();
            let layout = Layout::from_size_align(bytes, self.align).unwrap();
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), layout);
            }
        }
    }
}

/// Non-temporal streaming copy (`_mm512_stream_si512`) when `dst` is 64-byte aligned and
/// `bytes` is a multiple of 64 bytes; eliminates Read-For-Ownership DRAM traffic and L1/L2
/// cache pollution when scattering into large cold parity arrays (`>= 16 MiB`).
///
/// Caller must call `stream_fence()` after completing a batch of streaming stores before
/// reading the written memory.
#[inline(always)]
pub(crate) unsafe fn stream_copy_bytes(src: *const u8, dst: *mut u8, bytes: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if (dst as usize) & 63 == 0 && bytes & 63 == 0 {
        use core::arch::x86_64::{_mm512_loadu_si512, _mm512_stream_si512};
        let mut off = 0;
        unsafe {
            while off < bytes {
                let v = _mm512_loadu_si512(src.add(off).cast());
                _mm512_stream_si512(dst.add(off).cast(), v);
                off += 64;
            }
        }
        return;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, bytes);
    }
}

#[inline(always)]
pub(crate) fn stream_fence() {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
}
