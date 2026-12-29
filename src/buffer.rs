//! Hugepage-advised aligned buffers and non-temporal streaming copies for large PCS buffers.

use core::{
    alloc::Layout,
    mem::{ManuallyDrop, MaybeUninit, align_of, size_of},
    ops::{Deref, DerefMut},
    ptr::NonNull,
    slice,
};

const HUGEPAGE_THRESHOLD: usize = 16 * 1024 * 1024; // 16 MiB (8 x 2 MiB THP; avoids glibc brk _int_memalign leak on 16 MiB codewords)

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
unsafe extern "C" {
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
unsafe fn alloc_mmap_hugepage(bytes: usize) -> Option<*mut u8> {
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;
    let raw = unsafe {
        mmap(
            core::ptr::null_mut(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == MAP_FAILED || raw.is_null() {
        return None;
    }
    advise_hugepage(raw.cast::<u8>(), bytes);
    Some(raw.cast::<u8>())
}

/// Advise the Linux kernel to back the page-aligned interior of `[ptr, ptr + bytes)` with
/// 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE = 14`), reducing minor page faults and
/// STLB misses on large PCS codewords, Merkle arenas, and sumcheck tables.
#[inline]
pub(crate) fn advise_hugepage(ptr: *mut u8, bytes: usize) {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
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
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    let _ = (ptr, bytes);
}

/// Pre-fault backing pages of an uninitialized slice in parallel across at most 8 disjoint
/// 2 MiB-aligned virtual address ranges, avoiding Linux THP/PMD lock contention at 16–32 threads.
pub(crate) fn prefault_uninit_slice<T>(slice: &mut [MaybeUninit<T>]) {
    let bytes = core::mem::size_of_val(slice);
    if bytes < HUGEPAGE_THRESHOLD {
        return;
    }
    const HUGE_PAGE: usize = 2 * 1024 * 1024;
    const PAGE: usize = 4096;
    let base = slice.as_mut_ptr() as usize;
    let end_addr = base + bytes;
    let aligned_start = base.next_multiple_of(HUGE_PAGE).min(end_addr);

    let mut addr = base;
    while addr < aligned_start {
        unsafe {
            core::ptr::write_volatile(addr as *mut u8, 0);
        }
        addr += PAGE;
    }
    if aligned_start >= end_addr {
        return;
    }

    let rem = end_addr - aligned_start;
    let num_hp = rem.div_ceil(HUGE_PAGE);
    let num_threads = p3_maybe_rayon::prelude::current_num_threads().clamp(1, 8);
    let hp_per_chunk = num_hp.div_ceil(num_threads).max(1);
    let chunk_bytes = hp_per_chunk * HUGE_PAGE;
    let num_chunks = rem.div_ceil(chunk_bytes);

    use p3_maybe_rayon::prelude::*;
    (0..num_chunks).into_par_iter().for_each(|cid| {
        let start = aligned_start + cid * chunk_bytes;
        let stop = (start + chunk_bytes).min(end_addr);
        let mut p = start;
        while p < stop {
            unsafe {
                core::ptr::write_volatile(p as *mut u8, 0);
            }
            p += PAGE;
        }
    });
}

/// Allocate a `Vec<MaybeUninit<T>>` of length `len` whose backing memory has been advised with
/// `MADV_HUGEPAGE`, bypassing single-threaded zero-fill while remaining sound under Rust's
/// initialization rules.
#[inline]
pub(crate) fn huge_uninit_vec<T: Copy>(len: usize) -> Vec<MaybeUninit<T>> {
    let mut v = Vec::<MaybeUninit<T>>::with_capacity(len);
    let bytes = len.saturating_mul(size_of::<T>());
    advise_hugepage(v.as_mut_ptr().cast::<u8>(), bytes);
    // SAFETY: `MaybeUninit<T>` requires no initialization and `v.capacity() >= len`.
    unsafe {
        v.set_len(len);
    }
    v
}

/// Convert a fully initialized `Vec<MaybeUninit<T>>` into `Vec<T>` with zero copying.
///
/// # Safety
/// Every element of `v` must have been initialized.
#[inline]
pub(crate) unsafe fn assume_init_vec<T>(v: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut v = ManuallyDrop::new(v);
    let ptr = v.as_mut_ptr().cast::<T>();
    let len = v.len();
    let cap = v.capacity();
    // SAFETY: `MaybeUninit<T>` has identical layout to `T` and caller guarantees full init.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

/// Copy `src` into an uninitialized slice `dst` and return it as an initialized mutable slice.
#[inline]
pub(crate) fn write_slice<'a, T: Copy>(dst: &'a mut [MaybeUninit<T>], src: &[T]) -> &'a mut [T] {
    assert_eq!(dst.len(), src.len());
    // SAFETY: `MaybeUninit<T>` has identical layout to `T`; slices are disjoint and equal length.
    unsafe {
        core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<T>(), src.len());
        slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<T>(), dst.len())
    }
}

/// Fill an uninitialized slice with `value` and return it as an initialized mutable slice.
#[inline]
pub(crate) fn fill_uninit_slice<T: Copy>(dst: &mut [MaybeUninit<T>], value: T) -> &mut [T] {
    dst.fill(MaybeUninit::new(value));
    // SAFETY: Every element of `dst` was just initialized with `value`.
    unsafe { slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<T>(), dst.len()) }
}

/// View a fully initialized `&[MaybeUninit<T>]` as `&[T]`.
///
/// # Safety
/// Every element of `slice` must have been initialized.
#[inline]
pub(crate) unsafe fn slice_assume_init_ref<T>(s: &[MaybeUninit<T>]) -> &[T] {
    // SAFETY: `MaybeUninit<T>` has identical layout to `T` and caller guarantees full init.
    unsafe { slice::from_raw_parts(s.as_ptr().cast::<T>(), s.len()) }
}

/// Reinterpret an initialized `&mut [T]` as `&mut [MaybeUninit<T>]` for write-only kernels.
///
/// # Safety
/// The callee must never write uninitialized values into the returned slice.
#[inline]
pub(crate) unsafe fn slice_as_uninit_mut<T>(s: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has identical layout to `T`; caller ensures only initialized `T`
    // values are written through the returned slice.
    unsafe { slice::from_raw_parts_mut(s.as_mut_ptr().cast::<MaybeUninit<T>>(), s.len()) }
}

/// 64-byte (or page-aligned anonymous `mmap` + `MADV_HUGEPAGE` for `>= 16 MiB` on Linux) aligned
/// heap buffer for large PCS codewords, Merkle arenas, and AVX-512 scratch buffers.
///
/// Large buffers (`>= 16 MiB`) bypass glibc's dynamic `brk` threshold via direct anonymous `mmap`
/// and `MADV_HUGEPAGE` on Linux, guaranteeing page/64-byte alignment, 2 MiB THP backing, immediate
/// OS reclamation on `Drop`, and zero `_int_memalign` `brk` fragmentation. Smaller buffers use
/// 64-byte alignment for split-free AVX-512 loads/stores.
pub struct AlignedBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    align: usize,
    via_mmap: bool,
}

// SAFETY: `AlignedBuf<T>` owns its allocation exclusively, like `Vec<T>`.
unsafe impl<T: Send> Send for AlignedBuf<T> {}
unsafe impl<T: Sync> Sync for AlignedBuf<T> {}

impl AlignedBuf<crate::algebra::fields::Poly128> {
    /// Allocate a zero-initialized 64-byte (or page-aligned `mmap` for `>= 16 MiB`) `Poly128` buffer.
    pub(crate) fn new_zeroed(len: usize) -> Self {
        type T = crate::algebra::fields::Poly128;
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                align: align_of::<T>().max(64),
                via_mmap: false,
            };
        }
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("AlignedBuf allocation size overflow");
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if bytes >= HUGEPAGE_THRESHOLD
            && let Some(raw) = unsafe { alloc_mmap_hugepage(bytes) }
        {
            // Anonymous `mmap` pages are guaranteed zero-initialized by the OS kernel.
            #[allow(clippy::cast_ptr_alignment)]
            let ptr = NonNull::new(raw.cast::<T>()).expect("non-null mmap");
            return Self {
                ptr,
                len,
                align: 4096.max(align_of::<T>()),
                via_mmap: true,
            };
        }
        let align = if bytes >= HUGEPAGE_THRESHOLD {
            4096.max(align_of::<T>())
        } else {
            64.max(align_of::<T>())
        };
        let layout = Layout::from_size_align(bytes, align).expect("invalid AlignedBuf layout");
        // SAFETY: `layout` has non-zero size, `align >= align_of::<T>()`, and zero is valid for `Poly128`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        #[allow(clippy::cast_ptr_alignment)]
        let Some(ptr) = NonNull::new(raw.cast::<T>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        advise_hugepage(raw, bytes);
        Self {
            ptr,
            len,
            align,
            via_mmap: false,
        }
    }
}

impl<T: Copy> AlignedBuf<MaybeUninit<T>> {
    /// Allocate an uninitialized aligned buffer of `len` elements with `MADV_HUGEPAGE` for `>= 16 MiB`.
    pub(crate) fn new_uninit(len: usize) -> Self {
        if len == 0 || size_of::<T>() == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len,
                align: align_of::<T>().max(64),
                via_mmap: false,
            };
        }
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("AlignedBuf allocation size overflow");
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if bytes >= HUGEPAGE_THRESHOLD
            && let Some(raw) = unsafe { alloc_mmap_hugepage(bytes) }
        {
            #[allow(clippy::cast_ptr_alignment)]
            let ptr = NonNull::new(raw.cast::<MaybeUninit<T>>()).expect("non-null mmap");
            return Self {
                ptr,
                len,
                align: 4096.max(align_of::<T>()),
                via_mmap: true,
            };
        }
        let align = if bytes >= HUGEPAGE_THRESHOLD {
            4096.max(align_of::<T>())
        } else {
            64.max(align_of::<T>())
        };
        let layout = Layout::from_size_align(bytes, align).expect("invalid AlignedBuf layout");
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw.cast::<MaybeUninit<T>>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        advise_hugepage(raw, bytes);
        Self {
            ptr,
            len,
            align,
            via_mmap: false,
        }
    }

    /// Pre-fault backing pages in parallel across disjoint 2 MiB-aligned virtual address ranges
    /// so subsequent strided multi-threaded scatter passes never collide on the same PMD/THP lock.
    pub(crate) fn prefault_parallel(&mut self) {
        prefault_uninit_slice(self);
    }

    /// Convert this buffer into an initialized `AlignedBuf<T>` with zero copying.
    ///
    /// # Safety
    /// Every element in `0..self.len` must have been initialized.
    #[inline]
    pub(crate) unsafe fn assume_init(self) -> AlignedBuf<T> {
        let me = ManuallyDrop::new(self);
        AlignedBuf {
            ptr: me.ptr.cast::<T>(),
            len: me.len,
            align: me.align,
            via_mmap: me.via_mmap,
        }
    }
}

impl<T> AlignedBuf<T> {
    #[inline]
    #[allow(clippy::needless_pass_by_ref_mut)] // Takes `&mut self` to enforce exclusive write access.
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
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if self.via_mmap {
                unsafe {
                    let _ = munmap(self.ptr.as_ptr().cast::<core::ffi::c_void>(), bytes);
                }
                return;
            }
            #[cfg(not(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            let _ = self.via_mmap;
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
    if (dst as usize).trailing_zeros() >= 6 && bytes.trailing_zeros() >= 6 {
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
