//! Per-thread allocation totals for measured public calls.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// System allocator with per-thread totals.
pub struct Counter;
thread_local! {
    static TOTAL: Cell<(usize, usize)> = const { Cell::new((0,0)) };
}
fn bill(bytes: usize) {
    let _ = TOTAL.try_with(|total| {
        let (calls, allocated) = total.get();
        total.set((calls.saturating_add(1), allocated.saturating_add(bytes)));
    });
}
// SAFETY: all memory operations forward their original arguments to System.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bill(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bill(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}
/// Return the result and (allocation calls, total bytes), excluding its drop.
pub fn measure<T>(call: impl FnOnce() -> T) -> (T, (usize, usize)) {
    let before = TOTAL.with(Cell::get);
    let result = call();
    let after = TOTAL.with(Cell::get);
    (result, (after.0 - before.0, after.1 - before.1))
}
