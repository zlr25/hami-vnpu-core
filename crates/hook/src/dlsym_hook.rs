//! Interpose `dlsym` so explicit `libascendcl.so` lookups (notably from
//! torch_npu) resolve to libvnpu's accounting wrappers. Internal resolution
//! uses `limiter::dynamic::raw_dlsym_lookup` to avoid recursing into this hook.
//!
//! `dlsym` is a naked trampoline: for `RTLD_NEXT` it resolves libc's real
//! `dlsym` and tail-jumps so glibc sees the original caller on the stack
//! (RTLD_NEXT searches from the caller onward). Other handles fall through to
//! `dlsym_dispatch`.
//!
//! Based on the approach in Project-HAMi/HAMi-core#315.

use std::arch::naked_asm;
use std::ffi::{CStr, c_void};
use std::ptr;

use limiter::dynamic;

/// Allocation/free/query entry points that affect HBM accounting.
const HOOKED_SYMBOLS: &[&[u8]] = &[
    b"aclrtMalloc\0",
    b"aclrtMallocAlign32\0",
    b"aclrtMallocCached\0",
    b"aclrtMallocWithCfg\0",
    b"aclrtMallocForTaskScheduler\0",
    b"aclrtMallocPhysical\0",
    b"aclrtFree\0",
    b"aclrtFreeWithDevSync\0",
    b"aclrtFreePhysical\0",
    b"aclrtMemRetainAllocationHandle\0",
    b"aclrtGetMemInfo\0",
];

fn hooked_address(name: &CStr) -> Option<*mut c_void> {
    let bytes = name.to_bytes_with_nul();
    Some(match bytes {
        b"aclrtMalloc\0" => crate::memory_acl::aclrtMalloc as *mut c_void,
        b"aclrtMallocAlign32\0" => crate::memory_acl::aclrtMallocAlign32 as *mut c_void,
        b"aclrtMallocCached\0" => crate::memory_acl::aclrtMallocCached as *mut c_void,
        b"aclrtMallocWithCfg\0" => crate::memory_acl::aclrtMallocWithCfg as *mut c_void,
        b"aclrtMallocForTaskScheduler\0" => {
            crate::memory_acl::aclrtMallocForTaskScheduler as *mut c_void
        }
        b"aclrtMallocPhysical\0" => crate::memory_acl::aclrtMallocPhysical as *mut c_void,
        b"aclrtFree\0" => crate::memory_acl::aclrtFree as *mut c_void,
        b"aclrtFreeWithDevSync\0" => crate::memory_acl::aclrtFreeWithDevSync as *mut c_void,
        b"aclrtFreePhysical\0" => crate::memory_acl::aclrtFreePhysical as *mut c_void,
        b"aclrtMemRetainAllocationHandle\0" => {
            crate::memory_acl::aclrtMemRetainAllocationHandle as *mut c_void
        }
        b"aclrtGetMemInfo\0" => crate::memory_acl::aclrtGetMemInfo as *mut c_void,
        _ => return None,
    })
}

fn handle_is_ascendcl(handle: *mut c_void) -> bool {
    if handle.is_null() || handle == libc::RTLD_NEXT.cast() || handle == libc::RTLD_DEFAULT.cast() {
        return false;
    }
    let mut lm: *mut limiter::dynamic::LinkMap = ptr::null_mut();
    if unsafe {
        libc::dlinfo(
            handle,
            libc::RTLD_DI_LINKMAP,
            &mut lm as *mut _ as *mut c_void,
        )
    } != 0
        || lm.is_null()
    {
        return false;
    }
    let name_ptr = unsafe { (*lm).l_name };
    if name_ptr.is_null() {
        return false;
    }
    let name = unsafe { CStr::from_ptr(name_ptr) };
    let path = name.to_bytes();
    let basename = path.rsplit(|byte| *byte == b'/').next().unwrap_or(path);
    basename == b"libascendcl.so" || basename.starts_with(b"libascendcl.so.")
}

#[inline]
fn is_hooked_symbol(name: &CStr) -> bool {
    let bytes = name.to_bytes_with_nul();
    HOOKED_SYMBOLS.contains(&bytes)
}

/// Return libc's real `dlsym` for the trampoline's RTLD_NEXT tail-jump.
#[unsafe(no_mangle)]
extern "C" fn resolve_real_dlsym() -> *mut c_void {
    dynamic::real_dlsym_fn()
        .map(|f| f as *mut c_void)
        .unwrap_or(ptr::null_mut())
}

/// Handle non-RTLD_NEXT requests: redirect whitelisted symbols from
/// `libascendcl.so` handles; pass everything else to the real `dlsym`.
///
/// # Safety
/// Follows the libc `dlsym` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dlsym_dispatch(
    handle: *mut c_void,
    symbol: *const libc::c_char,
) -> *mut c_void {
    let raw = dynamic::raw_dlsym_lookup;

    if !limiter::config::vnpu_configuration_requested() {
        return unsafe { raw(handle, symbol) };
    }

    if symbol.is_null() {
        return unsafe { raw(handle, symbol) };
    }
    let name = unsafe { CStr::from_ptr(symbol) };

    if !is_hooked_symbol(name) {
        return unsafe { raw(handle, symbol) };
    }

    if !handle_is_ascendcl(handle) {
        return unsafe { raw(handle, symbol) };
    }

    let Some(address) = hooked_address(name) else {
        return unsafe { raw(handle, symbol) };
    };

    let native = unsafe { raw(handle, symbol) };
    if native.is_null() {
        return native;
    }

    address
}

/// Naked trampoline exported as `dlsym`. For `RTLD_NEXT` it resolves the real
/// libc `dlsym` and jump to it, preserving the original caller so glibc
/// searches from the correct DSO. Other handles tail-jump to `dlsym_dispatch`.
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn dlsym(handle: *mut c_void, symbol: *const libc::c_char) -> *mut c_void {
    naked_asm!(
        "endbr64",
        "cmp rdi, -1",
        "jne {dispatch}",
        "push rdi",
        "push rsi",
        "sub rsp, 8",
        "call {resolve}",
        "add rsp, 8",
        "pop rsi",
        "pop rdi",
        "test rax, rax",
        "je 2f",
        "jmp rax",
        "2:",
        "xor eax, eax",
        "ret",
        dispatch = sym dlsym_dispatch,
        resolve = sym resolve_real_dlsym,
    )
}

/// Naked trampoline for aarch64. Same logic as x86_64 but uses the ARM
/// calling convention.
#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
#[unsafe(naked)]
pub unsafe extern "C" fn dlsym(handle: *mut c_void, symbol: *const libc::c_char) -> *mut c_void {
    naked_asm!(
        ".inst 0xd503245f",  // BTI c
        "cmn x0, #1",
        "b.ne {dispatch}",
        "stp x0, x1, [sp, #-32]!",
        "str x30, [sp, #16]",
        "bl {resolve}",
        "mov x16, x0",
        "ldr x30, [sp, #16]",
        "ldp x0, x1, [sp], #32",
        "cbz x16, 2f",
        "br x16",
        "2:",
        "mov x0, xzr",
        "ret",
        dispatch = sym dlsym_dispatch,
        resolve = sym resolve_real_dlsym,
    )
}
