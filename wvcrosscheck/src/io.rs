// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! File access: read-only source opening (without touching atime where the OS allows),
//! positional reads, anonymous temporary files, free space, priorities.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};

/// Open a source file read-only. On Linux `O_NOATIME` is tried first (allowed for the
/// file's owner and root) so that reading does not change the access time.
pub fn open_source(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(f) = OpenOptions::new().read(true).custom_flags(libc::O_NOATIME | libc::O_NOFOLLOW).open(path) {
            return Ok(f);
        }
    }
    #[cfg(unix)]
    {
        OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW).open(path)
    }
    #[cfg(not(unix))]
    {
        OpenOptions::new().read(true).open(path)
    }
}

/// Read `buf.len()` bytes at `off` (fewer only at the end of the file).
pub fn read_at_full(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match f.read_at(&mut buf[n..], off + n as u64) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// Read exactly `len` bytes at `off` into a new vector (error if the file is shorter).
pub fn read_vec(f: &File, off: u64, len: usize) -> io::Result<Vec<u8>> {
    let mut v = vec![0u8; len];
    let n = read_at_full(f, &mut v, off)?;
    if n != len {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
    }
    Ok(v)
}

/// Tell the kernel the file is read sequentially / is no longer needed in the page cache.
pub fn advise(f: &File, sequential: bool) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let adv = if sequential { libc::POSIX_FADV_SEQUENTIAL } else { libc::POSIX_FADV_DONTNEED };
        // SAFETY: plain syscall on an open descriptor.
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, adv) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (f, sequential);
}

/// An anonymous temporary file in `dir`: created and immediately unlinked, so it disappears
/// when it is closed, whatever happens to the process (error, panic, Ctrl-C, kill -9).
pub fn anon_temp(dir: &Path, tag: &str) -> io::Result<File> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = dir.join(format!(".wvcrosscheck-{}-{n}-{tag}.tmp", std::process::id()));
    let f = OpenOptions::new().read(true).write(true).create_new(true).open(&p)?;
    std::fs::remove_file(&p)?;
    Ok(f)
}

/// Bytes available to this user on the file system holding `dir`.
pub fn free_space(dir: &Path) -> io::Result<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c = CString::new(dir.as_os_str().as_bytes()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path"))?;
    // SAFETY: statvfs fills the zeroed struct; `c` is a NUL-terminated path.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c.as_ptr(), &mut s) != 0 {
            return Err(io::Error::last_os_error());
        }
        #[allow(clippy::unnecessary_cast)]
        Ok(s.f_bavail as u64 * s.f_frsize as u64)
    }
}

/// Lowest CPU priority, and the idle I/O class on Linux.
pub fn be_nice() -> String {
    let mut done = Vec::new();
    // SAFETY: plain syscalls on the calling process.
    unsafe {
        if libc::setpriority(libc::PRIO_PROCESS, 0, 19) == 0 {
            done.push("nice 19");
        }
        #[cfg(target_os = "linux")]
        {
            // ioprio_set(IOPRIO_WHO_PROCESS, 0, IOPRIO_PRIO_VALUE(IOPRIO_CLASS_IDLE, 0))
            const IOPRIO_WHO_PROCESS: libc::c_long = 1;
            const IOPRIO_CLASS_IDLE: libc::c_long = 3;
            if libc::syscall(libc::SYS_ioprio_set, IOPRIO_WHO_PROCESS, 0 as libc::c_long, IOPRIO_CLASS_IDLE << 13) == 0 {
                done.push("I/O class idle");
            }
        }
    }
    done.join(", ")
}

/// glibc only: every allocation of 1 MiB or more gets its own memory mapping, which goes
/// back to the OS when it is freed. (By default glibc raises that threshold, up to 32 MiB,
/// each time such a block is freed; the multi-megabyte wrapper trailers and stream
/// buffers of the worker threads then stay in the per-thread heaps, and the resident size
/// grows with every large trailer seen.)
pub fn release_large_allocations() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: mallopt() only changes an allocator parameter; called before any thread starts.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 1 << 20);
    }
}
