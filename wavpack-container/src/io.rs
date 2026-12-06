// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Read-only file access: opening a source without touching it, positional reads.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};

/// Open a source file read-only, without following a symbolic link in the last path
/// component. On Linux `O_NOATIME` is tried first (allowed for the file's owner and root),
/// so that reading does not change the access time.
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

/// Read `buf.len()` bytes at `off` (fewer only at the end of the file); returns the number
/// of bytes read.
pub fn read_at_full(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        #[cfg(unix)]
        let r = f.read_at(&mut buf[n..], off + n as u64);
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(f, &mut buf[n..], off + n as u64);
        match r {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// Read exactly `len` bytes at `off` into a new vector (an error if the file is shorter).
pub fn read_vec(f: &File, off: u64, len: usize) -> io::Result<Vec<u8>> {
    let mut v = vec![0u8; len];
    let n = read_at_full(f, &mut v, off)?;
    if n != len {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
    }
    Ok(v)
}
