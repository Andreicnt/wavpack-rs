// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Minimal streaming bindings to libwavpack (C): an encoder that hands out finished blocks
//! and a decoder that reads a `.wv` file through a seekable reader. Only the functions
//! wvcrosscheck needs are declared (by hand, no bindgen).

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::File;
use wavpack_rs::EncodeConfig;

#[repr(C)]
struct WavpackStreamReader64 {
    read_bytes: extern "C" fn(*mut c_void, *mut c_void, i32) -> i32,
    write_bytes: extern "C" fn(*mut c_void, *mut c_void, i32) -> i32,
    get_pos: extern "C" fn(*mut c_void) -> i64,
    set_pos_abs: extern "C" fn(*mut c_void, i64) -> c_int,
    set_pos_rel: extern "C" fn(*mut c_void, i64, c_int) -> c_int,
    push_back_byte: extern "C" fn(*mut c_void, c_int) -> c_int,
    get_length: extern "C" fn(*mut c_void) -> i64,
    can_seek: extern "C" fn(*mut c_void) -> c_int,
    truncate_here: extern "C" fn(*mut c_void) -> c_int,
    close: extern "C" fn(*mut c_void) -> c_int,
}

#[repr(C)]
struct WavpackConfig {
    bitrate: f32,
    shaping_weight: f32,
    bits_per_sample: c_int,
    bytes_per_sample: c_int,
    qmode: c_int,
    flags: c_int,
    xmode: c_int,
    num_channels: c_int,
    float_norm_exp: c_int,
    block_samples: i32,
    worker_threads: i32,
    sample_rate: i32,
    channel_mask: i32,
    md5_checksum: [u8; 16],
    md5_read: u8,
    num_tag_strings: c_int,
    tag_strings: *mut *mut c_char,
}

type WavpackContext = c_void;
type BlockOutput = extern "C" fn(*mut c_void, *mut c_void, i32) -> c_int;

extern "C" {
    fn WavpackGetLibraryVersionString() -> *const c_char;
    fn WavpackOpenFileInputEx64(
        reader: *mut WavpackStreamReader64,
        wv_id: *mut c_void,
        wvc_id: *mut c_void,
        error: *mut c_char,
        flags: c_int,
        norm_offset: c_int,
    ) -> *mut WavpackContext;
    fn WavpackGetNumChannels(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetNumSamples64(wpc: *mut WavpackContext) -> i64;
    fn WavpackGetNumErrors(wpc: *mut WavpackContext) -> c_int;
    fn WavpackUnpackSamples(wpc: *mut WavpackContext, buffer: *mut i32, samples: u32) -> u32;
    fn WavpackCloseFile(wpc: *mut WavpackContext) -> *mut WavpackContext;
    fn WavpackGetErrorMessage(wpc: *mut WavpackContext) -> *mut c_char;
    fn WavpackGetWrapperBytes(wpc: *mut WavpackContext) -> u32;
    fn WavpackGetWrapperData(wpc: *mut WavpackContext) -> *mut u8;
    fn WavpackFreeWrapper(wpc: *mut WavpackContext);
    fn WavpackSeekTrailingWrapper(wpc: *mut WavpackContext);

    fn WavpackOpenFileOutput(blockout: BlockOutput, wv_id: *mut c_void, wvc_id: *mut c_void) -> *mut WavpackContext;
    fn WavpackSetFileInformation(wpc: *mut WavpackContext, file_extension: *const c_char, file_format: u8);
    fn WavpackSetConfiguration64(wpc: *mut WavpackContext, config: *mut WavpackConfig, total_samples: i64, chan_ids: *const u8) -> c_int;
    fn WavpackPackInit(wpc: *mut WavpackContext) -> c_int;
    fn WavpackPackSamples(wpc: *mut WavpackContext, sample_buffer: *mut i32, sample_count: u32) -> c_int;
    fn WavpackFlushSamples(wpc: *mut WavpackContext) -> c_int;
    fn WavpackAddWrapper(wpc: *mut WavpackContext, data: *mut c_void, bcount: u32) -> c_int;
}

const OPEN_WRAPPER: c_int = 0x4;
const OPEN_DSD_NATIVE: c_int = 0x100;
const OPEN_ALT_TYPES: c_int = 0x400;

/// libwavpack's version string (`WavpackGetLibraryVersionString()`).
pub fn library_version() -> String {
    // SAFETY: libwavpack returns a pointer to a static NUL-terminated string.
    unsafe { CStr::from_ptr(WavpackGetLibraryVersionString()).to_string_lossy().into_owned() }
}

/// Whether the linked libwavpack contains the x86-64 assembly: known for a library built by
/// build.rs; for a system library, looked up as a dynamic symbol (often hidden by the
/// library's export list, then "unknown").
pub fn asm_status() -> String {
    let built = env!("WVX_LIB_ASM");
    if built != "unknown" {
        return built.to_string();
    }
    #[cfg(unix)]
    {
        for sym in [c"unpack_decorr_stereo_pass_cont_x64", c"pack_decorr_stereo_pass_cont_x64", c"log2buffer_x64"] {
            // SAFETY: dlsym with RTLD_DEFAULT and a NUL-terminated name only looks the
            // symbol up; the pointer is not used.
            let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, sym.as_ptr()) };
            if !p.is_null() {
                return "yes (x64 symbols found in the loaded library)".into();
            }
        }
    }
    "unknown (system library; the x86-64 symbols are not exported)".into()
}

// ---------------------------------------------------------------- encoder

extern "C" fn block_out(id: *mut c_void, data: *mut c_void, bcount: i32) -> c_int {
    // SAFETY: `id` is the `Box<Vec<u8>>` pointer CEncoder::new() passed to
    // WavpackOpenFileOutput(); it lives as long as the context and is only touched from the
    // thread that calls libwavpack. libwavpack passes `bcount` valid bytes at `data`.
    unsafe {
        let v = &mut *(id as *mut Vec<u8>);
        v.extend_from_slice(std::slice::from_raw_parts(data as *const u8, bcount.max(0) as usize));
    }
    1
}

/// libwavpack encoder with the configuration of a `wavpack_rs::EncodeConfig`, fed the same
/// way the wavpack command-line program feeds it. Finished blocks are collected in an
/// internal buffer ([`CEncoder::take`]).
pub struct CEncoder {
    wpc: *mut WavpackContext,
    out: Box<Vec<u8>>,
}

// SAFETY: the context is used by one thread at a time (moved, never shared).
unsafe impl Send for CEncoder {}

impl CEncoder {
    /// `WavpackOpenFileOutput()`, `WavpackSetFileInformation()`, `WavpackSetConfiguration64()`,
    /// `WavpackAddWrapper(header)`, `WavpackPackInit()`.
    pub fn new(cfg: &EncodeConfig, total_frames: u64) -> Result<CEncoder, String> {
        let mut out: Box<Vec<u8>> = Box::default();
        let mut config = WavpackConfig {
            bitrate: 0.0,
            shaping_weight: 0.0,
            bits_per_sample: cfg.bits_per_sample as c_int,
            bytes_per_sample: cfg.bytes_per_sample as c_int,
            qmode: cfg.qmode as c_int,
            flags: cfg.config_flags() as c_int,
            xmode: cfg.extra as c_int,
            num_channels: cfg.channels as c_int,
            float_norm_exp: if cfg.float { cfg.float_norm_exp.max(1) as c_int } else { 0 },
            block_samples: cfg.block_samples.unwrap_or(0) as i32,
            worker_threads: 0,
            sample_rate: cfg.sample_rate as i32,
            channel_mask: cfg.effective_channel_mask() as i32,
            md5_checksum: [0; 16],
            md5_read: 0,
            num_tag_strings: 0,
            tag_strings: std::ptr::null_mut(),
        };
        let ext = cfg.file_extension.as_ref().map(|e| CString::new(e.as_str()).unwrap_or_default());
        // SAFETY: plain libwavpack API use; `out`, `config`, `ext` and the header copy outlive
        // the calls that receive pointers to them; the context is closed on every error path.
        unsafe {
            let wpc = WavpackOpenFileOutput(block_out, &mut *out as *mut Vec<u8> as *mut c_void, std::ptr::null_mut());
            if wpc.is_null() {
                return Err("WavpackOpenFileOutput failed".into());
            }
            let fail = |wpc: *mut WavpackContext, what: &str| {
                let m = CStr::from_ptr(WavpackGetErrorMessage(wpc)).to_string_lossy().into_owned();
                WavpackCloseFile(wpc);
                Err(format!("{what}: {m}"))
            };
            if cfg.file_format != 0 || ext.is_some() {
                WavpackSetFileInformation(wpc, ext.as_ref().map(|e| e.as_ptr()).unwrap_or(std::ptr::null()), cfg.file_format);
            }
            if WavpackSetConfiguration64(wpc, &mut config, total_frames as i64, std::ptr::null()) == 0 {
                return fail(wpc, "WavpackSetConfiguration64");
            }
            // The header goes in after the configuration (the CLI adds it before; the only
            // difference is that metadata blocks written before the configuration, for a
            // header above 1 MB, carry stream version 0x407 and an unknown length).
            let mut h = cfg.wrapper_header.clone().unwrap_or_default();
            // (a zero-length wrapper also stops libwavpack from making up a RIFF header)
            if WavpackAddWrapper(wpc, h.as_mut_ptr() as *mut c_void, h.len() as u32) == 0 {
                return fail(wpc, "WavpackAddWrapper");
            }
            if WavpackPackInit(wpc) == 0 {
                return fail(wpc, "WavpackPackInit");
            }
            Ok(CEncoder { wpc, out })
        }
    }

    /// `WavpackPackSamples()` with interleaved frames.
    pub fn pack(&mut self, samples: &mut [i32], channels: u32) -> Result<(), String> {
        let frames = samples.len() / channels as usize;
        if frames == 0 {
            return Ok(());
        }
        // SAFETY: `samples` holds `frames * channels` samples, which is what libwavpack reads.
        if unsafe { WavpackPackSamples(self.wpc, samples.as_mut_ptr(), frames as u32) } == 0 {
            return Err(self.error("WavpackPackSamples"));
        }
        Ok(())
    }

    fn error(&self, what: &str) -> String {
        // SAFETY: the context is open; the message is a NUL-terminated string inside it.
        let m = unsafe { CStr::from_ptr(WavpackGetErrorMessage(self.wpc)).to_string_lossy().into_owned() };
        format!("{what}: {m}")
    }

    /// Blocks produced so far.
    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut *self.out)
    }

    /// `WavpackFlushSamples()`, `WavpackAddWrapper(trailer)`, `WavpackFlushSamples()`.
    pub fn finish(&mut self, trailer: &[u8]) -> Result<(), String> {
        // SAFETY: the context is open; the trailer copy outlives the call.
        unsafe {
            if WavpackFlushSamples(self.wpc) == 0 {
                return Err(self.error("WavpackFlushSamples"));
            }
            if !trailer.is_empty() {
                let mut t = trailer.to_vec();
                if WavpackAddWrapper(self.wpc, t.as_mut_ptr() as *mut c_void, t.len() as u32) == 0 {
                    return Err(self.error("WavpackAddWrapper (trailer)"));
                }
                if WavpackFlushSamples(self.wpc) == 0 {
                    return Err(self.error("WavpackFlushSamples"));
                }
            }
        }
        Ok(())
    }
}

impl Drop for CEncoder {
    fn drop(&mut self) {
        // SAFETY: the context was opened by new() and is closed exactly once.
        unsafe { WavpackCloseFile(self.wpc) };
    }
}

// ---------------------------------------------------------------- decoder

/// Seekable reader over a file (positional reads with a small read-ahead buffer).
struct FileReader {
    file: File,
    len: u64,
    pos: u64,
    buf: Vec<u8>,
    buf_start: u64,
    pushback: Option<u8>,
}

impl FileReader {
    fn read(&mut self, dst: &mut [u8]) -> usize {
        let mut n = 0;
        if let Some(b) = self.pushback.take() {
            if dst.is_empty() {
                self.pushback = Some(b);
                return 0;
            }
            dst[0] = b;
            n = 1;
            self.pos += 1;
        }
        while n < dst.len() && self.pos < self.len {
            let in_buf = self.pos >= self.buf_start && self.pos < self.buf_start + self.buf.len() as u64;
            if !in_buf {
                let want = (1usize << 20).min((self.len - self.pos) as usize);
                self.buf.resize(want, 0);
                let got = crate::io::read_at_full(&self.file, &mut self.buf, self.pos).unwrap_or(0);
                self.buf.truncate(got);
                self.buf_start = self.pos;
                if got == 0 {
                    break;
                }
            }
            let off = (self.pos - self.buf_start) as usize;
            let k = (self.buf.len() - off).min(dst.len() - n);
            dst[n..n + k].copy_from_slice(&self.buf[off..off + k]);
            n += k;
            self.pos += k as u64;
        }
        n
    }
}

fn reader<'a>(id: *mut c_void) -> &'a mut FileReader {
    // SAFETY: `id` is the `Box<FileReader>` CDecoder::open() passed to libwavpack; it outlives
    // the context and is only used from the thread that calls libwavpack.
    unsafe { &mut *(id as *mut FileReader) }
}

extern "C" fn rd_read(id: *mut c_void, data: *mut c_void, bcount: i32) -> i32 {
    // SAFETY: libwavpack provides room for `bcount` bytes at `data`.
    let dst = unsafe { std::slice::from_raw_parts_mut(data as *mut u8, bcount.max(0) as usize) };
    reader(id).read(dst) as i32
}
extern "C" fn rd_write(_id: *mut c_void, _d: *mut c_void, _b: i32) -> i32 {
    0
}
extern "C" fn rd_get_pos(id: *mut c_void) -> i64 {
    reader(id).pos as i64
}
extern "C" fn rd_set_pos_abs(id: *mut c_void, pos: i64) -> c_int {
    let r = reader(id);
    if pos < 0 || pos as u64 > r.len {
        return -1;
    }
    r.pos = pos as u64;
    r.pushback = None;
    0
}
extern "C" fn rd_set_pos_rel(id: *mut c_void, delta: i64, mode: c_int) -> c_int {
    let r = reader(id);
    let base = match mode {
        0 => 0i64,
        1 => r.pos as i64,
        _ => r.len as i64,
    };
    rd_set_pos_abs(id, base + delta)
}
extern "C" fn rd_push_back(id: *mut c_void, c: c_int) -> c_int {
    let r = reader(id);
    if r.pos > 0 {
        r.pos -= 1;
        r.pushback = Some(c as u8);
    }
    c
}
extern "C" fn rd_len(id: *mut c_void) -> i64 {
    reader(id).len as i64
}
extern "C" fn rd_can_seek(_id: *mut c_void) -> c_int {
    1
}
extern "C" fn rd_zero(_id: *mut c_void) -> c_int {
    0
}

/// libwavpack decoder reading a `.wv` file.
pub struct CDecoder {
    wpc: *mut WavpackContext,
    _reader: Box<FileReader>,
    _vt: Box<WavpackStreamReader64>,
    channels: usize,
    total: i64,
}

// SAFETY: the context is used by one thread at a time (moved, never shared).
unsafe impl Send for CDecoder {}

impl CDecoder {
    /// `WavpackOpenFileInputEx64()` with `OPEN_WRAPPER | OPEN_ALT_TYPES | OPEN_DSD_NATIVE`
    /// (wrapper data of every file type, DSD as bytes).
    pub fn open(file: File, len: u64) -> Result<CDecoder, String> {
        let mut vt = Box::new(WavpackStreamReader64 {
            read_bytes: rd_read,
            write_bytes: rd_write,
            get_pos: rd_get_pos,
            set_pos_abs: rd_set_pos_abs,
            set_pos_rel: rd_set_pos_rel,
            push_back_byte: rd_push_back,
            get_length: rd_len,
            can_seek: rd_can_seek,
            truncate_here: rd_zero,
            close: rd_zero,
        });
        let mut r = Box::new(FileReader { file, len, pos: 0, buf: Vec::new(), buf_start: 0, pushback: None });
        let mut err = [0 as c_char; 128];
        // SAFETY: the reader table and the reader box outlive the context (both are kept in
        // the returned CDecoder); `err` has room for libwavpack's 80-byte messages.
        unsafe {
            let wpc = WavpackOpenFileInputEx64(
                &mut *vt,
                &mut *r as *mut FileReader as *mut c_void,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                OPEN_WRAPPER | OPEN_ALT_TYPES | OPEN_DSD_NATIVE,
                0,
            );
            if wpc.is_null() {
                return Err(CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned());
            }
            let channels = WavpackGetNumChannels(wpc).max(1) as usize;
            let total = WavpackGetNumSamples64(wpc);
            Ok(CDecoder { wpc, _reader: r, _vt: vt, channels, total })
        }
    }

    /// Total frames according to the stream (-1 if unknown).
    pub fn total_frames(&self) -> i64 {
        self.total
    }

    /// Take the wrapper data collected so far (the header right after opening).
    pub fn take_wrapper(&mut self) -> Vec<u8> {
        // SAFETY: the pointer/length pair comes from libwavpack and is copied before the
        // wrapper is freed.
        unsafe {
            let n = WavpackGetWrapperBytes(self.wpc) as usize;
            let v = if n > 0 { std::slice::from_raw_parts(WavpackGetWrapperData(self.wpc), n).to_vec() } else { Vec::new() };
            WavpackFreeWrapper(self.wpc);
            v
        }
    }

    /// After the last sample: the trailing wrapper, read the way wvunpack gets it (what the
    /// decoder collected, else `WavpackSeekTrailingWrapper()`).
    pub fn trailer(&mut self) -> Vec<u8> {
        // SAFETY: the context is open.
        unsafe {
            if WavpackGetWrapperBytes(self.wpc) == 0 {
                WavpackSeekTrailingWrapper(self.wpc);
            }
        }
        self.take_wrapper()
    }

    /// `WavpackUnpackSamples()`: up to `frames` frames into `buf` (resized); returns the
    /// number of frames (0 at the end).
    pub fn unpack(&mut self, buf: &mut Vec<i32>, frames: usize) -> usize {
        buf.resize(frames * self.channels, 0);
        // SAFETY: `buf` has room for `frames * channels` samples.
        let n = unsafe { WavpackUnpackSamples(self.wpc, buf.as_mut_ptr(), frames as u32) } as usize;
        buf.truncate(n * self.channels);
        n
    }

    /// Errors libwavpack counted (damaged blocks it muted).
    pub fn errors(&self) -> u32 {
        // SAFETY: the context is open.
        unsafe { WavpackGetNumErrors(self.wpc) as u32 }
    }
}

impl Drop for CDecoder {
    fn drop(&mut self) {
        // SAFETY: the context was opened by open() and is closed exactly once.
        unsafe { WavpackCloseFile(self.wpc) };
    }
}
