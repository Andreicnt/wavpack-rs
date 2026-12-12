// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! TEST-ONLY differential oracle around the system libwavpack (C library, 5.8.1).
//!
//! This crate exists so the pure-Rust `wavpack-rs` can be checked bit-for-bit against the
//! reference implementation. It must never be a dependency of `wavpack-rs` itself or of code
//! that uses it.
//!
//! It declares the few libwavpack functions it needs by hand (no bindgen), wraps them in
//! [`oracle_encode`] (same settings as `wavpack_rs::EncodeConfig`) and [`oracle_decode`],
//! and runs libwavpack over in-memory buffers through a `WavpackStreamReader64` /
//! block-output callback shim. The differential tests in `tests/` and the `wvbench`
//! benchmark are built on these two functions. `build.rs` links the system `libwavpack`.
//!
//! # Which libwavpack build
//!
//! libwavpack has an x86-64 assembly version of `log2buffer()` and a portable C version,
//! which can choose different (equally valid) filters for blocks with at most 4
//! significant bits (see `wavpack_rs::EncodeConfig::log2_portable`). [`lib_build()`]
//! finds out at run time which one the linked library uses, and [`for_oracle()`] sets
//! `log2_portable` to match, so that the tests can demand byte-identical streams from
//! either build.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;
use wavpack_rs::{EncodeConfig, Mode};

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
    fn WavpackOpenFileInputEx64(
        reader: *mut WavpackStreamReader64,
        wv_id: *mut c_void,
        wvc_id: *mut c_void,
        error: *mut c_char,
        flags: c_int,
        norm_offset: c_int,
    ) -> *mut WavpackContext;
    fn WavpackGetNumChannels(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetBitsPerSample(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetBytesPerSample(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetSampleRate(wpc: *mut WavpackContext) -> u32;
    fn WavpackGetNativeSampleRate(wpc: *mut WavpackContext) -> u32;
    fn WavpackGetNumSamples64(wpc: *mut WavpackContext) -> i64;
    fn WavpackGetChannelMask(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetFloatNormExp(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetMode(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetQualifyMode(wpc: *mut WavpackContext) -> c_int;
    fn WavpackGetNumErrors(wpc: *mut WavpackContext) -> c_int;
    fn WavpackLossyBlocks(wpc: *mut WavpackContext) -> c_int;
    fn WavpackUnpackSamples(wpc: *mut WavpackContext, buffer: *mut i32, samples: u32) -> u32;
    fn WavpackCloseFile(wpc: *mut WavpackContext) -> *mut WavpackContext;
    fn WavpackGetErrorMessage(wpc: *mut WavpackContext) -> *mut c_char;
    fn WavpackGetWrapperBytes(wpc: *mut WavpackContext) -> u32;
    fn WavpackGetWrapperData(wpc: *mut WavpackContext) -> *mut u8;
    fn WavpackGetMD5Sum(wpc: *mut WavpackContext, data: *mut u8) -> c_int;

    fn WavpackOpenFileOutput(blockout: BlockOutput, wv_id: *mut c_void, wvc_id: *mut c_void) -> *mut WavpackContext;
    fn WavpackSetConfiguration64(wpc: *mut WavpackContext, config: *mut WavpackConfig, total_samples: i64, chan_ids: *const u8) -> c_int;
    fn WavpackPackInit(wpc: *mut WavpackContext) -> c_int;
    fn WavpackPackSamples(wpc: *mut WavpackContext, sample_buffer: *mut i32, sample_count: u32) -> c_int;
    fn WavpackFlushSamples(wpc: *mut WavpackContext) -> c_int;
    fn WavpackAddWrapper(wpc: *mut WavpackContext, data: *mut c_void, bcount: u32) -> c_int;
    fn WavpackStoreMD5Sum(wpc: *mut WavpackContext, data: *mut u8) -> c_int;
    fn WavpackSetFileInformation(wpc: *mut WavpackContext, file_extension: *const c_char, file_format: u8);
}

/// `OPEN_WVC`: also read the correction stream.
pub const OPEN_WVC: i32 = 0x1;
/// `OPEN_WRAPPER`: make the wrapper (RIFF header/trailer) available.
pub const OPEN_WRAPPER: i32 = 0x4;
/// `OPEN_DSD_NATIVE`: return DSD audio as bytes at the native rate / 8.
pub const OPEN_DSD_NATIVE: i32 = 0x100;
/// `OPEN_ALT_TYPES`: accept non-WAV wrapper types.
pub const OPEN_ALT_TYPES: i32 = 0x400;

struct MemReader {
    data: Vec<u8>,
    pos: usize,
}

extern "C" fn rd_read(id: *mut c_void, data: *mut c_void, bcount: i32) -> i32 {
    // SAFETY: `id` is the `*mut MemReader` that oracle_decode() passed to
    // WavpackOpenFileInputEx64(); the Box it points to outlives the context, and libwavpack
    // calls the reader callbacks from the calling thread only, so no other reference exists.
    let r = unsafe { &mut *(id as *mut MemReader) };
    let n = (bcount.max(0) as usize).min(r.data.len().saturating_sub(r.pos));
    // SAFETY: `n <= data.len() - pos`, so the source range is inside `r.data`; libwavpack
    // guarantees `data` has room for `bcount >= n` bytes, and the buffers cannot overlap
    // (one is ours, one is libwavpack's).
    unsafe { std::ptr::copy_nonoverlapping(r.data.as_ptr().add(r.pos), data as *mut u8, n) };
    r.pos += n;
    n as i32
}
extern "C" fn rd_write(_id: *mut c_void, _d: *mut c_void, _b: i32) -> i32 {
    0
}
extern "C" fn rd_get_pos(id: *mut c_void) -> i64 {
    // SAFETY: `id` is the `*mut MemReader` that oracle_decode() passed to
    // WavpackOpenFileInputEx64(); the Box it points to outlives the context, and libwavpack
    // calls the reader callbacks from the calling thread only, so no other reference exists.
    unsafe { (*(id as *mut MemReader)).pos as i64 }
}
extern "C" fn rd_set_pos_abs(id: *mut c_void, pos: i64) -> c_int {
    // SAFETY: `id` is the `*mut MemReader` that oracle_decode() passed to
    // WavpackOpenFileInputEx64(); the Box it points to outlives the context, and libwavpack
    // calls the reader callbacks from the calling thread only, so no other reference exists.
    let r = unsafe { &mut *(id as *mut MemReader) };
    if pos < 0 || pos as usize > r.data.len() {
        return -1;
    }
    r.pos = pos as usize;
    0
}
extern "C" fn rd_set_pos_rel(id: *mut c_void, delta: i64, mode: c_int) -> c_int {
    // SAFETY: `id` is the `*mut MemReader` that oracle_decode() passed to
    // WavpackOpenFileInputEx64(); the Box it points to outlives the context, and libwavpack
    // calls the reader callbacks from the calling thread only, so no other reference exists.
    let r = unsafe { &mut *(id as *mut MemReader) };
    let base = match mode {
        0 => 0i64,
        1 => r.pos as i64,
        _ => r.data.len() as i64,
    };
    let p = base + delta;
    if p < 0 || p as usize > r.data.len() {
        return -1;
    }
    r.pos = p as usize;
    0
}
extern "C" fn rd_push_back(id: *mut c_void, c: c_int) -> c_int {
    // SAFETY: `id` is the `*mut MemReader` that oracle_decode() passed to
    // WavpackOpenFileInputEx64(); the Box it points to outlives the context, and libwavpack
    // calls the reader callbacks from the calling thread only, so no other reference exists.
    let r = unsafe { &mut *(id as *mut MemReader) };
    if r.pos > 0 {
        r.pos -= 1;
    }
    c
}
extern "C" fn rd_len(id: *mut c_void) -> i64 {
    // SAFETY: `id` is the `*mut MemReader` that oracle_decode() passed to
    // WavpackOpenFileInputEx64(); the Box it points to outlives the context, and libwavpack
    // calls the reader callbacks from the calling thread only, so no other reference exists.
    unsafe { (*(id as *mut MemReader)).data.len() as i64 }
}
extern "C" fn rd_can_seek(_id: *mut c_void) -> c_int {
    1
}
extern "C" fn rd_zero(_id: *mut c_void) -> c_int {
    0
}

fn reader_vtable() -> WavpackStreamReader64 {
    WavpackStreamReader64 {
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
    }
}

/// Result of a libwavpack decode: the samples and what libwavpack reports about the stream
/// (field names follow the `WavpackGet*()` functions they come from).
#[derive(Debug, Clone)]
pub struct OracleDecoded {
    pub samples: Vec<i32>,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub bytes_per_sample: u32,
    pub sample_rate: u32,
    pub native_sample_rate: u32,
    pub total_samples: i64,
    pub channel_mask: u32,
    pub float_norm_exp: u32,
    pub mode: i32,
    pub qmode: i32,
    pub errors: u32,
    pub lossy_blocks: bool,
    pub wrapper: Vec<u8>,
    pub md5: Option<[u8; 16]>,
}

/// Decode a complete stream with libwavpack. `flags` are OPEN_* flags (`OPEN_WVC` is added
/// when a correction stream is given).
///
/// # Errors
///
/// libwavpack's error message if it cannot open the stream. Decoding errors inside the
/// stream are not errors here: libwavpack mutes the block and counts them in `errors`.
pub fn oracle_decode(wv: &[u8], wvc: Option<&[u8]>, flags: i32) -> Result<OracleDecoded, String> {
    let mut vt = reader_vtable();
    let mut r = Box::new(MemReader { data: wv.to_vec(), pos: 0 });
    let mut rc = wvc.map(|c| Box::new(MemReader { data: c.to_vec(), pos: 0 }));
    let mut err = [0 as c_char; 128];
    let open_flags = flags | if rc.is_some() { OPEN_WVC } else { 0 };
    // SAFETY: plain libwavpack API use. The reader table `vt`, the MemReader boxes `r` / `rc`
    // and `err` (128 bytes, more than the 80 libwavpack writes at most) outlive the context,
    // which is closed before returning; `buf` holds `chunk * channels` samples, the most
    // WavpackUnpackSamples() writes; the wrapper pointer/length pair comes from libwavpack
    // and is copied before the context is closed; error strings are NUL-terminated C strings.
    unsafe {
        let wpc = WavpackOpenFileInputEx64(
            &mut vt,
            &mut *r as *mut MemReader as *mut c_void,
            rc.as_mut().map(|b| &mut **b as *mut MemReader as *mut c_void).unwrap_or(std::ptr::null_mut()),
            err.as_mut_ptr(),
            open_flags,
            0,
        );
        if wpc.is_null() {
            return Err(CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned());
        }
        let channels = WavpackGetNumChannels(wpc) as u32;
        let total = WavpackGetNumSamples64(wpc);
        let mut samples = Vec::new();
        let chunk = 4096u32;
        let mut buf = vec![0i32; chunk as usize * channels as usize];
        loop {
            let n = WavpackUnpackSamples(wpc, buf.as_mut_ptr(), chunk);
            if n == 0 {
                break;
            }
            samples.extend_from_slice(&buf[..n as usize * channels as usize]);
        }
        let mut md5 = [0u8; 16];
        let has_md5 = WavpackGetMD5Sum(wpc, md5.as_mut_ptr()) != 0;
        let wb = WavpackGetWrapperBytes(wpc) as usize;
        let wrapper = if wb > 0 { std::slice::from_raw_parts(WavpackGetWrapperData(wpc), wb).to_vec() } else { Vec::new() };
        let out = OracleDecoded {
            samples,
            channels,
            bits_per_sample: WavpackGetBitsPerSample(wpc) as u32,
            bytes_per_sample: WavpackGetBytesPerSample(wpc) as u32,
            sample_rate: WavpackGetSampleRate(wpc),
            native_sample_rate: WavpackGetNativeSampleRate(wpc),
            total_samples: total,
            channel_mask: WavpackGetChannelMask(wpc) as u32,
            float_norm_exp: WavpackGetFloatNormExp(wpc) as u32,
            mode: WavpackGetMode(wpc),
            qmode: WavpackGetQualifyMode(wpc),
            errors: WavpackGetNumErrors(wpc) as u32,
            lossy_blocks: WavpackLossyBlocks(wpc) != 0,
            wrapper,
            md5: if has_md5 { Some(md5) } else { None },
        };
        let _ = WavpackGetErrorMessage(wpc);
        WavpackCloseFile(wpc);
        Ok(out)
    }
}

extern "C" fn block_out(id: *mut c_void, data: *mut c_void, bcount: i32) -> c_int {
    if id.is_null() {
        return 1;
    }
    // SAFETY: `id` is one of the `Box<Vec<u8>>` pointers oracle_encode() passed to
    // WavpackOpenFileOutput(); the boxes outlive the context and nothing else touches them
    // while libwavpack runs (single thread).
    let v = unsafe { &mut *(id as *mut Vec<u8>) };
    // SAFETY: libwavpack passes a block of `bcount` valid bytes at `data`.
    let s = unsafe { std::slice::from_raw_parts(data as *const u8, bcount as usize) };
    v.extend_from_slice(s);
    1
}

/// Encode with libwavpack using the same settings as `wavpack_rs::EncodeConfig`.
/// Returns (wv, wvc). No RIFF header is generated unless `cfg.wrapper_header` is set.
///
/// # Errors
///
/// A short description (or libwavpack's message) if a libwavpack call fails.
pub fn oracle_encode(samples: &[i32], cfg: &EncodeConfig) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut wv: Box<Vec<u8>> = Box::default();
    let mut wvc: Box<Vec<u8>> = Box::default();
    let nch = cfg.channels as usize;
    let total = (samples.len() / nch) as i64;
    let mut config = WavpackConfig {
        bitrate: cfg.hybrid.as_ref().map(|h| h.bitrate).unwrap_or(0.0),
        shaping_weight: cfg.hybrid.as_ref().and_then(|h| h.shaping).unwrap_or(0.0),
        bits_per_sample: cfg.bits_per_sample as c_int,
        bytes_per_sample: cfg.bytes_per_sample as c_int,
        qmode: cfg.qmode as c_int,
        flags: cfg.config_flags() as c_int | if cfg.compatible_write { 0x400000 } else { 0 },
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
    let chan_ids: Option<Vec<u8>> = cfg.channel_identities.as_ref().map(|v| {
        let mut x = v.clone();
        x.push(0);
        x
    });
    // SAFETY: plain libwavpack API use. The output boxes `wv` / `wvc`, `config`, `chan_ids`
    // (NUL-terminated above) and the sample / wrapper / MD5 buffers outlive every call that
    // receives a pointer to them; `s` holds `total` frames of `channels` samples, which is
    // what WavpackPackSamples() reads; the context is closed on every path.
    unsafe {
        let wvc_ptr = if cfg.hybrid.as_ref().map(|h| h.create_wvc).unwrap_or(false) {
            &mut *wvc as *mut Vec<u8> as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        let wpc = WavpackOpenFileOutput(block_out, &mut *wv as *mut Vec<u8> as *mut c_void, wvc_ptr);
        if wpc.is_null() {
            return Err("open output".into());
        }
        if cfg.file_format != 0 || cfg.file_extension.is_some() {
            let ext = cfg.file_extension.as_ref().map(|e| std::ffi::CString::new(e.as_str()).expect("extension without NUL"));
            WavpackSetFileInformation(wpc, ext.as_ref().map(|e| e.as_ptr()).unwrap_or(std::ptr::null()), cfg.file_format);
        }
        let add_header = |wpc: *mut WavpackContext| match &cfg.wrapper_header {
            Some(h) if !h.is_empty() => {
                let mut h = h.clone();
                WavpackAddWrapper(wpc, h.as_mut_ptr() as *mut c_void, h.len() as u32);
            }
            _ => {
                // suppress the automatically generated RIFF header
                let mut dummy = [0u8; 1];
                WavpackAddWrapper(wpc, dummy.as_mut_ptr() as *mut c_void, 0);
            }
        };
        // before the configuration, as the CLI does (EncodeConfig::wrapper_before_config)
        if cfg.wrapper_before_config {
            add_header(wpc);
        }
        if WavpackSetConfiguration64(wpc, &mut config, total, chan_ids.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null())) == 0 {
            let m = CStr::from_ptr(WavpackGetErrorMessage(wpc)).to_string_lossy().into_owned();
            WavpackCloseFile(wpc);
            return Err(m);
        }
        if !cfg.wrapper_before_config {
            add_header(wpc);
        }
        if WavpackPackInit(wpc) == 0 {
            WavpackCloseFile(wpc);
            return Err("pack init".into());
        }
        let mut s = samples.to_vec();
        if total > 0 && WavpackPackSamples(wpc, s.as_mut_ptr(), total as u32) == 0 {
            WavpackCloseFile(wpc);
            return Err("pack samples".into());
        }
        if WavpackFlushSamples(wpc) == 0 {
            WavpackCloseFile(wpc);
            return Err("flush".into());
        }
        let mut need_flush = false;
        if let Some(t) = &cfg.wrapper_trailer {
            if !t.is_empty() {
                let mut t = t.clone();
                WavpackAddWrapper(wpc, t.as_mut_ptr() as *mut c_void, t.len() as u32);
                need_flush = true;
            }
        }
        if let Some(m) = &cfg.md5 {
            let mut m = *m;
            WavpackStoreMD5Sum(wpc, m.as_mut_ptr());
            need_flush = true;
        }
        if need_flush {
            WavpackFlushSamples(wpc);
        }
        WavpackCloseFile(wpc);
    }
    Ok((*wv, *wvc))
}

/// Convenience: oracle encode with a plain configuration.
///
/// # Panics
///
/// If libwavpack fails to encode.
pub fn oracle_encode_simple(samples: &[i32], channels: u32, bits: u32, bytes: u32, float: bool, rate: u32, mode: Mode) -> Vec<u8> {
    let cfg = EncodeConfig::new(channels, bits, bytes, float, rate, mode);
    oracle_encode(samples, &cfg).expect("oracle encode").0
}

/// Which `log2buffer()` the linked libwavpack uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibBuild {
    /// The x86-64 assembly (`log2buffer_x64`): upstream's default build on x86-64.
    X86_64Asm,
    /// The portable C code: aarch64, Apple Silicon, other CPUs, x86-64 with `--disable-asm`.
    PortableC,
}

impl LibBuild {
    /// Short description for test output.
    pub fn describe(self) -> &'static str {
        match self {
            LibBuild::X86_64Asm => "x86-64 assembly build",
            LibBuild::PortableC => "portable C build (no x86-64 assembly)",
        }
    }
}

/// What build.rs found in the static library: "yes" (it defines `log2buffer_x64`), "no",
/// or "unknown" (system library).
pub const BUILD_TIME_ASM: &str = env!("WAVPACK_ORACLE_LIB_ASM");

/// The probe of [`lib_build()`]: mono, 2 significant bits in 32-bit samples, 4676 zeros
/// followed by 1433 samples of -1 (found by `fuzz_property`), high mode. The two
/// `log2buffer()` versions choose different filters for it.
fn probe() -> (Vec<i32>, EncodeConfig) {
    let mut s = vec![0i32; 4676];
    s.resize(4676 + 1433, -1 << 30);
    (s, EncodeConfig::new(1, 2, 4, false, 44_100, Mode::High))
}

/// Which `log2buffer()` the linked libwavpack uses, determined once at run time: libwavpack
/// encodes a probe signal, and its stream must equal wavpack-rs's stream for one of the
/// two settings of `log2_portable` (which give different streams for the probe). When
/// build.rs could tell from the static library whether it defines `log2buffer_x64`, both
/// answers must agree.
///
/// # Panics
///
/// If libwavpack's stream matches neither, or contradicts what build.rs found.
pub fn lib_build() -> LibBuild {
    static BUILD: OnceLock<LibBuild> = OnceLock::new();
    *BUILD.get_or_init(|| {
        let (s, mut cfg) = probe();
        let c = oracle_encode(&s, &cfg).expect("oracle encode (build probe)").0;
        let asm = wavpack_rs::encode_with(&s, &cfg).expect("encode (build probe)");
        cfg.log2_portable = true;
        let portable = wavpack_rs::encode_with(&s, &cfg).expect("encode (build probe)");
        assert!(asm != portable, "build probe: both log2buffer() versions give the same stream");
        let found = if c == asm {
            LibBuild::X86_64Asm
        } else if c == portable {
            LibBuild::PortableC
        } else {
            panic!("build probe: libwavpack's stream matches neither log2buffer() version (not libwavpack 5.8.1?)");
        };
        let expected = match BUILD_TIME_ASM {
            "yes" => Some(LibBuild::X86_64Asm),
            "no" => Some(LibBuild::PortableC),
            _ => None,
        };
        if let Some(e) = expected {
            assert_eq!(found, e, "build probe contradicts the static library's symbols (log2buffer_x64 defined: {BUILD_TIME_ASM})");
        }
        found
    })
}

/// `true` if the linked libwavpack is the portable C build (see [`lib_build()`]).
pub fn log2_portable() -> bool {
    lib_build() == LibBuild::PortableC
}

/// `cfg` with `log2_portable` set to match the linked libwavpack, so that wavpack-rs's
/// stream must be byte-identical to [`oracle_encode()`]'s.
pub fn for_oracle(cfg: &EncodeConfig) -> EncodeConfig {
    let mut c = cfg.clone();
    c.log2_portable = log2_portable();
    c
}

/// Where two streams first differ: the block (counting every block of the stream), its
/// byte offset, and the magnitude field of its header in each stream (`MAG` of the flags:
/// the number of significant bits of the block's largest sample; `None` where that stream
/// has no such block).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDiff {
    pub block: usize,
    pub offset: usize,
    pub mag_a: Option<u32>,
    pub mag_b: Option<u32>,
}

impl BlockDiff {
    /// The larger magnitude of the two versions of the block (`None` if a stream ended).
    pub fn max_significant_bits(&self) -> Option<u32> {
        Some(self.mag_a?.max(self.mag_b?))
    }
}

/// The blocks of a stream as (offset, bytes); stops at anything that is not a whole block.
pub fn blocks(s: &[u8]) -> Vec<(usize, &[u8])> {
    let mut v = Vec::new();
    let mut pos = 0;
    while pos + 32 <= s.len() && &s[pos..pos + 4] == b"wvpk" {
        let end = pos + u32::from_le_bytes(s[pos + 4..pos + 8].try_into().unwrap()) as usize + 8;
        if end > s.len() {
            break;
        }
        v.push((pos, &s[pos..end]));
        pos = end;
    }
    v
}

fn block_mag(b: &[u8]) -> u32 {
    (u32::from_le_bytes(b[24..28].try_into().unwrap()) >> 18) & 0x1f
}

/// Where two streams first differ, block by block (`None` if they are identical).
pub fn first_block_difference(a: &[u8], b: &[u8]) -> Option<BlockDiff> {
    if a == b {
        return None;
    }
    let (ba, bb) = (blocks(a), blocks(b));
    let mut i = 0;
    loop {
        match (ba.get(i), bb.get(i)) {
            (Some(x), Some(y)) if x.1 == y.1 => i += 1,
            (x, y) => {
                return Some(BlockDiff {
                    block: i,
                    offset: x.or(y).map(|b| b.0).unwrap_or(a.len().min(b.len())),
                    mag_a: x.map(|b| block_mag(b.1)),
                    mag_b: y.map(|b| block_mag(b.1)),
                })
            }
        }
    }
}
