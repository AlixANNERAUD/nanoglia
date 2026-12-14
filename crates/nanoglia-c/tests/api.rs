//! The C API called from Rust: memory sizing, loading, the golden keyword-spotting samples with
//! `compute` and `step`, cancellation, pinned inputs, and every invalid argument.

use core::ffi::{CStr, c_void};
use core::ptr;
use nanoglia_c::*;
use std::path::{Path, PathBuf};

#[path = "../../nanoglia/tests/signature_models/mod.rs"]
mod signature_models;

fn testdata() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata")
}

/// Bytes on a 16-byte boundary, at `offset` bytes past it.
#[derive(Debug)]
struct Buffer {
    storage: Vec<u128>,
    offset: usize,
    len: usize,
}

impl Buffer {
    fn zeroed(len: usize, offset: usize) -> Self {
        Self {
            storage: vec![0; (len + offset).div_ceil(16)],
            offset,
            len,
        }
    }

    fn from(bytes: &[u8]) -> Self {
        let mut buffer = Self::zeroed(bytes.len(), 0);
        buffer.bytes_mut().copy_from_slice(bytes);
        buffer
    }

    fn ptr(&mut self) -> *mut u8 {
        // SAFETY: `offset` is within the storage.
        unsafe { self.storage.as_mut_ptr().cast::<u8>().add(self.offset) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        let len = self.len;
        // SAFETY: `len` bytes from `offset` are within the storage.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), len) }
    }
}

fn kws() -> Buffer {
    Buffer::from(&std::fs::read(testdata().join("mlperf-tiny/kws_ref_model.tflite")).unwrap())
}

fn sample(k: usize, name: &str) -> Vec<u8> {
    std::fs::read(testdata().join(format!(
        "mlperf-tiny/golden/kws_ref_model/sample_{k}/{name}"
    )))
    .unwrap()
}

fn error() -> ErrorInfo {
    ErrorInfo {
        status: Status::Unknown,
        detail: DetailKind::Unknown,
        index: u32::MAX,
        code: -1,
        size: usize::MAX,
        actual: usize::MAX,
        backend: [1; BACKEND_NAME_SIZE],
    }
}

fn requirements(model: &mut Buffer) -> Memory {
    let mut scratch = vec![0u8; 64 * 1024];
    let mut memory = Memory {
        graph_bytes: 0,
        context_bytes: 0,
        memory_bytes: 0,
    };
    let mut report = error();
    // SAFETY: valid pointers and lengths.
    let status = unsafe {
        nanoglia_memory_requirements(
            model.ptr(),
            model.len,
            scratch.as_mut_ptr().cast(),
            scratch.len(),
            &mut memory,
            &mut report,
        )
    };
    assert_eq!(status, Status::Ok);
    assert_eq!(report.status, Status::Ok);
    assert_eq!(report.detail, DetailKind::None);
    memory
}

fn load(model: &mut Buffer, memory: &mut Buffer) -> Result<*mut Nanoglia, ErrorInfo> {
    let mut nn = ptr::null_mut();
    let mut report = error();
    // SAFETY: valid pointers and lengths; the buffers outlive the handle in every test.
    let status = unsafe {
        nanoglia_load(
            model.ptr(),
            model.len,
            memory.ptr().cast(),
            memory.len,
            &mut nn,
            &mut report,
        )
    };
    assert_eq!(status, report.status);
    if status == Status::Ok {
        assert!(!nn.is_null());
        Ok(nn)
    } else {
        assert!(nn.is_null());
        Err(report)
    }
}

/// Copies golden sample `k`'s input into the handle.
fn write_input(nn: *mut Nanoglia, k: usize) {
    let input = sample(k, "input_0.bin");
    let mut tensor = core::mem::MaybeUninit::<Tensor>::uninit();
    // SAFETY: a live handle and a writable tensor.
    let status = unsafe { nanoglia_input(nn, 0, tensor.as_mut_ptr()) };
    assert_eq!(status, Status::Ok);
    // SAFETY: written on success.
    let tensor = unsafe { tensor.assume_init() };
    assert_eq!(tensor.size, input.len());
    // SAFETY: `size` writable bytes in the handle's buffer.
    unsafe { ptr::copy_nonoverlapping(input.as_ptr(), tensor.data.cast(), input.len()) };
}

fn output(nn: *const Nanoglia) -> Vec<u8> {
    let mut tensor = core::mem::MaybeUninit::<Tensor>::uninit();
    // SAFETY: a live handle and a writable tensor.
    let status = unsafe { nanoglia_output(nn, 0, tensor.as_mut_ptr()) };
    assert_eq!(status, Status::Ok);
    // SAFETY: written on success; `size` readable bytes.
    unsafe {
        let tensor = tensor.assume_init();
        std::slice::from_raw_parts(tensor.data.cast::<u8>(), tensor.size).to_vec()
    }
}

fn release(nn: *mut Nanoglia) {
    // SAFETY: a live handle.
    assert_eq!(unsafe { nanoglia_release(nn) }, Status::Ok);
}

#[test]
fn golden_samples_with_compute_and_step() {
    let mut model = kws();
    let needs = requirements(&mut model);
    let mut memory = Buffer::zeroed(needs.memory_bytes, 0);
    let nn = load(&mut model, &mut memory).unwrap();
    // SAFETY: a live handle.
    let operators = unsafe { nanoglia_operator_count(nn) };
    assert!(operators > 1);

    for k in 0..3 {
        let expected = sample(k, "output_0.bin");
        write_input(nn, k);
        let mut report = error();
        // SAFETY: a live handle.
        assert_eq!(unsafe { nanoglia_compute(nn, &mut report) }, Status::Ok);
        assert_eq!(report.status, Status::Ok);
        assert_eq!(output(nn), expected, "sample {k} with compute");

        write_input(nn, k);
        let mut steps = 0;
        let mut done = false;
        while !done {
            // SAFETY: a live handle.
            let status = unsafe { nanoglia_step(nn, &mut done, ptr::null_mut()) };
            assert_eq!(status, Status::Ok);
            steps += 1;
        }
        assert_eq!(steps, operators);
        assert_eq!(output(nn), expected, "sample {k} with step");
    }
    release(nn);
}

#[test]
fn cancel_starts_the_inference_over() {
    let mut model = kws();
    let needs = requirements(&mut model);
    let mut memory = Buffer::zeroed(needs.memory_bytes, 0);
    let nn = load(&mut model, &mut memory).unwrap();
    let expected = sample(1, "output_0.bin");

    write_input(nn, 1);
    let mut done = false;
    // SAFETY: a live handle.
    unsafe {
        for _ in 0..3 {
            assert_eq!(nanoglia_step(nn, &mut done, ptr::null_mut()), Status::Ok);
            assert!(!done);
        }
        assert_eq!(nanoglia_cancel(nn), Status::Ok);
    }
    // The first operators overwrote memory the input shared: write it again.
    write_input(nn, 1);
    let mut steps = 0;
    while !done {
        // SAFETY: a live handle.
        let status = unsafe { nanoglia_step(nn, &mut done, ptr::null_mut()) };
        assert_eq!(status, Status::Ok);
        steps += 1;
    }
    // SAFETY: a live handle.
    assert_eq!(steps, unsafe { nanoglia_operator_count(nn) });
    assert_eq!(output(nn), expected);
    release(nn);
}

#[test]
fn memory_bytes_is_exact_at_any_alignment() {
    let mut model = kws();
    let needs = requirements(&mut model);
    assert!(needs.memory_bytes > needs.graph_bytes + needs.context_bytes);
    for offset in 0..16 {
        let mut memory = Buffer::zeroed(needs.memory_bytes, offset);
        let nn = load(&mut model, &mut memory).unwrap();
        write_input(nn, 0);
        // SAFETY: a live handle.
        assert_eq!(unsafe { nanoglia_compute(nn, ptr::null_mut()) }, Status::Ok);
        assert_eq!(output(nn), sample(0, "output_0.bin"));
        release(nn);
    }
    // One byte less does not fit when the buffer starts one byte past a 16-byte boundary.
    let mut memory = Buffer::zeroed(needs.memory_bytes - 1, 1);
    let report = load(&mut model, &mut memory).unwrap_err();
    assert_eq!(report.status, Status::TooLarge);
    assert_eq!(report.detail, DetailKind::OutOfMemory);
}

#[test]
fn small_buffers_are_too_large_errors() {
    let mut model = kws();
    let needs = requirements(&mut model);
    for len in [0, 1, 64, needs.memory_bytes / 2] {
        let mut memory = Buffer::zeroed(len, 0);
        let report = load(&mut model, &mut memory).unwrap_err();
        assert_eq!(report.status, Status::TooLarge, "{len} bytes");
        assert_eq!(report.detail, DetailKind::OutOfMemory);
        assert!(report.size > 0);
    }

    let mut scratch = [0u8; 8];
    let mut memory = core::mem::MaybeUninit::<Memory>::uninit();
    let mut report = error();
    // SAFETY: valid pointers and lengths.
    let status = unsafe {
        nanoglia_memory_requirements(
            model.ptr(),
            model.len,
            scratch.as_mut_ptr().cast(),
            scratch.len(),
            memory.as_mut_ptr(),
            &mut report,
        )
    };
    assert_eq!(status, Status::TooLarge);
    assert_eq!(report.detail, DetailKind::OutOfMemory);
}

#[test]
fn corrupted_models_are_errors() {
    let original = std::fs::read(testdata().join("mlperf-tiny/kws_ref_model.tflite")).unwrap();
    let mut memory = Buffer::zeroed(256 * 1024, 0);

    let mut garbage = Buffer::from(b"not a model, not even close");
    let report = load(&mut garbage, &mut memory).unwrap_err();
    assert_eq!(report.status, Status::InvalidEncoding);

    let mut truncated = Buffer::from(&original[..original.len() / 2]);
    let report = load(&mut truncated, &mut memory).unwrap_err();
    assert_eq!(report.status, Status::InvalidEncoding);
    assert_eq!(report.detail, DetailKind::MalformedModel);

    // Flip bytes all over the model: each load is an error or a model that runs, never a crash.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..200 {
        let mut corrupted = Buffer::from(&original);
        for _ in 0..8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let at = (state as usize) % original.len();
            corrupted.bytes_mut()[at] ^= (state >> 32) as u8 | 1;
        }
        if let Ok(nn) = load(&mut corrupted, &mut memory) {
            // SAFETY: a live handle.
            unsafe { nanoglia_compute(nn, ptr::null_mut()) };
            release(nn);
        }
    }
}

#[test]
fn tensors_and_lookups() {
    let mut model = kws();
    let needs = requirements(&mut model);
    let mut memory = Buffer::zeroed(needs.memory_bytes, 0);
    let nn = load(&mut model, &mut memory).unwrap();
    // SAFETY: a live handle, valid pointers.
    unsafe {
        assert_eq!(nanoglia_input_count(nn), 1);
        assert_eq!(nanoglia_output_count(nn), 1);

        let mut tensor = core::mem::MaybeUninit::<Tensor>::uninit();
        assert_eq!(nanoglia_input(nn, 0, tensor.as_mut_ptr()), Status::Ok);
        let input = tensor.assume_init();
        assert_eq!(input.element_type, ElementType::Int8);
        assert_eq!(input.rank, 4);
        assert_eq!(input.dims, [1, 49, 10, 1, 0, 0]);
        assert_eq!(input.size, 490);
        assert_eq!(input.scale, 0.584_702_9);
        assert_eq!(input.zero_point, 83);
        let name = std::slice::from_raw_parts(input.name.cast::<u8>(), input.name_length);
        assert_eq!(name, b"input_1");

        assert_eq!(nanoglia_output(nn, 0, tensor.as_mut_ptr()), Status::Ok);
        let output = tensor.assume_init();
        assert_eq!(output.element_type, ElementType::Int8);
        assert_eq!(&output.dims[..2], &[1, 12]);
        assert_eq!(output.size, 12);
        assert_eq!(output.scale, 0.003_906_25);
        assert_eq!(output.zero_point, -128);

        assert_eq!(
            nanoglia_input(nn, 1, tensor.as_mut_ptr()),
            Status::InvalidArgument
        );
        assert_eq!(
            nanoglia_output(nn, 1, tensor.as_mut_ptr()),
            Status::InvalidArgument
        );

        let mut index = usize::MAX;
        assert_eq!(
            nanoglia_input_index(nn, c"input_1".as_ptr(), 7, &mut index),
            Status::Ok
        );
        assert_eq!(index, 0);
        assert_eq!(
            nanoglia_output_index(nn, c"Identity".as_ptr(), 8, &mut index),
            Status::Ok
        );
        assert_eq!(index, 0);
        assert_eq!(
            nanoglia_output_index(nn, c"Identity".as_ptr(), 3, &mut index),
            Status::NotFound
        );
        assert_eq!(
            nanoglia_input_index(nn, b"\xff".as_ptr().cast(), 1, &mut index),
            Status::NotFound
        );
    }
    release(nn);
}

fn input(nn: *mut Nanoglia) -> &'static mut [u8] {
    let mut tensor = core::mem::MaybeUninit::<Tensor>::uninit();
    // SAFETY: a live handle and a writable tensor.
    let status = unsafe { nanoglia_input(nn, 0, tensor.as_mut_ptr()) };
    assert_eq!(status, Status::Ok);
    // SAFETY: written on success; `size` writable bytes in the handle's buffer, which each test
    // keeps until it releases the handle and no longer uses this view.
    unsafe {
        let tensor = tensor.assume_init();
        std::slice::from_raw_parts_mut(tensor.data.cast::<u8>(), tensor.size)
    }
}

#[test]
fn a_pinned_input_keeps_its_bytes() {
    let mut model = kws();
    let pinned = [0usize];
    let options = LoadOptions {
        pinned_inputs: pinned.as_ptr(),
        pinned_input_count: pinned.len(),
        signature: ptr::null(),
        signature_length: 0,
        states: ptr::null(),
        state_count: 0,
        forbid_in_place: false,
        forbid_fusion: false,
    };
    let mut scratch = vec![0u8; 64 * 1024];
    let mut needs = core::mem::MaybeUninit::<Memory>::uninit();
    let mut report = error();
    // SAFETY: valid pointers and lengths.
    let status = unsafe {
        nanoglia_memory_requirements_with_options(
            model.ptr(),
            model.len,
            &options,
            scratch.as_mut_ptr().cast(),
            scratch.len(),
            needs.as_mut_ptr(),
            &mut report,
        )
    };
    assert_eq!(status, Status::Ok);
    // SAFETY: written on success.
    let needs = unsafe { needs.assume_init() };
    assert!(needs.context_bytes >= requirements(&mut model).context_bytes);

    // Not zeros, so the check below proves that loading clears the pinned input.
    let mut memory = Buffer::zeroed(needs.memory_bytes, 0);
    memory.bytes_mut().fill(0xA5);
    let mut nn = ptr::null_mut();
    // SAFETY: valid pointers and lengths; the buffers outlive the handle.
    let status = unsafe {
        nanoglia_load_with_options(
            model.ptr(),
            model.len,
            &options,
            memory.ptr().cast(),
            memory.len,
            &mut nn,
            &mut report,
        )
    };
    assert_eq!(status, Status::Ok);
    assert!(input(nn).iter().all(|&b| b == 0));
    write_input(nn, 0);
    let expected = sample(0, "output_0.bin");
    for _ in 0..2 {
        // SAFETY: a live handle.
        assert_eq!(unsafe { nanoglia_compute(nn, &mut report) }, Status::Ok);
        assert_eq!(input(nn), &sample(0, "input_0.bin")[..]);
        assert_eq!(output(nn), expected);
    }
    release(nn);

    // Null options are the defaults; so are zeroed ones.
    let defaults = LoadOptions {
        pinned_inputs: ptr::null(),
        pinned_input_count: 0,
        signature: ptr::null(),
        signature_length: 0,
        states: ptr::null(),
        state_count: 0,
        forbid_in_place: false,
        forbid_fusion: false,
    };
    for options in [ptr::null(), &raw const defaults] {
        let mut sizes = core::mem::MaybeUninit::<Memory>::uninit();
        // SAFETY: valid pointers and lengths.
        let status = unsafe {
            nanoglia_memory_requirements_with_options(
                model.ptr(),
                model.len,
                options,
                scratch.as_mut_ptr().cast(),
                scratch.len(),
                sizes.as_mut_ptr(),
                &mut report,
            )
        };
        assert_eq!(status, Status::Ok);
        // SAFETY: written on success.
        assert_eq!(unsafe { sizes.assume_init() }, requirements(&mut model));
    }

    // An index that is not an input.
    let outside = [0usize, 1];
    let options = LoadOptions {
        pinned_inputs: outside.as_ptr(),
        pinned_input_count: outside.len(),
        signature: ptr::null(),
        signature_length: 0,
        states: ptr::null(),
        state_count: 0,
        forbid_in_place: false,
        forbid_fusion: false,
    };
    // SAFETY: valid pointers and lengths.
    let status = unsafe {
        nanoglia_load_with_options(
            model.ptr(),
            model.len,
            &options,
            memory.ptr().cast(),
            memory.len,
            &mut nn,
            &mut report,
        )
    };
    assert_eq!(status, Status::InvalidArgument);
    assert_eq!(report.detail, DetailKind::IndexOutOfRange);
    assert_eq!(report.index, 1);
}

/// The language model of `testdata/language-model`: inputs `tokens`, `input_pos`, four key/value
/// caches and `mask`; outputs `logits` and the four caches. Its 16 greedy steps start with
/// token 1; `greedy_logits.bin` has the logits of each step.
fn language_model() -> Buffer {
    Buffer::from(&std::fs::read(testdata().join("language-model/model.tflite")).unwrap())
}

/// The cache inputs 2 to 5 with the cache outputs 1 to 4.
const CACHES: [StatePair; 4] = [
    StatePair {
        input: 2,
        output: 1,
    },
    StatePair {
        input: 3,
        output: 2,
    },
    StatePair {
        input: 4,
        output: 3,
    },
    StatePair {
        input: 5,
        output: 4,
    },
];

fn state_options(states: &[StatePair], forbid_in_place: bool) -> LoadOptions {
    LoadOptions {
        pinned_inputs: ptr::null(),
        pinned_input_count: 0,
        signature: ptr::null(),
        signature_length: 0,
        states: states.as_ptr(),
        state_count: states.len(),
        forbid_in_place,
        forbid_fusion: false,
    }
}

/// Loads `model` with `options` (readable, or null) in a buffer of the exact size.
fn load_with_options(
    model: &mut Buffer,
    options: *const LoadOptions,
) -> Result<(Buffer, *mut Nanoglia), ErrorInfo> {
    let mut scratch = vec![0u8; 64 * 1024];
    let mut needs = Memory {
        graph_bytes: 0,
        context_bytes: 0,
        memory_bytes: 0,
    };
    let mut report = error();
    // SAFETY: valid pointers and lengths; `options` points to valid states.
    let status = unsafe {
        nanoglia_memory_requirements_with_options(
            model.ptr(),
            model.len,
            options,
            scratch.as_mut_ptr().cast(),
            scratch.len(),
            &mut needs,
            &mut report,
        )
    };
    assert_eq!(status, report.status);
    if status != Status::Ok {
        return Err(report);
    }
    let mut memory = Buffer::zeroed(needs.memory_bytes, 0);
    let mut nn = ptr::null_mut();
    // SAFETY: valid pointers and lengths; the buffers outlive the handle in every test.
    let status = unsafe {
        nanoglia_load_with_options(
            model.ptr(),
            model.len,
            options,
            memory.ptr().cast(),
            memory.len,
            &mut nn,
            &mut report,
        )
    };
    assert_eq!(status, report.status);
    if status == Status::Ok {
        Ok((memory, nn))
    } else {
        Err(report)
    }
}

/// Writes input `index`, whole.
fn set_input(nn: *mut Nanoglia, index: usize, bytes: &[u8]) {
    let mut tensor = core::mem::MaybeUninit::<Tensor>::uninit();
    // SAFETY: a live handle and a writable tensor.
    let status = unsafe { nanoglia_input(nn, index, tensor.as_mut_ptr()) };
    assert_eq!(status, Status::Ok);
    // SAFETY: written on success.
    let tensor = unsafe { tensor.assume_init() };
    assert_eq!(tensor.size, bytes.len());
    // SAFETY: `size` writable bytes in the buffer of the handle.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), tensor.data.cast(), bytes.len()) };
}

/// The logits of the 16 greedy steps of the language model: each step writes the token, the
/// position and the mask, never a cache.
fn decode(nn: *mut Nanoglia) -> Vec<u8> {
    let (mut token, mut logits) = (1i32, Vec::new());
    for step in 0..16usize {
        set_input(nn, 0, &token.to_le_bytes());
        set_input(nn, 1, &(step as i32).to_le_bytes());
        let mask: Vec<u8> = (0..32)
            .map(|i| if i <= step { 0.0 } else { f32::NEG_INFINITY })
            .flat_map(f32::to_le_bytes)
            .collect();
        set_input(nn, 6, &mask);
        // SAFETY: a live handle.
        assert_eq!(unsafe { nanoglia_compute(nn, ptr::null_mut()) }, Status::Ok);
        let bytes = output(nn);
        let step_logits: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        // The first largest logit.
        let mut best = 0;
        for (i, value) in step_logits.iter().enumerate() {
            if *value > step_logits[best] {
                best = i;
            }
        }
        token = best as i32;
        logits.extend(bytes);
    }
    logits
}

fn state_info(nn: *const Nanoglia, index: usize) -> Result<State, ErrorInfo> {
    let mut state = State {
        input: usize::MAX,
        output: usize::MAX,
        bytes: usize::MAX,
        in_place: false,
    };
    // SAFETY: a live handle and a writable state.
    let status = unsafe { nanoglia_state_info(nn, index, &mut state) };
    match status {
        Status::Ok => Ok(state),
        _ => {
            let mut report = error();
            report.status = status;
            Err(report)
        }
    }
}

#[test]
fn states_keep_the_caches_between_inferences() {
    let expected = std::fs::read(testdata().join("language-model/greedy_logits.bin")).unwrap();
    let mut model = language_model();
    let mut contexts = Vec::new();
    for forbid_in_place in [false, true] {
        let options = state_options(&CACHES, forbid_in_place);
        let (memory, nn) = load_with_options(&mut model, &options).unwrap();
        // SAFETY: a live handle.
        assert_eq!(unsafe { nanoglia_state_count(nn) }, CACHES.len());
        for (i, pair) in CACHES.iter().enumerate() {
            let state = state_info(nn, i).unwrap();
            assert_eq!((state.input, state.output), (pair.input, pair.output));
            assert_eq!(state.bytes, 32 * 2 * 8 * 4);
            // The decoder writes each cache with DYNAMIC_UPDATE_SLICE, which runs in place.
            assert_eq!(state.in_place, !forbid_in_place, "state {i}");
        }
        assert_eq!(decode(nn), expected, "forbid_in_place {forbid_in_place}");
        assert_eq!(
            state_info(nn, CACHES.len()).unwrap_err().status,
            Status::InvalidArgument
        );
        contexts.push(memory.len);
        release(nn);
    }
    // Forbidding in-place pairs costs memory.
    assert!(contexts[1] > contexts[0], "{contexts:?}");
}

#[test]
fn forbid_fusion_inlines_the_composites() {
    let expected = std::fs::read(testdata().join("language-model/greedy_logits.bin")).unwrap();
    let mut model = language_model();
    let mut operators = Vec::new();
    // A C `bool` that holds 2 is true: the third load inlines too.
    for forbid_fusion in [0u8, 1, 2] {
        let mut options = core::mem::MaybeUninit::new(state_options(&CACHES, false));
        let flag = core::mem::offset_of!(LoadOptions, forbid_fusion);
        // SAFETY: the byte of `forbid_fusion`, inside `options`; never read as a Rust `bool`
        // before it is 0 or 1.
        unsafe {
            options
                .as_mut_ptr()
                .cast::<u8>()
                .add(flag)
                .write(forbid_fusion)
        };
        let (_memory, nn) = load_with_options(&mut model, options.as_ptr()).unwrap();
        // The same logits, bit for bit, fused or not.
        assert_eq!(decode(nn), expected, "forbid_fusion {forbid_fusion}");
        // SAFETY: a live handle.
        operators.push(unsafe { nanoglia_operator_count(nn) });
        release(nn);
    }
    // A fused attention is one operator, its decomposition many.
    assert!(operators[0] < operators[1], "{operators:?}");
    assert_eq!(operators[1], operators[2], "{operators:?}");
}

#[test]
fn invalid_states_are_refused() {
    let mut model = language_model();
    let outside = [StatePair {
        input: 7,
        output: 1,
    }];
    let beyond = [StatePair {
        input: 2,
        output: 5,
    }];
    // `tokens` is an int32 input and `logits` a float32 output: they cannot hold one state. The
    // pair is the second one.
    let mixed = [
        CACHES[0],
        StatePair {
            input: 0,
            output: 0,
        },
    ];
    for (states, detail, index) in [
        (&outside[..], DetailKind::IndexOutOfRange, 7),
        (&beyond[..], DetailKind::IndexOutOfRange, 5),
        (&mixed[..], DetailKind::InvalidState, 1),
    ] {
        let report = load_with_options(&mut model, &state_options(states, false)).unwrap_err();
        assert_eq!(report.status, Status::InvalidArgument);
        assert_eq!(report.detail, detail);
        assert_eq!(report.index, index);
    }

    // A null array with a count: also the memory requirements.
    let mut options = state_options(&CACHES, false);
    options.states = ptr::null();
    let report = load_with_options(&mut model, &options).unwrap_err();
    assert_eq!(report.status, Status::InvalidArgument);
    assert_eq!(report.detail, DetailKind::None);
    // A null array without a count is no state.
    options.state_count = 0;
    let (_memory, nn) = load_with_options(&mut model, &options).unwrap();
    // SAFETY: a live handle.
    assert_eq!(unsafe { nanoglia_state_count(nn) }, 0);
    release(nn);

    // A C `bool` that holds 2 is true: every state is in copy mode.
    let mut bytes = core::mem::MaybeUninit::new(state_options(&CACHES, false));
    let flag = core::mem::offset_of!(LoadOptions, forbid_in_place);
    // SAFETY: the byte of `forbid_in_place`, inside `bytes`; never read as a Rust `bool`.
    unsafe { bytes.as_mut_ptr().cast::<u8>().add(flag).write(2) };
    let (_memory, nn) = load_with_options(&mut model, bytes.as_ptr()).unwrap();
    for i in 0..CACHES.len() {
        assert!(!state_info(nn, i).unwrap().in_place, "state {i}");
    }
    release(nn);

    // The getters check their arguments.
    // SAFETY: null pointers.
    unsafe {
        assert_eq!(nanoglia_state_count(ptr::null()), 0);
        assert_eq!(
            nanoglia_state_info(ptr::null(), 0, ptr::null_mut()),
            Status::InvalidArgument
        );
    }
    assert_eq!(
        state_info(ptr::null(), 0).unwrap_err().status,
        Status::InvalidArgument
    );
}

/// Loads `model` with the signature `key` (none for `None`) in `memory`.
fn load_signature(
    model: &mut Buffer,
    memory: &mut Buffer,
    key: Option<&[u8]>,
) -> Result<*mut Nanoglia, ErrorInfo> {
    let options = LoadOptions {
        pinned_inputs: ptr::null(),
        pinned_input_count: 0,
        signature: key.map_or(ptr::null(), |key| key.as_ptr().cast()),
        signature_length: key.map_or(0, <[u8]>::len),
        states: ptr::null(),
        state_count: 0,
        forbid_in_place: false,
        forbid_fusion: false,
    };
    let mut nn = ptr::null_mut();
    let mut report = error();
    // SAFETY: valid pointers and lengths; the buffers outlive the handle.
    let status = unsafe {
        nanoglia_load_with_options(
            model.ptr(),
            model.len,
            &options,
            memory.ptr().cast(),
            memory.len,
            &mut nn,
            &mut report,
        )
    };
    assert_eq!(status, report.status);
    if status == Status::Ok {
        Ok(nn)
    } else {
        Err(report)
    }
}

#[test]
fn a_signature_names_the_inputs_and_outputs() {
    // The model has one subgraph and the signature `serving_default`.
    let mut model = Buffer::from(
        &std::fs::read(testdata().join("mlperf-tiny/str_ww_ref_model.tflite")).unwrap(),
    );
    let mut memory = Buffer::zeroed(1 << 20, 0);
    let mut index = usize::MAX;

    // Not named: the names of the tensors, as before.
    let nn = load_signature(&mut model, &mut memory, None).unwrap();
    // SAFETY: a live handle, a name of 7 bytes, a writable index.
    let status = unsafe { nanoglia_input_index(nn, c"input_1".as_ptr(), 7, &mut index) };
    assert_eq!(status, Status::NotFound);
    release(nn);

    // Named: the names of the signature. The key needs no NUL.
    let nn = load_signature(&mut model, &mut memory, Some(b"serving_default")).unwrap();
    // SAFETY: as above.
    unsafe {
        assert_eq!(
            nanoglia_input_index(nn, c"input_1".as_ptr(), 7, &mut index),
            Status::Ok
        );
        assert_eq!(index, 0);
        assert_eq!(
            nanoglia_output_index(nn, c"dense".as_ptr(), 5, &mut index),
            Status::Ok
        );
        assert_eq!(index, 0);
    }
    release(nn);

    // A key the model does not have, or that is not UTF-8.
    for key in [&b"decode"[..], b"serving", b"", b"\xff"] {
        let report = load_signature(&mut model, &mut memory, Some(key)).unwrap_err();
        assert_eq!(report.status, Status::NotFound, "{key:?}");
        assert_eq!(report.detail, DetailKind::None);
    }
}

/// The memory a model loaded with the signature `key` (none for `None`) needs, or the error.
fn requirements_with_signature(
    model: &mut Buffer,
    key: Option<&[u8]>,
) -> Result<Memory, ErrorInfo> {
    let options = LoadOptions {
        pinned_inputs: ptr::null(),
        pinned_input_count: 0,
        signature: key.map_or(ptr::null(), |key| key.as_ptr().cast()),
        signature_length: key.map_or(0, <[u8]>::len),
        states: ptr::null(),
        state_count: 0,
        forbid_in_place: false,
        forbid_fusion: false,
    };
    let mut scratch = vec![0u8; 64 * 1024];
    let mut needs = core::mem::MaybeUninit::<Memory>::uninit();
    let mut report = error();
    // SAFETY: valid pointers and lengths.
    let status = unsafe {
        nanoglia_memory_requirements_with_options(
            model.ptr(),
            model.len,
            &options,
            scratch.as_mut_ptr().cast(),
            scratch.len(),
            needs.as_mut_ptr(),
            &mut report,
        )
    };
    assert_eq!(status, report.status);
    if status == Status::Ok {
        // SAFETY: written on success.
        Ok(unsafe { needs.assume_init() })
    } else {
        Err(report)
    }
}

#[test]
fn a_signature_selects_the_entry_subgraph() {
    use signature_models::{ABS, NEG, graph, model, signature, signature_maps, subgraph};
    // `decode` runs ABS in subgraph 0; `prefill` runs ABS then NEG in subgraph 1, which has one
    // tensor and one operator more, so the two signatures need different sizes.
    let bytes = model(
        vec![
            subgraph(["decode_x:0", "decode_y:0"], ABS, None),
            graph(
                &["prefill_x:0", "prefill_h:0", "prefill_y:0"],
                &[0],
                &[2],
                &[(ABS, &[0], &[1]), (NEG, &[1], &[2])],
            ),
        ],
        vec![
            signature("decode", 0, "tokens", "logits"),
            signature_maps("prefill", 1, &[("tokens", 0)], &[("logits", 2)]),
        ],
    );
    let mut model = Buffer::from(&bytes);
    let values = [-1.0f32, 2.0, -3.0, 4.0];
    let mut sizes = Vec::new();
    for (key, expected) in [
        (&b"decode"[..], [1.0f32, 2.0, 3.0, 4.0]),
        (b"prefill", [-1.0, -2.0, -3.0, -4.0]),
    ] {
        let needs = requirements_with_signature(&mut model, Some(key)).unwrap();
        // The sizes computed with the signature are those of its entry subgraph: they are
        // enough in a buffer one byte past an alignment boundary, and one byte less does not
        // fit.
        let mut memory = Buffer::zeroed(needs.memory_bytes, 1);
        let nn = load_signature(&mut model, &mut memory, Some(key)).unwrap();
        let mut index = usize::MAX;
        // SAFETY: a live handle, names of 6 bytes, a writable index.
        unsafe {
            assert_eq!(
                nanoglia_input_index(nn, c"tokens".as_ptr(), 6, &mut index),
                Status::Ok
            );
            assert_eq!(index, 0);
            assert_eq!(
                nanoglia_output_index(nn, c"logits".as_ptr(), 6, &mut index),
                Status::Ok
            );
            assert_eq!(index, 0);
        }
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        input(nn).copy_from_slice(&bytes);
        // SAFETY: a live handle.
        assert_eq!(unsafe { nanoglia_compute(nn, ptr::null_mut()) }, Status::Ok);
        let result: Vec<f32> = output(nn)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(result, expected, "{key:?}");
        release(nn);

        let mut memory = Buffer::zeroed(needs.memory_bytes - 1, 1);
        let report = load_signature(&mut model, &mut memory, Some(key)).unwrap_err();
        assert_eq!(report.status, Status::TooLarge, "{key:?}");
        sizes.push(needs);
    }
    assert!(sizes[1].graph_bytes > sizes[0].graph_bytes, "{sizes:?}");

    // Without a signature, the model has two subgraphs and two signatures: none is selected.
    let report = requirements_with_signature(&mut model, None).unwrap_err();
    assert_eq!(report.status, Status::UnsupportedOperation);
    assert_eq!(report.detail, DetailKind::UnsupportedStructure);
    // A key the model does not have.
    let report = requirements_with_signature(&mut model, Some(b"verify")).unwrap_err();
    assert_eq!(report.status, Status::NotFound);
    assert_eq!(report.detail, DetailKind::None);
}

#[test]
fn invalid_arguments() {
    let mut model = kws();
    let needs = requirements(&mut model);
    let mut memory = Buffer::zeroed(needs.memory_bytes, 0);
    let mut scratch = [0u8; 1024];
    let mut sizes = core::mem::MaybeUninit::<Memory>::uninit();
    let mut nn = ptr::null_mut();
    let mut report = error();
    let null: *mut Nanoglia = ptr::null_mut();
    let mut tensor = core::mem::MaybeUninit::<Tensor>::uninit();
    let mut index = 0usize;
    let mut done = false;
    // SAFETY: null pointers, or valid ones.
    unsafe {
        let m = model.ptr();
        let s = scratch.as_mut_ptr().cast::<c_void>();
        let n = model.len;
        for status in [
            nanoglia_memory_requirements(ptr::null(), n, s, 1024, sizes.as_mut_ptr(), &mut report),
            nanoglia_memory_requirements(
                m,
                n,
                ptr::null_mut(),
                1024,
                sizes.as_mut_ptr(),
                &mut report,
            ),
            nanoglia_memory_requirements(m, n, s, 1024, ptr::null_mut(), &mut report),
            // The model one byte past a 16-byte boundary.
            nanoglia_memory_requirements(m.add(1), n - 1, s, 1024, sizes.as_mut_ptr(), &mut report),
            nanoglia_load(
                ptr::null(),
                n,
                memory.ptr().cast(),
                memory.len,
                &mut nn,
                &mut report,
            ),
            nanoglia_load(m, n, ptr::null_mut(), memory.len, &mut nn, &mut report),
            nanoglia_load(
                m,
                n,
                memory.ptr().cast(),
                memory.len,
                ptr::null_mut(),
                &mut report,
            ),
            nanoglia_load(
                m.add(1),
                n - 1,
                memory.ptr().cast(),
                memory.len,
                &mut nn,
                &mut report,
            ),
            // A count without indices.
            nanoglia_memory_requirements_with_options(
                m,
                n,
                &LoadOptions {
                    pinned_inputs: ptr::null(),
                    pinned_input_count: 1,
                    signature: ptr::null(),
                    signature_length: 0,
                    states: ptr::null(),
                    state_count: 0,
                    forbid_in_place: false,
                    forbid_fusion: false,
                },
                s,
                1024,
                sizes.as_mut_ptr(),
                &mut report,
            ),
            nanoglia_load_with_options(
                m,
                n,
                &LoadOptions {
                    pinned_inputs: ptr::null(),
                    pinned_input_count: 1,
                    signature: ptr::null(),
                    signature_length: 0,
                    states: ptr::null(),
                    state_count: 0,
                    forbid_in_place: false,
                    forbid_fusion: false,
                },
                memory.ptr().cast(),
                memory.len,
                &mut nn,
                &mut report,
            ),
            // A length without a key.
            nanoglia_memory_requirements_with_options(
                m,
                n,
                &LoadOptions {
                    pinned_inputs: ptr::null(),
                    pinned_input_count: 0,
                    signature: ptr::null(),
                    signature_length: 6,
                    states: ptr::null(),
                    state_count: 0,
                    forbid_in_place: false,
                    forbid_fusion: false,
                },
                s,
                1024,
                sizes.as_mut_ptr(),
                &mut report,
            ),
            nanoglia_load_with_options(
                m,
                n,
                &LoadOptions {
                    pinned_inputs: ptr::null(),
                    pinned_input_count: 0,
                    signature: ptr::null(),
                    signature_length: 6,
                    states: ptr::null(),
                    state_count: 0,
                    forbid_in_place: false,
                    forbid_fusion: false,
                },
                memory.ptr().cast(),
                memory.len,
                &mut nn,
                &mut report,
            ),
            // A key longer than any object.
            nanoglia_load_with_options(
                m,
                n,
                &LoadOptions {
                    pinned_inputs: ptr::null(),
                    pinned_input_count: 0,
                    signature: c"decode".as_ptr(),
                    signature_length: usize::MAX,
                    states: ptr::null(),
                    state_count: 0,
                    forbid_in_place: false,
                    forbid_fusion: false,
                },
                memory.ptr().cast(),
                memory.len,
                &mut nn,
                &mut report,
            ),
            nanoglia_release(null),
            nanoglia_input(null, 0, tensor.as_mut_ptr()),
            nanoglia_output(null, 0, tensor.as_mut_ptr()),
            nanoglia_input_index(null, c"input_1".as_ptr(), 7, &mut index),
            nanoglia_output_index(null, c"Identity".as_ptr(), 8, &mut index),
            nanoglia_compute(null, &mut report),
            nanoglia_step(null, &mut done, &mut report),
            nanoglia_cancel(null),
        ] {
            assert_eq!(status, Status::InvalidArgument);
        }
        assert_eq!(report.status, Status::InvalidArgument);
        assert_eq!(report.detail, DetailKind::None);
        assert!(nn.is_null());
        assert_eq!(nanoglia_input_count(null), 0);
        assert_eq!(nanoglia_output_count(null), 0);
        assert_eq!(nanoglia_operator_count(null), 0);

        // Null out-parameters of a live handle.
        let nn = load(&mut model, &mut memory).unwrap();
        assert_eq!(
            nanoglia_input(nn, 0, ptr::null_mut()),
            Status::InvalidArgument
        );
        assert_eq!(
            nanoglia_output(nn, 0, ptr::null_mut()),
            Status::InvalidArgument
        );
        assert_eq!(
            nanoglia_input_index(nn, ptr::null(), 0, &mut index),
            Status::InvalidArgument
        );
        assert_eq!(
            nanoglia_input_index(nn, c"input_1".as_ptr(), 7, ptr::null_mut()),
            Status::InvalidArgument
        );
        assert_eq!(
            nanoglia_step(nn, ptr::null_mut(), &mut report),
            Status::InvalidArgument
        );

        // A released handle is no longer one, as long as its buffer is not reused.
        release(nn);
        assert_eq!(nanoglia_release(nn), Status::InvalidArgument);
        assert_eq!(nanoglia_compute(nn, &mut report), Status::InvalidArgument);
        assert_eq!(nanoglia_input_count(nn), 0);
        // Memory that never held a handle is not one either.
        let mut zeros = Buffer::zeroed(4096, 0);
        assert_eq!(
            nanoglia_compute(zeros.ptr().cast(), &mut report),
            Status::InvalidArgument
        );
    }
}

#[test]
fn descriptions() {
    let text = |p| {
        // SAFETY: the descriptions are static NUL-terminated strings.
        unsafe { CStr::from_ptr(p) }.to_str().unwrap()
    };
    assert_eq!(
        text(nanoglia_status_description(Status::Ok as i32)),
        "success"
    );
    assert_eq!(
        text(nanoglia_status_description(Status::TooLarge as i32)),
        "too large"
    );
    assert_eq!(text(nanoglia_status_description(42)), "unknown status");
    assert_eq!(text(nanoglia_status_description(-1)), "unknown status");
    assert_eq!(
        text(nanoglia_detail_description(DetailKind::OutOfMemory as i32)),
        "out of memory"
    );
    assert_eq!(text(nanoglia_detail_description(99)), "unknown detail");
}
