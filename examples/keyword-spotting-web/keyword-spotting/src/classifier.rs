//! The keyword-spotting model loaded with nanoglia: quantization of a [`Window`], one inference,
//! the [`Scores`].

use nanoglia::core::quant::quantize_f32;
use nanoglia::{Allocator, DataType, Encoding, Error, Graph, GraphExecutionContext, Target};

use crate::{COEFFICIENTS, FRAMES, LABELS, Scores, Window};

/// The model bytes, on a 16-byte boundary so that its constant buffers are aligned.
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(
    "../../../../testdata/mlperf-tiny/kws_ref_model.tflite"
));

/// The bytes of the model, `testdata/mlperf-tiny/kws_ref_model.tflite`.
pub fn model() -> &'static [u8] {
    &MODEL.0
}

/// The number of values in the input of the model: [`FRAMES`] frames of [`COEFFICIENTS`]
/// coefficients, frame after frame.
pub const INPUT_LENGTH: usize = FRAMES * COEFFICIENTS;

/// Why the model cannot run.
#[derive(Clone, Copy, Debug)]
pub enum SetupError {
    /// nanoglia refuses the model, or the allocator has too little memory.
    Model(Error),
    /// The input of the model is not one int8 tensor of shape `[1, 49, 10, 1]`.
    Input,
    /// The output of the model is not one int8 tensor of shape `[1, 12]`.
    Output,
}

impl core::fmt::Display for SetupError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Model(error) => write!(f, "nanoglia cannot run the model: {error}"),
            Self::Input => write!(f, "the input of the model is not int8 [1, 49, 10, 1]"),
            Self::Output => write!(f, "the output of the model is not int8 [1, 12]"),
        }
    }
}

impl From<Error> for SetupError {
    fn from(error: Error) -> Self {
        Self::Model(error)
    }
}

/// The scale and the zero point of a quantized tensor: `real = scale * (quantized - zero_point)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quantization {
    /// The scale.
    pub scale: f32,
    /// The zero point.
    pub zero_point: i32,
}

/// The model, loaded once, and the execution context of its inferences.
pub struct Classifier<A: Allocator + Clone> {
    context: GraphExecutionContext<Graph<'static, A>, A>,
    input: Quantization,
    output: Quantization,
}

impl<A: Allocator + Clone> Classifier<A> {
    /// Loads the model and creates its execution context, both in `alloc`: two allocations.
    /// Checks the type and the shape of the input and of the output, and reads their
    /// quantization from the model.
    ///
    /// The two allocations take about 23 KiB: `arena_bytes(1)` of `kws_ref_model` in
    /// `documentation/reference/memory.md` (with the default features of nanoglia, 23183 bytes on
    /// a 64-bit host, 23087 bytes on a 32-bit target). The tests give an `Arena` of 32 KiB.
    pub fn new_in(alloc: A) -> Result<Self, SetupError> {
        let graph = Graph::load_in(
            &[model()],
            Encoding::Autodetect,
            Target::Auto,
            alloc.clone(),
        )?;
        let input = graph.input(0)?;
        if graph.input_count() != 1
            || input.dtype != DataType::I8
            || input.dims.as_slice() != [1, FRAMES as i32, COEFFICIENTS as i32, 1]
        {
            return Err(SetupError::Input);
        }
        let output = graph.output(0)?;
        if graph.output_count() != 1
            || output.dtype != DataType::I8
            || output.dims.as_slice() != [1, LABELS.len() as i32]
        {
            return Err(SetupError::Output);
        }
        let input = Quantization {
            scale: input.quant.scale(),
            zero_point: input.quant.zero_point(),
        };
        let output = Quantization {
            scale: output.quant.scale(),
            zero_point: output.quant.zero_point(),
        };
        let context = GraphExecutionContext::new_in(graph, alloc)?;
        Ok(Self {
            context,
            input,
            output,
        })
    }

    /// The quantization of the input, read from the model.
    pub fn input_quantization(&self) -> Quantization {
        self.input
    }

    /// The quantization of the output, read from the model.
    pub fn output_quantization(&self) -> Quantization {
        self.output
    }

    /// Quantizes `features` into the input of the model: TFLite's rule,
    /// `zero_point + round(value / scale)`, clamped to the int8 range.
    pub fn quantize(&self, features: &[[f32; COEFFICIENTS]; FRAMES]) -> [i8; INPUT_LENGTH] {
        let mut input = [0; INPUT_LENGTH];
        for (quantized, value) in input.iter_mut().zip(features.iter().flatten()) {
            let value = quantize_f32(*value, self.input.scale, self.input.zero_point);
            *quantized = value.clamp(i8::MIN.into(), i8::MAX.into()) as i8;
        }
        input
    }

    /// Runs the model on a quantized input. Returns its quantized output.
    pub fn run(&mut self, input: &[i8; INPUT_LENGTH]) -> Result<[i8; LABELS.len()], Error> {
        // The checks of `new_in` make the two lengths equal: `zip` copies everything.
        let mut tensor = self.context.input_mut(0)?;
        for (destination, value) in tensor.as_mut_slice::<i8>()?.iter_mut().zip(input) {
            *destination = *value;
        }
        self.context.compute()?;
        let mut output = [0; LABELS.len()];
        for (destination, value) in output
            .iter_mut()
            .zip(self.context.output(0)?.as_slice::<i8>()?)
        {
            *destination = *value;
        }
        Ok(output)
    }

    /// Runs the model on the normalized features of `window`. Returns `None`, without running the
    /// model, while the window is not full ([`Window::is_full`]): the training never gave the
    /// model the zeros of the missing frames.
    pub fn classify(&mut self, window: &Window) -> Result<Option<Scores>, Error> {
        if !window.is_full() {
            return Ok(None);
        }
        let input = self.quantize(&window.features());
        let output = self.run(&input)?;
        let mut probabilities = [0.0; LABELS.len()];
        for (probability, value) in probabilities.iter_mut().zip(output) {
            *probability = self.output.scale * (i32::from(value) - self.output.zero_point) as f32;
        }
        Ok(Some(Scores { probabilities }))
    }
}
