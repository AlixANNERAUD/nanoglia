/*
 * Tests of the C API, from C: the golden keyword-spotting samples with nanoglia_compute() and
 * nanoglia_step(), cancellation, the exact buffer size, buffers too small, corrupted models,
 * invalid arguments, and the states and the fusion of a small language model.
 *
 *     nanoglia_test TESTDATA_DIRECTORY
 */

#undef NDEBUG

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nanoglia.h"

#define MODEL_CAPACITY (64 * 1024)
#define MEMORY_CAPACITY (64 * 1024)

static const char *testdata;
static _Alignas(16) unsigned char model[MODEL_CAPACITY];
static size_t model_length;
static _Alignas(16) unsigned char memory[MEMORY_CAPACITY + 16];
static _Alignas(16) unsigned char corrupted[MODEL_CAPACITY];
static nanoglia_memory needs;

#define LANGUAGE_MODEL_CAPACITY (192 * 1024)
#define LANGUAGE_MEMORY_CAPACITY (320 * 1024)
#define LANGUAGE_STEPS 16
#define LANGUAGE_VOCABULARY 128
#define LANGUAGE_CACHE_LENGTH 32
#define LANGUAGE_CACHE_BYTES (LANGUAGE_CACHE_LENGTH * 2 * 8 * sizeof(float))

static _Alignas(16) unsigned char language_model[LANGUAGE_MODEL_CAPACITY];
static size_t language_model_length;
static _Alignas(16) unsigned char language_memory[LANGUAGE_MEMORY_CAPACITY];

static size_t read_file(const char *path, unsigned char *buffer, size_t capacity) {
    char full[1024];
    snprintf(full, sizeof full, "%s/%s", testdata, path);
    FILE *file = fopen(full, "rb");
    if (file == NULL) {
        perror(full);
        exit(1);
    }
    size_t size = fread(buffer, 1, capacity, file);
    assert(fgetc(file) == EOF); /* the whole file fits */
    fclose(file);
    return size;
}

/* Reads file `name` of golden sample `k` of the keyword-spotting model. */
static size_t read_sample(int k, const char *name, unsigned char *buffer, size_t capacity) {
    char path[256];
    snprintf(path, sizeof path, "mlperf-tiny/golden/kws_ref_model/sample_%d/%s", k, name);
    return read_file(path, buffer, capacity);
}

static nanoglia *load_at(size_t offset, size_t length, nanoglia_error *error) {
    nanoglia *nn = NULL;
    nanoglia_status status = nanoglia_load(model, model_length, memory + offset, length, &nn, error);
    assert(status == error->status);
    assert((status == NANOGLIA_STATUS_OK) == (nn != NULL));
    return nn;
}

static nanoglia *load(void) {
    nanoglia_error error;
    nanoglia *nn = load_at(0, needs.memory_bytes, &error);
    assert(nn != NULL);
    return nn;
}

static void write_input(nanoglia *nn, int k) {
    nanoglia_tensor input;
    assert(nanoglia_input(nn, 0, &input) == NANOGLIA_STATUS_OK);
    assert(read_sample(k, "input_0.bin", input.data, input.size) == input.size);
}

static void check_output(const nanoglia *nn, int k) {
    unsigned char expected[64];
    size_t length = read_sample(k, "output_0.bin", expected, sizeof expected);
    nanoglia_tensor output;
    assert(nanoglia_output(nn, 0, &output) == NANOGLIA_STATUS_OK);
    assert(output.size == length);
    assert(memcmp(output.data, expected, length) == 0);
}

static size_t run_steps(nanoglia *nn) {
    size_t steps = 0;
    bool done = false;
    while (!done) {
        nanoglia_error error;
        assert(nanoglia_step(nn, &done, &error) == NANOGLIA_STATUS_OK);
        assert(error.status == NANOGLIA_STATUS_OK);
        steps++;
    }
    return steps;
}

static void computes_memory_requirements(void) {
    nanoglia_error error;
    assert(nanoglia_memory_requirements(model, model_length, memory, MEMORY_CAPACITY, &needs, &error) ==
           NANOGLIA_STATUS_OK);
    assert(error.status == NANOGLIA_STATUS_OK && error.detail == NANOGLIA_DETAIL_NONE);
    assert(needs.graph_bytes > 0 && needs.context_bytes > 0);
    assert(needs.memory_bytes > needs.graph_bytes + needs.context_bytes);
    assert(needs.memory_bytes <= MEMORY_CAPACITY);
    printf("graph %zu, context %zu, memory %zu bytes\n", needs.graph_bytes, needs.context_bytes,
           needs.memory_bytes);

    /* Scratch memory too small for the planner. */
    nanoglia_memory unused;
    assert(nanoglia_memory_requirements(model, model_length, memory, 8, &unused, &error) ==
           NANOGLIA_STATUS_TOO_LARGE);
    assert(error.detail == NANOGLIA_DETAIL_OUT_OF_MEMORY && error.size > 8);
}

static void runs_the_golden_samples(void) {
    nanoglia *nn = load();
    assert(nanoglia_input_count(nn) == 1);
    assert(nanoglia_output_count(nn) == 1);
    size_t operators = nanoglia_operator_count(nn);
    assert(operators > 1);
    for (int k = 0; k < 3; k++) {
        nanoglia_error error;
        write_input(nn, k);
        assert(nanoglia_compute(nn, &error) == NANOGLIA_STATUS_OK);
        assert(error.status == NANOGLIA_STATUS_OK);
        check_output(nn, k);

        write_input(nn, k);
        assert(run_steps(nn) == operators);
        check_output(nn, k);
    }
    assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
}

static void cancels(void) {
    nanoglia *nn = load();
    write_input(nn, 2);
    bool done = false;
    for (int i = 0; i < 3; i++) {
        assert(nanoglia_step(nn, &done, NULL) == NANOGLIA_STATUS_OK);
        assert(!done);
    }
    assert(nanoglia_cancel(nn) == NANOGLIA_STATUS_OK);
    /* The operators that ran may have reused the memory of the input: write it again. */
    write_input(nn, 2);
    assert(run_steps(nn) == nanoglia_operator_count(nn));
    check_output(nn, 2);

    /* nanoglia_compute() abandons an inference in progress too. */
    write_input(nn, 1);
    assert(nanoglia_step(nn, &done, NULL) == NANOGLIA_STATUS_OK);
    write_input(nn, 1);
    assert(nanoglia_compute(nn, NULL) == NANOGLIA_STATUS_OK);
    check_output(nn, 1);
    assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
}

static void needs_exactly_memory_bytes(void) {
    /* Exactly memory_bytes, at every alignment of the buffer. */
    for (size_t offset = 0; offset < 16; offset++) {
        nanoglia_error error;
        nanoglia *nn = load_at(offset, needs.memory_bytes, &error);
        assert(nn != NULL);
        write_input(nn, 0);
        assert(nanoglia_compute(nn, NULL) == NANOGLIA_STATUS_OK);
        check_output(nn, 0);
        assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
    }

    /* One byte less, one byte past a 16-byte boundary: too small. */
    nanoglia_error error;
    assert(load_at(1, needs.memory_bytes - 1, &error) == NULL);
    assert(error.status == NANOGLIA_STATUS_TOO_LARGE);
    assert(error.detail == NANOGLIA_DETAIL_OUT_OF_MEMORY);

    const size_t small[] = {0, 1, 64, needs.graph_bytes, needs.memory_bytes / 2};
    for (size_t i = 0; i < sizeof small / sizeof small[0]; i++) {
        assert(load_at(0, small[i], &error) == NULL);
        assert(error.status == NANOGLIA_STATUS_TOO_LARGE);
        assert(error.detail == NANOGLIA_DETAIL_OUT_OF_MEMORY);
        assert(error.size > 0);
    }
}

static nanoglia_status load_corrupted(size_t length, nanoglia_error *error) {
    nanoglia *nn = NULL;
    nanoglia_status status = nanoglia_load(corrupted, length, memory, MEMORY_CAPACITY, &nn, error);
    if (status == NANOGLIA_STATUS_OK) {
        /* A corruption the model survives: it must still run, or fail cleanly. */
        nanoglia_compute(nn, NULL);
        assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
    }
    return status;
}

static void rejects_corrupted_models(void) {
    nanoglia_error error;
    memcpy(corrupted, "not a model, not even close", 27);
    assert(load_corrupted(27, &error) == NANOGLIA_STATUS_INVALID_ENCODING);

    memcpy(corrupted, model, model_length);
    assert(load_corrupted(model_length / 2, &error) == NANOGLIA_STATUS_INVALID_ENCODING);
    assert(error.detail == NANOGLIA_DETAIL_MALFORMED_MODEL);

    /* Flip bytes all over the model: an error or a model that runs, never a crash. */
    uint64_t state = 0x9e3779b97f4a7c15u;
    for (int round = 0; round < 200; round++) {
        memcpy(corrupted, model, model_length);
        for (int flip = 0; flip < 8; flip++) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            corrupted[state % model_length] ^= (unsigned char)((state >> 32) | 1);
        }
        load_corrupted(model_length, &error);
    }
}

static void describes_tensors(void) {
    nanoglia *nn = load();
    nanoglia_tensor tensor;
    assert(nanoglia_input(nn, 0, &tensor) == NANOGLIA_STATUS_OK);
    assert(tensor.element_type == NANOGLIA_TYPE_INT8);
    assert(tensor.rank == 4);
    assert(tensor.dims[0] == 1 && tensor.dims[1] == 49 && tensor.dims[2] == 10 && tensor.dims[3] == 1);
    assert(tensor.size == 490);
    assert(tensor.zero_point == 83);
    assert(tensor.scale > 0.58f && tensor.scale < 0.59f);
    assert(tensor.name_length == 7 && memcmp(tensor.name, "input_1", 7) == 0);
    /* The input lies in the buffer of the handle. */
    assert((unsigned char *)tensor.data >= memory &&
           (unsigned char *)tensor.data + tensor.size <= memory + needs.memory_bytes);

    assert(nanoglia_output(nn, 0, &tensor) == NANOGLIA_STATUS_OK);
    assert(tensor.element_type == NANOGLIA_TYPE_INT8);
    assert(tensor.rank == 2 && tensor.dims[0] == 1 && tensor.dims[1] == 12);
    assert(tensor.zero_point == -128 && tensor.scale == 1.0f / 256);

    assert(nanoglia_input(nn, 1, &tensor) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_output(nn, 1, &tensor) == NANOGLIA_STATUS_INVALID_ARGUMENT);

    size_t index = 99;
    assert(nanoglia_input_index(nn, "input_1", 7, &index) == NANOGLIA_STATUS_OK && index == 0);
    assert(nanoglia_output_index(nn, "Identity", 8, &index) == NANOGLIA_STATUS_OK && index == 0);
    assert(nanoglia_output_index(nn, "Identity", 3, &index) == NANOGLIA_STATUS_NOT_FOUND);
    assert(nanoglia_input_index(nn, "output", 6, &index) == NANOGLIA_STATUS_NOT_FOUND);
    assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
}

static void rejects_invalid_arguments(void) {
    nanoglia_error error;
    nanoglia_memory sizes;
    nanoglia_tensor tensor;
    nanoglia *nn = NULL;
    size_t index;
    bool done;
    static _Alignas(16) unsigned char scratch[1024];

    assert(nanoglia_memory_requirements(NULL, model_length, scratch, sizeof scratch, &sizes, &error) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(error.status == NANOGLIA_STATUS_INVALID_ARGUMENT && error.detail == NANOGLIA_DETAIL_NONE);
    assert(nanoglia_memory_requirements(model, model_length, NULL, sizeof scratch, &sizes, &error) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_memory_requirements(model, model_length, scratch, sizeof scratch, NULL, NULL) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    /* A model off its 16-byte boundary. */
    assert(nanoglia_memory_requirements(model + 1, model_length - 1, scratch, sizeof scratch, &sizes, NULL) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);

    assert(nanoglia_load(NULL, model_length, memory, MEMORY_CAPACITY, &nn, &error) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_load(model, model_length, NULL, MEMORY_CAPACITY, &nn, &error) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_load(model, model_length, memory, MEMORY_CAPACITY, NULL, &error) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_load(model + 1, model_length - 1, memory, MEMORY_CAPACITY, &nn, NULL) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nn == NULL);

    assert(nanoglia_release(NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_input_count(NULL) == 0);
    assert(nanoglia_output_count(NULL) == 0);
    assert(nanoglia_operator_count(NULL) == 0);
    assert(nanoglia_input(NULL, 0, &tensor) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_output(NULL, 0, &tensor) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_input_index(NULL, "input_1", 7, &index) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_output_index(NULL, "Identity", 8, &index) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_compute(NULL, &error) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_step(NULL, &done, &error) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_cancel(NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);

    nn = load();
    assert(nanoglia_input(nn, 0, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_output(nn, 0, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_input_index(nn, NULL, 0, &index) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_output_index(nn, "Identity", 8, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_step(nn, NULL, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);

    /* A released handle is no longer one, as long as its buffer is not reused. */
    assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
    assert(nanoglia_release(nn) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_compute(nn, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(nanoglia_input_count(nn) == 0);
    /* Nor is memory that never held a handle. */
    assert(nanoglia_compute((nanoglia *)scratch, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);
}

static void describes_statuses(void) {
    assert(strcmp(nanoglia_status_description(NANOGLIA_STATUS_OK), "success") == 0);
    assert(strcmp(nanoglia_status_description(NANOGLIA_STATUS_INVALID_ENCODING), "invalid encoding") == 0);
    assert(strcmp(nanoglia_status_description(1000), "unknown status") == 0);
    assert(strcmp(nanoglia_detail_description(NANOGLIA_DETAIL_MALFORMED_MODEL), "malformed model") == 0);
    assert(strcmp(nanoglia_detail_description(-5), "unknown detail") == 0);
}

static void keeps_pinned_inputs(void) {
    const size_t pinned[] = {0};
    nanoglia_load_options options = {0};
    options.pinned_inputs = pinned;
    options.pinned_input_count = 1;
    nanoglia_memory sizes;
    nanoglia_error error;
    assert(nanoglia_memory_requirements_with_options(model, model_length, &options, memory, MEMORY_CAPACITY,
                                                     &sizes, &error) == NANOGLIA_STATUS_OK);
    assert(sizes.context_bytes >= needs.context_bytes && sizes.memory_bytes <= MEMORY_CAPACITY);

    nanoglia *nn = NULL;
    assert(nanoglia_load_with_options(model, model_length, &options, memory, sizes.memory_bytes, &nn, &error) ==
           NANOGLIA_STATUS_OK);
    /* Written once: the input keeps its contents from one inference to the next. */
    write_input(nn, 1);
    for (int i = 0; i < 2; i++) {
        assert(nanoglia_compute(nn, &error) == NANOGLIA_STATUS_OK);
        check_output(nn, 1);
    }
    assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);

    /* An index that is not an input. */
    const size_t outside[] = {1};
    options.pinned_inputs = outside;
    assert(nanoglia_load_with_options(model, model_length, &options, memory, MEMORY_CAPACITY, &nn, &error) ==
           NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(error.detail == NANOGLIA_DETAIL_INDEX_OUT_OF_RANGE && error.index == 1);
}

static void names_a_signature(void) {
    /* The model has no signature: a key is not found. */
    nanoglia_load_options options = {0};
    options.signature = "decode";
    options.signature_length = 6;
    nanoglia *nn = NULL;
    nanoglia_error error;
    assert(nanoglia_load_with_options(model, model_length, &options, memory, MEMORY_CAPACITY, &nn, &error) ==
           NANOGLIA_STATUS_NOT_FOUND);
    assert(error.detail == NANOGLIA_DETAIL_NONE && nn == NULL);
}

/*
 * The language model of testdata/language-model: inputs `tokens`, `input_pos`, four key/value
 * caches (inputs 2 to 5) and `mask`; outputs `logits` and the four caches (outputs 1 to 4).
 */
static const nanoglia_state_pair caches[] = {{2, 1}, {3, 2}, {4, 3}, {5, 4}};
#define CACHE_COUNT (sizeof caches / sizeof caches[0])

/* Loads the language model with `options` in `language_memory`, after checking that the sizes
 * fit; NULL with the error when either call fails. */
static nanoglia *load_language_model(const nanoglia_load_options *options, size_t *memory_bytes,
                                     nanoglia_error *error) {
    nanoglia_memory sizes;
    nanoglia_status status = nanoglia_memory_requirements_with_options(
        language_model, language_model_length, options, memory, MEMORY_CAPACITY, &sizes, error);
    if (status != NANOGLIA_STATUS_OK) {
        return NULL;
    }
    assert(sizes.memory_bytes <= LANGUAGE_MEMORY_CAPACITY);
    *memory_bytes = sizes.memory_bytes;
    nanoglia *nn = NULL;
    status = nanoglia_load_with_options(language_model, language_model_length, options, language_memory,
                                        sizes.memory_bytes, &nn, error);
    assert(status == error->status);
    assert((status == NANOGLIA_STATUS_OK) == (nn != NULL));
    return nn;
}

static void set_input(nanoglia *nn, size_t index, const void *bytes, size_t size) {
    nanoglia_tensor input;
    assert(nanoglia_input(nn, index, &input) == NANOGLIA_STATUS_OK);
    assert(input.size == size);
    memcpy(input.data, bytes, size);
}

/* Decodes greedily from token 1: each step writes the token, the position and the mask, never a
 * cache, and gives the logits of golden data. */
static void decodes_greedily(nanoglia *nn) {
    static unsigned char expected[LANGUAGE_STEPS * LANGUAGE_VOCABULARY * sizeof(float)];
    assert(read_file("language-model/greedy_logits.bin", expected, sizeof expected) == sizeof expected);
    int32_t token = 1;
    for (int32_t step = 0; step < LANGUAGE_STEPS; step++) {
        float mask[LANGUAGE_CACHE_LENGTH];
        for (int32_t i = 0; i < LANGUAGE_CACHE_LENGTH; i++) {
            mask[i] = i <= step ? 0.0f : -(float)INFINITY;
        }
        set_input(nn, 0, &token, sizeof token);
        set_input(nn, 1, &step, sizeof step);
        set_input(nn, 6, mask, sizeof mask);
        assert(nanoglia_compute(nn, NULL) == NANOGLIA_STATUS_OK);

        nanoglia_tensor logits;
        assert(nanoglia_output(nn, 0, &logits) == NANOGLIA_STATUS_OK);
        assert(logits.size == LANGUAGE_VOCABULARY * sizeof(float));
        assert(memcmp(logits.data, expected + (size_t)step * logits.size, logits.size) == 0);
        /* The first largest logit. */
        const float *scores = logits.data;
        int32_t best = 0;
        for (int32_t i = 1; i < LANGUAGE_VOCABULARY; i++) {
            if (scores[i] > scores[best]) {
                best = i;
            }
        }
        token = best;
    }
}

static void holds_states(void) {
    size_t sizes[2];
    for (int forbid = 0; forbid < 2; forbid++) {
        nanoglia_load_options options = {0};
        options.states = caches;
        options.state_count = CACHE_COUNT;
        options.forbid_in_place = forbid != 0;
        nanoglia_error error;
        nanoglia *nn = load_language_model(&options, &sizes[forbid], &error);
        assert(nn != NULL);

        assert(nanoglia_state_count(nn) == CACHE_COUNT);
        for (size_t i = 0; i < CACHE_COUNT; i++) {
            nanoglia_state state;
            assert(nanoglia_state_info(nn, i, &state) == NANOGLIA_STATUS_OK);
            assert(state.input == caches[i].input && state.output == caches[i].output);
            assert(state.bytes == LANGUAGE_CACHE_BYTES);
            /* DYNAMIC_UPDATE_SLICE writes a cache in place, unless the planner is forbidden to. */
            assert(state.in_place == (forbid == 0));
        }
        nanoglia_state unused;
        assert(nanoglia_state_info(nn, CACHE_COUNT, &unused) == NANOGLIA_STATUS_INVALID_ARGUMENT);
        assert(nanoglia_state_info(nn, 0, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);

        /* The same logits in both modes, bit for bit. */
        decodes_greedily(nn);
        assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
    }
    /* Without the in-place pairs, a context needs more memory. */
    assert(sizes[1] > sizes[0]);

    /* Without states. */
    assert(nanoglia_state_count(NULL) == 0);
    assert(nanoglia_state_info(NULL, 0, NULL) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    size_t unused_bytes;
    nanoglia_error error;
    nanoglia *nn = load_language_model(NULL, &unused_bytes, &error);
    assert(nn != NULL && nanoglia_state_count(nn) == 0);
    assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
}

static void forbids_fusion(void) {
    size_t operators[2];
    for (int forbid = 0; forbid < 2; forbid++) {
        nanoglia_load_options options = {0};
        options.states = caches;
        options.state_count = CACHE_COUNT;
        options.forbid_fusion = forbid != 0;
        nanoglia_error error;
        size_t memory_bytes;
        nanoglia *nn = load_language_model(&options, &memory_bytes, &error);
        assert(nn != NULL);
        operators[forbid] = nanoglia_operator_count(nn);
        /* The same logits, bit for bit, fused or inlined. */
        decodes_greedily(nn);
        assert(nanoglia_release(nn) == NANOGLIA_STATUS_OK);
    }
    /* A fused attention is one operator, its decomposition many. */
    assert(operators[0] < operators[1]);
}

static void rejects_invalid_states(void) {
    size_t unused;
    nanoglia_error error;
    nanoglia_load_options options = {0};
    options.state_count = 1;

    /* A null array with a count. */
    assert(load_language_model(&options, &unused, &error) == NULL);
    assert(error.status == NANOGLIA_STATUS_INVALID_ARGUMENT && error.detail == NANOGLIA_DETAIL_NONE);

    /* An index that is not an input, or not an output. */
    const nanoglia_state_pair beyond_inputs[] = {{7, 1}};
    options.states = beyond_inputs;
    assert(load_language_model(&options, &unused, &error) == NULL);
    assert(error.status == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(error.detail == NANOGLIA_DETAIL_INDEX_OUT_OF_RANGE && error.index == 7);
    const nanoglia_state_pair beyond_outputs[] = {{2, 5}};
    options.states = beyond_outputs;
    assert(load_language_model(&options, &unused, &error) == NULL);
    assert(error.detail == NANOGLIA_DETAIL_INDEX_OUT_OF_RANGE && error.index == 5);

    /* `tokens` is an int32 input and `logits` a float32 output: the second pair cannot hold a
     * state. */
    const nanoglia_state_pair mixed[] = {{2, 1}, {0, 0}};
    options.states = mixed;
    options.state_count = 2;
    assert(load_language_model(&options, &unused, &error) == NULL);
    assert(error.status == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(error.detail == NANOGLIA_DETAIL_INVALID_STATE && error.index == 1);

    /* The loading refuses them as the sizes do. */
    nanoglia *nn = NULL;
    assert(nanoglia_load_with_options(language_model, language_model_length, &options, language_memory,
                                      LANGUAGE_MEMORY_CAPACITY, &nn, &error) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(error.detail == NANOGLIA_DETAIL_INVALID_STATE && error.index == 1 && nn == NULL);
    options.states = NULL;
    assert(nanoglia_load_with_options(language_model, language_model_length, &options, language_memory,
                                      LANGUAGE_MEMORY_CAPACITY, &nn, &error) == NANOGLIA_STATUS_INVALID_ARGUMENT);
    assert(error.detail == NANOGLIA_DETAIL_NONE && nn == NULL);
    assert(strcmp(nanoglia_detail_description(NANOGLIA_DETAIL_INVALID_STATE), "invalid state") == 0);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s TESTDATA_DIRECTORY\n", argv[0]);
        return 2;
    }
    testdata = argv[1];
    model_length = read_file("mlperf-tiny/kws_ref_model.tflite", model, sizeof model);
    language_model_length = read_file("language-model/model.tflite", language_model, sizeof language_model);

    computes_memory_requirements();
    runs_the_golden_samples();
    cancels();
    keeps_pinned_inputs();
    names_a_signature();
    holds_states();
    forbids_fusion();
    rejects_invalid_states();
    needs_exactly_memory_bytes();
    rejects_corrupted_models();
    describes_tensors();
    rejects_invalid_arguments();
    describes_statuses();
    printf("all tests passed\n");
    return 0;
}
