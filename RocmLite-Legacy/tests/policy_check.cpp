// The dispatcher's decisions, executed on the host, including the values it must refuse.
//
// `runtime/non_wmma_dispatch.cpp` cannot be built in a tree without ROCm: it includes the
// library's own headers and calls the HIP runtime. What it *decides*, though, is a function of
// integers -- a layout order, an operation flag, a batch mode, an epilogue value -- and a
// function of integers can be run here. So the decisions live in `non_wmma_policy.hpp`, this file
// drives them through every value the enums can hold, and the dispatcher's job shrinks to
// launching what the policy admitted.
//
// The ABI this is compiled against is `tests/rocblaslt_stub/rocblaslt.h`, generated from
// `data/rocblaslt-abi.json`, which was transcribed from the pinned sources. So a wrong field name
// is a compile error here rather than a review note, and a wrong enum value is a failed check
// below: the stub carries the real numbers, and the checks compare against the real numbers.
//
//   build: g++ -std=c++17 -O2 -I tests/rocblaslt_stub -I runtime tests/policy_check.cpp
//
// What this cannot prove: that the *kernel* whose launch the policy authorises computes what the
// policy's flags claim. That is `tests/gemm_emul_check.cpp`, which executes the kernel body.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#include "non_wmma_policy.hpp"

namespace {

int checks = 0, failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else if (std::getenv("ROCMLITE_CHECK_NAMES") != nullptr) {
        std::printf("CHECK %s\n", what);
    }
}

using namespace rocblaslt_nonwmma::policy;

// A layout, zero-initialised except for the fields under test: the stub has the real field names
// and the real defaults, so a default-constructed one is `ORDER_COL`, strided, batch 1.
Order order_of(hipblasLtOrder_t o) { return orderOf(o); }

void check_enum_values_match_the_pin() {
    // If someone bumps the pin and the values move, every check below would still pass against
    // the stub -- so the stub's numbers are asserted against the numbers the ABI snapshot says.
    check(HIPBLASLT_ORDER_COL == 0 && HIPBLASLT_ORDER_ROW == 1, "order values are 0 and 1");
    check(HIPBLAS_OP_N == 111 && HIPBLAS_OP_T == 112 && HIPBLAS_OP_C == 113,
          "hipblasOperation_t is 111/112/113");
    check(HIPBLASLT_BATCH_MODE_STRIDED == 0 && HIPBLASLT_BATCH_MODE_POINTER_ARRAY == 1
              && HIPBLASLT_BATCH_MODE_GROUPED == 2,
          "batch modes are 0/1/2");
    check(ROCBLASLT_EPILOGUE_DEFAULT == 1 && ROCBLASLT_EPILOGUE_BIAS == 4
              && ROCBLASLT_EPILOGUE_RELU == 2 && ROCBLASLT_EPILOGUE_RELU_BIAS == 6,
          "the four epilogues the int8 path keeps are 1/4/2/6");
    check(ROCBLASLT_EPILOGUE_GELU == 32 && ROCBLASLT_EPILOGUE_GELU_BIAS == 36,
          "GELU is 32/36");
    check(ROCBLASLT_EPILOGUE_SWISH_EXT == 65536 && ROCBLASLT_EPILOGUE_SWISH_BIAS_EXT == 65540,
          "swish is 65536/65540");
    // The claim that makes the two enums interchangeable, and the reason the original switch
    // compiled in nobody's tree: same values, different names.
    check(static_cast<int>(HIPBLASLT_EPILOGUE_DEFAULT) == static_cast<int>(ROCBLASLT_EPILOGUE_DEFAULT)
              && static_cast<int>(HIPBLASLT_EPILOGUE_RELU_BIAS)
                     == static_cast<int>(ROCBLASLT_EPILOGUE_RELU_BIAS),
          "hipblasLtEpilogue_t and rocblaslt_epilogue agree by value");
}

void check_order_classification() {
    check(order_of(HIPBLASLT_ORDER_COL) == Order::column, "COL is column-major");
    check(order_of(HIPBLASLT_ORDER_ROW) == Order::row, "ROW is row-major");
    // Every tiled order at the pin. Enumerated one by one: a range test would pass for a value
    // added later that is *not* tiled.
    for (int swizzled : {99, 100, 101, 102, 103, 104}) {
        char what[96];
        std::snprintf(what, sizeof what, "order %d is swizzled, not a stride", swizzled);
        check(order_of(static_cast<hipblasLtOrder_t>(swizzled)) == Order::swizzled, what);
    }
    check(order_of(static_cast<hipblasLtOrder_t>(2)) == Order::swizzled,
          "an order value the build does not know is refused, not guessed");
    check(order_of(static_cast<hipblasLtOrder_t>(98)) == Order::swizzled,
          "a value below the tiled block is refused too");
}

void check_orientation_truth_table() {
    // The four combinations, and the two that must be refused. The table is the whole point: the
    // first draft read the layout and ignored op_A/op_B, which is correct in box (0,0) only.
    struct Row {
        hipblasLtOrder_t  order;
        hipblasOperation_t op;
        bool              expectOk;
        bool              expectTransposed;
        const char*       what;
    };
    const Row rows[] = {
        {HIPBLASLT_ORDER_ROW, HIPBLAS_OP_N, true, false, "ROW + N reads row-major directly"},
        {HIPBLASLT_ORDER_ROW, HIPBLAS_OP_T, true, true, "ROW + T is a transposed row-major read"},
        {HIPBLASLT_ORDER_COL, HIPBLAS_OP_N, true, true, "COL + N is a row-major A^T"},
        {HIPBLASLT_ORDER_COL, HIPBLAS_OP_T, true, false, "COL + T transposes back to row-major"},
        {HIPBLASLT_ORDER_COL, HIPBLAS_OP_C, false, false, "COL + C is refused"},
        {HIPBLASLT_ORDER_ROW, HIPBLAS_OP_C, false, false, "ROW + C is refused"},
        {HIPBLASLT_ORDER_COL16_4R32, HIPBLAS_OP_N, false, false, "a tiled order is refused"},
        {HIPBLASLT_ORDER_ROW, static_cast<hipblasOperation_t>(7), false, false,
         "an unknown op is refused"},
    };
    for (const Row& r : rows) {
        bool transposed = true;  // deliberately wrong, so a refusal that forgot to clear it shows
        const Verdict v = orientation(r.order, r.op, transposed);
        check(v.ok == r.expectOk, r.what);
        if (r.expectOk)
            check(transposed == r.expectTransposed, r.what);
        else {
            check(!transposed, "a refused orientation leaves the flag false");
            check(v.why != nullptr && v.why[0] != '\0', "a refusal carries a reason");
        }
    }
}

void check_output_order() {
    rocblaslt_matrix_layout d = new _rocblaslt_matrix_layout();
    rocblaslt_matrix_layout c = new _rocblaslt_matrix_layout();

    bool transposed = false;
    check(outputOrder(nullptr, d, transposed).ok, "a null C is fine: no accumulation");
    check(transposed, "column-major D is written transposed");

    d->order = HIPBLASLT_ORDER_ROW;
    check(outputOrder(nullptr, d, transposed).ok && !transposed,
          "row-major D is written as-is");
    d->order = HIPBLASLT_ORDER_COL;
    c->order = HIPBLASLT_ORDER_ROW;
    check(!outputOrder(c, d, transposed).ok, "C and D in different orders is refused");
    c->order = HIPBLASLT_ORDER_COL;
    check(outputOrder(c, d, transposed).ok, "C and D in the same order is accepted");
    d->order = HIPBLASLT_ORDER_COL16_4R8;
    check(!outputOrder(c, d, transposed).ok, "a tiled D order is refused");
    c->order = HIPBLASLT_ORDER_COL16_4R8;
    d->order = HIPBLASLT_ORDER_COL16_4R8;
    check(!outputOrder(c, d, transposed).ok, "two tiled orders are still refused");

    delete c;
    delete d;
}

void check_batch() {
    rocblaslt_matrix_layout d = new _rocblaslt_matrix_layout();

    check(batchCount(d) == 1, "a fresh layout is one batch (batch_count defaults to 1 here)");
    d->batch_count = 0;
    check(batchCount(d) == 1, "batch_count 0 means one, not zero");
    d->batch_count = -3;
    check(batchCount(d) == 1, "a negative batch_count is one, not a negative loop");
    d->batch_count = 7;
    check(batchCount(d) == 7, "a real batch count is used as-is");

    d->batch_mode = HIPBLASLT_BATCH_MODE_STRIDED;
    d->batch_offset = 0;
    check(batchAdmissible(d).ok, "strided with no offset is admissible");
    d->batch_offset = 4;
    check(!batchAdmissible(d).ok, "a batch offset the fallback cannot apply is refused");
    d->batch_offset = 0;
    d->batch_mode = HIPBLASLT_BATCH_MODE_GROUPED;
    check(!batchAdmissible(d).ok, "grouped is refused");
    d->batch_mode = HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
    check(!batchAdmissible(d).ok, "pointer-array is refused");
    d->batch_mode = static_cast<hipblasLtBatchMode_t>(9);
    check(!batchAdmissible(d).ok, "an unknown batch mode is refused");
    check(!batchAdmissible(nullptr).ok, "a null D layout is refused");

    delete d;
}

void check_epilogue_mapping() {
    struct Row {
        rocblaslt_epilogue in;
        bool               expectOk;
        Fused              expect;
        const char*        what;
    };
    const Row rows[] = {
        {ROCBLASLT_EPILOGUE_DEFAULT, true, Fused::none, "DEFAULT is no epilogue"},
        {ROCBLASLT_EPILOGUE_BIAS, true, Fused::bias, "BIAS is fp16 bias add"},
        {ROCBLASLT_EPILOGUE_RELU, true, Fused::relu, "RELU is relu"},
        {ROCBLASLT_EPILOGUE_RELU_BIAS, true, Fused::biasRelu, "RELU_BIAS is bias then relu"},
        {ROCBLASLT_EPILOGUE_GELU, true, Fused::geluErf, "GELU is the erf GELU"},
        {ROCBLASLT_EPILOGUE_GELU_BIAS, true, Fused::biasGeluErf, "GELU_BIAS is bias then erf GELU"},
        {ROCBLASLT_EPILOGUE_SWISH_EXT, true, Fused::silu, "SWISH_EXT is silu"},
        {ROCBLASLT_EPILOGUE_SWISH_BIAS_EXT, true, Fused::biasSilu, "SWISH_BIAS_EXT is bias then silu"},
        // Everything with an auxiliary output, a gradient, or a shape the kernel does not have.
        {ROCBLASLT_EPILOGUE_RELU_AUX, false, Fused::none, "RELU_AUX needs an auxiliary output"},
        {ROCBLASLT_EPILOGUE_RELU_AUX_BIAS, false, Fused::none, "RELU_AUX_BIAS is refused"},
        {ROCBLASLT_EPILOGUE_GELU_AUX, false, Fused::none, "GELU_AUX is refused"},
        {ROCBLASLT_EPILOGUE_GELU_AUX_BIAS, false, Fused::none, "GELU_AUX_BIAS is refused"},
        {ROCBLASLT_EPILOGUE_DRELU, false, Fused::none, "DRELU is a gradient: refused"},
        {ROCBLASLT_EPILOGUE_DRELU_BGRAD, false, Fused::none, "DRELU_BGRAD is refused"},
        {ROCBLASLT_EPILOGUE_DGELU, false, Fused::none, "DGELU is a gradient: refused"},
        {ROCBLASLT_EPILOGUE_DGELU_BGRAD, false, Fused::none, "DGELU_BGRAD is refused"},
        {ROCBLASLT_EPILOGUE_BGRADA, false, Fused::none, "BGRADA is refused"},
        {ROCBLASLT_EPILOGUE_BGRADB, false, Fused::none, "BGRADB is refused"},
        {ROCBLASLT_EPILOGUE_SIGMOID, false, Fused::none, "SIGMOID is not written by this kernel"},
        {ROCBLASLT_EPILOGUE_SWISH_AUX_EXT, false, Fused::none, "SWISH_AUX_EXT is refused"},
        {ROCBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT, false, Fused::none, "SWISH_AUX_BIAS_EXT is refused"},
        {ROCBLASLT_EPILOGUE_CLAMP_EXT, false, Fused::none, "CLAMP_EXT is refused"},
        {ROCBLASLT_EPILOGUE_CLAMP_BIAS_EXT, false, Fused::none, "CLAMP_BIAS_EXT is refused"},
        {ROCBLASLT_EPILOGUE_CLAMP_AUX_EXT, false, Fused::none, "CLAMP_AUX_EXT is refused"},
        {ROCBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT, false, Fused::none, "CLAMP_AUX_BIAS_EXT is refused"},
        {static_cast<rocblaslt_epilogue>(0), false, Fused::none, "0 is not an epilogue"},
        {static_cast<rocblaslt_epilogue>(3), false, Fused::none, "3 is not an epilogue"},
        {static_cast<rocblaslt_epilogue>(131073), false, Fused::none,
         "a value between two real ones is refused"},
    };
    for (const Row& r : rows) {
        Fused   out  = Fused::none;
        Verdict v    = fusedEpilogue(r.in, out);
        check(v.ok == r.expectOk, r.what);
        if (r.expectOk)
            check(out == r.expect, r.what);
    }

    // The supported set is exactly the eight names above: sweep every value a 32-bit enum can
    // reach in the ranges the header actually uses, and count.
    Fused out = Fused::none;
    int   accepted = 0;
    for (int v = 0; v <= 70000; ++v)
        if (fusedEpilogue(static_cast<rocblaslt_epilogue>(v), out).ok)
            ++accepted;
    for (int v = 131072; v <= 131300; ++v)
        if (fusedEpilogue(static_cast<rocblaslt_epilogue>(v), out).ok)
            ++accepted;
    check(accepted == 8, "exactly eight epilogue values are accepted in [0,70000] and [131072,131300]");

    check(epilogueHasBias(Fused::bias) && epilogueHasBias(Fused::biasRelu)
              && epilogueHasBias(Fused::biasSilu) && epilogueHasBias(Fused::biasGeluErf)
              && epilogueHasBias(Fused::biasGeluTanh),
          "every bias variant reads the bias vector");
    check(!epilogueHasBias(Fused::none) && !epilogueHasBias(Fused::relu)
              && !epilogueHasBias(Fused::geluErf) && !epilogueHasBias(Fused::silu),
          "no non-bias epilogue reads it");
}

void check_analyse_end_to_end() {
    rocblaslt_matrix_layout a = new _rocblaslt_matrix_layout();
    rocblaslt_matrix_layout b = new _rocblaslt_matrix_layout();
    rocblaslt_matrix_layout c = new _rocblaslt_matrix_layout();
    rocblaslt_matrix_layout d = new _rocblaslt_matrix_layout();
    rocblaslt_matmul_desc   desc = new _rocblaslt_matmul_desc();

    // The default call a hipBLASLt user makes: everything column-major, no transposes.
    rocblaslt_nonwmma::policy::Decisions dec = analyse(desc, a, b, c, d);
    check(dec.verdict.ok, "an all-column-major problem is admitted");
    check(dec.transA && dec.transB, "column-major A and B are read transposed by the kernel");
    check(dec.transposeOut, "and D is written transposed");
    check(dec.batch == 1, "with one batch");
    check(dec.epilogue == Fused::none, "and no epilogue");

    // The other common call: row-major everywhere with op None.
    a->order = b->order = c->order = d->order = HIPBLASLT_ORDER_ROW;
    dec = analyse(desc, a, b, c, d);
    check(dec.verdict.ok && !dec.transA && !dec.transB && !dec.transposeOut,
          "row-major everywhere needs no transposes");

    // A mixed one: A row-major with op T, B column-major with op N.
    a->order = HIPBLASLT_ORDER_ROW;
    b->order = HIPBLASLT_ORDER_COL;
    desc->op_A = HIPBLAS_OP_T;
    desc->op_B = HIPBLAS_OP_N;
    dec = analyse(desc, a, b, c, d);
    check(dec.verdict.ok && dec.transA && dec.transB, "mixed orders are each read correctly");

    // Order of precedence: the first thing wrong is the thing reported.
    desc->op_A = HIPBLAS_OP_C;
    desc->epilogue = ROCBLASLT_EPILOGUE_CLAMP_EXT;
    dec = analyse(desc, a, b, c, d);
    check(!dec.verdict.ok, "a refused op is reported");
    desc->op_A = HIPBLAS_OP_N;
    dec = analyse(desc, a, b, c, d);
    check(!dec.verdict.ok, "and then the refused epilogue");

    // Null arguments, each one.
    check(!analyse(nullptr, a, b, c, d).verdict.ok, "a null descriptor is refused");
    check(!analyse(desc, nullptr, b, c, d).verdict.ok, "a null A layout is refused");
    check(!analyse(desc, a, nullptr, c, d).verdict.ok, "a null B layout is refused");
    check(!analyse(desc, a, b, c, nullptr).verdict.ok, "a null D layout is refused");

    delete desc;
    delete d;
    delete c;
    delete b;
    delete a;
}

// The fallback's own enum and this one have to agree, or `static_cast<Epilogue>` in the
// dispatcher is a silent reinterpretation. The dispatcher carries the static_asserts that tie
// them; here the values are stated so that a change to either is a failed check on both sides.
void check_fused_values_are_the_dispatchers() {
    check(static_cast<int>(Fused::none) == 0 && static_cast<int>(Fused::bias) == 1
              && static_cast<int>(Fused::relu) == 2 && static_cast<int>(Fused::geluErf) == 3
              && static_cast<int>(Fused::geluTanh) == 4 && static_cast<int>(Fused::silu) == 5
              && static_cast<int>(Fused::biasRelu) == 6 && static_cast<int>(Fused::biasGeluErf) == 7
              && static_cast<int>(Fused::biasGeluTanh) == 8 && static_cast<int>(Fused::biasSilu) == 9,
          "policy::Fused values are the fallback's Epilogue values");
}

}  // namespace

int main() {
    check_enum_values_match_the_pin();
    check_order_classification();
    check_orientation_truth_table();
    check_output_order();
    check_batch();
    check_epilogue_mapping();
    check_analyse_end_to_end();
    check_fused_values_are_the_dispatchers();

    if (failures != 0) {
        std::printf("%d/%d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("PASSED: %d checks, 0 failures\n", checks);
    return 0;
}
