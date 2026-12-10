## The StableHLO emitter (`src/stablehlo.agc`): the text of a graph, the order of its arguments, and the ops it
## refuses. The numbers are checked by the goldens of `train/` (IREE's outputs).

import Support from "support"
import Graph from "../src/trace/graph"
import Emitter from "../src/stablehlo"
import Stablehlo from "../src/xla/emit"
import StablehloAudit from "../src/stablehlo/audit"
import Tensor from "../src/tensor"
import Trace from "../src/trace"
import Types from "../src/types"
import XlaDevice from "../src/xla/device"

private

def test_a_graph_is_one_function_of_its_inputs_then_its_constants() -> Result[Void]
  bias = try Support.f32([0.5, 1.5], [2])
  m = try Trace.stablehlo([spec([3, 4], Tensor.Dtype.F32)], ->(xs: List[Tensor.Tensor]) { shifted(xs[0], bias) })
  try Test.eq(m.constants.size, 1)
  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<3x4xf32>, %arg1: tensor<2xf32>) -> (tensor<6x2xf32>) {
          %0 = "stablehlo.broadcast_in_dim"(%arg1) {broadcast_dimensions = array<i64: 1>} : (tensor<2xf32>) -> (tensor<6x2xf32>)
          %1 = "stablehlo.reshape"(%arg0) : (tensor<3x4xf32>) -> (tensor<6x2xf32>)
          %2 = "stablehlo.add"(%1, %0) : (tensor<6x2xf32>, tensor<6x2xf32>) -> (tensor<6x2xf32>)
          func.return %2 : tensor<6x2xf32>
        }
      }
    MLIR
  )
end

## A maximum starts from `-inf` and keeps its axis as a 1; a comparison of integers is `SIGNED`.
def test_the_reductions_and_the_comparisons_take_their_neutral_elements_and_types() -> Result[Void]
  specs = [spec([2, 3], Tensor.Dtype.F32), spec([3], Tensor.Dtype.I32)]
  m = try Trace.stablehlo(specs, ->(xs: List[Tensor.Tensor]) { reduced(xs[0], xs[1]) })
  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3xi32>) -> (tensor<2x1xf32>, tensor<3xi1>) {
          %0 = "stablehlo.iota"() {iota_dimension = 0 : i64} : () -> (tensor<3xi32>)
          %1 = "stablehlo.constant"() {value = dense<0xFF800000> : tensor<f32>} : () -> (tensor<f32>)
          %2 = "stablehlo.reduce"(%arg0, %1) ({
          ^bb0(%ir2_0r0_a0: tensor<f32>, %ir2_0r0_a1: tensor<f32>):
            %ir2_0r0_0_0 = "stablehlo.maximum"(%ir2_0r0_a0, %ir2_0r0_a1) : (tensor<f32>, tensor<f32>) -> (tensor<f32>)
            "stablehlo.return"(%ir2_0r0_0_0) : (tensor<f32>) -> ()
          }) {dimensions = array<i64: 1>} : (tensor<2x3xf32>, tensor<f32>) -> (tensor<2xf32>)
          %3 = "stablehlo.reshape"(%2) : (tensor<2xf32>) -> (tensor<2x1xf32>)
          %4 = "stablehlo.compare"(%arg1, %0) {comparison_direction = #stablehlo<comparison_direction EQ>, compare_type = #stablehlo<comparison_type SIGNED>} : (tensor<3xi32>, tensor<3xi32>) -> (tensor<3xi1>)
          func.return %3, %4 : tensor<2x1xf32>, tensor<3xi1>
        }
      }
    MLIR
  )
end

## An `arange` that starts at 1 in steps of 2, a `mean` that keeps its axis, and a fill whose float has an exponent.
def test_an_arange_a_kept_mean_and_a_small_fill() -> Result[Void]
  m = try Trace.stablehlo([spec([2, 3], Tensor.Dtype.F32)], ->(xs: List[Tensor.Tensor]) { counted(xs[0]) })
  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x3xf32>) -> (tensor<3xi32>, tensor<2x1xf32>) {
          %0 = "stablehlo.constant"() {value = dense<1.0e-8> : tensor<2x1xf32>} : () -> (tensor<2x1xf32>)
          %1 = "stablehlo.iota"() {iota_dimension = 0 : i64} : () -> (tensor<3xi32>)
          %2 = "stablehlo.constant"() {value = dense<2> : tensor<3xi32>} : () -> (tensor<3xi32>)
          %3 = "stablehlo.multiply"(%1, %2) : (tensor<3xi32>, tensor<3xi32>) -> (tensor<3xi32>)
          %4 = "stablehlo.constant"() {value = dense<1> : tensor<3xi32>} : () -> (tensor<3xi32>)
          %5 = "stablehlo.add"(%3, %4) : (tensor<3xi32>, tensor<3xi32>) -> (tensor<3xi32>)
          %6 = "stablehlo.constant"() {value = dense<0.0> : tensor<f32>} : () -> (tensor<f32>)
          %7 = "stablehlo.reduce"(%arg0, %6) ({
          ^bb0(%ir7_0r0_a0: tensor<f32>, %ir7_0r0_a1: tensor<f32>):
            %ir7_0r0_0_0 = "stablehlo.add"(%ir7_0r0_a0, %ir7_0r0_a1) : (tensor<f32>, tensor<f32>) -> (tensor<f32>)
            "stablehlo.return"(%ir7_0r0_0_0) : (tensor<f32>) -> ()
          }) {dimensions = array<i64: 1>} : (tensor<2x3xf32>, tensor<f32>) -> (tensor<2xf32>)
          %8 = "stablehlo.constant"() {value = dense<3.0> : tensor<2xf32>} : () -> (tensor<2xf32>)
          %9 = "stablehlo.divide"(%7, %8) : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>)
          %10 = "stablehlo.reshape"(%9) : (tensor<2xf32>) -> (tensor<2x1xf32>)
          %11 = "stablehlo.add"(%10, %0) : (tensor<2x1xf32>, tensor<2x1xf32>) -> (tensor<2x1xf32>)
          func.return %5, %11 : tensor<3xi32>, tensor<2x1xf32>
        }
      }
    MLIR
  )
end

def test_xla_rejects_a_device_other_than_cpu() -> Result[Void]
  r = Trace.stablehlo(
    [spec([2, 2], Tensor.Dtype.F32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.to_device(xs[0], Tensor.Device.Vulkan(0))]) },
  )

  case r
    ok(_) -> error("XLA accepted a Vulkan to_device target")
    error(e) -> Test.assert(e.message.include?("cannot lower to_device to Vulkan(0)"), e.message)
  end
end

def test_fp8_types_constants_and_comparisons_emit_stablehlo() -> Result[Void]
  dtype = Tensor.Dtype.F8E4M3
  nan = Tensor.Values.Float(Float.from_bits(9221120237041090560))
  inf = Float.from_bits(9218868437227405312)
  m = try Trace.stablehlo(
    [spec([1], dtype)],
    ->(xs: List[Tensor.Tensor]) {
      zeros = try Tensor.zeros([1], dtype, Tensor.Backend.Trace)
      filled = try Tensor.full([1], nan, dtype, Tensor.Backend.Trace)
      positive = try Tensor.full([1], Tensor.Values.Float(inf), dtype, Tensor.Backend.Trace)
      negative = try Tensor.full([1], Tensor.Values.Float(-inf), dtype, Tensor.Backend.Trace)
      ok([try Tensor.lt(xs[0], zeros), filled, positive, negative])
    },
  )

  try Test.assert(m.text.include?("%arg0: tensor<1xf8E4M3>"), m.text)
  try Test.assert(m.text.include?("dense<0.0> : tensor<1xf8E4M3>"), m.text)
  try Test.assert(m.text.include?("dense<0x7C> : tensor<1xf8E4M3>"), m.text)
  try Test.assert(m.text.include?("dense<0x78> : tensor<1xf8E4M3>"), m.text)
  try Test.assert(m.text.include?("dense<0xF8> : tensor<1xf8E4M3>"), m.text)
  Test.assert(m.text.include?("comparison_type FLOAT"), m.text)
end

## A slice is `stablehlo.slice` with the start and end of each dimension.
def test_a_slice_names_its_extents() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([2, 7], Tensor.Dtype.F32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.slice(xs[0], [1, 2], [2, 5])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x7xf32>) -> (tensor<1x3xf32>) {
          %0 = "stablehlo.slice"(%arg0) {start_indices = array<i64: 1, 2>, limit_indices = array<i64: 2, 5>, strides = array<i64: 1, 1>} : (tensor<2x7xf32>) -> (tensor<1x3xf32>)
          func.return %0 : tensor<1x3xf32>
        }
      }
    MLIR
  )
end

## An `argmax` takes the first index of the maximum: the maximum reduced, the positions where it is reached, and the
## smallest of them. Without an axis it reduces every axis.
def test_argmax_text_reduces_the_maximum_then_the_first_index() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([2, 3], Tensor.Dtype.F32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.argmax(xs[0], some([1])), try Tensor.argmax(xs[0])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x3xf32>) -> (tensor<2xi64>, tensor<i64>) {
          %0 = "stablehlo.reshape"(%arg0) : (tensor<2x3xf32>) -> (tensor<2x3xf32>)
          %1 = "stablehlo.constant"() {value = dense<0xFF800000> : tensor<f32>} : () -> (tensor<f32>)
          %2 = "stablehlo.reduce"(%0, %1) ({
          ^bb0(%ir2_0r0_a0: tensor<f32>, %ir2_0r0_a1: tensor<f32>):
            %ir2_0r0_0_0 = "stablehlo.maximum"(%ir2_0r0_a0, %ir2_0r0_a1) : (tensor<f32>, tensor<f32>) -> (tensor<f32>)
            "stablehlo.return"(%ir2_0r0_0_0) : (tensor<f32>) -> ()
          }) {dimensions = array<i64: 1>} : (tensor<2x3xf32>, tensor<f32>) -> (tensor<2xf32>)
          %3 = "stablehlo.broadcast_in_dim"(%2) {broadcast_dimensions = array<i64: 0>} : (tensor<2xf32>) -> (tensor<2x3xf32>)
          %4 = "stablehlo.compare"(%0, %3) {comparison_direction = #stablehlo<comparison_direction EQ>, compare_type = #stablehlo<comparison_type FLOAT>} : (tensor<2x3xf32>, tensor<2x3xf32>) -> (tensor<2x3xi1>)
          %5 = "stablehlo.iota"() {iota_dimension = 1 : i64} : () -> (tensor<2x3xi64>)
          %6 = "stablehlo.constant"() {value = dense<3> : tensor<2x3xi64>} : () -> (tensor<2x3xi64>)
          %7 = "stablehlo.select"(%4, %5, %6) : (tensor<2x3xi1>, tensor<2x3xi64>, tensor<2x3xi64>) -> (tensor<2x3xi64>)
          %8 = "stablehlo.constant"() {value = dense<3> : tensor<i64>} : () -> (tensor<i64>)
          %9 = "stablehlo.reduce"(%7, %8) ({
          ^bb0(%ir9_0r0_a0: tensor<i64>, %ir9_0r0_a1: tensor<i64>):
            %ir9_0r0_0_0 = "stablehlo.minimum"(%ir9_0r0_a0, %ir9_0r0_a1) : (tensor<i64>, tensor<i64>) -> (tensor<i64>)
            "stablehlo.return"(%ir9_0r0_0_0) : (tensor<i64>) -> ()
          }) {dimensions = array<i64: 1>} : (tensor<2x3xi64>, tensor<i64>) -> (tensor<2xi64>)
          %10 = "stablehlo.reshape"(%arg0) : (tensor<2x3xf32>) -> (tensor<6xf32>)
          %11 = "stablehlo.constant"() {value = dense<0xFF800000> : tensor<f32>} : () -> (tensor<f32>)
          %12 = "stablehlo.reduce"(%10, %11) ({
          ^bb0(%ir12_0r0_a0: tensor<f32>, %ir12_0r0_a1: tensor<f32>):
            %ir12_0r0_0_0 = "stablehlo.maximum"(%ir12_0r0_a0, %ir12_0r0_a1) : (tensor<f32>, tensor<f32>) -> (tensor<f32>)
            "stablehlo.return"(%ir12_0r0_0_0) : (tensor<f32>) -> ()
          }) {dimensions = array<i64: 0>} : (tensor<6xf32>, tensor<f32>) -> (tensor<f32>)
          %13 = "stablehlo.broadcast_in_dim"(%12) {broadcast_dimensions = array<i64>} : (tensor<f32>) -> (tensor<6xf32>)
          %14 = "stablehlo.compare"(%10, %13) {comparison_direction = #stablehlo<comparison_direction EQ>, compare_type = #stablehlo<comparison_type FLOAT>} : (tensor<6xf32>, tensor<6xf32>) -> (tensor<6xi1>)
          %15 = "stablehlo.iota"() {iota_dimension = 0 : i64} : () -> (tensor<6xi64>)
          %16 = "stablehlo.constant"() {value = dense<6> : tensor<6xi64>} : () -> (tensor<6xi64>)
          %17 = "stablehlo.select"(%14, %15, %16) : (tensor<6xi1>, tensor<6xi64>, tensor<6xi64>) -> (tensor<6xi64>)
          %18 = "stablehlo.constant"() {value = dense<6> : tensor<i64>} : () -> (tensor<i64>)
          %19 = "stablehlo.reduce"(%17, %18) ({
          ^bb0(%ir19_0r0_a0: tensor<i64>, %ir19_0r0_a1: tensor<i64>):
            %ir19_0r0_0_0 = "stablehlo.minimum"(%ir19_0r0_a0, %ir19_0r0_a1) : (tensor<i64>, tensor<i64>) -> (tensor<i64>)
            "stablehlo.return"(%ir19_0r0_0_0) : (tensor<i64>) -> ()
          }) {dimensions = array<i64: 0>} : (tensor<6xi64>, tensor<i64>) -> (tensor<i64>)
          func.return %9, %19 : tensor<2xi64>, tensor<i64>
        }
      }
    MLIR
  )
end

## A product and a batched product are one `dot_general` each, and the rows of a table are one `gather`.
def test_products_and_gather_text_name_their_dimensions() -> Result[Void]
  specs = [spec([2, 3], Tensor.Dtype.F32), spec([3, 4], Tensor.Dtype.F32), spec([2], Tensor.Dtype.I32)]
  m = try Trace.stablehlo(specs, ->(xs: List[Tensor.Tensor]) { products(xs) })
  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>, %arg2: tensor<2xi32>) -> (tensor<2x4xf32>, tensor<1x2x4xf32>, tensor<2x4xf32>) {
          %0 = "stablehlo.dot_general"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x3xf32>, tensor<3x4xf32>) -> (tensor<2x4xf32>)
          %1 = "stablehlo.reshape"(%arg0) : (tensor<2x3xf32>) -> (tensor<1x2x3xf32>)
          %2 = "stablehlo.reshape"(%arg1) : (tensor<3x4xf32>) -> (tensor<1x3x4xf32>)
          %3 = "stablehlo.dot_general"(%1, %2) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>} : (tensor<1x2x3xf32>, tensor<1x3x4xf32>) -> (tensor<1x2x4xf32>)
          %4 = "stablehlo.gather"(%arg1, %arg2) {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false} : (tensor<3x4xf32>, tensor<2xi32>) -> (tensor<2x4xf32>)
          func.return %0, %3, %4 : tensor<2x4xf32>, tensor<1x2x4xf32>, tensor<2x4xf32>
        }
      }
    MLIR
  )
end

def products(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  ok([
    try Tensor.matmul(xs[0], xs[1]),
    try Tensor.batch_matmul(try Tensor.reshape(xs[0], [1, 2, 3]), try Tensor.reshape(xs[1], [1, 3, 4])),
    try Tensor.gather(xs[1], xs[2]),
  ])
end

## An `F16` weight stays half as an argument and is widened inside the program, where an `F32` result reads it: a product
## and the rows of a table (only a `BF16` weight is read half by a product, ml#555, since an `F16` input could overflow).
## A product of two other mixed dtypes is an error naming it.
def test_an_f16_weight_is_widened_where_an_f32_result_reads_it() -> Result[Void]
  # the text of a NeuronCore widens by the bits (`half_by_bits?`), which `xla_half_bits_test.agc` checks
  return ok() if XlaDevice.half_by_bits?(XlaDevice.compiler_flags(Trace.Phase.Any))
  m = try Trace.stablehlo(
    [spec([2, 3], Tensor.Dtype.F32), spec([3, 2], Tensor.Dtype.F16)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.matmul(xs[0], xs[1])]) },
  )

  try Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf16>) -> (tensor<2x2xf32>) {
          %0 = "stablehlo.convert"(%arg1) : (tensor<3x2xf16>) -> (tensor<3x2xf32>)
          %1 = "stablehlo.dot_general"(%arg0, %0) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x3xf32>, tensor<3x2xf32>) -> (tensor<2x2xf32>)
          func.return %1 : tensor<2x2xf32>
        }
      }
    MLIR
  )

  rows = try Trace.stablehlo(
    [spec([5, 3], Tensor.Dtype.F16), spec([2], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.to_dtype(try Tensor.gather(xs[0], xs[1]), Tensor.Dtype.F32)]) },
  )

  try Test.assert(rows.text.include?("(tensor<2x3xf16>) -> (tensor<2x3xf32>)"), rows.text)
  r = Trace.stablehlo(
    [spec([2, 2], Tensor.Dtype.F32), spec([2, 2], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.matmul(xs[0], xs[1])]) },
  )

  try Test.assert(!r.ok?, "a matmul of F32 by I32 was emitted")
  ok()
end

## A `BF16` weight is read half by a product: `linear` converts its input to `BF16` and contracts the weight on its
## input axis, with no transpose and no widening (ml#555), and `embedding` gathers
## the rows of the table first and converts only those.
def test_a_bf16_weight_is_read_half_by_a_product() -> Result[Void]
  # on a NeuronCore the `to_dtype` of the rows widens by the bits (`half_by_bits?`), which
  # `xla_half_bits_test.agc` checks
  return ok() if XlaDevice.half_by_bits?(XlaDevice.compiler_flags(Trace.Phase.Any))
  m = try Trace.stablehlo(
    [spec([2, 3], Tensor.Dtype.F32), spec([2, 3], Tensor.Dtype.BF16)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.linear(xs[0], xs[1], none, true)]) },
  )

  try Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x3xf32>, %arg1: tensor<2x3xbf16>) -> (tensor<2x2xf32>) {
          %0 = "stablehlo.convert"(%arg0) : (tensor<2x3xf32>) -> (tensor<2x3xbf16>)
          %1 = "stablehlo.dot_general"(%0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>} : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> (tensor<2x2xf32>)
          func.return %1 : tensor<2x2xf32>
        }
      }
    MLIR
  )

  rows = try Trace.stablehlo(
    [spec([5, 3], Tensor.Dtype.BF16), spec([2], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.to_dtype(try Tensor.embedding(xs[1], xs[0]), Tensor.Dtype.F32)]) },
  )

  Test.eq(
    rows.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<5x3xbf16>, %arg1: tensor<2xi32>) -> (tensor<2x3xf32>) {
          %0 = "stablehlo.gather"(%arg0, %arg1) {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>, indices_are_sorted = false} : (tensor<5x3xbf16>, tensor<2xi32>) -> (tensor<2x3xbf16>)
          %1 = "stablehlo.convert"(%0) : (tensor<2x3xbf16>) -> (tensor<2x3xf32>)
          func.return %1 : tensor<2x3xf32>
        }
      }
    MLIR
  )
end

## The indices of `scatter_add` are clamped into the rows before the scatter, in a checked program and in the text of
## an unchecked one; `U8` indices into more rows than `U8` holds are not.
def test_scatter_add_text_clamps_its_indices_into_the_rows() -> Result[Void]
  for dtype in [Tensor.Dtype.I32, Tensor.Dtype.U8]
    m = try Trace.stablehlo(
      [spec([4], dtype), spec([4, 3], Tensor.Dtype.F32)],
      ->(xs: List[Tensor.Tensor]) { ok([try Tensor.scatter_add(xs[0], xs[1], 300)]) },
    )

    try Test.eq(m.text.include?("\"stablehlo.clamp\"(%0, %arg0, %1)"), dtype == Tensor.Dtype.I32)
  end

  ok()
end

## The text of `set_rows` on a rank-2 cache: the positions clamped into the rows (an index outside them faults a
## NeuronCore) and made a column, the rows moved to the scatter layout, and one scatter that replaces the rows. This
## golden is the one the emitter must keep when it builds the scatter with `agc-ir`.
def test_set_rows_text_of_rank_two_is_a_scatter_of_the_rows() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([4, 3], Tensor.Dtype.F32), spec([2, 3], Tensor.Dtype.F32), spec([2], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.set_rows(xs[0], xs[1], xs[2])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<4x3xf32>, %arg1: tensor<2x3xf32>, %arg2: tensor<2xi32>) -> (tensor<4x3xf32>) {
          %0 = "stablehlo.constant"() {value = dense<0> : tensor<i32>} : () -> (tensor<i32>)
          %1 = "stablehlo.constant"() {value = dense<3> : tensor<i32>} : () -> (tensor<i32>)
          %2 = "stablehlo.clamp"(%0, %arg2, %1) : (tensor<i32>, tensor<2xi32>, tensor<i32>) -> (tensor<2xi32>)
          %3 = "stablehlo.reshape"(%2) : (tensor<2xi32>) -> (tensor<2x1xi32>)
          %4 = "stablehlo.transpose"(%arg1) {permutation = array<i64: 0, 1>} : (tensor<2x3xf32>) -> (tensor<2x3xf32>)
          %5 = "stablehlo.scatter"(%arg0, %3, %4) ({
          ^bb0(%set_rows3_r0_a0: tensor<f32>, %set_rows3_r0_a1: tensor<f32>):
            "stablehlo.return"(%set_rows3_r0_a1) : (tensor<f32>) -> ()
          }) {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false} : (tensor<4x3xf32>, tensor<2x1xi32>, tensor<2x3xf32>) -> (tensor<4x3xf32>)
          func.return %5 : tensor<4x3xf32>
        }
      }
    MLIR
  )
end

## The text of `slot_rows` (ml#557): each column of the `[slot, position]` pairs clamped into its axis, the `F32` rows
## made `[n, kv, d]` and rounded once to the `BF16` cache, and one scatter on the axes 0 and 2.
def test_slot_rows_text_is_one_scatter_on_the_slot_and_position_axes() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([3, 2, 4, 2], Tensor.Dtype.BF16), spec([2, 2, 1, 2], Tensor.Dtype.F32), spec([2, 2], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.slot_rows(xs[0], xs[1], xs[2])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<3x2x4x2xbf16>, %arg1: tensor<2x2x1x2xf32>, %arg2: tensor<2x2xi32>) -> (tensor<3x2x4x2xbf16>) {
          %0 = "stablehlo.slice"(%arg2) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 1>, strides = array<i64: 1, 1>} : (tensor<2x2xi32>) -> (tensor<2x1xi32>)
          %1 = "stablehlo.constant"() {value = dense<0> : tensor<i32>} : () -> (tensor<i32>)
          %2 = "stablehlo.constant"() {value = dense<2> : tensor<i32>} : () -> (tensor<i32>)
          %3 = "stablehlo.clamp"(%1, %0, %2) : (tensor<i32>, tensor<2x1xi32>, tensor<i32>) -> (tensor<2x1xi32>)
          %4 = "stablehlo.slice"(%arg2) {start_indices = array<i64: 0, 1>, limit_indices = array<i64: 2, 2>, strides = array<i64: 1, 1>} : (tensor<2x2xi32>) -> (tensor<2x1xi32>)
          %5 = "stablehlo.constant"() {value = dense<0> : tensor<i32>} : () -> (tensor<i32>)
          %6 = "stablehlo.constant"() {value = dense<3> : tensor<i32>} : () -> (tensor<i32>)
          %7 = "stablehlo.clamp"(%5, %4, %6) : (tensor<i32>, tensor<2x1xi32>, tensor<i32>) -> (tensor<2x1xi32>)
          %8 = "stablehlo.concatenate"(%3, %7) {dimension = 1 : i64} : (tensor<2x1xi32>, tensor<2x1xi32>) -> (tensor<2x2xi32>)
          %9 = "stablehlo.reshape"(%arg1) : (tensor<2x2x1x2xf32>) -> (tensor<2x2x2xf32>)
          %10 = "stablehlo.convert"(%9) : (tensor<2x2x2xf32>) -> (tensor<2x2x2xbf16>)
          %11 = "stablehlo.scatter"(%arg0, %8, %10) ({
          ^bb0(%ir11_0r0_a0: tensor<bf16>, %ir11_0r0_a1: tensor<bf16>):
            "stablehlo.return"(%ir11_0r0_a1) : (tensor<bf16>) -> ()
          }) {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], inserted_window_dims = [0, 2], scatter_dims_to_operand_dims = [0, 2], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false} : (tensor<3x2x4x2xbf16>, tensor<2x2xi32>, tensor<2x2x2xbf16>) -> (tensor<3x2x4x2xbf16>)
          func.return %11 : tensor<3x2x4x2xbf16>
        }
      }
    MLIR
  )
end

## The text of `update_slice`: the offsets as scalars, the `F32` part rounded to the `BF16` tensor, and one
## `dynamic_update_slice`.
def test_update_slice_text_is_a_dynamic_update_slice() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([3, 2, 4, 2], Tensor.Dtype.BF16), spec([1, 2, 2, 2], Tensor.Dtype.F32), spec([4], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.update_slice(xs[0], xs[1], xs[2])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<3x2x4x2xbf16>, %arg1: tensor<1x2x2x2xf32>, %arg2: tensor<4xi32>) -> (tensor<3x2x4x2xbf16>) {
          %0 = "stablehlo.slice"(%arg2) {start_indices = array<i64: 0>, limit_indices = array<i64: 1>, strides = array<i64: 1>} : (tensor<4xi32>) -> (tensor<1xi32>)
          %1 = "stablehlo.reshape"(%0) : (tensor<1xi32>) -> (tensor<i32>)
          %2 = "stablehlo.slice"(%arg2) {start_indices = array<i64: 1>, limit_indices = array<i64: 2>, strides = array<i64: 1>} : (tensor<4xi32>) -> (tensor<1xi32>)
          %3 = "stablehlo.reshape"(%2) : (tensor<1xi32>) -> (tensor<i32>)
          %4 = "stablehlo.slice"(%arg2) {start_indices = array<i64: 2>, limit_indices = array<i64: 3>, strides = array<i64: 1>} : (tensor<4xi32>) -> (tensor<1xi32>)
          %5 = "stablehlo.reshape"(%4) : (tensor<1xi32>) -> (tensor<i32>)
          %6 = "stablehlo.slice"(%arg2) {start_indices = array<i64: 3>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<4xi32>) -> (tensor<1xi32>)
          %7 = "stablehlo.reshape"(%6) : (tensor<1xi32>) -> (tensor<i32>)
          %8 = "stablehlo.convert"(%arg1) : (tensor<1x2x2x2xf32>) -> (tensor<1x2x2x2xbf16>)
          %9 = "stablehlo.dynamic_update_slice"(%arg0, %8, %1, %3, %5, %7) : (tensor<3x2x4x2xbf16>, tensor<1x2x2x2xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> (tensor<3x2x4x2xbf16>)
          func.return %9 : tensor<3x2x4x2xbf16>
        }
      }
    MLIR
  )
end

## `slot_rows` and `update_slice` refuse what they cannot write, and run only in a trace.
def test_slot_writes_refuse_bad_shapes_and_eager_tensors() -> Result[Void]
  traced: Fn[List[Tensor.Tensor], Result[List[Tensor.Tensor]]] = ->(xs: List[Tensor.Tensor]) {
    try Test.error?(Tensor.slot_rows(xs[0], xs[1], xs[1]))
    try Test.error?(Tensor.slot_rows(xs[0], xs[0], xs[2]))
    try Test.error?(Tensor.update_slice(xs[0], xs[1], xs[2]))
    try Test.error?(Tensor.update_slice(xs[1], xs[0], xs[3]))
    ok([xs[0]])
  }

  _ = try Trace.stablehlo(
    [
      spec([3, 2, 4, 2], Tensor.Dtype.F32),
      spec([2, 2, 1, 2], Tensor.Dtype.F32),
      spec([2, 2], Tensor.Dtype.I32),
      spec([4], Tensor.Dtype.I32),
    ],
    traced,
  )

  cache = try Tensor.zeros([3, 2, 4, 2], Tensor.Dtype.F32, Tensor.Backend.Reference)
  rows = try Tensor.zeros([1, 2, 1, 2], Tensor.Dtype.F32, Tensor.Backend.Reference)
  at = try Tensor.from_list(
    [Tensor.Values.Int(0), Tensor.Values.Int(0)],
    [1, 2],
    Tensor.Dtype.I32,
    Tensor.Backend.Reference,
  )

  starts = try Tensor.from_list(List.repeat(Tensor.Values.Int(0), 4), [4], Tensor.Dtype.I32, Tensor.Backend.Reference)
  try Test.error?(Tensor.slot_rows(cache, rows, at))
  Test.error?(Tensor.update_slice(cache, rows, starts))
end

## The text of `set_rows` on a rank-3 cache: the rows axis is the one before the width, so the updates move it to the front.
def test_set_rows_text_of_rank_three_moves_the_rows_axis() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([2, 4, 3], Tensor.Dtype.F32), spec([2, 2, 3], Tensor.Dtype.F32), spec([2], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.set_rows(xs[0], xs[1], xs[2])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2x4x3xf32>, %arg1: tensor<2x2x3xf32>, %arg2: tensor<2xi32>) -> (tensor<2x4x3xf32>) {
          %0 = "stablehlo.constant"() {value = dense<0> : tensor<i32>} : () -> (tensor<i32>)
          %1 = "stablehlo.constant"() {value = dense<3> : tensor<i32>} : () -> (tensor<i32>)
          %2 = "stablehlo.clamp"(%0, %arg2, %1) : (tensor<i32>, tensor<2xi32>, tensor<i32>) -> (tensor<2xi32>)
          %3 = "stablehlo.reshape"(%2) : (tensor<2xi32>) -> (tensor<2x1xi32>)
          %4 = "stablehlo.transpose"(%arg1) {permutation = array<i64: 1, 0, 2>} : (tensor<2x2x3xf32>) -> (tensor<2x2x3xf32>)
          %5 = "stablehlo.scatter"(%arg0, %3, %4) ({
          ^bb0(%set_rows3_r0_a0: tensor<f32>, %set_rows3_r0_a1: tensor<f32>):
            "stablehlo.return"(%set_rows3_r0_a1) : (tensor<f32>) -> ()
          }) {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], inserted_window_dims = [1], scatter_dims_to_operand_dims = [1], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false} : (tensor<2x4x3xf32>, tensor<2x1xi32>, tensor<2x2x3xf32>) -> (tensor<2x4x3xf32>)
          func.return %5 : tensor<2x4x3xf32>
        }
      }
    MLIR
  )
end

## The text of `expert_matmul`: the selected expert matrices gathered, the input broadcast over them, then one batched
## product per row. The golden is the emitter's text before it is built with `agc-ir`.
def test_expert_matmul_text_gathers_then_contracts_each_row() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([3, 2, 4], Tensor.Dtype.F32), spec([2, 1, 4], Tensor.Dtype.F32), spec([2, 2], Tensor.Dtype.I32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.expert_matmul(xs[0], xs[1], xs[2])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<3x2x4xf32>, %arg1: tensor<2x1x4xf32>, %arg2: tensor<2x2xi32>) -> (tensor<2x2x2xf32>) {
          %0 = "stablehlo.gather"(%arg0, %arg2) {dimension_numbers = #stablehlo.gather<offset_dims = [2, 3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1, 2, 4>, indices_are_sorted = false} : (tensor<3x2x4xf32>, tensor<2x2xi32>) -> (tensor<2x2x2x4xf32>)
          %1 = "stablehlo.broadcast_in_dim"(%arg1) {broadcast_dimensions = array<i64: 0, 1, 2>} : (tensor<2x1x4xf32>) -> (tensor<2x2x4xf32>)
          %2 = "stablehlo.dot_general"(%1, %0) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [3]>} : (tensor<2x2x4xf32>, tensor<2x2x2x4xf32>) -> (tensor<2x2x2xf32>)
          func.return %2 : tensor<2x2x2xf32>
        }
      }
    MLIR
  )
end

## The transpose of a `linear` weight is folded into its product, unless something else reads it or it is an output.
def test_a_linear_weight_is_transposed_only_when_something_else_reads_it() -> Result[Void]
  specs = [spec([2, 3], Tensor.Dtype.F32), spec([4, 3], Tensor.Dtype.F32)]
  alone = try Trace.stablehlo(specs, ->(xs: List[Tensor.Tensor]) { ok([try Tensor.linear(xs[0], xs[1], none, true)]) })
  try Test.assert(!alone.text.include?("stablehlo.transpose"), alone.text)
  try Test.assert(alone.text.include?("rhs_contracting_dimensions = [1]"), alone.text)
  shared = try Trace.stablehlo(
    specs,
    ->(xs: List[Tensor.Tensor]) {
      w = try Tensor.transpose(xs[1])
      ok([try Tensor.matmul(xs[0], w), w])
    },
  )

  try Test.eq(shared.text.split("stablehlo.transpose").size, 2)
  try Test.assert(shared.text.include?("rhs_contracting_dimensions = [0]"), shared.text)
  added = try Trace.stablehlo(
    specs,
    ->(xs: List[Tensor.Tensor]) {
      w = try Tensor.transpose(xs[1])
      ok([try Tensor.matmul(xs[0], w), try Tensor.add(w, w)])
    },
  )

  try Test.eq(added.text.split("stablehlo.transpose").size, 2)
  Test.assert(added.text.include?("rhs_contracting_dimensions = [0]"), added.text)
end

## The audit finds a weight transposed, widened and multiplied in F32 (the text `linear` had before ml#555), each with
## its bytes, and only a half product in today's text.
def test_the_audit_finds_a_weight_widened_and_transposed() -> Result[Void]
  old = <<~MLIR
    module {
      func.func public @main(%arg0: tensor<2x3xf32>, %arg1: tensor<2x3xbf16>) -> (tensor<2x2xf32>) {
        %0 = "stablehlo.transpose"(%arg1) {permutation = array<i64: 1, 0>} : (tensor<2x3xbf16>) -> (tensor<3x2xbf16>)
        %1 = "stablehlo.convert"(%0) : (tensor<3x2xbf16>) -> (tensor<3x2xf32>)
        %2 = "stablehlo.dot_general"(%arg0, %1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x3xf32>, tensor<3x2xf32>) -> (tensor<2x2xf32>)
        func.return %2 : tensor<2x2xf32>
      }
    }
  MLIR
  found = try StablehloAudit.audit(old, 1)
  try Test.eq(found.half_dots, 0)
  try Test.eq(found.transposes.map { |f| f.bytes }, [12])
  try Test.eq(found.widens.map { |f| f.bytes }, [24])
  try Test.eq(found.f32_dots.map { |f| f.bytes }, [24])
  try Test.eq(found.bad_dots.size + found.other_dots.size, 0)
  m = try Trace.stablehlo(
    [spec([2, 3], Tensor.Dtype.F32), spec([2, 3], Tensor.Dtype.BF16)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.linear(xs[0], xs[1], none, true)]) },
  )

  now = try StablehloAudit.audit(m.text, 1)
  try Test.eq(now.half_dots, 1)
  Test.eq(now.transposes.size + now.widens.size + now.f32_dots.size + now.bad_dots.size, 0)
end

## A half product over an `[out, in]` weight contracts its last axis, which Neuron transposes on every run (ml#587);
## over the same weight held `[in, out]` it does not.
def test_the_audit_finds_a_product_over_the_last_axis_of_a_weight() -> Result[Void]
  x = spec([2, 3], Tensor.Dtype.F32)
  out_in = try Trace.stablehlo(
    [x, spec([4, 3], Tensor.Dtype.BF16)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.linear(xs[0], xs[1], none, true)]) },
  )

  in_out = try Trace.stablehlo(
    [x, spec([3, 4], Tensor.Dtype.BF16)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.linear(xs[0], xs[1])]) },
  )

  try Test.eq((try StablehloAudit.audit(out_in.text, 1)).last_axis_dots.map { |f| f.bytes }, [24])
  found = try StablehloAudit.audit(in_out.text, 1)
  try Test.eq(found.half_dots, 1)
  Test.eq(found.last_axis_dots.size, 0)
end

## The audit counts a cache repeated per query head, a broadcast from rank 4 to rank 5, with its bytes (ml#556).
def test_the_audit_counts_a_repeat_per_head() -> Result[Void]
  repeated = <<~MLIR
    module {
      func.func public @main(%arg0: tensor<2x2x5x8xf32>) -> (tensor<2x4x5x8xf32>) {
        %0 = "stablehlo.broadcast_in_dim"(%arg0) {broadcast_dimensions = array<i64: 0, 1, 3, 4>} : (tensor<2x2x5x8xf32>) -> (tensor<2x2x2x5x8xf32>)
        %1 = "stablehlo.reshape"(%0) : (tensor<2x2x2x5x8xf32>) -> (tensor<2x4x5x8xf32>)
        func.return %1 : tensor<2x4x5x8xf32>
      }
    }
  MLIR
  Test.eq((try StablehloAudit.audit(repeated, 1)).repeats.map { |f| f.bytes }, [1280])
end

def spec(shape: List[Int], dtype: Tensor.Dtype) -> Trace.Spec
  Trace.Spec(shape: shape, dtype: dtype, backend: Tensor.Backend.Reference)
end

## `x` as `[6, 2]` plus the `bias` constant widened.
def shifted(x: Tensor.Tensor, bias: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  wide = try Tensor.broadcast_to(Trace.constant(bias), [6, 2])
  ok([try Tensor.add(try Tensor.reshape(x, [6, 2]), wide)])
end

def reduced(x: Tensor.Tensor, labels: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  classes = try Tensor.arange(0, 3, 1, Tensor.Dtype.I32, Tensor.Backend.Trace)
  ok([try Tensor.max(x, some([1]), true), try Tensor.eq(labels, classes)])
end

def counted(x: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  tiny = try Tensor.full([2, 1], Tensor.Values.Float(0.00000001), Tensor.Dtype.F32, Tensor.Backend.Trace)
  ok([
    try Tensor.arange(1, 7, 2, Tensor.Dtype.I32, Tensor.Backend.Trace),
    try Tensor.add(try Tensor.mean(x, some([1]), true), tiny),
  ])
end

## A sigmoid is `1 / (1 + exp(-x))`, never `logistic`: neuronx-cc 2.29 fails (NCC_ILTO901) on `logistic` times its
## operand after a `BF16` product that answers `F32`.
def test_sigmoid_is_written_as_one_over_one_plus_exp() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([2], Tensor.Dtype.BF16)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.sigmoid(xs[0])]) },
  )

  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<2xbf16>) -> (tensor<2xbf16>) {
          %0 = "stablehlo.negate"(%arg0) : (tensor<2xbf16>) -> (tensor<2xbf16>)
          %1 = "stablehlo.exponential"(%0) : (tensor<2xbf16>) -> (tensor<2xbf16>)
          %2 = "stablehlo.constant"() {value = dense<1.0> : tensor<2xbf16>} : () -> (tensor<2xbf16>)
          %3 = "stablehlo.add"(%2, %1) : (tensor<2xbf16>, tensor<2xbf16>) -> (tensor<2xbf16>)
          %4 = "stablehlo.divide"(%2, %3) : (tensor<2xbf16>, tensor<2xbf16>) -> (tensor<2xbf16>)
          func.return %4 : tensor<2xbf16>
        }
      }
    MLIR
  )
end

## The ops of a transformer step are written without a plugin (`xla_ops_test.agc` runs them): the text names each one.
def test_the_ops_of_a_transformer_step_are_written() -> Result[Void]
  specs = [
    spec([2, 4, 3, 8], Tensor.Dtype.F32),
    spec([2, 2, 5, 8], Tensor.Dtype.F32),
    spec([3, 5], Tensor.Dtype.F32),
    spec([3], Tensor.Dtype.I32),
    spec([4], Tensor.Dtype.I32),
    spec([4, 3], Tensor.Dtype.F32),
  ]

  m = try Trace.stablehlo(specs, ->(xs: List[Tensor.Tensor]) { transformer_ops(xs) })
  wanted = [
    "stablehlo.power",
    "stablehlo.clamp",
    "comparison_direction NE",
    "stablehlo.transpose",
    "stablehlo.concatenate",
    "lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [3]",
    "lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]",
    "\"stablehlo.minimum\"",
    "\"chlo.erf\"",
    "stablehlo.cosine",
    "stablehlo.sine",
    "stablehlo.negate",
    "stablehlo.exponential",
    "index_vector_dim = 1",
    "\"chlo.top_k\"",
    "stablehlo.sign",
    "stablehlo.floor",
    "#1) {start_indices",
    "\"stablehlo.scatter\"",
    "(tensor<2x4x3x8xf32>) -> (tensor<2x2x6x8xf32>)",
    "inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]",
  ]

  for w in wanted
    try Test.assert(m.text.include?(w), "the program has no #{w}")
  end

  # the attention of 4 query heads over 2 key heads reads the keys as they are, never repeated per head (ml#556)
  found = try StablehloAudit.audit(m.text, specs.size)
  try Test.assert(found.repeats.empty?, StablehloAudit.summary(found))

  ok()
end

def transformer_ops(xs: List[Tensor.Tensor]) -> Result[List[Tensor.Tensor]]
  q = xs[0]
  small = try Tensor.reshape(q, [24, 8])
  flat = try Tensor.reshape(q, [2, 4, 24])
  ok([
    try Tensor.pow(try Tensor.sigmoid(q), try Tensor.clamp(q, -1.0, 1.0)),
    try Tensor.to_dtype(try Tensor.to_dtype(q, Tensor.Dtype.I32), Tensor.Dtype.Bool),
    try Tensor.permute(try Tensor.stack([q, q], 1), [1, 0, 2, 3, 4]),
    try Tensor.concat([try Tensor.squeeze(try Tensor.unsqueeze(small, 0), some(0)), small], 1),
    try Tensor.batch_matmul(flat, try Tensor.permute(flat, [0, 2, 1])),
    try Tensor.batch_matmul(small, try Tensor.permute(small, [1, 0])),
    try Tensor.argmax(q, some([1, 3]), true),
    try Tensor.layer_norm(try Tensor.gelu_erf(small), 0.00001),
    try Tensor.rms_norm(small, 0.000001),
    try Tensor.rope(q, xs[3]),
    try Tensor.rope(q, xs[3], 10000.0, some(4), false, true),
    try Tensor.attention(q, xs[1], xs[1], mask: some(xs[2])),
    try Tensor.scatter_add(xs[4], xs[5], 5),
    try Tensor.top_ids(try Tensor.reshape(q, [6, 32]), 3),
  ])
end

## Split inputs (ml#250) make a module for XLA's SPMD partitioner: the partitions, a one-axis Shardy mesh, and the
## split of every argument and result; an output that is not written in place is whole on each device.
def test_split_inputs_annotate_every_argument_and_result() -> Result[Void]
  two = [Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]
  on = Tensor.Backend.Xla(two[0])
  m = try Trace.stablehlo(
    [
      Trace.Spec(shape: [2, 4], dtype: Tensor.Dtype.F32, backend: on, split: some(Tensor.Split(devices: two))),
      Trace.Spec(
        shape: [4, 6],
        dtype: Tensor.Dtype.F32,
        backend: on,
        split: some(Tensor.Split(devices: two, axis: some(1))),
      ),
    ],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.matmul(xs[0], xs[1])]) },
  )

  try Test.eq(m.devices, two)
  try Test.eq(m.splits, [Tensor.Split(devices: two)])
  Test.eq(
    m.text,
    <<~MLIR,
      module attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} {
        sdy.mesh @mesh = <["m"=2]>
        func.func public @main(%arg0: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}, %arg1: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"m"}]>}) -> (tensor<2x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
          %0 = "stablehlo.dot_general"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x4xf32>, tensor<4x6xf32>) -> (tensor<2x6xf32>)
          func.return %0 : tensor<2x6xf32>
        }
      }
    MLIR
  )
end

## `emit` reads the widening of half weights, the products of `BF16` weights and the flags from its target, not from
## the environment, so no process per value is needed.
def test_emit_follows_its_target_not_the_environment() -> Result[Void]
  x = Graph.record(Types.Op.Input, [], [4], Tensor.Dtype.BF16)
  outs = [try Tensor.to_dtype(x, Tensor.Dtype.F32)]
  exact = Emitter.Target(device: Tensor.Device.Cpu, by_bits: false, flags: "--auto-cast none")
  by_bits = try Emitter.emit([x], outs, exact.with(by_bits: true))
  try Test.assert(by_bits.text.include?("stablehlo.shift_left"), "widened by bits: #{by_bits.text}")
  converted = try Emitter.emit([x], outs, exact)
  try Test.assert(!converted.text.include?("shift_left"), "converted: #{converted.text}")
  try Test.eq(converted.flags, "--auto-cast none")

  a = Graph.record(Types.Op.Input, [], [2, 3], Tensor.Dtype.F32)
  w = Graph.record(Types.Op.Input, [], [3, 4], Tensor.Dtype.BF16)
  product = [try Tensor.matmul(a, w)]
  kept = try Emitter.emit([a, w], product, exact)
  widened = try Emitter.emit([a, w], product, exact.with(half_products: false))
  weight_to_f32 = "(tensor<3x4xbf16>) -> (tensor<3x4xf32>)"
  try Test.assert(!kept.text.include?(weight_to_f32), "a product reads the BF16 weight as it is: #{kept.text}")
  Test.assert(widened.text.include?(weight_to_f32), "the weight widened first: #{widened.text}")
end

## `keep_split` in a split program is Shardy's sharding constraint and makes its output lie split; on one device it
## emits nothing, and a length that does not split evenly is refused.
def test_keep_split_constrains_and_splits_an_output() -> Result[Void]
  two = [Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]
  whole = Tensor.Split(devices: two)
  x = Graph.record(Types.Op.Input, [], [2, 4], Tensor.Dtype.F32)
  outs = [try Tensor.keep_split(try Tensor.exp(x), 1)]
  m = try Stablehlo.emit([x], outs, splits: [some(whole)])
  try Test.eq(m.splits, [Tensor.Split(devices: two, axis: some(1))])
  for part in [
    "%1 = \"sdy.sharding_constraint\"(%0) {sharding = #sdy.sharding<@mesh, [{}, {\"m\"}]>} : (tensor<2x4xf32>) -> (tensor<2x4xf32>)",
    "-> (tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"m\"}]>})",
  ]
    try Test.assert(m.text.include?(part), "no #{part} in #{m.text}")
  end

  one = try Stablehlo.emit([x], outs)
  try Test.assert(!one.text.include?("sdy"), "a program on one device has no constraint: #{one.text}")
  three = [Tensor.Device.Neuron(0), Tensor.Device.Neuron(1), Tensor.Device.Neuron(2)]
  try Test.eq(
    Stablehlo.emit([x], outs, splits: [some(Tensor.Split(devices: three))]).message,
    "keep_split: 4 along axis 1 does not split evenly over 3 devices",
  )

  Test.eq(Tensor.keep_split(x, 2).message, "keep_split: axis 2 of a tensor of rank 2")
end

## A reshape of a tensor kept split is made on each device's part, in Shardy's `manual_computation`, when the parts land
## whole (ml#587): Neuron's partitioner would gather the whole tensor. Elsewhere it is a plain reshape.
def test_a_reshape_of_a_kept_split_runs_on_each_part() -> Result[Void]
  two = [Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]
  x = Graph.record(Types.Op.Input, [], [2, 8], Tensor.Dtype.F32)
  outs = [try Tensor.exp(try Tensor.reshape(try Tensor.keep_split(x, 1), [2, 4, 2]))]
  m = try Stablehlo.emit([x], outs, splits: [some(Tensor.Split(devices: two))])
  for part in [
    "\"sdy.manual_computation\"(%0) ({",
    "\"stablehlo.reshape\"(%ir1_0r0_a0) : (tensor<2x4xf32>) -> (tensor<2x2x2xf32>)",
    "in_shardings = #sdy.sharding_per_value<[<@mesh, [{}, {\"m\"}]>]>",
    "out_shardings = #sdy.sharding_per_value<[<@mesh, [{}, {\"m\"}, {}]>]>",
    "manual_axes = #sdy<manual_axes {\"m\"}>",
  ]
    try Test.assert(m.text.include?(part), "no #{part} in #{m.text}")
  end

  one = try Stablehlo.emit([x], outs)
  try Test.assert(!one.text.include?("manual_computation"), one.text)
  plain = [try Tensor.reshape(try Tensor.keep_split(x, 1), [16])]
  merged = try Stablehlo.emit([x], plain, splits: [some(Tensor.Split(devices: two))])
  Test.assert(!merged.text.include?("manual_computation"), merged.text)
end

## A cache split by heads and written in place keeps its split and its alias in one attribute, its output lies as it
## does, and the scalar flag of the index check is whole on each device.
def test_a_split_cache_written_in_place_lies_as_its_input() -> Result[Void]
  two = [Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]
  heads = Tensor.Split(devices: two, axis: some(0))
  cache = Graph.record(Types.Op.Input, [], [2, 4, 3], Tensor.Dtype.F32)
  fresh = Graph.record(Types.Op.Input, [], [2, 1, 3], Tensor.Dtype.F32)
  at = Graph.record(Types.Op.Input, [], [1], Tensor.Dtype.I32)
  outs = [try Tensor.set_rows(cache, fresh, at)]
  m = try Stablehlo.emit(
    [cache, fresh, at],
    outs,
    true,
    true,
    splits: [some(heads), some(heads), some(Tensor.Split(devices: two))],
  )

  try Test.eq(m.donated, [0])
  try Test.eq(m.splits, [heads])
  for part in [
    "%arg0: tensor<2x4x3xf32> {tf.aliasing_output = 0 : i32, sdy.sharding = #sdy.sharding<@mesh, [{\"m\"}, {}, {}]>}",
    "%arg2: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}",
    "-> (tensor<2x4x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"m\"}, {}, {}]>}, tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>})",
  ]
    try Test.assert(m.text.include?(part), "no #{part} in #{m.text}")
  end

  ok()
end

## Every argument of a split module lies over the same devices: a splits list of another length, other devices, or an
## input on one device beside split ones is an error.
def test_split_arguments_must_lie_over_the_same_devices() -> Result[Void]
  two = [Tensor.Device.Neuron(0), Tensor.Device.Neuron(1)]
  x = Graph.record(Types.Op.Input, [], [2, 4], Tensor.Dtype.F32)
  y = Graph.record(Types.Op.Input, [], [2, 4], Tensor.Dtype.F32)
  outs = [try Tensor.add(x, y)]
  whole = some(Tensor.Split(devices: two))
  other = some(Tensor.Split(devices: [Tensor.Device.Neuron(1), Tensor.Device.Neuron(0)]))
  try Test.assert(Stablehlo.emit([x, y], outs, splits: [whole]).message.include?("1 splits for 2 inputs"), "length")
  try Test.assert(
    Stablehlo.emit([x, y], outs, splits: [whole, other]).message.include?("different devices"),
    "devices",
  )

  Test.assert(
    Stablehlo.emit([x, y], outs, splits: [whole, none]).message.include?("argument 1 is on one device"),
    "mixed",
  )
end

## `Tensor.clamp` lowers to `maximum` then `minimum` rather than `stablehlo.clamp`: Neuron's PJRT plugin aborts
## under SPMD when `ConstantSliceClampSimplifier` sees a 1-element float `stablehlo.clamp`.
def test_clamp_lowers_to_maximum_and_minimum() -> Result[Void]
  m = try Trace.stablehlo(
    [spec([1, 1], Tensor.Dtype.F32)],
    ->(xs: List[Tensor.Tensor]) { ok([try Tensor.clamp(xs[0], 0.5, 4.0)]) },
  )

  try Test.assert(!m.text.include?("stablehlo.clamp"), m.text)
  Test.eq(
    m.text,
    <<~MLIR,
      module {
        func.func public @main(%arg0: tensor<1x1xf32>) -> (tensor<1x1xf32>) {
          %0 = "stablehlo.constant"() {value = dense<0.5> : tensor<1x1xf32>} : () -> (tensor<1x1xf32>)
          %1 = "stablehlo.constant"() {value = dense<4.0> : tensor<1x1xf32>} : () -> (tensor<1x1xf32>)
          %2 = "stablehlo.maximum"(%arg0, %0) : (tensor<1x1xf32>, tensor<1x1xf32>) -> (tensor<1x1xf32>)
          %3 = "stablehlo.minimum"(%2, %1) : (tensor<1x1xf32>, tensor<1x1xf32>) -> (tensor<1x1xf32>)
          func.return %3 : tensor<1x1xf32>
        }
      }
    MLIR
  )
end
