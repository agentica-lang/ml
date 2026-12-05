import Delta from "../src/stablehlo_delta"
import IR from "pkg/agc-ir/ir"

private

I32 = IR.TensorType(shape: [], element: IR.Element.I32)

def test_while_requires_a_boolean_condition() -> Result[Void]
  outer = IR.block([I32])
  cond = IR.block([I32])
  body = IR.block([I32])
  bad_cond = try IR.append(cond, "stablehlo.return", cond.args, [])
  yielded = try IR.append(body, "stablehlo.return", body.args, [])
  result = Delta.while_loop(outer, outer.args, bad_cond.block, yielded.block)
  try Test.error?(result)
  Test.assert(result.message.include?("return types"), result.message)
end

## The helper of the gated-delta recurrence is a private function with one `while` over the tokens, whose inputs are the
## three sequences, the two gates and the state, and whose answer is the outputs and the state packed in rows.
def test_the_gated_delta_helper_is_a_function_with_one_loop_over_the_tokens() -> Result[Void]
  text = try Delta.emit("gated", 3, 2, 4)
  try Test.assert(text.include?("func.func private @gated("), text)
  try Test.eq(text.split("stablehlo.while").size, 2)
  try Test.assert(text.include?("tensor<3x2x4xf32>"), text)
  try Test.assert(text.include?("tensor<3x2xf32>"), text)
  try Test.assert(text.include?("tensor<2x4x4xf32>"), text)
  try Test.assert(text.include?("tensor<7x8xf32>"), text)
  ok()
end
