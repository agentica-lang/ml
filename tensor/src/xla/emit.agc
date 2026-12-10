## `Stablehlo.emit` with the process's own device and flags: the one place the emitter's `Target` is read from the
## environment (`XlaDevice`), for `Trace` and the tests.

import Stablehlo from "../stablehlo"
import Types from "../types"
import XlaDevice from "../xla_device"

## The `Target` of a program on `device` (`XlaDevice.device()` when none) compiled with `flags` (those of `Phase.Any`
## from the environment when none).
def target(device: Optional[Types.Device] = none, flags: Optional[String] = none) -> Stablehlo.Target
  given = flags.unwrap_or(XlaDevice.compiler_flags(Types.Phase.Any))
  Stablehlo.Target(
    device: device.unwrap_or(XlaDevice.device()),
    by_bits: XlaDevice.half_by_bits?(given),
    flags: given,
    half_products: XlaDevice.half_products?(),
  )
end

## `Stablehlo.emit` over `target(device, flags)`.
def emit(
  inputs: List[Types.Tensor],
  outs: List[Types.Tensor],
  donate: Bool = false,
  checked: Bool = false,
  device: Optional[Types.Device] = none,
  flags: Optional[String] = none,
  splits: List[Optional[Types.Split]] = [],
) -> Result[Stablehlo.Module]
  Stablehlo.emit(inputs, outs, target(device, flags), donate, checked, splits)
end
