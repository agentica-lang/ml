## Where `layers_on_device` puts the blocks of a model, its embedding table and its head: the rule of llama.cpp's `-ngl`,
## shared by the models that take the option.

import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Tensor from "pkg/tensor/tensor"

## The code of the error of a start that would leave less memory than the floor.
MEMORY_FLOOR_CODE = "ML-MEMORY-FLOOR"

## The bytes of `MemAvailable` that a start leaves free when `AGENTICA_ML_MEMORY_FLOOR` is not set. A rough guard: it is
## checked against the bytes of the weights that the host holds, not the KV cache, the compute buffers or what else the
## process takes.
MEMORY_FLOOR_BYTES = 1500000000

## Where the embedding table is, and the head with the final norm.
struct Placement
  table: Tensor.Backend
  head: Tensor.Backend
end

## Where the keys and values of a decode are kept: `Device` where the blocks that make them are (the cache of a block
## on the CPU is in host memory, the others stay on the device), `Host` all in host memory, as llama.cpp's
## `--no-kv-offload` does: the attention then reads them on the CPU. The step of the prompt still makes the whole cache
## on the card, at the capacity of the prompt, and copies it over, so that is the card's peak; the steps after it keep
## the cache in host memory, where it grows.
enum Kv
  Device
  Host
end

## Where the routed experts of a model are in host memory: `Loaded` reads them into the process, `Mapped` leaves them in
## their GGUF file (`Tensor.map_file`), so the page cache holds the ones the tokens use and the rest costs no memory. The
## choice is made once, by `residency`, and passed down to the loader of the experts.
enum Residency
  Loaded
  Mapped
end

## The tensor names a load reads, for counting what it holds: the blocks are the tensors under `layers`, `blocks` of them,
## then the `table`, the `head` (the table when `tied_head` says so, else when there is none) and the final `norm`. A
## block tensor whose name holds `experts` is a routed expert: `.experts.` under Hugging Face's names, `_exps.` under a
## GGUF file's own (`blk.N.ffn_gate_exps.weight`).
struct Names
  layers: String
  blocks: Int
  table: String
  head: String
  norm: String
  tied_head: Optional[Bool]
  experts: String = ".experts."
end

## What a model puts on the card, in bytes: each block (with its KV cache, if the caller counts it), the embedding table,
## and the head with the final norm. `tied` says the head is the table: `head` is then the size of the copy of the table
## that `layers_on_device` makes on the card (with every block there the table is the head, and `fit` counts it once).
struct Footprint
  blocks: List[Int]
  table: Int
  head: Int
  tied: Bool
end

## The sides of the table and of the head (with the final norm) of a model of `blocks` blocks opened on `backend` with
## `layers_on_device: n`, as llama.cpp's `-ngl` puts them: with `n` below `blocks` on a ggml GPU device (Vulkan or CUDA) the table is on the
## CPU, and the head is on the device for an `n` of 1 or more and on the CPU for 0; with `none` or an `n` of `blocks` or
## more, or on any other backend, both are on `backend`.
def placement(backend: Tensor.Backend, blocks: Int, layers_on_device: Optional[Int]) -> Placement
  return Placement(table: backend, head: backend) if layers_on_device.none? or layers_on_device.unwrap! >= blocks

  Placement(
    table: layer_backend(backend, blocks - 1, layers_on_device),
    head: layer_backend(backend, 0, layers_on_device),
  )
end

## The backend of block `i`: the CPU from block `layers_on_device` on when the model is on a ggml GPU device
## (Vulkan or CUDA).
def layer_backend(backend: Tensor.Backend, i: Int, layers_on_device: Optional[Int]) -> Tensor.Backend
  return backend if layers_on_device.none? or i < layers_on_device.unwrap!
  case backend
    Tensor.Backend.Ggml(Tensor.Device.Vulkan(_)) -> Tensor.Backend.Ggml(Tensor.Device.Cpu)
    Tensor.Backend.Ggml(Tensor.Device.Cuda(_)) -> Tensor.Backend.Ggml(Tensor.Device.Cpu)
    _ -> backend
  end
end

## The `Footprint` of the checkpoint `c` under `weights`, counted from its shapes and dtypes (`Load.held_bytes`) without
## reading a value: block `i` is the tensors named `{layers}{i}.` plus `kv` bytes for its KV cache, `table` and `head`
## are tensors by name, and the head is the table when `tied_head` says so (else when the checkpoint has no `head`).
## `norm` is the final norm, counted with the head.
def footprint(
  c: Hub.Checkpoint,
  layers: String,
  blocks: Int,
  table: String,
  head: String,
  norm: String,
  weights: Tensor.Dtype,
  kv: Int,
  tied_head: Optional[Bool] = none,
) -> Result[Footprint]
  names = Hub.names(c)
  sizes: List[Int] = []
  for i in 0...blocks
    prefix = "#{layers}#{i}."
    bytes = kv
    for name in names.select { |n| n.start_with?(prefix) }
      bytes = bytes + try Load.held_bytes(c, name, weights)
    end

    sizes = sizes.push(bytes)
  end

  held = try Load.held_bytes(c, table, weights)
  tied = tied_head.unwrap_or(not Hub.has?(c, head))
  head_name = head
  if tied
    head_name = table
  end

  head_bytes = try Load.held_bytes(c, head_name, weights) + try Load.held_bytes(c, norm, weights)
  ok(Footprint(blocks: sizes, table: held, head: head_bytes, tied: tied))
end

## The largest `layers_on_device` whose layout needs at most `budget` bytes on the card, 0 when not even one block fits.
## The layout is the one `placement` makes: with `n` of 0 nothing is on the card; with `n` below the blocks the first `n`
## blocks and the head (a tied head is a copy of the table there); with every block, the blocks and the table, and the
## head too unless it is the table.
def fit(footprint: Footprint, budget: Int) -> Int
  count = footprint.blocks.size
  used = 0
  fitting = 0
  for n in 1..count
    used = used + footprint.blocks[n - 1]
    need = used + footprint.head
    if n == count and not footprint.tied
      need = need + footprint.table
    end

    if need <= budget
      fitting = n
    end
  end

  fitting
end

## The bytes a model may take on the card: `free` less the `reserve` that the compute buffers and the rest of the process
## need, and not more than `cap` when the user set one; never below 0.
def budget(free: Int, reserve: Int, cap: Optional[Int]) -> Int
  room = free - reserve
  if cap.some? and cap.unwrap! < room
    room = cap.unwrap!
  end

  return 0 if room < 0
  room
end

## What a model keeps in host memory, in bytes: its blocks, its table, and its head unless the head is the table.
def resident(footprint: Footprint) -> Int
  total = footprint.table
  for b in footprint.blocks
    total = total + b
  end

  return total if footprint.tied
  total + footprint.head
end

## The bytes of the routed-expert tensors (`names.experts` in their names) among the blocks of `names`, under `weights`.
def expert_bytes(c: Hub.Checkpoint, names: Names, weights: Tensor.Dtype) -> Result[Int]
  total = 0
  for name in Hub.names(c)
    if name.start_with?(names.layers) and name.include?(names.experts)
      total = total + try Load.held_bytes(c, name, weights)
    end
  end

  ok(total)
end

## Whether every routed-expert tensor of `names` can be mapped on `backend` under `weights` (`Load.mappable?`), and there is
## one: the checkpoint is a GGUF file.
def mappable?(c: Hub.Checkpoint, backend: Tensor.Backend, weights: Tensor.Dtype, names: Names) -> Bool
  experts = Hub.names(c).select { |n| n.start_with?(names.layers) and n.include?(names.experts) }
  return false if experts.empty? or c.gguf.none?
  experts.all? { |n: String| Load.mappable?(c, n, backend, weights) }
end

## The largest tensor the load reads, in bytes: what a load that puts every weight on a device has on the host at a time.
def largest(c: Hub.Checkpoint, names: Names, weights: Tensor.Dtype) -> Result[Int]
  top = 0
  for name in Hub.names(c)
    if name.start_with?(names.layers) or name == names.table or name == names.head or name == names.norm
      top = [top, try Load.held_bytes(c, name, weights)].max.unwrap!
    end
  end

  ok(top)
end

## The `Residency` of the experts of a load that holds `shared` bytes besides them and `experts` bytes of them, when
## `available` bytes of host memory are free (`none`: not known, nothing is refused) and `floor` must stay free after it.
## `requested` is the caller's choice or `none` for the rule: `Loaded` when everything fits above the floor, else `Mapped`
## when the file can be mapped (`can_map`) and the shared part fits. A choice that breaks the floor, or `Mapped` where the
## file cannot be mapped, is an error; the floor errors carry `MEMORY_FLOOR_CODE`.
def choose(
  requested: Optional[Residency],
  shared: Int,
  experts: Int,
  can_map: Bool,
  available: Optional[Int],
  floor: Int,
) -> Result[Residency]
  free = available.unwrap_or(9223372036854775807)
  loaded = check_floor(free, shared + experts, floor)
  case requested
    some(Residency.Loaded) ->
      try loaded
      ok(Residency.Loaded)
    some(Residency.Mapped) ->
      try mapping(can_map)
      try check_floor(free, shared, floor)
      ok(Residency.Mapped)
    none ->
      return ok(Residency.Loaded) if loaded.ok?
      if not can_map
        try loaded
      end

      try check_floor(free, shared, floor)
      ok(Residency.Mapped)
  end
end

## An error unless the experts can be mapped.
def mapping(can_map: Bool) -> Result[Void]
  return ok() if can_map
  error(
    "the experts cannot be mapped: they need a GGUF file, the ggml CPU backend and weights that keep the dtype of the file",
  )
end

## The `Names` of a model whose tensors are under `root` (`model.layers.N.`, `model.embed_tokens.weight`, `model.norm.weight`)
## with a head `lm_head.weight` (the table when `tied_head`), `blocks` blocks.
def names(root: String, blocks: Int, tied_head: Bool) -> Names
  Names(
    layers: "#{root}.layers.",
    blocks: blocks,
    table: "#{root}.embed_tokens.weight",
    head: "lm_head.weight",
    norm: "#{root}.norm.weight",
    tied_head: some(tied_head),
  )
end

## What the host holds of a load of `names` on `backend` under `weights`, as `[shared, experts]` bytes, or `none` when it is
## not counted. Counted: on the ggml CPU backend every weight (`resident`), the experts apart; on a ggml GPU device
## (Vulkan or CUDA) what `layers_on_device` leaves on the CPU (the blocks from the `n`th on, the table and the head
## where `placement` puts them there) plus the largest tensor, which the host holds while it is copied over. Not
## counted yet (ml#657): any other backend, so no floor applies to it; the weights of the CPU ones are in host memory
## too, but an unmeasured count could refuse a load that works.
def host_bytes(
  c: Hub.Checkpoint,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  names: Names,
  layers_on_device: Optional[Int],
) -> Result[Optional[List[Int]]]
  case backend
    Tensor.Backend.Ggml(Tensor.Device.Cpu) ->
      experts = try expert_bytes(c, names, weights)
      ok(some([resident(try footprint_of(c, names, weights)) - experts, experts]))
    _ ->
      return ok(none) if !ggml_gpu?(backend)
      fp = try footprint_of(c, names, weights)
      side = placement(backend, names.blocks, layers_on_device)
      held = try largest(c, names, weights)
      first = names.blocks
      if layers_on_device.some? and layers_on_device.unwrap! < names.blocks
        first = layers_on_device.unwrap!
      end

      for i in first...names.blocks
        held = held + fp.blocks[i]
      end

      home = Tensor.Backend.Ggml(Tensor.Device.Cpu)
      if side.table == home
        held = held + fp.table
      end

      if side.head == home and not fp.tied
        held = held + fp.head
      end

      ok(some([held, 0]))
  end
end

## The `Footprint` of the tensors that `names` says a load reads, with no KV cache.
def footprint_of(c: Hub.Checkpoint, names: Names, weights: Tensor.Dtype) -> Result[Footprint]
  footprint(c, names.layers, names.blocks, names.table, names.head, names.norm, weights, 0, names.tied_head)
end

## `choose` for the checkpoint `c` on `backend` under `weights`, against this machine's `MemAvailable` and the floor of the
## environment (as `ensure_floor`), for the weights `host_bytes` counts: a backend it does not count (ml#657) is `Loaded` with
## no check (`Mapped` there is an error), and so is a checkpoint with no routed experts.
## `layers_on_device` is what `Qwen3.open` was given.
def residency(
  c: Hub.Checkpoint,
  backend: Tensor.Backend,
  weights: Tensor.Dtype,
  names: Names,
  requested: Optional[Residency] = none,
  layers_on_device: Optional[Int] = none,
) -> Result[Residency]
  return ok(Residency.Loaded) if try expert_bytes(c, names, weights) == 0
  held = try host_bytes(c, backend, weights, names, layers_on_device)
  if held.none?
    case requested
      some(Residency.Mapped) -> try mapping(false)
      _ -> nil
    end

    return ok(Residency.Loaded)
  end

  floor = try floor_of(System.env("AGENTICA_ML_MEMORY_FLOOR").unwrap_or(""))
  available: Optional[Int] = none
  case File.read_text("/proc/meminfo")
    ok(text) -> available = available_bytes(text)
    error(_) -> nil
  end

  sizes = held.unwrap!
  choose(requested, sizes[0], sizes[1], mappable?(c, backend, weights, names), available, floor)
end

## `MemAvailable` of the text of `/proc/meminfo`, in bytes, `none` when it has no such line. It is what the kernel can
## give without swapping, the page cache that it would drop included; a driver's free figure is not (an iGPU shares
## this memory).
def available_bytes(meminfo: String) -> Optional[Int]
  for line in meminfo.split("\n")
    if line.start_with?("MemAvailable:")
      words = line.split(" ").select { |w| !w.empty? }
      if words.size >= 2
        case words[1].to_i
          ok(kb) -> return some(kb * 1024)
          error(_) -> return none
        end
      end
    end
  end

  none
end

## The floor of `AGENTICA_ML_MEMORY_FLOOR` (a whole number of bytes, 0 or more): `MEMORY_FLOOR_BYTES` when `text` is empty.
def floor_of(text: String) -> Result[Int]
  return ok(MEMORY_FLOOR_BYTES) if text == ""
  case text.to_i
    ok(n) ->
      return error("AGENTICA_ML_MEMORY_FLOOR is 0 or more, got #{text}") if n < 0
      ok(n)
    error(_) -> error("AGENTICA_ML_MEMORY_FLOOR is a whole number of bytes, got #{text}")
  end
end

## An error with `MEMORY_FLOOR_CODE` when `need` is negative, or when taking `need` bytes of the `available` ones would leave less than `floor`.
def check_floor(available: Int, need: Int, floor: Int) -> Result[Void]
  return error("#{MEMORY_FLOOR_CODE}: the bytes a start takes are 0 or more, got #{need}") if need < 0
  return ok() if available - need >= floor
  error(
    "#{MEMORY_FLOOR_CODE}: starting takes #{need} bytes of host memory, #{available} are available and #{floor} must " +
    "stay free (AGENTICA_ML_MEMORY_FLOOR); a smaller or more quantized model leaves more, and on a ggml GPU device " +
    "`layers_on_device` keeps more blocks there",
  )
end

## `check_floor` against this machine's `MemAvailable`, with the floor of the environment. A machine whose
## `/proc/meminfo` cannot be read is not checked. `MemAvailable` is the whole machine's: a cgroup limit (a container) is
## not in it.
def ensure_floor(need: Int) -> Result[Void]
  floor = try floor_of(System.env("AGENTICA_ML_MEMORY_FLOOR").unwrap_or(""))
  case File.read_text("/proc/meminfo")
    ok(text) ->
      case available_bytes(text)
        some(available) -> check_floor(available, need, floor)
        none -> ok()
      end

    error(_) -> ok()
  end
end

## The `Kv` of the `AGENTICA_ML_KV` variable that the tools read (`host` or `device`, `device` when it is not set).
def kv_from_env() -> Result[Kv] = ok(kv_of(try Load.kv_host_from_env()))

## `Host` for true, `Device` for false.
def kv_of(host: Bool) -> Kv
  return Kv.Host if host
  Kv.Device
end

## The backend a cache tensor made on `backend` is kept on under `kv`: `Host` moves a tensor of a ggml GPU device
## (Vulkan or CUDA) to the CPU; any other tensor stays where it is.
def cache_backend(kv: Kv, backend: Tensor.Backend) -> Tensor.Backend
  case kv
    Kv.Device -> backend
    Kv.Host ->
      case backend
        Tensor.Backend.Ggml(Tensor.Device.Vulkan(_)) -> Tensor.Backend.Ggml(Tensor.Device.Cpu)
        Tensor.Backend.Ggml(Tensor.Device.Cuda(_)) -> Tensor.Backend.Ggml(Tensor.Device.Cpu)
        _ -> backend
      end
  end
end

private

## True when `backend` is a ggml GPU device (Vulkan or CUDA): the ones whose blocks `layers_on_device` can leave
## on the CPU, and whose host side `host_bytes` counts.
def ggml_gpu?(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Ggml(Tensor.Device.Vulkan(_)) -> true
    Tensor.Backend.Ggml(Tensor.Device.Cuda(_)) -> true
    _ -> false
  end
end
