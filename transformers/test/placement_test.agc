## Where `layers_on_device` puts the blocks, the table and the head: pure, so it runs on any machine.

import Placement from "../src/placement"
import Hub from "pkg/hub/hub"
import Tensor from "pkg/tensor/tensor"
import Write from "pkg/hub/safetensors_write"

HOME = Tensor.Backend.Ggml(Tensor.Device.Cpu)
CARD = Tensor.Backend.Ggml(Tensor.Device.Vulkan(0))
BLOCKS = 28
MB = 1000000
MEMINFO = "MemTotal:       12000000 kB\nMemFree:          500000 kB\nMemAvailable:    6000000 kB\nBuffers: 1 kB\n"

## On a Vulkan device the blocks from the `n`th on are on the CPU; with `none`, or on any other backend, they stay.
def test_the_blocks_from_n_on_are_on_the_cpu_under_a_vulkan_device() -> Result[Void]
  unset: Optional[Int] = none
  for i in [0, 13, BLOCKS - 1]
    try Test.eq(Placement.layer_backend(CARD, i, unset), CARD)
    try Test.eq(Placement.layer_backend(HOME, i, some(5)), HOME)
  end

  try Test.eq(Placement.layer_backend(CARD, 4, some(5)), CARD)
  try Test.eq(Placement.layer_backend(CARD, 5, some(5)), HOME)
  try Test.eq(Placement.layer_backend(CARD, 0, some(0)), HOME)
  ok()
end

## On a Vulkan device the table is on the CPU for an `n` below the blocks, and the head is there only for 0; everything
## else, and every other backend, stays where the model opens.
def test_the_placement_of_the_table_and_the_head() -> Result[Void]
  unset: Optional[Int] = none
  for n in [unset, some(BLOCKS), some(BLOCKS + 1)]
    for backend in [HOME, CARD]
      side = Placement.placement(backend, BLOCKS, n)
      try Test.eq(side.table, backend)
      try Test.eq(side.head, backend)
    end
  end

  for n in [0, 1, BLOCKS - 1]
    away = Placement.placement(CARD, BLOCKS, some(n))
    try Test.eq(away.table, HOME)
    head = CARD
    if n == 0
      head = HOME
    end

    try Test.eq(away.head, head)
    same = Placement.placement(HOME, BLOCKS, some(n))
    try Test.eq(same.table, HOME)
    try Test.eq(same.head, HOME)
  end

  ok()
end

## The keys and values of a cache are made where the block that makes them is; `Host` keeps them all in host memory
## (llama.cpp's `--no-kv-offload`), `Device` leaves them where they are made.
def test_the_cache_follows_its_block_or_stays_in_host_memory() -> Result[Void]
  for backend in [HOME, CARD, Tensor.Backend.Reference]
    try Test.eq(Placement.cache_backend(Placement.Kv.Device, backend), backend)
  end

  try Test.eq(Placement.cache_backend(Placement.Kv.Host, CARD), HOME)
  try Test.eq(Placement.cache_backend(Placement.Kv.Host, HOME), HOME)
  try Test.eq(Placement.cache_backend(Placement.Kv.Host, Tensor.Backend.Reference), Tensor.Backend.Reference)
  ok()
end

## The tools read `AGENTICA_ML_KV` (`host` or `device`) as a `Kv`.
def test_a_host_flag_gives_the_kv_of_the_tools() -> Result[Void]
  try Test.eq(Placement.kv_of(true), Placement.Kv.Host)
  Test.eq(Placement.kv_of(false), Placement.Kv.Device)
end

## What the card holds for `n` blocks of 100 MB each, in 5 blocks, with a table of 40 MB and a head of 30 MB (`fit` counts
## the head's own copy, as `layers_on_device` makes it, for an `n` between 1 and the blocks, and the table and the head
## once each when all of them are on the card).
def sizes(tied: Bool) -> Placement.Footprint
  head = 30 * MB
  if tied
    head = 40 * MB
  end

  Placement.Footprint(
    blocks: [100 * MB, 100 * MB, 100 * MB, 100 * MB, 100 * MB],
    table: 40 * MB,
    head: head,
    tied: tied,
  )
end

## `fit` is the largest `n` whose layout is within the budget, and 0 when not even one block fits.
def test_fit_gives_the_most_blocks_that_the_budget_holds() -> Result[Void]
  untied = sizes(false)
  try Test.eq(Placement.fit(untied, 0), 0)
  try Test.eq(Placement.fit(untied, 129 * MB), 0)
  try Test.eq(Placement.fit(untied, 130 * MB), 1)
  try Test.eq(Placement.fit(untied, 329 * MB), 2)
  try Test.eq(Placement.fit(untied, 430 * MB), 4)
  try Test.eq(Placement.fit(untied, 569 * MB), 4)
  try Test.eq(Placement.fit(untied, 570 * MB), 5)
  try Test.eq(Placement.fit(untied, 10000 * MB), 5)
  ok()
end

## A tied head is the table when every block is on the card, so it costs nothing more there: 540 MB hold all five.
def test_a_tied_head_is_not_counted_twice_with_every_block_on_the_card() -> Result[Void]
  tied = sizes(true)
  try Test.eq(Placement.fit(tied, 539 * MB), 4)
  try Test.eq(Placement.fit(tied, 540 * MB), 5)
  try Test.eq(Placement.fit(tied, 440 * MB), 4)
  ok()
end

## The budget is what is free less the reserve, capped by the limit the user set; it is never below 0.
def test_the_budget_is_the_free_memory_less_the_reserve_up_to_the_cap() -> Result[Void]
  try Test.eq(Placement.budget(1000 * MB, 200 * MB, none), 800 * MB)
  try Test.eq(Placement.budget(1000 * MB, 200 * MB, some(500 * MB)), 500 * MB)
  try Test.eq(Placement.budget(1000 * MB, 200 * MB, some(900 * MB)), 800 * MB)
  try Test.eq(Placement.budget(100 * MB, 200 * MB, none), 0)
  ok()
end

## A checkpoint of two blocks (the second twice the first), a table of 10 x 4 and a norm, with a head of its own when
## `tied` is false, and a block `10` that the second must not count.
def with_checkpoint(tied: Bool, body: Fn[Hub.Checkpoint, Result[Void]]) -> Result[Void]
  dir = "/tmp/agentica-placement-#{Random.int(0, 999999999)}"
  try Dir.mkdir_private(dir, 5000)
  zeros = ->(shape: List[Int]) { Tensor.zeros(shape, Tensor.Dtype.F32, Tensor.Backend.Reference) }
  tensors = {
    "model.embed_tokens.weight": try zeros.call([10, 4]),
    "model.norm.weight": try zeros.call([4]),
    "model.layers.0.up.weight": try zeros.call([3, 4]),
    "model.layers.0.norm.weight": try zeros.call([4]),
    "model.layers.1.up.weight": try zeros.call([6, 4]),
    "model.layers.1.norm.weight": try zeros.call([4]),
    "model.layers.10.up.weight": try zeros.call([100, 4]),
  }

  if not tied
    tensors = Map.put(tensors, "lm_head.weight", try zeros.call([10, 4]))
  end

  try Write.write("#{dir}/model.safetensors", tensors)
  result = body.call(try Hub.open("#{dir}/model.safetensors"))
  _ = Path.remove(dir, 5000)
  result
end

## The footprint of a checkpoint is its blocks by their prefix (a block `1` is not block `10`), the KV cache of each one added,
## the table, and the head with the final norm: of its own when the checkpoint has one, the size of the table when tied.
def test_the_footprint_counts_the_tensors_of_each_block_the_table_and_the_head() -> Result[Void]
  f32 = Tensor.Dtype.F32
  try with_checkpoint(false) do |c|
    got = try Placement.footprint(
      c,
      "model.layers.",
      2,
      "model.embed_tokens.weight",
      "lm_head.weight",
      "model.norm.weight",
      f32,
      1000,
    )

    try Test.eq(got.blocks, [(12 + 4) * 4 + 1000, (24 + 4) * 4 + 1000])
    try Test.eq(got.table, 10 * 4 * 4)
    try Test.eq(got.head, 10 * 4 * 4 + 4 * 4)
    try Test.eq(got.tied, false)
    ok()
  end

  with_checkpoint(true) do |c|
    got = try Placement.footprint(
      c,
      "model.layers.",
      2,
      "model.embed_tokens.weight",
      "lm_head.weight",
      "model.norm.weight",
      f32,
      0,
    )

    try Test.eq(got.blocks, [(12 + 4) * 4, (24 + 4) * 4])
    try Test.eq(got.head, 10 * 4 * 4 + 4 * 4)
    Test.eq(got.tied, true)
  end
end

## The memory a model keeps in the host: its blocks, its table, and its head when the head is not the table.
def test_resident_counts_the_head_only_when_it_is_not_the_table() -> Result[Void]
  try Test.eq(Placement.resident(sizes(false)), 570 * MB)
  Test.eq(Placement.resident(sizes(true)), 540 * MB)
end

## `MemAvailable` is read in bytes from the text of `/proc/meminfo`, and a text without it gives `none`.
def test_available_memory_is_read_from_meminfo() -> Result[Void]
  try Test.eq(Placement.available_bytes(MEMINFO), some(6000000 * 1024))
  try Test.eq(Placement.available_bytes("MemTotal: 1 kB\nMemFree: 1 kB\n"), none)
  Test.eq(Placement.available_bytes("MemAvailable: lots kB\n"), none)
end

## A start that leaves `floor` bytes free or more passes; one that leaves less is refused with the code of the floor.
def test_a_start_that_would_break_the_floor_is_refused_with_its_code() -> Result[Void]
  try Test.eq(Placement.check_floor(6000 * MB, 4500 * MB, 1500 * MB), ok())
  try Test.eq(Placement.check_floor(6000 * MB, 0, 6000 * MB), ok())
  case Placement.check_floor(6000 * MB, 4501 * MB, 1500 * MB)
    ok(_) -> return error("a start that leaves 1499 MB free passed a floor of 1500 MB")
    error(e) -> try Test.assert(e.message.start_with?(Placement.MEMORY_FLOOR_CODE), e.message)
  end

  ok()
end

## The floor is `AGENTICA_ML_MEMORY_FLOOR` bytes, 1.5 GB when it is empty, and a bad value is an error naming it.
def test_the_floor_of_the_environment_is_a_number_of_bytes() -> Result[Void]
  try Test.eq(Placement.floor_of(""), ok(Placement.MEMORY_FLOOR_BYTES))
  try Test.eq(Placement.floor_of("2000000000"), ok(2000000000))
  try Test.eq(Placement.floor_of("0"), ok(0))
  case Placement.floor_of("-1")
    ok(_) -> return error("a negative floor passed")
    error(e) -> try Test.assert(e.message.include?("AGENTICA_ML_MEMORY_FLOOR"), e.message)
  end

  case Placement.floor_of("lots")
    ok(_) -> return error("a floor of words passed")
    error(e) -> try Test.assert(e.message.include?("whole number"), e.message)
  end

  ok()
end

## Against this machine, whatever it has: a start that needs nothing passes or is refused with the code of the floor (a
## machine with less than the floor available), and one that needs more than all memory is refused with it.
def test_ensure_floor_reads_this_machine() -> Result[Void]
  case Placement.ensure_floor(0)
    ok(_) -> nil
    error(e) -> try Test.assert(e.message.start_with?(Placement.MEMORY_FLOOR_CODE), e.message)
  end

  return ok() if !File.read_text("/proc/meminfo").ok?
  case Placement.ensure_floor(1000000000000000)
    ok(_) -> error("a start of a petabyte passed")
    error(e) -> Test.assert(e.message.start_with?(Placement.MEMORY_FLOOR_CODE), e.message)
  end
end

## A negative number of bytes is a caller's mistake, refused as such.
def test_a_negative_need_is_refused() -> Result[Void]
  case Placement.check_floor(6000 * MB, -1, 0)
    ok(_) -> error("a start of -1 bytes passed")
    error(e) -> Test.assert(e.message.include?("0 or more"), e.message)
  end
end

## The experts are loaded when everything fits above the floor, mapped when only the shared weights do, and a choice that
## breaks the floor is refused with its code. The edges: a need that leaves exactly the floor, one byte less, an unknown
## `MemAvailable` (nothing is refused), and a file that cannot be mapped.
def test_the_experts_are_loaded_or_mapped_by_what_fits_above_the_floor() -> Result[Void]
  floor = 1500 * MB
  avail = some(6000 * MB)
  none_asked: Optional[Placement.Residency] = none
  loaded = Placement.Residency.Loaded
  mapped = Placement.Residency.Mapped
  try Test.eq(try Placement.choose(none_asked, 1000 * MB, 3500 * MB, true, avail, floor), loaded)
  try Test.eq(try Placement.choose(none_asked, 1000 * MB, 3500 * MB + 1, true, avail, floor), mapped)
  try Test.eq(try Placement.choose(none_asked, 1000 * MB, 18000 * MB, true, avail, floor), mapped)
  try Test.eq(try Placement.choose(some(mapped), 1000 * MB, 100 * MB, true, avail, floor), mapped)
  try Test.eq(try Placement.choose(some(loaded), 1000 * MB, 3500 * MB, true, avail, floor), loaded)
  try Test.eq(try Placement.choose(none_asked, 1000 * MB, 18000 * MB, true, none, floor), loaded)
  try Test.eq(try Placement.choose(some(mapped), 1000 * MB, 18000 * MB, true, none, floor), mapped)
  try Test.eq(try Placement.choose(none_asked, 4500 * MB, 18000 * MB, true, avail, floor), mapped)
  for refused in [
    Placement.choose(some(loaded), 1000 * MB, 3500 * MB + 1, true, avail, floor),
    Placement.choose(none_asked, 1000 * MB, 18000 * MB, false, avail, floor),
    Placement.choose(none_asked, 4500 * MB + 1, 18000 * MB, true, avail, floor),
    Placement.choose(some(mapped), 4500 * MB + 1, 100 * MB, true, avail, floor),
  ]
    case refused
      ok(_) -> return error("a choice that breaks the floor passed")
      error(e) -> try Test.assert(e.message.start_with?(Placement.MEMORY_FLOOR_CODE), e.message)
    end
  end

  for unmappable in [Placement.choose(some(mapped), 1 * MB, 1 * MB, false, avail, floor)]
    case unmappable
      ok(_) -> return error("experts that cannot be mapped were mapped")
      error(e) -> try Test.assert(e.message.include?("cannot be mapped"), e.message)
    end
  end

  ok()
end
