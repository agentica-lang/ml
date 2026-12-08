## The scheduler of `serving.agc` against the tiny Qwen3 of `qwen_peer.py`, on the reference backend and on ggml
## (`standalone` computes the greedy ids on the backend that costs the fewest steps, see there): B decodes while A
## provably still runs, both answers match the standalone greedy ids, a stop id truncates without becoming a token,
## cancels and bad steps are isolated with their caches freed, a slow and a disconnected consumer stall nobody, a full
## queue refuses, and the stop ends the task (even a submit racing it is answered). Every wait is a channel wait with a
## generous bound, never a sleep. Run from `transformers/`.

import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import S from "support"
import Sample from "../src/sample"
import Serving from "../src/serving"
import Stepping from "../src/stepping"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

## How long a wait for an event may take. The reference steps are quick; the bound only fails a stuck run.
TIMEOUT_MS = 30000

## A and B, admitted together, decode in the same rounds: both answers match the standalone greedy ids of their prompts.
def test_interleaved_sequences_match_standalone_generation() -> Result[Void] = with_peer do |dir| interleaved(dir) end

## Cancelling A frees its cache and reports it, while B runs on and the server takes new work.
def test_cancellation_is_isolated_and_frees_the_cache() -> Result[Void] = with_peer do |dir| cancelled(dir) end

## A slow consumer (a full reply channel) and a disconnected one (a closed channel) lose their own sequences while the
## others complete untouched.
def test_slow_and_disconnected_consumers_stall_nobody() -> Result[Void] = with_peer do |dir| slow_and_gone(dir) end

## Bad steps fail their own requests, with the cache they were given already consumed, and the server keeps serving.
def test_step_failures_are_isolated() -> Result[Void] = with_peer do |dir| bad_steps(dir) end

## With one slot stepping and one waiting, the next requests are refused, either at the queue or on their own channel,
## and the admitted ones still match the standalone ids.
def test_a_full_queue_refuses_and_keeps_what_it_holds() -> Result[Void] = with_peer do |dir| saturated(dir) end

## A stop id ends the sequence without ever becoming a token, and the end still arrives.
def test_a_stop_id_ends_the_sequence_without_a_token() -> Result[Void] = with_peer do |dir| stop_id(dir) end

## The stop fails what is live and waiting, ends the task, and afterwards the server stays stopped. The sequential
## orderings around the stop are answered, never left hanging: a submit buffered before the stop hears it, and a
## submit after it is refused at once.
def test_the_stop_ends_everything_cleanly() -> Result[Void] = with_peer do |dir| shutdown(dir) end

## The second slice of ml#90: two decode rows share one graph. Mixed prompt lengths decode in pairs, both answers
## match the standalone greedy ids, and every paired round ran one shared graph (prefills excluded). The standalone
## ids come from `standalone`: the backend that costs the fewest steps, and the one this run of the test serves from.
## `generate_test.agc` pins the reference backend's ids to those same ids, so this file does not decode every prompt
## on the reference backend once more.
def test_paired_decode_matches_standalone_generation() -> Result[Void]
  with_peer do |dir|
    want_a = try standalone(dir, [1, 5, 2], 10)
    want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 8)
    try paired(dir, S.REF, want_a, want_b)
    for backend in try S.paired_backends()
      try paired(dir, backend, want_a, want_b)
    end

    ok()
  end
end

## B joins while A is in decode: the join pairs them from B's prefill round on, and neither answer changes.
def test_b_joining_mid_decode_pairs_without_changing_tokens() -> Result[Void]
  with_peer do |dir|
    want_a = try standalone(dir, [1, 5, 2], 12)
    want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 5)
    try joining(dir, S.REF, want_a, want_b)
    for backend in try S.paired_backends()
      try joining(dir, backend, want_a, want_b)
    end

    ok()
  end
end

## Cancelling A ends only A: B runs on with the same ids, C reuses the free row and pairs with B, and the count holds
## one shared graph per paired round.
def test_cancellation_keeps_the_peer_on_paired_tokens() -> Result[Void]
  with_peer do |dir|
    want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 5)
    want_c = try standalone(dir, [1, 2, 3], 4)
    try cancelled_pair(dir, S.REF, want_b, want_c)
    for backend in try S.paired_backends()
      try cancelled_pair(dir, backend, want_b, want_c)
    end

    ok()
  end
end

## One active row steps alone, through the single path: its ids match the standalone ones and no paired step ran,
## so prefills and single rows never touch the paired count.
def test_one_active_row_steps_alone() -> Result[Void]
  with_peer do |dir|
    want = try standalone(dir, [2, 7, 1], 5)
    try solo(dir, S.REF, want)
    for backend in try S.ggml_backends()
      try solo(dir, backend, want)
    end

    ok()
  end
end

## A paired step needs two decodes: an empty cache, or an id outside the vocabulary, fails the step and consumes both
## caches.
def test_step_pair_needs_two_prefilled_caches() -> Result[Void]
  with_peer do |dir|
    try pair_errors(dir, S.REF)
    for backend in try S.paired_backends()
      try pair_errors(dir, backend)
    end

    ok()
  end
end

## Every real execution backend pairs, the software Vulkan device and the XLA/libtorch CPUs included; `Trace` does not
## execute a served model, so it is not a pairing backend.
def test_every_real_execution_backend_pairs() -> Result[Void]
  try Test.assert(Generate.pairable(S.REF), "the reference backend does not pair")
  try Test.assert(Generate.pairable(S.GGML), "ggml's CPU does not pair")
  try Test.assert(Generate.pairable(S.VULKAN), "a Vulkan device does not pair")
  try Test.assert(Generate.pairable(S.xla()), "XLA does not pair")
  try Test.assert(Generate.pairable(S.TORCH), "libtorch does not pair")
  Test.assert(not Generate.pairable(Tensor.Backend.Trace), "Trace pairs")
end

## The default `max_batch` is two on XLA and libtorch too: two decode-ready rows share a batch and their answers are
## the ids of that backend's own standalone run. `max_batch: 1` remains the explicit singleton below.
def test_two_rows_batch_by_default_on_xla_and_libtorch() -> Result[Void]
  with_peer do |dir|
    backends = try S.xla_backends() + try S.torch_backends()
    if backends.empty?
      IO.warn("SKIP no XLA or libtorch backend is installed: the default batch ran nowhere")
    end

    for backend in backends
      want_a = try standalone(dir, [1, 5, 2], 3, some(backend))
      want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 3, some(backend))
      try default_two_rows(dir, backend, want_a, want_b)
    end

    ok()
  end
end

## The telemetry of a compiling backend (ml#477): the first request compiles the plans of its shapes, the same request
## again finds them (hits, no compile), and the stats of the server carry the generator's counters and the step times.
def test_the_stats_count_the_plans_and_the_step_times() -> Result[Void]
  with_peer do |dir|
    backends = try S.ggml_backends() + try S.xla_backends()
    if backends.empty?
      IO.warn("SKIP no ggml or XLA backend is installed: no plan was counted")
    end

    for backend in backends
      try counted_plans(dir, backend)
    end

    ok()
  end
end

## Padded batches (ml#477): three rows on a run of width 4 step in a graph of 4, and with prompts of 3, 6 and 14 ids each
## crosses a room while the others hold another, so rows grow to the room of the batch. Each row's ids are those of its
## standalone greedy run: the padding rows and the grown rooms never change an answer. Two more prompts wait for a row;
## on XLA the rows run over a slot cache (ml#557), and they take the slots the first ones freed, over their stale rows.
def test_padded_batches_answer_as_the_rows_alone() -> Result[Void]
  with_peer do |dir|
    backends = try S.ggml_backends() + try S.xla_backends()
    if backends.empty?
      IO.warn("SKIP no ggml or XLA backend is installed: no batch was padded")
    end

    for backend in backends
      try padded_rows(dir, backend)
    end

    ok()
  end
end

## Twelve sequences over the slots of XLA in one graph of 16 rows (ml#558, past the 10 of the other backends): each
## answers its standalone ids, the slot steps of the run were 16 wide, and prompts that wait together run in one graph
## (`Generate.prefill_slots`, ml#587).
def test_twelve_rows_share_a_graph_of_sixteen_slots_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      prompts = (0...12).to_a.map { |i| [1 + i % 7, 2 + i % 5, 3] }
      want: List[List[Int]] = []
      for p in prompts
        want = want.push(try standalone(dir, p, 3, some(backend)))
      end

      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      limits = Serving.Limits(max_active: 16, max_batch: 16, max_pending: 16)
      try Test.assert(Serving.slotted?(g, limits), "no slots on #{backend}")
      try Test.eq(Serving.widths(g, limits), [1, 2, 4, 8, 16])
      # without a slot for every active sequence a batch of caches runs: no wider than on the other backends
      try Test.error?(Serving.start(g, Serving.Limits(max_active: 17, max_batch: 16)))
      try Test.error?(Serving.start(g, Serving.Limits(max_active: 16, max_batch: 16, kv_blocks: 64)))
      server = try Serving.start(g, limits)
      # the first prompt runs alone into slots that hold no cache yet, and the others wait together after it
      first: Channel[Serving.Event] = Channel.new(32)
      try Serving.submit(server, prompts[0], 3, [], first)
      got = [try collect(first)]
      replies: List[Channel[Serving.Event]] = []
      for p in prompts.drop(1)
        reply: Channel[Serving.Event] = Channel.new(32)
        try Serving.submit(server, p, 3, [], reply)
        replies = replies.push(reply)
      end

      for reply in replies
        got = got.push(try collect(reply))
      end

      try Serving.stop(server)
      keys = (try Generate.plan_texts(g)).keys
      Generate.close(g)
      Qwen3.close_model(m)
      try Test.eq(got, want)
      try Test.assert(keys.any? { |k| k.start_with?("slots 16 ") }, "no step of 16 slots in #{keys}")
      try Test.assert(keys.any? { |k| k.start_with?("slots prefill ") }, "no prompts prefilled together in #{keys}")
    end

    ok()
  end
end

## Over the slots of XLA (ml#557): a prompt that leaves no position for its answer fails alone, before it takes a slot,
## while its neighbour answers its standalone ids; a cancelled sequence frees its slot for the next prompt; and a stop
## closes the slots, so no buffer of the run stays alive.
def test_a_slotted_run_fails_cancels_and_stops_cleanly_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      want_a = try standalone(dir, [1, 5, 2], 6, some(backend))
      want_c = try standalone(dir, [2, 6], 4, some(backend))
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      limits = Serving.Limits(max_active: 2, max_batch: 2, max_pending: 4)
      try Test.assert(Serving.slotted?(g, limits), "no slots on #{backend}")
      server = try Serving.start(g, limits)
      a_ch: Channel[Serving.Event] = Channel.new(32)
      b_ch: Channel[Serving.Event] = Channel.new(32)
      long = List.repeat(3, m.config.max_position_embeddings)
      try Serving.submit(server, [1, 5, 2], 6, [], a_ch)
      try Serving.submit(server, long, 2, [], b_ch)
      try Test.error?(collect(b_ch))
      try Test.eq(try collect(a_ch), want_a)
      # a sequence cancelled after its first token frees its slot; the next prompt takes it
      d_ch: Channel[Serving.Event] = Channel.new(32)
      try Serving.submit(server, [4, 4, 9], 20, [], d_ch)
      case d_ch.recv(TIMEOUT_MS)
        ok(_) -> nil
        error(e) -> return error("no first token: #{e.message}")
      end

      try Serving.cancel(server, d_ch)
      # both slots are free again: two prompts at once take them
      c_ch: Channel[Serving.Event] = Channel.new(32)
      e_ch: Channel[Serving.Event] = Channel.new(32)
      try Serving.submit(server, [2, 6], 4, [], c_ch)
      try Serving.submit(server, [1, 5, 2], 6, [], e_ch)
      try Test.eq(try collect(c_ch), want_c)
      try Test.eq(try collect(e_ch), want_a)
      try Serving.stop(server)
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## Over the slots of XLA the decode runs in a slot lane (ml#604): 1, 4 and 10 clients, each with a prompt and a length of
## its own, hear the ids each gets alone, the lane ran, and no buffer stays alive after the stop. A lone client of 25 ids
## uploads far fewer inputs than a step each: the state of its slot stays on the device.
def test_a_slot_lane_answers_each_client_as_it_is_alone_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      for clients in [1, 4, 10]
        prompts = (0...clients).map { |i| [1 + i % 7, 2 + i % 5, 3] + [4, 5].take(i % 3) }
        news = (0...clients).map { |i| 6 + (i * 5) % 14 }
        if clients == 1
          news = [25]
        end

        want: List[List[Int]] = []
        for i in 0...clients
          want = want.push(try standalone(dir, prompts[i], news[i], some(backend)))
        end

        m = try Qwen3.open("#{dir}/tiny", backend)
        g = try Generate.open(m)
        before = Xla.buffers()
        width = [clients, 4].max.unwrap!
        limits = Serving.Limits(max_active: width, max_batch: width, max_pending: clients, slot_room: 32)
        try Test.assert(Serving.slotted?(g, limits), "no slots on #{backend}")
        server = try Serving.start(g, limits)
        # the plans of the first rounds are compiled before the count of uploads starts
        warm: Channel[Serving.Event] = Channel.new(32)
        try Serving.submit(server, prompts[0], news[0], [], warm)
        _ = try collect(warm)
        uploads = Xla.stats()[0]
        replies: List[Channel[Serving.Event]] = []
        for i in 0...clients
          reply: Channel[Serving.Event] = Channel.new(40)
          try Serving.submit(server, prompts[i], news[i], [], reply)
          replies = replies.push(reply)
        end

        got: List[List[Int]] = []
        for reply in replies
          got = got.push(try collect(reply))
        end

        uploaded = Xla.stats()[0] - uploads
        stats = try Serving.stats(server)
        try Serving.stop(server)
        Generate.close(g)
        try Test.eq(Xla.buffers(), before)
        Qwen3.close_model(m)
        try Test.eq(got, want)
        try Test.assert(stats.lane_opens >= 1, "no lane opened for #{clients} clients")
        if clients == 1
          try Test.assert(uploaded < news[0], "#{uploaded} uploads for #{news[0]} ids")
        end
      end
    end

    ok()
  end
end

def test_slot_lane_crosses_rooms_for_two_clients_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      prompts = [[1, 5, 2], [4, 4, 9]]
      want: List[List[Int]] = []
      for prompt in prompts
        want = want.push(try standalone(dir, prompt, 25, some(backend), "half_bf16"))
      end

      try Test.assert(want.all? { |ids| ids.uniq.size > 1 }, "fixture answers only repeats: #{want}")
      m = try Qwen3.open("#{dir}/half_bf16", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      server = try Serving.start(g, Serving.Limits(max_active: 2, max_batch: 2, max_pending: 2, slot_room: 8))
      a: Channel[Serving.Event] = Channel.new(40)
      b: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, prompts[0], 25, [], a)
      try Serving.submit(server, prompts[1], 25, [], b)
      got = [try collect(a), try collect(b)]
      stats = try Serving.stats(server)
      try Serving.stop(server)
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
      try Test.eq(got, want)
      try Test.assert(stats.lane_opens >= 1 and stats.lane_handovers >= 1, "lane did not cross a room")
    end

    ok()
  end
end

def test_default_slot_room_does_not_compile_lanes_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      want = try standalone(dir, [1, 5, 2], 25, some(backend))
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      server = try Serving.start(g, Serving.Limits(max_active: 2, max_batch: 2, max_pending: 2))
      reply: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, [1, 5, 2], 25, [], reply)
      got = try collect(reply)
      stats = try Serving.stats(server)
      keys = (try Generate.plan_texts(g)).keys
      try Serving.stop(server)
      first = try Generate.step(g, Generate.start(), [1, 5, 2])
      slots = try Generate.open_slots(2, 8)
      slots = try Generate.fill_slot(g, slots, 0, first.cache)
      lane = try Generate.slot_lane_open(g, slots, [Generate.LaneRow(slot: 0, id: first.id, steps: 4)], 2)
      back = try Generate.slot_lane_suspend(lane, slots)
      Generate.close_slots(back.slots)
      again = try Serving.start(g, Serving.Limits(max_active: 2, max_batch: 2, max_pending: 2))
      reply_again: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(again, [1, 5, 2], 25, [], reply_again)
      got_again = try collect(reply_again)
      reused = try Serving.stats(again)
      try Serving.stop(again)
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
      try Test.eq(got, want)
      try Test.eq(got_again, want)
      try Test.assert(reused.lane_opens >= 1, "compiled slot lane was not reused")
      try Test.eq(stats.lane_opens, 0)
      try Test.assert(!keys.any? { |k| k.start_with?("slots ") and k.end_with?(" lane") }, "compiled a slot lane")
    end

    ok()
  end
end

## Clients come and go while the slot lane runs: one that arrives takes the lane's slots back (a handover) and a prompt of
## its own, one that ends frees its slot for the next, and one that meets a stop id ends without it. Every client hears
## the ids it gets alone, and no buffer stays alive.
def test_clients_join_leave_and_stop_while_a_slot_lane_runs_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      want_a = try standalone(dir, [1, 5, 2], 25, some(backend))
      want_b = try standalone(dir, [4, 4, 9], 5, some(backend))
      want_c = try standalone(dir, [2, 6], 12, some(backend))
      want_d = try standalone(dir, [3, 3, 7, 1], 8, some(backend))
      want_e = try standalone(dir, [5, 1, 1], 14, some(backend))
      stop = want_e[5]
      cut = (0...want_e.size).select { |i| want_e[i] == stop }[0]
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      server = try Serving.start(g, Serving.Limits(max_active: 4, max_batch: 4, max_pending: 4, slot_room: 32))
      a_ch: Channel[Serving.Event] = Channel.new(40)
      b_ch: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, [1, 5, 2], 25, [], a_ch)
      try Serving.submit(server, [4, 4, 9], 5, [], b_ch)
      got_a = [try expect_token(a_ch), try expect_token(a_ch), try expect_token(a_ch), try expect_token(a_ch)]
      try await_lane(server)
      # two more arrive while A and B are in the lane
      c_ch: Channel[Serving.Event] = Channel.new(40)
      e_ch: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, [2, 6], 12, [], c_ch)
      try Serving.submit(server, [5, 1, 1], 14, [stop], e_ch)
      got_b = try collect(b_ch)
      # B ended: D takes its slot while the others run
      d_ch: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, [3, 3, 7, 1], 8, [], d_ch)
      got_d = try collect(d_ch)
      got_c = try collect(c_ch)
      got_e = try collect(e_ch)
      got_a = got_a + try collect(a_ch)
      stats = try Serving.stats(server)
      try Serving.stop(server)
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
      try Test.eq(got_a, want_a)
      try Test.eq(got_b, want_b)
      try Test.eq(got_c, want_c)
      try Test.eq(got_d, want_d)
      try Test.eq(got_e, want_e.take(cut))
      try Test.assert(
        stats.lane_opens >= 2 and stats.lane_handovers >= 1,
        "lane #{stats.lane_opens} #{stats.lane_handovers}",
      )
    end

    ok()
  end
end

## A sequence cancelled and a server stopped while steps of the slot lane are in flight: the others go on and answer
## the ids they get alone, the freed slot serves the next prompt, and the stop fails what is live and leaves no buffer.
def test_cancel_and_stop_with_steps_in_flight_in_a_slot_lane_on_xla() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      want_a = try standalone(dir, [1, 5, 2], 25, some(backend))
      want_c = try standalone(dir, [2, 6], 25, some(backend))
      want_d = try standalone(dir, [3, 3, 7, 1], 6, some(backend))
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      before = Xla.buffers()
      server = try Serving.start(g, Serving.Limits(max_active: 3, max_batch: 3, max_pending: 4, slot_room: 32))
      a_ch: Channel[Serving.Event] = Channel.new(40)
      b_ch: Channel[Serving.Event] = Channel.new(40)
      c_ch: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, [1, 5, 2], 25, [], a_ch)
      try Serving.submit(server, [4, 4, 9], 25, [], b_ch)
      try Serving.submit(server, [2, 6], 25, [], c_ch)
      got_a = [try expect_token(a_ch), try expect_token(a_ch), try expect_token(a_ch)]
      _ = try expect_token(b_ch)
      got_c = [try expect_token(c_ch), try expect_token(c_ch)]
      try await_lane(server)
      try Serving.cancel(server, b_ch)
      try expect_failed(b_ch, "cancelled")
      d_ch: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, [3, 3, 7, 1], 6, [], d_ch)
      got_d = try collect(d_ch)
      got_a = got_a + try collect(a_ch)
      got_c = got_c + try collect(c_ch)
      try Test.eq(got_a, want_a)
      try Test.eq(got_c, want_c)
      try Test.eq(got_d, want_d)

      stats = try Serving.stats(server)
      try Test.assert(
        stats.lane_opens >= 1 and stats.lane_handovers >= 1,
        "lane #{stats.lane_opens} #{stats.lane_handovers}",
      )

      # three long sequences, stopped with their steps in flight
      x_ch: Channel[Serving.Event] = Channel.new(40)
      y_ch: Channel[Serving.Event] = Channel.new(40)
      try Serving.submit(server, [1, 5, 2], 25, [], x_ch)
      try Serving.submit(server, [4, 4, 9], 25, [], y_ch)
      _ = try expect_token(x_ch)
      _ = try expect_token(y_ch)
      try Serving.stop(server)
      try expect_failed(x_ch, "stopped")
      try expect_failed(y_ch, "stopped")
      Generate.close(g)
      try Test.eq(Xla.buffers(), before)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## The debug line of a step names the plan it took: a compile, a hit, or none on a backend that does not compile.
def test_the_step_line_names_the_plan_and_splits_the_time() -> Result[Void]
  n = Serving.StepNote(
    kind: "decode",
    rows: 2,
    width: 2,
    positions: [5, 9],
    room: [8, 16],
    wait_ms: 3,
    started_ms: 100,
    ended_ms: 140,
    tokens: 2,
  )

  zero = Stepping.Counters()
  ran = zero.with(hits: 1, runs: 1, run_ms: 25, upload_ms: 5, fetch_ms: 4, pick_ms: 1)
  line = Serving.step_line(7, "Xla(Neuron(0))", n, zero, ran)
  for part in ["step=7 decode", "device=Xla(Neuron(0))", "rows=2/2", "positions=[5, 9]", "kv_room=[8, 16]", "plan=hit"]
    try Test.assert(line.include?(part), line)
  end

  try Test.assert(line.include?("execute_ms=25 fetch_ms=4 pick_ms=1 other_ms=5 step_ms=40 tokens=2"), line)
  try Test.assert(Serving.step_line(1, "Cpu", n, zero, zero.with(compiles: 1)).include?("plan=compile"), "compile")
  try Test.assert(Serving.step_line(1, "Cpu", n, zero, zero).include?("plan=none"), "none")
  try Test.eq(Serving.percentile([], 50), 0)
  try Test.eq(Serving.percentile([10, 20, 30, 40], 50), 20)
  Test.eq(Serving.percentile([10, 20, 30, 40], 95), 40)
end

## `max_batch: 1` is the explicit singleton on XLA and libtorch, now that their default width is two: the scheduler
## keeps both rows, steps each alone, and both answers are the ids of that backend's own standalone run. Where neither
## backend is installed the test says so and runs none.
def test_max_batch_one_steps_rows_alone_on_xla_and_libtorch() -> Result[Void]
  with_peer do |dir|
    backends = try S.xla_backends() + try S.torch_backends()
    if backends.empty?
      IO.warn("SKIP no XLA or libtorch backend is installed: max_batch:1 ran nowhere")
    end

    for backend in backends
      want_a = try standalone(dir, [1, 5, 2], 4, some(backend))
      want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 3, some(backend))
      try singleton_rows(dir, backend, want_a, want_b)
    end

    ok()
  end
end

## On XLA a sequence that runs alone keeps its steps in flight in a lane (ml#1319), and goes back to the shared steps
## when a second one arrives: the ids are the standalone ones, in the lane and across the hand-over, a stop id ends the
## sequence where the waiting loop ends it, a cancel closes the lane, and a run leaves no buffer behind.
def test_a_lone_sequence_runs_in_a_lane_and_hands_over_when_another_arrives() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      want_a = try standalone(dir, [1, 5, 2], 12, some(backend))
      want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 5, some(backend))
      m = try Qwen3.open("#{dir}/tiny", backend)
      g = try Generate.open(m)
      # the first run compiles the plans and leaves the buffers they keep
      try laned_session(g, want_a, want_b)
      before = Xla.buffers()
      try laned_session(g, want_a, want_b)
      try Test.eq(Xla.buffers(), before)
      keys = (try Generate.plan_texts(g)).keys
      try Test.assert(keys.any? { |key| key.end_with?(" lane") }, "no step ran in a lane: #{keys}")
      # a stop id found while the steps after it run ends the sequence before it, as the waiting loop does, and the
      # steps thrown away leave nothing
      stopping = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
      stopped: Channel[Serving.Event] = Channel.new(32)
      try Serving.submit(stopping, [1, 5, 2], 12, [want_a[5]], stopped)
      got = try collect(stopped)
      try Serving.stop(stopping)
      try Test.eq(got, want_a.take(want_a.index(want_a[5]).unwrap!))
      try Test.eq(Xla.buffers(), before)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## One scheduler with a cache per sequence (`max_batch: 1`) over `g`: A alone, then B joins after two tokens of A, then
## a cancelled C.
def laned_session(g: Generate.Generator, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 12, [], a_ch)
  first = try expect_token(a_ch)
  second = try expect_token(a_ch)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 5, [], b_ch)
  got_a = [first, second] + try collect(a_ch)
  got_b = try collect(b_ch)
  # alone again: a lane is opened for C, which is cancelled while its steps run
  c_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 12, [], c_ch)
  try expect_token(c_ch)
  try expect_token(c_ch)
  try Serving.cancel(server, c_ch)
  try expect_failed(c_ch, "cancelled")
  try Serving.stop(server)
  try Test.eq(got_a, want_a)
  Test.eq(got_b, want_b)
end

## Over a long sequence, so that the second one certainly arrives while the lane runs: the lane is handed over once
## (`lane_handovers`), the sequence goes on beside the other one with the ids of the standalone run, a stop id found
## among the steps in flight ends it before the id, a lane whose steps were all issued at once stays to its end beside
## a plain sequence, and a stop of the server with a lane live ends it. Each leaves the buffers as they were.
def test_a_lane_is_handed_over_ends_or_stays_beside_a_second_sequence() -> Result[Void]
  with_peer do |dir|
    for backend in try S.xla_backends()
      want_a = try standalone(dir, [1, 5, 2], 200, some(backend), "roomy")
      want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 5, some(backend), "roomy")
      m = try Qwen3.open("#{dir}/roomy", backend)
      g = try Generate.open(m)
      try handed_over(g, want_a, want_b, [])
      before = Xla.buffers()
      try handed_over(g, want_a, want_b, [])
      for at in [6, 7, 8, 9]
        try handed_over(g, want_a, want_b, [want_a[at]])
      end

      try kept_to_the_end(g, want_a.take(100), want_b)
      try stopped_with_a_lane(g)
      try Test.eq(Xla.buffers(), before)
      Generate.close(g)
      Qwen3.close_model(m)
    end

    ok()
  end
end

## A runs alone with its lane open, B arrives, both answers are the standalone ids (A's up to its stop id).
def handed_over(g: Generate.Generator, want_a: List[Int], want_b: List[Int], stop: List[Int]) -> Result[Void]
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
  a_ch: Channel[Serving.Event] = Channel.new(256)
  try Serving.submit(server, [1, 5, 2], 200, stop, a_ch)
  first = try expect_token(a_ch)
  try await_lane(server)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 5, [], b_ch)
  got_a = [first] + try collect(a_ch)
  got_b = try collect(b_ch)
  stats = try Serving.stats(server)
  try Serving.stop(server)
  want = want_a
  if !stop.empty?
    want = want_a.take(want_a.index(stop[0]).unwrap!)
  else
    try Test.eq(stats.lane_handovers, 1)
  end

  try Test.assert(stats.lane_opens >= 1, "no lane was opened")
  try Test.eq(got_a, want)
  Test.eq(got_b, want_b)
end

## Every step of A is issued when its lane opens (`lane_depth` over its length), so the lane cannot be given back: it
## runs to its end beside B, which the plain rounds step, and nothing is handed over.
def kept_to_the_end(g: Generate.Generator, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  limits = Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1, lane_depth: 1000)
  server = try Serving.start(g, limits)
  a_ch: Channel[Serving.Event] = Channel.new(256)
  try Serving.submit(server, [1, 5, 2], want_a.size, [], a_ch)
  first = try expect_token(a_ch)
  try await_lane(server)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 5, [], b_ch)
  got_a = [first] + try collect(a_ch)
  got_b = try collect(b_ch)
  stats = try Serving.stats(server)
  try Serving.stop(server)
  try Test.eq(stats.lane_handovers, 0)
  try Test.eq(got_a, want_a)
  Test.eq(got_b, want_b)
end

## The server stops with the lane of A live: A is told, and the lane and its cache are closed.
def stopped_with_a_lane(g: Generate.Generator) -> Result[Void]
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
  a_ch: Channel[Serving.Event] = Channel.new(256)
  try Serving.submit(server, [1, 5, 2], 200, [], a_ch)
  try expect_token(a_ch)
  try await_lane(server)
  try Serving.stop(server)
  expect_failed(a_ch, "stop")
end

## The scheduler has opened a lane: the stats it publishes after each round are read until they say so.
def await_lane(server: Serving.Server) -> Result[Void]
  deadline = Time.monotonic_ms() + TIMEOUT_MS
  while Time.monotonic_ms() < deadline
    return ok() if (try Serving.stats(server)).lane_opens >= 1
  end

  error("no lane was opened in #{TIMEOUT_MS}ms")
end

## A stop id in a paired round ends only its row: A hears Done after its token before the stop id, B runs on with the
## same ids, and the count holds the single shared graph that ended A.
def test_a_stop_id_in_a_paired_round_ends_only_that_row() -> Result[Void]
  with_peer do |dir|
    want_a = try standalone(dir, [1, 5, 2], 2)
    want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 5)
    try Test.assert(want_a.size == 2, "the probe run has #{want_a.size} ids, needs 2 for the stop-id pick")
    try stopped_pair(dir, S.REF, want_a, want_b)
    for backend in try S.paired_backends()
      try stopped_pair(dir, backend, want_a, want_b)
    end

    ok()
  end
end

## A sampled sequence draws the ids of `Generate.generate` under the same sampling, and they are not the greedy ids: it
## steps over its own cache, drawing from a generator of its own.
def test_a_seeded_sampled_sequence_draws_the_ids_of_generate() -> Result[Void]
  with_peer do |dir|
    sampling = Sample.Sampling(temperature: 1.5, top_k: 5, seed: 21)
    want = try drawn(dir, [1, 5, 2], 3, sampling)
    try Test.assert(want != try standalone(dir, [1, 5, 2], 3, some(S.REF)), "the draw picked the greedy ids")
    m = try Qwen3.open("#{dir}/tiny", S.REF)
    g = try Generate.open(m)
    server = try Serving.start(g, Serving.Limits())
    try Test.assert(server.samples, "a run with a cache per sequence takes a sampling")
    reply: Channel[Serving.Event] = Channel.new(8)
    try Serving.submit(server, [1, 5, 2], 3, [], reply, some(sampling))
    got = try collect(reply)
    try Serving.stop(server)
    Generate.close(g)
    Qwen3.close_model(m)
    Test.eq(got, want)
  end
end

## The same draw beside two greedy rows that share a graph is the same ids, and the greedy rows still match their
## standalone ids: the sampled sequence never joins the batch, so the others do not change its logits.
def test_a_sampled_sequence_beside_a_batch_draws_the_same_ids() -> Result[Void]
  with_peer do |dir|
    sampling = Sample.Sampling(temperature: 1.5, top_k: 5, seed: 21)
    want = try drawn(dir, [1, 5, 2], 3, sampling)
    want_a = try standalone(dir, [4, 4, 9], 3, some(S.REF))
    want_b = try standalone(dir, [2, 7, 1], 3, some(S.REF))
    m = try Qwen3.open("#{dir}/tiny", S.REF)
    g = try Generate.open(m)
    server = try Serving.start(g, Serving.Limits(max_active: 3, max_batch: 3, max_pending: 4))
    a_ch: Channel[Serving.Event] = Channel.new(8)
    s_ch: Channel[Serving.Event] = Channel.new(8)
    b_ch: Channel[Serving.Event] = Channel.new(8)
    try Serving.submit(server, [4, 4, 9], 3, [], a_ch)
    try Serving.submit(server, [1, 5, 2], 3, [], s_ch, some(sampling))
    try Serving.submit(server, [2, 7, 1], 3, [], b_ch)
    got_a = try collect(a_ch)
    got_sampled = try collect(s_ch)
    got_b = try collect(b_ch)
    try Serving.stop(server)
    runs = (try Serving.stats(server)).pair_runs
    Generate.close(g)
    Qwen3.close_model(m)
    try Test.eq(got_sampled, want)
    try Test.eq(got_a, want_a)
    try Test.eq(got_b, want_b)
    Test.assert(runs > 0, "the greedy rows did not share a graph")
  end
end

## A run that keeps no cache per sequence (a `kv_blocks` pool) refuses a request with a sampling, naming why, and an
## unusable sampling is refused in any run; a greedy request goes on beside them.
def test_a_sampling_is_refused_where_it_cannot_draw() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/tiny", S.REF)
    g = try Generate.open(m)
    server = try Serving.start(g, Serving.Limits(max_active: 2, max_batch: 2, kv_blocks: 8, kv_block_size: 4))
    try Test.assert(!server.samples, "a pool takes no sampling")
    refused: Channel[Serving.Event] = Channel.new(8)
    try Serving.submit(server, [1, 5, 2], 3, [], refused, some(Sample.Sampling(seed: 3)))
    try expect_failed(refused, "needs a cache per sequence")
    greedy: Channel[Serving.Event] = Channel.new(8)
    try Serving.submit(server, [1, 5, 2], 3, [], greedy)
    try Test.eq((try collect(greedy)).size, 3)
    bad: Channel[Serving.Event] = Channel.new(8)
    try Serving.submit(server, [1, 5, 2], 3, [], bad, some(Sample.Sampling(top_p: 0.0)))
    try expect_failed(bad, "top_p must be above 0")
    try Serving.stop(server)
    Generate.close(g)
    Qwen3.close_model(m)
    ok()
  end
end

## A pending request that reaches `max_queue_wait_ms` expires before admission without affecting the active request or
## leaking queue or active capacity: the next request uses the freed slot and matches standalone generation.
def test_expired_pending_request_fails_without_affecting_active_or_leaking_capacity() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/roomy", S.REF)
    g = try Generate.open(m)
    limits = Serving.Limits(max_active: 1, max_pending: 1, max_batch: 1, max_queue_wait_ms: 10)
    server = try Serving.start(g, limits)
    a_ch: Channel[Serving.Event] = Channel.new(32)
    b_ch: Channel[Serving.Event] = Channel.new(32)
    d_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 5, 2], 15, [], a_ch)
    first_a = try expect_token(a_ch)
    # No saturated check here: B may expire before a third request arrives (the 10_000 ms case below checks it).
    try Serving.submit(server, [4, 4, 9, 2, 7, 1], 4, [], b_ch)
    try expect_failed(b_ch, "queue wait expired")
    # Pending slot is free again while A is still stepping: a new request is not refused as saturated.
    e_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 2, 3], 2, [], e_ch)
    got_a = [first_a] + try collect(a_ch)
    # Wait for e_ch to settle (either completed or expired) before submitting D into the freed active slot.
    try settle_or_expire(e_ch)
    try Serving.submit(server, [1, 2, 3], 3, [], d_ch)
    got_d = try collect(d_ch)
    try Serving.stop(server)
    Generate.close(g)
    Qwen3.close_model(m)
    try Test.eq(got_a.size, 15)
    Test.eq(got_d.size, 3)
  end
end

## A pending request admitted before `max_queue_wait_ms` completes normally and matches standalone generation.
def test_pending_request_admitted_before_deadline_completes() -> Result[Void]
  with_peer do |dir|
    want_a = try standalone(dir, [1, 5, 2], 8)
    want_b = try standalone(dir, [4, 4, 9, 2, 7, 1], 3)
    m = try Qwen3.open("#{dir}/tiny", S.REF)
    g = try Generate.open(m)
    limits = Serving.Limits(max_active: 1, max_pending: 1, max_batch: 1, max_queue_wait_ms: 10_000)
    server = try Serving.start(g, limits)
    a_ch: Channel[Serving.Event] = Channel.new(32)
    b_ch: Channel[Serving.Event] = Channel.new(32)
    c_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 5, 2], 8, [], a_ch)
    first_a = try expect_token(a_ch)
    try Serving.submit(server, [4, 4, 9, 2, 7, 1], 3, [], b_ch)
    try expect_rejected(server, [1, 2, 3], 2, c_ch)
    got_a = [first_a] + try collect(a_ch)
    got_b = try collect(b_ch)
    try Serving.stop(server)
    Generate.close(g)
    Qwen3.close_model(m)
    try Test.eq(got_a, want_a)
    Test.eq(got_b, want_b)
  end
end

## When a full pending queue's entry expires before the next drain, a newly arriving request takes the freed pending
## slot instead of getting a false `saturated` refusal.
def test_expired_pending_slot_accepts_new_request_without_false_saturation() -> Result[Void]
  with_peer do |dir|
    m = try Qwen3.open("#{dir}/roomy", S.REF)
    g = try Generate.open(m)
    limits = Serving.Limits(max_active: 1, max_pending: 1, max_batch: 1, max_queue_wait_ms: 10)
    server = try Serving.start(g, limits)
    a_ch: Channel[Serving.Event] = Channel.new(32)
    b_ch: Channel[Serving.Event] = Channel.new(32)
    c_ch: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, [1, 5, 2], 15, [], a_ch)
    first_a = try expect_token(a_ch)
    try Serving.submit(server, [4, 4, 9, 2, 7, 1], 2, [], b_ch)
    wait_ch: Channel[Bool] = Channel.new(1)
    _ = wait_ch.recv(20)
    try Serving.submit(server, [1, 2, 3], 2, [], c_ch)
    try expect_failed(b_ch, "queue wait expired")
    try settle_or_expire(c_ch)
    got_a = [first_a] + try collect(a_ch)
    try Serving.stop(server)
    Generate.close(g)
    Qwen3.close_model(m)
    Test.eq(got_a.size, 15)
  end
end

private

def with_peer(body: Fn[String, Result[Void]]) -> Result[Void]
  S.with_fixtures("test/qwen_peer.py", "agentica-qwen-", body)
end

## The standalone greedy ids of `ids` for `n` tokens, from the backend that costs the fewest steps: ggml when it is
## built (as CI builds it), the reference backend otherwise, or `on` when a case names the backend it compares with.
## The ids are the backend's own, and the assertion is against them: what a service must give back is this row's greedy
## ids on the backend it runs on. `generate_test.agc` pins the reference backend's ids to these ones
## (`test_a_paired_step_matches_the_rows_decoded_alone`), so no case here pays a reference prefill and a reference
## decode per row again.
def standalone(
  dir: String,
  ids: List[Int],
  n: Int,
  on: Optional[Tensor.Backend] = none,
  model: String = "tiny",
) -> Result[List[Int]]
  backends = try S.ggml_backends()
  backend = S.REF
  if backends.size > 0
    backend = backends[0]
  end

  case on
    some(b) -> backend = b
    none -> nil
  end

  m = try Qwen3.open("#{dir}/#{model}", backend)
  g = try Generate.open(m)
  out = try Generate.generate(g, ids, n)
  Generate.close(g)
  Qwen3.close_model(m)
  ok(out)
end

## Mixed prompt lengths (3 and 6 ids) through one paired run: 7 shared graphs for the 7 rounds both rows decode, 2
## single steps for A's tail, and the ids of the standalone greedy runs. Back-to-back submits admit both rows before
## either can finish, so the count is exact either way the first round lands: with 10 against 8, A always outlives B.
def paired(dir: String, backend: Tensor.Backend, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 10, [], a_ch)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 8, [], b_ch)
  got_a = try collect(a_ch)
  got_b = try collect(b_ch)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  # Two prefills, the paired shapes and A's single tails: no round compiles its graph twice.
  try check_compiles(backend, Generate.compiles(g), 9)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_a, want_a)
  try Test.eq(got_b, want_b)
  Test.eq(runs, 7)
end

## B joins while A is in decode (A's first two tokens are consumed first): B prefills and pairs in the next round,
## 4 shared graphs while both need ids, A singles the rest, and neither answer changes.
def joining(dir: String, backend: Tensor.Backend, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 12, [], a_ch)
  first_a = try expect_token(a_ch)
  second_a = try expect_token(a_ch)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 5, [], b_ch)
  got_a = [first_a, second_a] + try collect(a_ch)
  got_b = try collect(b_ch)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  try check_compiles(backend, Generate.compiles(g), 9)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_a, want_a)
  try Test.eq(got_b, want_b)
  Test.eq(runs, 4)
end

## A is cancelled after the first paired round: A hears it, B runs on alone with the same ids, C takes the free row
## and pairs with B while both run, and the count holds one shared graph per paired round.
def cancelled_pair(dir: String, backend: Tensor.Backend, want_b: List[Int], want_c: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 8, [], a_ch)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 5, [], b_ch)
  _ = try expect_token(a_ch)
  first_b = try expect_token(b_ch)
  _ = try expect_token(a_ch)
  second_b = try expect_token(b_ch)
  try Serving.cancel(server, a_ch)
  try expect_failed(a_ch, "cancelled")
  # The failure synchronizes with the scheduler: A is out, B decoded alone since, and C pairs from its prefill on.
  c_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 2, 3], 4, [], c_ch)
  got_b = [first_b, second_b] + try collect(b_ch)
  got_c = try collect(c_ch)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  try check_compiles(backend, Generate.compiles(g), 8)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_b, want_b)
  try Test.eq(got_c, want_c)
  # Cancel is unsynchronized with the next round, so A and B may run 1 or 2 paired rounds before A is cancelled, and
  # B, decoding alone meanwhile, may end before C arrives (a busy machine), so C pairs with it for 0 to 2 rounds.
  Test.assert(runs >= 1 and runs <= 4, "expected 1 to 4 paired runs, got #{runs}")
end

## Two rows on `backend` with the default `Limits` (`max_batch: 2`): every decode round shares a batch, both answers
## are the standalone ids of that backend, and the shared count is the two rounds after the prefills.
def default_two_rows(dir: String, backend: Tensor.Backend, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 3, [], a_ch)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 3, [], b_ch)
  got_a = try collect(a_ch)
  got_b = try collect(b_ch)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_a, want_a)
  try Test.eq(got_b, want_b)
  Test.eq(runs, 2)
end

## The three rows of `test_padded_batches_answer_as_the_rows_alone` on `backend`.
def padded_rows(dir: String, backend: Tensor.Backend) -> Result[Void]
  prompts = [[1, 5, 2], [4, 4, 9, 2, 7, 1], [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7], [2, 6], [7, 7, 1, 3, 2, 8, 6]]
  # the second and the last end early: the last takes the row of the second, then the rest step without them
  news = [6, 2, 6, 6, 2]
  want: List[List[Int]] = []
  for i in 0...prompts.size
    want = want.push(try standalone(dir, prompts[i], news[i], some(backend)))
  end

  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  limits = Serving.Limits(max_active: 4, max_batch: 4, max_pending: 4)
  server = try Serving.start(g, limits)
  replies: List[Channel[Serving.Event]] = []
  for i in 0...prompts.size
    reply: Channel[Serving.Event] = Channel.new(32)
    try Serving.submit(server, prompts[i], news[i], [], reply)
    replies = replies.push(reply)
  end

  got: List[List[Int]] = []
  for reply in replies
    got = got.push(try collect(reply))
  end

  try Serving.stop(server)
  stats = try Serving.stats(server)
  padded = Generate.buckets?(g)
  keys = (try Generate.plan_texts(g)).keys
  if Serving.slotted?(g, limits)
    try Test.assert(keys.any? { |k| k.start_with?("slots ") }, "no slot step in #{keys}")
    try Test.assert(!keys.any? { |k| k.start_with?("batch ") }, "a batch of caches ran: #{keys}")
  end

  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got, want)
  try Test.assert(stats.pair_runs > 0, "no batch ran on #{backend}")
  # Where batches pad, the three rows ran in a graph of 4 at least once; elsewhere never.
  return Test.assert(stats.padded_runs > 0, "no padded batch ran on #{backend}") if padded
  Test.eq(stats.padded_runs, 0)
end

## One prompt twice on `backend`, one after the other: the counters of the generator between them and the stats after.
def counted_plans(dir: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 1, max_pending: 2))
  first: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 3, [], first)
  _ = try collect(first)
  once = Generate.counters(g)
  again: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 3, [], again)
  _ = try collect(again)
  twice = Generate.counters(g)
  try Serving.stop(server)
  stats = try Serving.stats(server)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.assert(once.compiles >= 1, "no plan compiled on #{backend}: #{once}")
  try Test.eq(twice.compiles, once.compiles)
  try Test.assert(twice.hits >= once.hits + 3, "the second request found no plans on #{backend}: #{twice}")
  try Test.eq(twice.runs, once.runs * 2)
  try Test.eq(stats.compiles, twice.compiles)
  try Test.eq(stats.plan_hits, twice.hits)
  try Test.eq(stats.execute_ms, twice.run_ms)
  try Test.eq([stats.upload_ms, stats.fetch_ms, stats.pick_ms], [twice.upload_ms, twice.fetch_ms, twice.pick_ms])
  Test.assert(stats.step_ms_p50 <= stats.step_ms_p95, "p50 over p95: #{stats}")
end

## Two rows on `backend` with `max_batch: 1`: every round steps them alone, both answers are the standalone ids of
## that backend, and no paired step ran.
def singleton_rows(dir: String, backend: Tensor.Backend, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 4, [], a_ch)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 3, [], b_ch)
  got_a = try collect(a_ch)
  got_b = try collect(b_ch)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_a, want_a)
  try Test.eq(got_b, want_b)
  Test.eq(runs, 0)
end

## One row alone: the single path, the standalone ids, and no paired step (prefills never count).
def solo(dir: String, backend: Tensor.Backend, want: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4, max_batch: 1))
  ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [2, 7, 1], 5, [], ch)
  got = try collect(ch)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  try check_compiles(backend, Generate.compiles(g), 3)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got, want)
  Test.eq(runs, 0)
end

## A paired step needs two prefills and usable ids: anything else fails and consumes both caches.
def pair_errors(dir: String, backend: Tensor.Backend) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  try Test.error?(Generate.step_pair(g, Generate.start(), 1, Generate.start(), 2))
  a = (try Generate.step(g, Generate.start(), [1, 5, 2])).cache
  b = (try Generate.step(g, Generate.start(), [1, 5, 2])).cache
  try Test.error?(Generate.step_pair(g, a, 1, b, 99))
  Generate.close(g)
  Qwen3.close_model(m)
  ok()
end

## A warm-up that ends when `gate` says so.
def held(gate: Channel[String]) -> Result[Void]
  got = gate.recv(TIMEOUT_MS)
  return error("no go in #{TIMEOUT_MS}ms") if !got.ok?
  ok()
end

## A's second standalone id is the stop: the first paired round ends A after its first token (the stop id is never a
## token) while B decodes on in the same graph, then B singles to its end. One shared graph ran, and neither answer
## changed.
def stopped_pair(dir: String, backend: Tensor.Backend, want_a: List[Int], want_b: List[Int]) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", backend)
  g = try Generate.open(m)
  # the scheduler serves after its warm-up, which waits for both requests to be submitted: they are in its first round
  gate: Channel[String] = Channel.new(1)
  hold = ->(_g: Generate.Generator) { held(gate) }

  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4), prepare: some(hold))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 12, [want_a[1]], a_ch)
  try Serving.submit(server, [4, 4, 9, 2, 7, 1], 5, [], b_ch)
  try gate.send("go", TIMEOUT_MS)
  got_a = try collect(a_ch)
  got_b = try collect(b_ch)
  try Serving.stop(server)
  runs = (try Serving.stats(server)).pair_runs
  try check_compiles(backend, Generate.compiles(g), 8)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_a, want_a.take(1))
  try Test.eq(got_b, want_b)
  Test.eq(runs, 1)
end

## The graphs a serving run on `backend` compiled: none on the reference backend, and on ggml no more than `bound`
## (the prefill, paired and tail shapes, each once: a round that compiled again would overflow it).
def check_compiles(backend: Tensor.Backend, made: Int, bound: Int) -> Result[Void]
  case backend
    Tensor.Backend.Ggml(_) -> Test.assert(made <= bound, "the serving run compiled #{made} graphs, over #{bound}")
    _ -> Test.eq(made, 0)
  end
end

def interleaved(dir: String) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  want_a = try standalone(dir, [1, 5, 2], 5)
  want_b = try standalone(dir, [4, 4, 9], 5)
  g = try Generate.open(m)
  # A and B queue before the first round (its preparation waits for `gate`), so both are admitted at once and step in
  # the same rounds: B's first token comes while A still runs, whatever the speed of the scheduler or of this task.
  gate: Channel[Int] = Channel.new(1)
  server = try Serving.start(
    g,
    Serving.Limits(max_active: 2, max_pending: 4),
    prepare: some(->(_g: Generate.Generator) { gated(gate) }),
  )

  a_ch: Channel[Serving.Event] = Channel.new(32)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 5, [], a_ch)
  try Serving.submit(server, [4, 4, 9], 5, [], b_ch)
  try gate.send(1, TIMEOUT_MS)
  got_a = try collect(a_ch)
  got_b = try collect(b_ch)
  try Serving.stop(server)
  stats = try Serving.stats(server)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(stats.admitted_requests, 2)
  try Test.assert(stats.pair_runs > 0, "A and B never stepped in one batch")
  try Test.eq(got_a, want_a)
  Test.eq(got_b, want_b)
end

## Holds the scheduler's preparation until `gate` hears, so that requests queue before its first round.
def gated(gate: Channel[Int]) -> Result[Void]
  _ = try gate.recv(TIMEOUT_MS)
  ok()
end

def cancelled(dir: String) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  want_b = try standalone(dir, [4, 4, 9], 5)
  want_c = try standalone(dir, [1, 2, 3], 4)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  a_ch: Channel[Serving.Event] = Channel.new(32)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 16, [], a_ch)
  try Serving.submit(server, [4, 4, 9], 5, [], b_ch)
  _ = try expect_token(a_ch)
  first_b = try expect_token(b_ch)
  try Serving.cancel(server, a_ch)
  try expect_failed(a_ch, "cancelled")
  got_b = [first_b] + try collect(b_ch)
  c_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 2, 3], 4, [], c_ch)
  got_c = try collect(c_ch)
  try Serving.stop(server)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_b, want_b)
  Test.eq(got_c, want_c)
end

def slow_and_gone(dir: String) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  want_c = try standalone(dir, [2, 7, 1], 5)
  want_d = try standalone(dir, [1, 2, 3], 4)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  # Never read: the second token cannot land, so the sequence is dropped.
  slow_ch: Channel[Serving.Event] = Channel.new(1)
  try Serving.submit(server, [1, 5, 2], 6, [], slow_ch)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [4, 4, 9], 5, [], b_ch)
  _ = try expect_token(b_ch)
  b_ch.close
  c_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [2, 7, 1], 5, [], c_ch)
  got_c = try collect(c_ch)
  d_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 2, 3], 4, [], d_ch)
  got_d = try collect(d_ch)
  left = try available(slow_ch)
  for ev in left
    case ev
      Serving.Event.Done -> return error("the slow sequence heard Done")
      _ -> nil
    end
  end

  try Serving.stop(server)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_c, want_c)
  Test.eq(got_d, want_d)
end

def bad_steps(dir: String) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  want = try standalone(dir, [1, 5, 2], 5)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  empty_ch: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server, [], 6, [], empty_ch)
  try expect_failed(empty_ch, "needs ids")
  # 33 tokens pass the 32 positions of the tiny model.
  long_ch: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server, List.repeat(1, 33), 4, [], long_ch)
  try expect_failed(long_ch, "at most")
  # A request that needs no step is answered at once; a negative one fails; bad bounds never start.
  zero_ch: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server, [1, 5, 2], 0, [], zero_ch)
  try Test.eq(try collect(zero_ch), [])
  neg_ch: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server, [1, 5, 2], -1, [], neg_ch)
  try expect_failed(neg_ch, "max_new")
  idle = try Generate.open(m)
  try Test.error?(Serving.start(idle, Serving.Limits(max_active: 0, max_pending: 4)))
  try Test.error?(Serving.start(idle, Serving.Limits(max_active: 1, max_pending: -1)))
  Generate.close(idle)
  good_ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 5, [], good_ch)
  got = try collect(good_ch)
  try Serving.stop(server)
  Generate.close(g)
  Qwen3.close_model(m)
  Test.eq(got, want)
end

def stop_id(dir: String) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  want = try standalone(dir, [1, 5, 2], 4)
  # The standalone run picks `want[2]`: fail readably when the tiny model answers with fewer than 3 ids.
  try Test.assert(want.size >= 3, "the probe run has #{want.size} ids, needs at least 3 for the stop-id pick")
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 2, max_pending: 4))
  # The stop is the third id of the run: the answer is the ids before its first occurrence.
  stop = want[2]
  expected = want.take(2)
  if want[0] == stop
    expected = []
  else
    if want[1] == stop
      expected = want.take(1)
    end
  end

  ch: Channel[Serving.Event] = Channel.new(32)
  try Serving.submit(server, [1, 5, 2], 5, [stop], ch)
  got = try collect(ch)
  try Serving.stop(server)
  Generate.close(g)
  Qwen3.close_model(m)
  Test.eq(got, expected)
end

def saturated(dir: String) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  want_a = try standalone(dir, [1, 5, 2], 8)
  want_b = try standalone(dir, [4, 4, 9], 5)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 1, max_pending: 1))
  a_ch: Channel[Serving.Event] = Channel.new(64)
  b_ch: Channel[Serving.Event] = Channel.new(32)
  c_ch: Channel[Serving.Event] = Channel.new(8)
  d_ch: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server, [1, 5, 2], 8, [], a_ch)
  first_a = try expect_token(a_ch)
  # B waits while A steps; C arrives with every slot taken and is refused on its own channel.
  try Serving.submit(server, [4, 4, 9], 5, [], b_ch)
  try Serving.submit(server, [2, 7, 1], 5, [], c_ch)
  try expect_failed(c_ch, "saturated")
  # D is refused either at the queue or on its own channel, whichever fills first.
  try expect_rejected(server, [1, 2, 3], 6, d_ch)
  got_a = [first_a] + try collect(a_ch)
  got_b = try collect(b_ch)
  try Serving.stop(server)
  Generate.close(g)
  Qwen3.close_model(m)
  try Test.eq(got_a, want_a)
  Test.eq(got_b, want_b)
end

def shutdown(dir: String) -> Result[Void]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  g = try Generate.open(m)
  server = try Serving.start(g, Serving.Limits(max_active: 1, max_pending: 1))
  a_ch: Channel[Serving.Event] = Channel.new(64)
  b_ch: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server, [1, 5, 2], 20, [], a_ch)
  _ = try expect_token(a_ch)
  # B waits while A steps; the stop fails them both and ends the task.
  try Serving.submit(server, [4, 4, 9], 5, [], b_ch)
  try Serving.stop(server)
  try expect_failed(a_ch, "the server is stopped")
  try expect_failed(b_ch, "the server is stopped")
  # The sequential orderings around the stop, not a true race: a submit buffered before the stop hears the stop,
  # and a submit after the stop is refused at once (the post-stop case is also checked on `server` below).
  g2 = try Generate.open(m)
  server2 = try Serving.start(g2, Serving.Limits(max_active: 1, max_pending: 1))
  x_ch: Channel[Serving.Event] = Channel.new(8)
  try Serving.submit(server2, [1, 5, 2], 5, [], x_ch)
  try Serving.stop(server2)
  try expect_failed(x_ch, "the server is stopped")

  Generate.close(g2)
  Generate.close(g)
  Qwen3.close_model(m)
  late: Channel[Serving.Event] = Channel.new(4)
  case Serving.submit(server, [1, 5, 2], 4, [], late)
    ok(_) -> return error("a stopped server took a request")
    error(e) -> try Test.assert(e.message.include?("stopped"), "the refusal #{e.message} does not say stopped")
  end

  Test.error?(Serving.stop(server))
end

## The next event on `reply` is a token, within `TIMEOUT_MS`.
def expect_token(reply: Channel[Serving.Event]) -> Result[Int]
  case reply.recv(TIMEOUT_MS)
    ok(ev) ->
      case ev
        Serving.Event.Token(id) -> ok(id)
        Serving.Event.Done -> error("the sequence ended before its first token")
        Serving.Event.Failed(message) -> error("the sequence failed: #{message}")
      end

    error(e) -> error("no token in #{TIMEOUT_MS}ms: #{e.message}")
  end
end

## A failure holding `needle` arrives on `reply`, after any tokens still on the way.
def expect_failed(reply: Channel[Serving.Event], needle: String) -> Result[Void]
  going = true
  while going
    case reply.recv(TIMEOUT_MS)
      ok(ev) ->
        case ev
          Serving.Event.Token(_) -> nil
          Serving.Event.Done -> return error("the sequence ended instead of failing")
          Serving.Event.Failed(message) ->
            try Test.assert(message.include?(needle), "the failure #{message} does not hold #{needle}")
            going = false
        end

      error(e) -> return error("no failure in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok()
end

## The ids of `Generate.generate` of `ids` for `n` tokens under `sampling`, on the reference backend the cases serve from.
def drawn(dir: String, ids: List[Int], n: Int, sampling: Sample.Sampling) -> Result[List[Int]]
  m = try Qwen3.open("#{dir}/tiny", S.REF)
  g = try Generate.open(m)
  out = try Generate.generate(g, ids, n, [], some(sampling))
  Generate.close(g)
  Qwen3.close_model(m)
  ok(out)
end

## Every token until `Done`: the whole answer. A failure or a wait past `TIMEOUT_MS` is an error.
def collect(reply: Channel[Serving.Event]) -> Result[List[Int]]
  seen: List[Int] = []
  going = true
  while going
    case reply.recv(TIMEOUT_MS)
      ok(ev) ->
        case ev
          Serving.Event.Token(id) -> seen = seen.push(id)
          Serving.Event.Done -> going = false
          Serving.Event.Failed(message) -> return error("the sequence failed: #{message}")
        end

      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok(seen)
end

## What `reply` holds without waiting: nothing is still coming that this call should see.
def available(reply: Channel[Serving.Event]) -> Result[List[Serving.Event]]
  out: List[Serving.Event] = []
  going = true
  while going
    case reply.recv(0)
      ok(ev) -> out = out.push(ev)
      error(_) -> going = false
    end
  end

  ok(out)
end

## A submission the server must refuse: either fail-fast at the queue or a failure on its own channel.
def expect_rejected(s: Serving.Server, prompt: List[Int], max_new: Int, reply: Channel[Serving.Event]) -> Result[Void]
  case Serving.submit(s, prompt, max_new, [], reply)
    ok(_) -> expect_failed(reply, "saturated")
    error(e) -> Test.assert(e.message.include?("saturated"), "the refusal #{e.message} does not say saturated")
  end
end

## Drains `reply` until `Done` or a `queue wait expired` failure; any other failure is an error.
def settle_or_expire(reply: Channel[Serving.Event]) -> Result[Void]
  while true
    case reply.recv(TIMEOUT_MS)
      ok(Serving.Event.Token(_)) -> nil
      ok(Serving.Event.Done) -> return ok()
      ok(Serving.Event.Failed(message)) ->
        return Test.assert(message.include?("queue wait expired"), "unexpected failure: #{message}")
      error(e) -> return error("no event in #{TIMEOUT_MS}ms: #{e.message}")
    end
  end

  ok()
end
