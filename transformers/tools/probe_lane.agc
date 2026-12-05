import Generate from "../src/generate"
import Qwen3 from "../src/qwen3"
import Tensor from "pkg/tensor/tensor"
import Xla from "pkg/tensor/xla"

def main() -> Void
  case run()
    ok(_) -> nil
    error(e) ->
      puts("probe: #{e.message}")
      System.exit(1)
  end
end

private

def run() -> Result[Void]
  backend = Tensor.Backend.Xla(Tensor.xla_device())
  p = try Process.spawn_captured("python3", ["-I", "test/qwen_peer.py"])
  out = try Process.output(p, 30000)
  _ = try Process.wait(p, 30000)
  dir = out.stdout.strip.split("\n").last
  m = try Qwen3.open("#{dir}/roomy", backend)
  g = try Generate.open(m)
  width = 4
  n = 200
  for pass in 0...2
    slots = try Generate.open_slots(width, 256)
    ids: List[Int] = []
    for i in 0...width
      first = try Generate.step(g, Generate.start(), [1, 2, 3, 4, 5, 6, 7, 8])
      slots = try Generate.fill_slot(g, slots, i, first.cache)
      ids = ids.push(first.id)
    end

    before = Xla.stats()
    t = Time.monotonic_ns
    s = slots
    cur = ids
    for _ in 0...n
      b = try Generate.step_slots(g, s, (0...width).map { |r| Generate.SlotRow(slot: r, id: cur[r]) })
      s = b.slots
      cur = b.ids
    end

    took = Time.monotonic_ns - t
    puts("pass=#{pass} step_slots us/round=#{took / 1000 / n} stats=#{Xla.stats()}  d=#{(0...7).map { |i| Xla.stats()[i] - before[i] }}")
    Generate.close_slots(s)

    for depth in [1, 2]
      slots = try Generate.open_slots(width, 256)
      ids = []
      for i in 0...width
        first = try Generate.step(g, Generate.start(), [1, 2, 3, 4, 5, 6, 7, 8])
        slots = try Generate.fill_slot(g, slots, i, first.cache)
        ids = ids.push(first.id)
      end

      rows = (0...width).map { |i| Generate.LaneRow(slot: i, id: ids[i], steps: n + 10) }
      before = Xla.stats()
      lane = try Generate.slot_lane_open(g, slots, rows, depth)
      t = Time.monotonic_ns
      for _ in 0...n
        pulled = try Generate.slot_lane_next(lane)
        lane = pulled.lane
      end

      took = Time.monotonic_ns - t
      puts("pass=#{pass} lane depth=#{depth} us/round=#{took / 1000 / n} d=#{(0...7).map { |i| Xla.stats()[i] - before[i] }}")
      Generate.slot_lane_close(lane)
    end
  end

  ok()
end
