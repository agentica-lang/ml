import Fp8 from "xla_fp8_greedy"

def test_qwen3_fp8_greedy_ids_on_xla_cpu() -> Result[Void] = Fp8.compare()
