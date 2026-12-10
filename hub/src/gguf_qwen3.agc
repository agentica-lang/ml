## The tensor names of `qwen3` and `qwen3moe` GGUF files (`hub/DESIGN.md`): the tables from the names of the file to
## those of Hugging Face's checkpoint, and the way back for one tensor. Plain names in and out: it reads no file, and
## `gguf.agc` (the format) uses it for `Gguf.shard` and `Gguf.gguf_name`. A later architecture's table goes beside it.

## The GGUF names of one `qwen3` or `qwen3moe` block and of the rest, to the names of Hugging Face's checkpoint. The
## experts of a `qwen3moe` block are stacked in one tensor per projection, which has no Hugging Face name (they store
## one tensor per expert): `mlp.experts.gate_proj.weight` is the stack of all of them.
BLOCK_NAMES = {
  "attn_norm.weight": "input_layernorm.weight",
  "attn_q.weight": "self_attn.q_proj.weight",
  "attn_k.weight": "self_attn.k_proj.weight",
  "attn_v.weight": "self_attn.v_proj.weight",
  "attn_output.weight": "self_attn.o_proj.weight",
  "attn_q_norm.weight": "self_attn.q_norm.weight",
  "attn_k_norm.weight": "self_attn.k_norm.weight",
  "ffn_norm.weight": "post_attention_layernorm.weight",
  "ffn_gate.weight": "mlp.gate_proj.weight",
  "ffn_up.weight": "mlp.up_proj.weight",
  "ffn_down.weight": "mlp.down_proj.weight",
  "ffn_gate_inp.weight": "mlp.gate.weight",
  "ffn_gate_exps.weight": "mlp.experts.gate_proj.weight",
  "ffn_up_exps.weight": "mlp.experts.up_proj.weight",
  "ffn_down_exps.weight": "mlp.experts.down_proj.weight",
}
TOP_NAMES = {
  "token_embd.weight": "model.embed_tokens.weight",
  "output_norm.weight": "model.norm.weight",
  "output.weight": "lm_head.weight",
}

## The Hugging Face name of the GGUF tensor `name`: the name itself when no table has it.
def hf_name(name: String) -> String
  return TOP_NAMES[name] if TOP_NAMES.key?(name)
  parts = name.split(".")
  if parts.size > 2 and parts[0] == "blk"
    rest = parts.drop(2).join(".")
    return "model.layers.#{parts[1]}.#{BLOCK_NAMES[rest]}" if BLOCK_NAMES.key?(rest)
  end

  name
end

## The GGUF name of the Hugging Face tensor `name` of a `qwen3` or `qwen3moe` model
## (`model.layers.0.self_attn.q_proj.weight` is `blk.0.attn_q.weight`): the other way of `Gguf.shard`. A name that has
## no GGUF one is an error.
def gguf_name(name: String) -> Result[String]
  for top in TOP_NAMES.keys
    return ok(top) if TOP_NAMES[top] == name
  end

  parts = name.split(".")
  if parts.size > 3 and parts[0] == "model" and parts[1] == "layers"
    case parts[2].to_i
      ok(n) ->
        if n < 0 or "#{n}" != parts[2]
          return error("the layer #{parts[2]} of #{name} is not a number without a sign or leading zeros")
        end

      error(_) -> return error("the layer #{parts[2]} of #{name} is not a number")
    end

    rest = parts.drop(3).join(".")
    for block in BLOCK_NAMES.keys
      return ok("blk.#{parts[2]}.#{block}") if BLOCK_NAMES[block] == rest
    end
  end

  error("the tensor #{name} has no GGUF name here (only qwen3 and qwen3moe)")
end
