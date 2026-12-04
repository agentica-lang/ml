## Reading a byte range of a file in Agentica, for the reference backend and for
## the native backends when `TENSOR_LOAD=agentica` (`tensor/DESIGN.md` §4).

## Whether `Tensor.from_file` reads the ranges for the native backends:
## `TENSOR_LOAD=agentica` in the environment. Anything else, or nothing, leaves
## the native `pread`.
def agentica_read?() -> Bool = System.env("TENSOR_LOAD").unwrap_or("") == "agentica"

## `length` bytes at `offset` of `path`: an `error` for a file that is too short.
def read_range(path: String, offset: Int, length: Int) -> Result[Bytes]
  return error("from_file: the offset is #{offset}, not 0 or more") if offset < 0
  size = (try File.stat(path)).size_bytes
  if offset + length > size
    return error("#{path} has #{size} bytes: the range of #{length} bytes at #{offset} ends past them")
  end

  File.open(path) do |f|
    try File.seek(f, offset)
    read_exact(f, path, length)
  end
end

## Reads the rows `ids` (each `row_bytes` bytes, starting at byte `offset` of `path`) into one `Bytes` buffer.
## Checks `offset`, `row_bytes`, `rows` (when given) and every `id` against the file size before reading.
def read_rows(path: String, offset: Int, row_bytes: Int, ids: List[Int], rows: Optional[Int] = none) -> Result[Bytes]
  return error("rows_from_file: the offset is #{offset}, not 0 or more") if offset < 0
  return error("rows_from_file: row_bytes is #{row_bytes}, not positive") if row_bytes <= 0
  size = (try File.stat(path)).size_bytes
  return error("#{path} has #{size} bytes: offset #{offset} is past them") if offset > size
  case rows
    some(n) ->
      return error("rows_from_file: rows is #{n}, not 0 or more") if n < 0
      if n > 0 and row_bytes > (9223372036854775807 - offset) / n
        return error("rows_from_file: #{n} rows of #{row_bytes} bytes at #{offset} reach past what an Int counts")
      end

      if offset + n * row_bytes > size
        return error("#{path} has #{size} bytes: #{n} rows of #{row_bytes} bytes at #{offset} end past them")
      end

    none -> nil
  end

  if row_bytes > 9223372036854775807 - offset
    return error("rows_from_file: row of #{row_bytes} bytes at #{offset} reaches past what an Int counts")
  end

  for id in ids
    return error("rows_from_file: row id #{id} is out of range") if id < 0
    case rows
      some(n) -> return error("rows_from_file: row id #{id} is out of range for #{n} rows") if id >= n
      none -> nil
    end

    if id > (9223372036854775807 - offset - row_bytes) / row_bytes
      return error("rows_from_file: row id #{id} at #{offset} reaches past what an Int counts")
    end

    if offset + (id + 1) * row_bytes > size
      return error("#{path} has #{size} bytes: row id #{id} at #{offset} ends past them")
    end
  end

  return ok(Bytes.from_list([]).unwrap!) if ids.empty?
  File.open(path) do |f|
    parts: List[Bytes] = []
    for id in ids
      try File.seek(f, offset + id * row_bytes)
      parts = parts.push(try read_exact(f, path, row_bytes))
    end

    ok(Bytes.concat(parts))
  end
end

private

## The bytes read at a time.
CHUNK = 1048576

def read_exact(f: File.Handle, path: String, length: Int) -> Result[Bytes]
  parts: List[Bytes] = []
  left = length
  while left > 0
    chunk = try File.read_bytes(f, [left, CHUNK].min.unwrap!)
    return error("#{path} ended while it was read") if chunk.empty?
    parts = parts.push(chunk)
    left = left - chunk.size
  end

  ok(Bytes.concat(parts))
end
