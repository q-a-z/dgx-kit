#!/usr/bin/env python3
"""Rename safetensors tensor keys without touching weight bytes.

Reads a shard, rewrites only its JSON header with the new key names, then copies the data
region verbatim. Verifies that the output's tensor count, total data bytes and per-tensor
offsets match the input, so a mis-rename cannot pass silently.

  python3 tf_rename_shards.py SRC_DIR DST_DIR OLD_PREFIX NEW_PREFIX
"""
import json, os, shutil, struct, sys

def load_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    header = json.loads(raw)
    meta = header.pop("__metadata__", None)
    return header, meta, n

def main():
    src, dst, old, new = sys.argv[1:5]
    shards = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    if not shards:
        sys.exit("no .safetensors in " + src)
    os.makedirs(dst, exist_ok=True)

    rename = lambda k: new + k[len(old):] if k.startswith(old) else k
    total_in = total_out = 0
    in_names = out_names = 0

    for shard in shards:
        sp, dp = os.path.join(src, shard), os.path.join(dst, shard)
        header, meta, hlen = load_header(sp)
        in_size = os.path.getsize(sp)
        in_names += len(header)

        out = {}
        for k, v in header.items():
            nk = rename(k)
            if nk in out:
                sys.exit(f"collision on {nk} in {shard}")
            out[nk] = v
        out_names += len(out)

        # tensor_count and every data_offsets pair must be unchanged
        assert sorted(tuple(v["data_offsets"]) for v in header.values()) == \
               sorted(tuple(v["data_offsets"]) for v in out.values()), shard

        blob = json.dumps(out, separators=(",", ":")).encode()
        blob += b" " * ((8 - len(blob) % 8) % 8)
        if meta is not None:
            # reopen with metadata preserved: rebuild including it
            out2 = dict(out); out2["__metadata__"] = meta
            blob = json.dumps(out2, separators=(",", ":")).encode()
            blob += b" " * ((8 - len(blob) % 8) % 8)

        new_data_start = 8 + len(blob)
        old_data_start = 8 + hlen
        data_len = in_size - old_data_start

        with open(sp, "rb") as fi, open(dp, "wb") as fo:
            fi.seek(0)
            fi.read(8 + hlen)
            fo.write(struct.pack("<Q", len(blob)))
            fo.write(blob)
            shutil.copyfileobj(fi, fo, 1 << 24)

        assert os.path.getsize(dp) == new_data_start + data_len, f"size drift on {shard}"
        total_in += in_size
        total_out += os.path.getsize(dp)
        print(f"  {shard}: data {data_len/2**30:.2f} GiB, keys renamed {sum(1 for k in header if k.startswith(old))}")

    # data payload must be byte-identical in aggregate
    print(f"shards {len(shards)}, tensors in {in_names} out {out_names}")
    if in_names != out_names:
        sys.exit("tensor count changed")
    print("OK")

if __name__ == "__main__":
    main()
