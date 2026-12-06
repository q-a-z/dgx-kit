"""Read-only bridge for the pinned Velo build's unexported decode-step counter.

No ptrace attach, signals, process writes, token text, or GPU calls. Only an
8-byte AtomicU64 is read. Unknown images/binaries are deliberately unsupported.
See docs/operations/velo-live-decode.md for the source contract and limitations.
"""
from __future__ import annotations

import json

IMAGE = "sha256:2f24c29cdb01e0e8348cb9817ea0669fdf2063fa1352734d0ae575bef27927c8"

# Executed in the model's PID namespace. Root + SYS_PTRACE are required by
# Linux for a read-only /proc/1/mem open; the model's own capabilities stay intact.
COUNTER_SCRIPT = r'''
import json, os, struct
with open('/proc/1/exe', 'rb') as exe:
    header = exe.read(64)
    if header[:6] != b'\x7fELF\x02\x01' or struct.unpack_from('<H', header, 18)[0] != 183:
        raise RuntimeError('unsupported ELF')
    phoff = struct.unpack_from('<Q', header, 32)[0]
    phsize, phnum = struct.unpack_from('<HH', header, 54)
    build_id = None
    for i in range(phnum):
        exe.seek(phoff + i * phsize)
        ph = exe.read(phsize)
        if struct.unpack_from('<I', ph)[0] != 4:  # PT_NOTE
            continue
        offset, size = struct.unpack_from('<Q', ph, 8)[0], struct.unpack_from('<Q', ph, 32)[0]
        if size >= 1048576:
            raise RuntimeError('invalid ELF notes')
        exe.seek(offset)
        notes = exe.read(size)
        pos = 0
        while pos + 12 <= len(notes):
            namesz, descsz, kind = struct.unpack_from('<III', notes, pos)
            pos += 12
            name = notes[pos:pos + namesz]
            pos += (namesz + 3) & ~3
            desc = notes[pos:pos + descsz]
            pos += (descsz + 3) & ~3
            if name == b'GNU\0' and kind == 3:
                build_id = desc.hex()
    if build_id != '80a6c48b3f9f426917bb8c4173e112af8224be1a':
        raise RuntimeError('unsupported Velo build')
path = os.readlink('/proc/1/exe')
with open('/proc/1/maps') as maps:
    rows = [line.split(maxsplit=5) for line in maps]
base = next(int(row[0].split('-')[0], 16) for row in rows
            if len(row) == 6 and row[5].strip() == path and int(row[2], 16) == 0)
address = base + 0xb1bd260  # lane_wide::TOKEN_CTR, verified from this build's nm table
if not any('r' in row[1] and int(row[0].split('-')[0],16) <= address
           and address + 8 <= int(row[0].split('-')[1],16) for row in rows):
    raise RuntimeError('counter outside readable mapping')
with open('/proc/1/stat') as stat:
    epoch = stat.read().rsplit(')', 1)[1].split()[19]
fd = os.open('/proc/1/mem', os.O_RDONLY)
try:
    value = struct.unpack('<Q', os.pread(fd, 8, address))[0]
finally:
    os.close(fd)
print(json.dumps([epoch, value]))
'''


class VeloLiveCounter:
    def __init__(self, runner, name: str, port: int):
        self.runner, self.name, self.port = runner, name, port

    def __call__(self) -> tuple[str, int] | None:
        container = self.runner.docker.containers.get("dgxkit-" + self.name)
        labels = container.labels
        if (container.attrs.get("Image") != IMAGE or container.status != "running"
                or labels.get("dgxkit.model") != self.name
                or labels.get("dgxkit.engine") != "velogb10"
                or labels.get("dgxkit.port") != str(self.port)):
            return None
        result = container.exec_run(["python3", "-c", COUNTER_SCRIPT], user="0", privileged=True)
        if result.exit_code:
            return None
        epoch, count = json.loads(result.output)
        if not isinstance(epoch, str) or type(count) is not int or count < 0:
            return None
        return container.id + ":" + epoch, count
