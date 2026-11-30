#!/usr/bin/env python3
"""Reads the memory in a title minidump: the MemoryList (stacks) and the
title-memory stream VIctory adds (crates/victory-hle/src/modules/dbghelp.rs).

  minidump-memory.py DUMP                  ranges held, the exception, registers
  minidump-memory.py DUMP ADDR [LEN]       qwords at ADDR (hex), LEN bytes (hex, default 0x100)
  minidump-memory.py DUMP writes [ADDR]    VIctory's last writes into title memory (those
                                           touching ADDR's 16 KiB block, with ADDR)
  minidump-memory.py DUMP pages [ADDR [LEN]]  every 64 KiB title page VIctory wrote over the
                                           run (those meeting [ADDR, ADDR+LEN), LEN default 1)
"""
import struct
import sys

STREAM = 0x56434D01
WRITES = 0x56434D02
PAGES = 0x56434D03
MAGIC = b"VICTORY-MEMORY\0\x01"
GPRS = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15".split()


def load(path):
    d = open(path, "rb").read()
    if d[:4] != b"MDMP":
        sys.exit(f"{path}: not a minidump")
    n, at = struct.unpack_from("<II", d, 8)
    streams = {}
    for i in range(n):
        kind, size, rva = struct.unpack_from("<III", d, at + 12 * i)
        streams.setdefault(kind, []).append((size, rva))
    mem = []  # (base, len, file offset)
    for size, rva in streams.get(5, []):  # MemoryList
        (count,) = struct.unpack_from("<I", d, rva)
        for i in range(count):
            base, length, off = struct.unpack_from("<QII", d, rva + 4 + 16 * i)
            mem.append((base, length, off, "stack"))
    for size, rva in streams.get(STREAM, []):
        if d[rva:rva + 16] != MAGIC:
            continue
        at, end = rva + 16, rva + size
        while at < end:
            base, length = struct.unpack_from("<QQ", d, at)
            mem.append((base, length, at + 16, "victory"))
            at += 16 + length
    return d, streams, sorted(mem)


def read(d, mem, addr, length):
    for base, n, off, _ in mem:
        if base <= addr < base + n:
            start = off + addr - base
            return d[start:start + min(length, base + n - addr)]
    return None


def writes(d, streams, addr):
    for size, rva in streams.get(WRITES, []):
        lines = d[rva:rva + size].decode(errors="replace").splitlines()
        now = int(lines[0].split()[-1], 16)
        rows = [line.split() for line in lines[1:]]
        if addr is not None:
            lo, hi = addr & ~0x3FFF, (addr & ~0x3FFF) + 0x4000
            rows = [r for r in rows if int(r[0], 16) < hi and int(r[0], 16) + int(r[1], 16) > lo]
        print(f"{len(rows)} writes{f' touching {lo:#x}+0x4000' if addr is not None else ''}")
        for at, n, us, site in rows[-200:]:
            ago = (now - int(us, 16)) / 1e6
            print(f"  {int(at, 16):#014x}+{int(n, 16):#x}  {ago:9.3f} s before the dump  {site}")
        return
    print("no writes stream in this dump")


def pages(d, streams, addr, length):
    for size, rva in streams.get(PAGES, []):
        lines = d[rva:rva + size].decode(errors="replace").splitlines()
        now = int(lines[0].split()[-1], 16)
        rows = [line.split() for line in lines[1:]]
        if addr is not None:
            rows = [r for r in rows if int(r[0], 16) < addr + length and int(r[1], 16) > addr]
        span = f" meeting {addr:#x}+{length:#x}" if addr is not None else ""
        print(f"{len(rows)} runs of pages we wrote{span}")
        for lo, hi, first, last, count, site in rows:
            print(f"  {int(lo, 16):#014x}-{int(hi, 16):#014x}  {int(count, 16):7d} writes, "
                  f"first {(now - int(first, 16)) / 1e6:9.3f} s, last {(now - int(last, 16)) / 1e6:9.3f} s "
                  f"before the dump  {site}")
        return
    print("no pages stream in this dump")


def main():
    d, streams, mem = load(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "pages":
        addr = int(sys.argv[3], 16) if len(sys.argv) > 3 else None
        pages(d, streams, addr, int(sys.argv[4], 16) if len(sys.argv) > 4 else 1)
        return
    if len(sys.argv) > 2 and sys.argv[2] == "writes":
        writes(d, streams, int(sys.argv[3], 16) if len(sys.argv) > 3 else None)
        return
    if len(sys.argv) > 2:
        addr = int(sys.argv[2], 16)
        length = int(sys.argv[3], 16) if len(sys.argv) > 3 else 0x100
        b = read(d, mem, addr, length)
        if b is None:
            sys.exit(f"{addr:#x} is not in the dump")
        for i in range(0, len(b) - 7, 16):
            q = struct.unpack_from("<%dQ" % (min(16, len(b) - i) // 8), b, i)
            print(f"{addr + i:#014x}: " + " ".join(f"{x:016x}" for x in q))
        return
    for kind in ("stack", "victory"):
        runs = [m for m in mem if m[3] == kind]
        print(f"{kind}: {len(runs)} ranges, {sum(m[1] for m in runs)} bytes")
    if 6 in streams:
        size, rva = streams[6][0]
        (tid,) = struct.unpack_from("<I", d, rva)
        code, _, _, addr = struct.unpack_from("<IIQQ", d, rva + 8)
        csize, crva = struct.unpack_from("<II", d, rva + 8 + 152)
        regs = struct.unpack_from("<16Q", d, crva + 0x78)
        print(f"exception {code:#x} at {addr:#x}, thread {tid}")
        for name, value in zip(GPRS, regs):
            held = "held" if read(d, mem, value, 8) else ""
            print(f"  {name:>3} {value:#018x} {held}")
    for base, n, _, kind in mem:
        if kind == "victory":
            print(f"  {base:#x}+{n:#x}")


if __name__ == "__main__":
    main()
