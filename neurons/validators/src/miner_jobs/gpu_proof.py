"""One card's side of the GPU work proof, run on the executor by GpuProofCheck (`python -I -c`, one process per card).

Standard library only. It reads one JSON request per line and answers with one JSON line, followed by `size` raw bytes
when the answer has a payload. For each piece of work it first sends only `root`, the SHA-256 of a list that fixes the
whole result (a digest per matrix row, a digest per read of the memory). The validator picks what it checks after that, and
the list and the picked rows or reads go out on its next request. The process ends when stdin closes, also in the middle
of a piece of work: that is how the validator gives the card back when a rental starts.
"""

import hashlib
import json
import os
import queue
import signal
import sys
import threading
from ctypes import CDLL, POINTER, byref, c_char_p, c_double, c_int, c_ulonglong, c_void_p, create_string_buffer

LIBRARY = "/usr/lib/libdmcompverify.so"
# of the card's free memory; the rest is for the read's own buffers
VRAM_FRACTION = 0.9
# a little more than the validator gives a card; a lost connection may never close stdin
MAX_SECONDS = 100


def reply(payload=b"", **answer):
    sys.stdout.buffer.write(json.dumps({**answer, "size": len(payload)}).encode() + b"\n" + payload)
    sys.stdout.buffer.flush()


class Card:
    def __init__(self):
        lib = self.lib = CDLL(LIBRARY)
        if not hasattr(lib, "fp16ProofRun"):
            raise RuntimeError("library")
        lib.fp16ProofRun.argtypes = [
            c_ulonglong, c_int, c_int, c_int, c_char_p, POINTER(c_double), POINTER(c_void_p),
        ]  # fmt: skip
        lib.fp16ProofRow.argtypes = [c_void_p, c_int, c_char_p]
        lib.fp16ProofEnd.argtypes = [c_void_p]
        lib.vramScanFill.argtypes = [c_ulonglong, c_double, c_ulonglong, POINTER(c_ulonglong), POINTER(c_void_p)]
        lib.vramScanSums.argtypes = [c_void_p, c_ulonglong, c_char_p, POINTER(c_double)]
        self.product, self.n, self.scan, self.blocks = c_void_p(), 0, c_void_p(), 0
        self.list, self.passes = b"", []

    def _done(self, rc):
        if rc:
            raise RuntimeError(f"rc {rc}")

    def _commit(self, digests, ms):
        self.list = digests
        reply(ok=True, root=hashlib.sha256(digests).hexdigest(), card_ms=ms)

    def work(self, seed, n, k, rounds):
        self.lib.fp16ProofEnd(self.product)
        self.product, self.n = c_void_p(), n
        digests, ms = create_string_buffer(32 * n), c_double()
        self._done(self.lib.fp16ProofRun(seed, n, k, rounds, digests, byref(ms), byref(self.product)))
        self._commit(digests.raw, ms.value)

    def rows(self, rows):
        out = [self.list]
        for row in rows:
            buffer = create_string_buffer(4 * self.n)
            self._done(self.lib.fp16ProofRow(self.product, row, buffer))
            out.append(buffer.raw)
        reply(b"".join(out), ok=True)

    def fill(self, seed):
        blocks = c_ulonglong()
        self._done(self.lib.vramScanFill(seed, VRAM_FRACTION, 0, byref(blocks), byref(self.scan)))
        self.blocks = blocks.value
        reply(ok=True, blocks=self.blocks)

    def read(self, nonce, passes):
        """Each read's nonce comes from the digest of the read before, so the reads run one after the other."""
        self.passes, digests, total = [], [], 0.0
        for _ in range(passes):
            sums, ms = create_string_buffer(8 * self.blocks), c_double()
            self._done(self.lib.vramScanSums(self.scan, nonce, sums, byref(ms)))
            self.passes.append(sums.raw)
            digests.append(hashlib.sha256(self.passes[-1]).digest())
            nonce, total = int.from_bytes(digests[-1][:8], "little"), total + ms.value
        self._commit(b"".join(digests), total)

    def sums(self, picks):
        reply(self.list + b"".join(self.passes[i] for i in picks), ok=True)

    def hello(self):
        reply(ok=True)


def listen(requests):
    for line in iter(sys.stdin.readline, ""):
        requests.put(line)
    os._exit(0)  # the main thread can be inside a CUDA call


def main():
    signal.alarm(MAX_SECONDS)  # the default action ends the process, whatever it is doing
    card, requests = None, queue.Queue()
    threading.Thread(target=listen, args=(requests,), daemon=True).start()
    while True:
        line = requests.get()
        try:
            request = json.loads(line)
            card = card or Card()
            getattr(card, request.pop("op"))(**request)
        except Exception as exc:  # noqa: BLE001 - the validator logs it
            reply(ok=False, error=str(exc)[:200])


main()
