"""Open the raw Kaggle files, reading .7z archives directly so they need not be unpacked.

Python has no built-in 7z reader, but each KKBox archive holds one file compressed as a
single LZMA2 stream, which the standard lzma module can decode.
"""
import io
import lzma
import struct
import zlib
from pathlib import Path


class UnsupportedArchive(Exception):
    pass


def _read_number(buf, pos):
    """Decode 7z's variable-length integer."""
    first, pos, mask, value = buf[pos], pos + 1, 0x80, 0
    for i in range(8):
        if not first & mask:
            return value | ((first & (mask - 1)) << (8 * i)), pos
        value |= buf[pos] << (8 * i)
        pos += 1
        mask >>= 1
    return value, pos


def _read_layout(f):
    """Return (data offset, packed size, dictionary size, unpacked size, checksum)."""
    start = f.read(32)
    if start[:6] != b"7z\xbc\xaf\x27\x1c":
        raise UnsupportedArchive("not a 7z file")
    offset, size = struct.unpack("<QQ", start[12:28])
    f.seek(32 + offset)
    h = f.read(size)
    try:
        if h[:3] != b"\x01\x04\x06":
            raise ValueError
        pack_pos, p = _read_number(h, 3)
        streams, p = _read_number(h, p)
        if streams != 1 or h[p] != 0x09:
            raise ValueError
        packed, p = _read_number(h, p + 1)
        # One folder, one coder, LZMA2, one property byte (the dictionary size).
        if h[p : p + 9] != bytes.fromhex("00070b010001212101"):
            raise ValueError
        d = h[p + 9]
        if h[p + 10] != 0x0C:
            raise ValueError
        unpacked, p = _read_number(h, p + 11)
        if h[p : p + 4] != b"\x00\x08\x0a\x01":
            raise ValueError
        crc = struct.unpack("<I", h[p + 4 : p + 8])[0]
    except (ValueError, IndexError, struct.error):
        raise UnsupportedArchive("unexpected 7z layout") from None
    return 32 + pack_pos, packed, (2 | (d & 1)) << (d // 2 + 11), unpacked, crc


class SevenZipStream(io.RawIOBase):
    """Read the single file inside a .7z as a stream, checking its checksum at the end."""

    def __init__(self, path):
        self._f = open(path, "rb")
        try:
            offset, self._left, dict_size, self.size, self._crc_expected = _read_layout(self._f)
        except UnsupportedArchive:
            self._f.close()
            raise
        self._f.seek(offset)
        self._dec = lzma.LZMADecompressor(
            lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": dict_size}]
        )
        self._crc = 0
        self.bytes_read = 0
        self.verified = False

    def readable(self):
        return True

    def readinto(self, out):
        data = b""
        while not data and not self._dec.eof:
            block = b""
            if self._dec.needs_input:
                block = self._f.read(min(1 << 20, self._left))
                self._left -= len(block)
                if not block:
                    raise EOFError("the .7z file ends early; it may be damaged")
            data = self._dec.decompress(block, max_length=len(out))
        out[: len(data)] = data
        self._crc = zlib.crc32(data, self._crc)
        self.bytes_read += len(data)
        if not data and not self.verified:
            if self.bytes_read != self.size or self._crc != self._crc_expected:
                raise OSError("checksum mismatch; the .7z file may be damaged")
            self.verified = True
        return len(data)

    def close(self):
        if not self.closed:
            self._f.close()
        super().close()


class PlainStream(io.FileIO):
    """An unpacked CSV with the same progress attributes as SevenZipStream."""

    verified = False  # there is no stored checksum to compare with

    def __init__(self, path):
        super().__init__(path)
        self.size = Path(path).stat().st_size
        self.bytes_read = 0

    def readinto(self, out):
        n = super().readinto(out)
        self.bytes_read += n
        return n


def open_raw(raw_dir, name):
    """Open raw_dir/name, preferring the compressed copy because it carries a checksum."""
    archive, plain = Path(raw_dir) / f"{name}.7z", Path(raw_dir) / name
    if archive.exists():
        try:
            return SevenZipStream(archive)
        except UnsupportedArchive:
            if not plain.exists():
                raise SystemExit(f"Can't read {archive.name} directly. Extract it into {raw_dir}.")
    if plain.exists():
        return PlainStream(plain)
    raise SystemExit(f"Missing file: put {name} or {name}.7z in {raw_dir}")
