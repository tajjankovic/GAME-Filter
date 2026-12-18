"""Bounded ZIP-member validation, including recoverable interrupted responses.

No extracted files are written. A completed member's compressed byte range is
indexed in the original response, with CRC32 and uncompressed SHA256. A partial
response is NOT represented as a complete ZIP. Supports stored/deflated local
entries and the data descriptors emitted by the ESA service; rejects encryption,
unknown methods and unsupported structures rather than guessing.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import PurePosixPath
import hashlib
import struct
import zipfile
import zlib

MIB = 1024**2


def safe_name(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe ZIP name')


def validate_fits(payload, expected):
    # Reuse the established per-source checks, one FITS file at a time.
    import dr4_download08 as d
    with d.fits.open(BytesIO(payload), memmap=False) as hdus:
        ids = {str(d.exact_id(h.header['SOURCEID'])) for h in hdus
               if isinstance(h, (d.fits.BinTableHDU, d.fits.TableHDU))}
    if len(ids) != 1 or not ids <= expected:
        raise ValueError('Unexpected/mixed source IDs in epoch product')
    sid = ids.pop()
    scratch = BytesIO()
    with zipfile.ZipFile(scratch, 'w', compression=zipfile.ZIP_STORED) as z:
        z.writestr('epoch.fits', payload)
    scratch.seek(0)
    return sid, d.validate_epoch_zip(scratch, sid)


class MemberStream:
    """Feed small raw ZIP chunks; callback is called only after member CRC passes."""
    def __init__(self, callback, *, member_limit=64*MIB, total_limit=4*1024**3,
                 max_members=6000):
        self.callback = callback
        self.member_limit, self.total_limit = member_limit, total_limit
        self.max_members = max_members
        self.buffer = b''
        self.offset = 0
        self.state = 'header'
        self.members = []
        self.total = 0

    def take(self, n):
        part, self.buffer = self.buffer[:n], self.buffer[n:]
        self.offset += n
        return part

    def expanded(self, data):
        self.payload.extend(data)
        self.total += len(data)
        if len(self.payload) > self.member_limit or self.total > self.total_limit:
            raise ValueError('ZIP expansion limit')

    def feed(self, chunk):
        if self.state == 'central':
            return  # Central directory is independently checked by finish().
        self.buffer += chunk
        while True:
            if self.state == 'header':
                if len(self.buffer) < 4:
                    return
                if self.buffer[:4] in (b'PK\x01\x02', b'PK\x05\x06', b'PK\x06\x06'):
                    self.state = 'central'; self.buffer = b''; return
                if self.buffer[:4] != b'PK\x03\x04':
                    raise ValueError('Invalid ZIP local signature')
                if len(self.buffer) < 30:
                    return
                _, version, flags, method, _, _, crc, packed, size, names, extras = struct.unpack('<4s5H3I2H', self.buffer[:30])
                if len(self.buffer) < 30 + names + extras:
                    return
                start = self.offset
                self.take(30)
                name = self.take(names).decode('utf8' if flags & 2048 else 'cp437')
                safe_name(name)
                extra = self.take(extras)
                zip64 = size == 0xffffffff or packed == 0xffffffff
                if zip64:
                    fields = {}
                    while extra:
                        if len(extra) < 4: raise ValueError('Invalid ZIP extra')
                        tag, n = struct.unpack('<HH', extra[:4])
                        if len(extra) < n+4: raise ValueError('Truncated ZIP extra')
                        fields[tag] = extra[4:4+n]; extra = extra[4+n:]
                    raw = fields.get(1, b'')
                    if size == 0xffffffff:
                        if len(raw) < 8: raise ValueError('Missing Zip64 size')
                        size, = struct.unpack('<Q', raw[:8]); raw = raw[8:]
                    if packed == 0xffffffff:
                        if len(raw) < 8: raise ValueError('Missing Zip64 compressed size')
                        packed, = struct.unpack('<Q', raw[:8])
                if flags & (1 | 64) or method not in (0, 8) or len(self.members) >= self.max_members:
                    raise ValueError('Unsupported ZIP entry')
                if method == 0 and flags & 8:
                    raise ValueError('Stored streaming descriptor unsupported')
                if size > self.member_limit and not flags & 8:
                    raise ValueError('ZIP member expansion limit')
                self.entry = dict(name=name, header_offset=start, data_offset=self.offset,
                                  method=method, zip64=zip64)
                self.flags, self.crc, self.packed, self.size = flags, crc, packed, size
                self.payload = bytearray()
                self.compressed = 0
                self.decoder = zlib.decompressobj(-15) if method == 8 else None
                self.state = 'data'
            elif self.state == 'data':
                if self.decoder is None:
                    n = min(len(self.buffer), self.packed-self.compressed)
                    self.expanded(self.take(n)); self.compressed += n
                    if self.compressed < self.packed: return
                else:
                    if not self.buffer: return
                    # Restrict output even for a highly compressed malicious entry.
                    data = self.decoder.decompress(self.buffer, self.member_limit-len(self.payload)+1)
                    used = len(self.buffer)-len(self.decoder.unused_data or self.decoder.unconsumed_tail)
                    self.take(used); self.compressed += used; self.expanded(data)
                    if not self.decoder.eof:
                        if self.decoder.unconsumed_tail:
                            raise ValueError('ZIP expansion limit')
                        return
                self.state = 'descriptor' if self.flags & 8 else 'commit'
            elif self.state == 'descriptor':
                if len(self.buffer) < 4: return
                signature = self.buffer[:4] == b'PK\x07\x08'
                width = 20 if self.entry['zip64'] else 12
                n = width + (4 if signature else 0)
                if len(self.buffer) < n: return
                if signature: self.take(4)
                self.crc, self.packed, self.size = struct.unpack('<IQQ' if self.entry['zip64'] else '<III', self.take(width))
                self.state = 'commit'
            elif self.state == 'commit':
                if self.compressed != self.packed or len(self.payload) != self.size or zlib.crc32(self.payload) != self.crc:
                    raise ValueError('ZIP member CRC/size mismatch')
                row = dict(self.entry, compressed_size=self.compressed,
                           uncompressed_size=len(self.payload), crc32=self.crc,
                           sha256=hashlib.sha256(self.payload).hexdigest())
                self.callback(row, bytes(self.payload))
                self.members.append(row)
                self.payload = bytearray(); self.state = 'header'

    def finish(self, path):
        if self.state != 'central' or not self.members:
            raise ValueError('Incomplete ZIP container')
        with zipfile.ZipFile(path) as z:
            info = z.infolist()
            if len(info) != len(self.members): raise ValueError('ZIP directory count mismatch')
            for entry, row in zip(info, self.members):
                if (entry.filename, entry.header_offset, entry.CRC, entry.compress_size, entry.file_size, entry.compress_type) != (
                    row['name'], row['header_offset'], row['crc32'], row['compressed_size'], row['uncompressed_size'], row['method']):
                    raise ValueError('ZIP directory mismatch')


def read_member(path, row, limit=64*MIB):
    """Read an indexed CRC-validated FITS from a complete OR partial raw response."""
    if not (0 <= row['uncompressed_size'] <= limit and 0 <= row['compressed_size'] <= limit):
        raise ValueError('Indexed member size limit')
    with open(path, 'rb') as stream:
        stream.seek(row['data_offset']); packed = stream.read(row['compressed_size'])
    if len(packed) != row['compressed_size']: raise ValueError('Truncated indexed member')
    if row['method'] == 8:
        decoder = zlib.decompressobj(-15)
        payload = decoder.decompress(packed, limit+1)
        if not decoder.eof or decoder.unused_data: raise ValueError('Indexed deflate stream invalid')
    elif row['method'] == 0:
        payload = packed
    else: raise ValueError('Indexed ZIP method unsupported')
    if len(payload) != row['uncompressed_size'] or zlib.crc32(payload) != row['crc32'] or hashlib.sha256(payload).hexdigest() != row['sha256']:
        raise ValueError('Indexed member checksum mismatch')
    return payload
