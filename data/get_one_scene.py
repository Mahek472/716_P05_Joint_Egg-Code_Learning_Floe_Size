"""Download one scene from an AI4Arctic raw zip on Figshare without downloading the whole zip."""
import io, os, sys, time, zlib, struct, zipfile, argparse, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = 'https://ndownloader.figshare.com/files/{}'
UA = {'User-Agent': 'python-urllib (ai4arctic one-scene fetch)'}


def get_range(url, a, b, timeout=120):
    """Bytes a..b (inclusive) of the file at url."""
    req = urllib.request.Request(url, headers={**UA, 'Range': f'bytes={a}-{b}'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def remote_size(url):
    req = urllib.request.Request(url, headers={**UA, 'Range': 'bytes=0-0'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers['Content-Range'].split('/')[-1])


class HttpRange(io.RawIOBase):
    """Makes a remote file look like a local one to zipfile: every read becomes a range request."""
    def __init__(self, url, size): self.url, self.size, self.pos = url, size, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def readinto(self, b):
        if self.pos >= self.size: return 0
        d = get_range(self.url, self.pos, min(self.pos + len(b), self.size) - 1)
        b[:len(d)] = d; self.pos += len(d); return len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip-id', default='37849752', help='Figshare file id of the zip (default: S1A 2018 zip)')
    ap.add_argument('--service', choices=['cis', 'dmi'], help='pick the smallest scene of this service')
    ap.add_argument('--name', help='exact scene file name')
    ap.add_argument('--out', default='data_one', help='folder to save the .nc into')
    ap.add_argument('--parts', type=int, default=8, help='parallel connections')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()

    url = URL.format(a.zip_id)
    size = remote_size(url)
    print(f'zip {a.zip_id}: {size / 1e9:.1f} GB; reading its table of contents...', flush=True)
    z = zipfile.ZipFile(io.BufferedReader(HttpRange(url, size), 1 << 16))
    scenes = [i for i in z.infolist() if i.filename.endswith('.nc')]

    if a.list:
        for i in sorted(scenes, key=lambda i: i.compress_size):
            print(f'{i.compress_size / 1e6:8.0f} MB  {os.path.basename(i.filename)}')
        return
    if a.name:
        pick = [i for i in scenes if os.path.basename(i.filename) == a.name]
    else:
        pick = [i for i in scenes if a.service is None or f'icechart_{a.service}' in i.filename]
        pick = sorted(pick, key=lambda i: i.compress_size)[:1]
    if not pick:
        sys.exit('no matching scene in this zip (try --list)')
    m = pick[0]
    name = os.path.basename(m.filename)
    print(f'scene: {name}  ({m.compress_size / 1e6:.0f} MB compressed)', flush=True)

    hdr = get_range(url, m.header_offset, m.header_offset + 29)
    n_name, n_extra = struct.unpack('<HH', hdr[26:30])
    start = m.header_offset + 30 + n_name + n_extra
    end = start + m.compress_size - 1

    os.makedirs(a.out, exist_ok=True)
    part = os.path.join(a.out, name + '.zpart')
    with open(part, 'wb') as fh:
        fh.truncate(m.compress_size)
    step = -(-m.compress_size // a.parts)
    pieces = [(start + k, min(start + k + step, end + 1) - 1) for k in range(0, m.compress_size, step)]
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.parts) as ex:
        futs = [ex.submit(fetch_piece, url, p, q, start, part) for p, q in pieces]
        for f in futs:
            done += f.result()
            print(f'  {100 * done / m.compress_size:5.1f}%  {(time.time() - t0) / 60:.1f} min', flush=True)

    out = os.path.join(a.out, name)
    dec = zlib.decompressobj(-15) if m.compress_type == zipfile.ZIP_DEFLATED else None
    crc, n = 0, 0
    with open(part, 'rb') as src, open(out + '.tmp', 'wb') as dst:
        while chunk := src.read(8 << 20):
            data = dec.decompress(chunk) if dec else chunk
            crc = zlib.crc32(data, crc); n += len(data); dst.write(data)
        if dec:
            data = dec.flush(); crc = zlib.crc32(data, crc); n += len(data); dst.write(data)
    if n != m.file_size or crc != m.CRC:
        sys.exit(f'CHECK FAILED (size {n} vs {m.file_size}, crc {crc} vs {m.CRC}); partial kept: {part}')
    os.replace(out + '.tmp', out); os.remove(part)
    print(f'saved {out}  ({n / 1e6:.0f} MB) in {(time.time() - t0) / 60:.1f} min')


def fetch_piece(url, a, b, start, path):
    """Download remote bytes a..b and write them at position a-start of the local file."""
    for t in range(6):
        try:
            data = get_range(url, a, b, timeout=600)
            if len(data) != b - a + 1: raise IOError(f'short read {len(data)}')
            with open(path, 'r+b') as fh:
                fh.seek(a - start); fh.write(data)
            return len(data)
        except Exception as e:
            print(f'  retry piece at {a}: {e!r}', flush=True); time.sleep(10 * (t + 1))
    raise IOError(f'piece {a}-{b} failed')


if __name__ == '__main__':
    main()
