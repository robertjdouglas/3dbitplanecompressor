import argparse
import numpy as np
import zlib
import time
from codec_3dbp import compress_block_fast


def run_benchmark(file_path, sample_mb=128):
    sample_size = sample_mb * 1024 * 1024
    with open(file_path, "rb") as f:
        chunk = f.read(sample_size)

    print(f"Benchmarking: {file_path}")
    print(f"Sample Size:  {len(chunk):,} bytes ({len(chunk) / (1024**2):.1f} MB)\n")

    # 1. Baseline: Standard ZIP / Deflate (zlib level 6)
    t0 = time.perf_counter()
    zip_out = zlib.compress(chunk, level=6)
    t_zip = time.perf_counter() - t0
    zip_pct = (1.0 - len(zip_out) / len(chunk)) * 100
    print(f"Standard zlib (level 6):       {len(zip_out):>11,} bytes ({zip_pct:5.2f}% saved | {t_zip:.2f}s)")

    # 2. 3D Bit-Plane + XOR across different physical stride geometries
    for name, stride in [
        ("Depth Sample (4B)", 4),
        ("4-Sample Window (16B)", 16),
        ("Vertical Trace (14.4KB)", 14_400),
        ("2D Cross-Section (20.4MB)", 20_448_000),
    ]:
        t0 = time.perf_counter()
        bp_raw = compress_block_fast(chunk, stride=stride, use_xor=True)
        bp_out = zlib.compress(bp_raw, level=6)
        t_bp = time.perf_counter() - t0
        bp_pct = (1.0 - len(bp_out) / len(chunk)) * 100
        print(f"3DBP {name:<25} {len(bp_out):>11,} bytes ({bp_pct:5.2f}% saved | {t_bp:.2f}s)")

    # 3. 4-Byte Float Shuffle (groups Byte 0, 1, 2, 3 without splitting bits)
    t0 = time.perf_counter()
    trimmed = chunk[: (len(chunk) // 4) * 4]
    shuffled = np.frombuffer(trimmed, dtype=np.uint8).reshape((-1, 4)).T.tobytes()
    shuf_out = zlib.compress(shuffled, level=6)
    t_shuf = time.perf_counter() - t0
    shuf_pct = (1.0 - len(shuf_out) / len(trimmed)) * 100
    print(f"Byte-Shuffle (4B) + zlib:      {len(shuf_out):>11,} bytes ({shuf_pct:5.2f}% saved | {t_shuf:.2f}s)")

    # 4. IEEE 754 Float32 Plane Split (Sign+Exponent MSB vs. Low Mantissa Noise)
    t0 = time.perf_counter()
    u32 = np.frombuffer(trimmed, dtype=np.uint32)
    hi16 = (u32 >> 16).astype(np.uint16)
    lo16 = (u32 & 0xFFFF).astype(np.uint16)

    hi_bytes = np.frombuffer(hi16.tobytes(), dtype=np.uint8).reshape((-1, 2)).T.tobytes()
    lo_bytes = lo16.tobytes()

    c_hi = zlib.compress(hi_bytes, level=6)
    c_lo = zlib.compress(lo_bytes, level=6)
    total_32bp = len(c_hi) + len(c_lo)
    t_32 = time.perf_counter() - t0
    pct_32 = (1.0 - total_32bp / len(trimmed)) * 100

    print(f"32-Bit Float Split + Shift:    {total_32bp:>11,} bytes ({pct_32:5.2f}% saved | {t_32:.2f}s)")
    print(f"  -> Top 16-bit (Exp+MSB):     {len(c_hi):>11,} bytes ({(1 - len(c_hi)/(len(trimmed)//2))*100:5.2f}% saved)")
    print(f"  -> Bottom 16-bit (Mantissa): {len(c_lo):>11,} bytes ({(1 - len(c_lo)/(len(trimmed)//2))*100:5.2f}% saved)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation & Stride Geometry Benchmark for 3DBP")
    parser.add_argument("input", help="Path to raw binary dataset")
    parser.add_argument("--mb", type=int, default=128, help="Sample chunk size in MB (default: 128)")
    args = parser.parse_args()
    run_benchmark(args.input, sample_mb=args.mb)
