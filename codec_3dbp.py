import argparse
import numpy as np
import zlib
import struct
import time
import os

DEFAULT_CHUNK_SIZE = 128 * 1024 * 1024  # 128 MB default streaming buffer


def detect_optimal_stride(file_path, sample_bytes=16 * 1024 * 1024):
    """
    Automatically detects header offset and repeating layer/frame stride (S)
    using delimiter sniffing and FFT autocorrelation.
    """
    with open(file_path, "rb") as f:
        sample = f.read(sample_bytes)

    if len(sample) < 4096:
        return 0, 1024

    # 1. Check for Y4M raw video frame markers ("FRAME\n")
    first_frame = sample.find(b"FRAME\n")
    if first_frame != -1 and first_frame < 512:
        second_frame = sample.find(b"FRAME\n", first_frame + 6)
        if second_frame != -1:
            return first_frame, second_frame - first_frame

    # 2. General-purpose FFT Autocorrelation on Most Significant Bits (MSB)
    arr = (np.frombuffer(sample[:8 * 1024 * 1024], dtype=np.uint8) >> 4).astype(np.float32)
    arr -= np.mean(arr)

    n = len(arr)
    fft_size = 1 << (n * 2 - 1).bit_length()
    freq = np.fft.rfft(arr, n=fft_size)
    autocorr = np.fft.irfft(freq * np.conj(freq))[:n // 2]

    # Ignore micro-lags (< 64 bytes) to avoid locking onto single word/float boundaries
    autocorr[:64] = 0
    best_lag = int(np.argmax(autocorr))
    peak_strength = autocorr[best_lag] / (autocorr[0] + 1e-9)

    if peak_strength > 0.15 and best_lag >= 64:
        return 0, best_lag

    return 0, 1024


def compress_block_fast(raw_bytes, stride, use_xor=True):
    """Folds block by stride, XORs consecutive Z-layers, and packs Z-axis bit-planes at C-speed."""
    orig_len = len(raw_bytes)
    pad_len = (stride - (orig_len % stride)) % stride
    padded = raw_bytes + (b'\x00' * pad_len)

    arr_2d = np.frombuffer(padded, dtype=np.uint8).reshape((-1, stride)).copy()

    if use_xor and arr_2d.shape[0] > 1:
        arr_2d[1:] ^= arr_2d[:-1]

    # Transpose so Z-axis (depth across layers) is contiguous in memory
    z_first = np.ascontiguousarray(arr_2d.T).ravel()
    output = bytearray(struct.pack('<IIB', orig_len, stride, int(use_xor)))

    # Pack 8 bit-planes (MSB to LSB)
    for bit_pos in range(7, -1, -1):
        plane_bits = (z_first >> bit_pos) & 1
        output.extend(np.packbits(plane_bits).tobytes())

    return bytes(output)


def decompress_block_fast(compressed_bytes):
    """Restores a single fast 3D bit-plane block back to exact original bytes."""
    orig_len, stride, use_xor = struct.unpack('<IIB', compressed_bytes[:9])
    offset = 9

    padded_len = orig_len + ((stride - (orig_len % stride)) % stride)
    depth = padded_len // stride
    bytes_per_plane = padded_len // 8

    z_first = np.zeros(padded_len, dtype=np.uint8)

    for bit_pos in range(7, -1, -1):
        packed_plane = np.frombuffer(compressed_bytes[offset:offset + bytes_per_plane], dtype=np.uint8)
        offset += bytes_per_plane
        plane_bits = np.unpackbits(packed_plane)[:padded_len]
        z_first |= (plane_bits << bit_pos)

    arr_2d = z_first.reshape((stride, depth)).T.copy()

    if use_xor and arr_2d.shape[0] > 1:
        np.bitwise_xor.accumulate(arr_2d, axis=0, out=arr_2d)

    return arr_2d.tobytes()[:orig_len]


def compress_file(input_path, output_path, stride=None, header_offset=0, level=6, chunk_size=DEFAULT_CHUNK_SIZE):
    if stride is None:
        header_offset, stride = detect_optimal_stride(input_path)
        print(f"Auto-Detected -> Header: {header_offset} bytes | Stride: {stride:,} bytes")
    else:
        print(f"Manual Config -> Header: {header_offset} bytes | Stride: {stride:,} bytes")

    layers_per_chunk = max(2, chunk_size // stride)
    aligned_chunk_size = layers_per_chunk * stride
    orig_size = os.path.getsize(input_path)

    print(f"Streaming {orig_size / (1024**3):.2f} GB ({layers_per_chunk} layers/chunk, zlib level={level})...")
    t0 = time.perf_counter()

    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        header_data = fin.read(header_offset)
        fout.write(b"3DBP")
        fout.write(struct.pack('<I', header_offset))
        fout.write(header_data)

        processed = header_offset
        chunk_idx = 0
        while True:
            chunk = fin.read(aligned_chunk_size)
            if not chunk:
                break
            comp_block = compress_block_fast(chunk, stride=stride, use_xor=True)
            comp_block = zlib.compress(comp_block, level=level)
            fout.write(struct.pack('<I', len(comp_block)))
            fout.write(comp_block)

            processed += len(chunk)
            chunk_idx += 1
            if chunk_idx % 8 == 0:
                print(f"  Progress: {processed / (1024**3):.2f} / {orig_size / (1024**3):.2f} GB")

    elapsed = time.perf_counter() - t0
    comp_size = os.path.getsize(output_path)
    reduction = (1.0 - (comp_size / orig_size)) * 100.0
    print(f"\nDone in {elapsed:.2f}s!")
    print(f"Original:   {orig_size:,} bytes")
    print(f"Compressed: {comp_size:,} bytes ({reduction:.2f}% reduction)")


def decompress_file(input_path, output_path):
    print(f"Decompressing {input_path} -> {output_path}...")
    t0 = time.perf_counter()

    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        magic = fin.read(4)
        if magic != b"3DBP":
            raise ValueError("Invalid archive: missing 3DBP header.")
        header_offset = struct.unpack('<I', fin.read(4))[0]
        fout.write(fin.read(header_offset))

        while True:
            len_bytes = fin.read(4)
            if not len_bytes:
                break
            block_len = struct.unpack('<I', len_bytes)[0]
            comp_block = zlib.decompress(fin.read(block_len))
            fout.write(decompress_block_fast(comp_block))

    elapsed = time.perf_counter() - t0
    out_size = os.path.getsize(output_path)
    print(f"Restored {out_size:,} bytes in {elapsed:.2f}s (100% lossless).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D Bit-Plane Volumetric & Strided Lossless Compressor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_comp = subparsers.add_parser("compress", help="Compress a raw/strided file")
    p_comp.add_argument("input", help="Path to raw input file")
    p_comp.add_argument("output", help="Path to output .3dbp archive")
    p_comp.add_argument("--stride", type=int, default=None, help="Exact byte width per 2D layer/frame (auto-detects if omitted)")
    p_comp.add_argument("--header", type=int, default=0, help="Header bytes to skip before folding (default: 0)")
    p_comp.add_argument("--level", type=int, default=6, help="zlib entropy compression level 1-9 (default: 6)")

    p_decomp = subparsers.add_parser("decompress", help="Restore a .3dbp archive")
    p_decomp.add_argument("input", help="Path to .3dbp archive")
    p_decomp.add_argument("output", help="Path to restored output file")

    args = parser.parse_args()
    if args.command == "compress":
        compress_file(args.input, args.output, stride=args.stride, header_offset=args.header, level=args.level)
    elif args.command == "decompress":
        decompress_file(args.input, args.output)
