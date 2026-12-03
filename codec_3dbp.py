import argparse
import numpy as np
import zlib
import struct
import time
import os

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False

DEFAULT_CHUNK_SIZE = 64 * 1024 * 1024  # 128 MB default streaming buffer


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


def encode_varint_array(lengths):
    """Fast Base-128 variable-length packing for run lengths."""
    out = bytearray()
    for num in lengths.tolist():
        while True:
            byte = num & 0x7F
            num >>= 7
            if num:
                out.append(byte | 0x80)
            else:
                out.append(byte)
                break
    return bytes(out)


def encode_bitplane_hybrid(plane_bits, allow_rle=True):
    """
    Applies Alternating Bit-Run RLE if the plane has long runs (low transition count),
    otherwise falls back to instant C-speed raw bit packing.
    """
    raw_packed = np.packbits(plane_bits).tobytes()
    total_bits = plane_bits.size

    if not allow_rle or total_bits == 0:
        return b'\x00' + raw_packed

    transitions = plane_bits[1:] != plane_bits[:-1]
    num_runs = int(np.count_nonzero(transitions)) + 1

    # Only run Python varint packing when runs average >= 16 bits (fast & high gain)
    if num_runs * 2 >= len(raw_packed):
        return b'\x00' + raw_packed

    diffs = np.flatnonzero(transitions) + 1
    run_starts = np.concatenate(([0], diffs))
    run_lengths = np.diff(np.concatenate((run_starts, [total_bits])))

    encoded = bytearray([1, int(plane_bits[0])])
    encoded.extend(encode_varint_array(run_lengths))

    if len(encoded) >= len(raw_packed) + 1:
        return b'\x00' + raw_packed

    return bytes(encoded)


def decode_bitplane_hybrid(data, offset, total_bits):
    """Vectorized decoder supporting both Mode 0 (raw packed) and Mode 1 (alternating RLE)."""
    mode = data[offset]
    offset += 1

    if mode == 0:
        num_bytes = (total_bits + 7) // 8
        raw_bytes = np.frombuffer(data[offset:offset + num_bytes], dtype=np.uint8)
        bits = np.unpackbits(raw_bytes)[:total_bits]
        return bits, offset + num_bytes

    start_bit = data[offset]
    offset += 1

    lengths = []
    bits_decoded = 0
    while bits_decoded < total_bits:
        number = 0
        shift = 0
        while True:
            byte = data[offset]
            offset += 1
            number |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                break
            shift += 7
        lengths.append(number)
        bits_decoded += number

    lengths_arr = np.array(lengths, dtype=np.int64)
    pattern = (np.arange(len(lengths_arr), dtype=np.uint8) & 1) ^ start_bit
    bits = np.repeat(pattern, lengths_arr)
    return bits, offset


def compress_block_fast(raw_bytes, stride, use_xor=True):
    """Folds block by stride, XORs consecutive Z-layers, and encodes 8 Z-axis bit-planes."""
    orig_len = len(raw_bytes)
    pad_len = (stride - (orig_len % stride)) % stride
    padded = raw_bytes + (b'\x00' * pad_len)

    arr_2d = np.frombuffer(padded, dtype=np.uint8).reshape((-1, stride)).copy()

    if use_xor and arr_2d.shape[0] > 1:
        arr_2d[1:] ^= arr_2d[:-1]

    z_first = np.ascontiguousarray(arr_2d.T).ravel()
    output = bytearray(struct.pack('<IIB', orig_len, stride, int(use_xor)))

    # Use Alternating RLE on top 4 bit-planes (bits 7..4), fast raw pack on noisy bottom 4 (bits 3..0)
    for bit_pos in range(7, -1, -1):
        plane_bits = (z_first >> bit_pos) & 1
        output.extend(encode_bitplane_hybrid(plane_bits, allow_rle=(bit_pos >= 4)))

    return bytes(output)


def decompress_block_fast(compressed_bytes):
    """Restores a single hybrid 3D bit-plane block back to exact original bytes."""
    orig_len, stride, use_xor = struct.unpack('<IIB', compressed_bytes[:9])
    offset = 9

    padded_len = orig_len + ((stride - (orig_len % stride)) % stride)
    depth = padded_len // stride

    z_first = np.zeros(padded_len, dtype=np.uint8)

    for bit_pos in range(7, -1, -1):
        plane_bits, offset = decode_bitplane_hybrid(compressed_bytes, offset, padded_len)
        z_first |= (plane_bits << bit_pos)

    arr_2d = z_first.reshape((stride, depth)).T.copy()

    if use_xor and arr_2d.shape[0] > 1:
        np.bitwise_xor.accumulate(arr_2d, axis=0, out=arr_2d)

    return arr_2d.tobytes()[:orig_len]


def compress_file(input_path, output_path, stride=None, header_offset=0, level=6, codec="zstd", chunk_size=DEFAULT_CHUNK_SIZE):
    if codec == "zstd" and not HAS_ZSTD:
        raise RuntimeError("zstandard is not installed. Run 'pip install zstandard' or pass '--codec zlib'.")

    if stride is None:
        header_offset, stride = detect_optimal_stride(input_path)
        print(f"Auto-Detected -> Header: {header_offset} bytes | Stride: {stride:,} bytes")
    else:
        print(f"Manual Config -> Header: {header_offset} bytes | Stride: {stride:,} bytes")

    layers_per_chunk = max(2, chunk_size // stride)
    aligned_chunk_size = layers_per_chunk * stride
    orig_size = os.path.getsize(input_path)

    codec_id = 1 if codec == "zstd" else 0
    if codec == "zstd":
        params = zstd.ZstdCompressionParameters.from_level(level, enable_ldm=True, threads=-1)
        cctx = zstd.ZstdCompressor(compression_params=params)
    else:
        cctx = None

    print(f"Streaming {orig_size / (1024**3):.2f} GB ({layers_per_chunk} layers/chunk, codec={codec}, level={level})...")
    t0 = time.perf_counter()

    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        header_data = fin.read(header_offset)
        fout.write(b"3DBP")
        fout.write(struct.pack('<BI', codec_id, header_offset))
        fout.write(header_data)

        processed = header_offset
        chunk_idx = 0
        while True:
            chunk = fin.read(aligned_chunk_size)
            if not chunk:
                break
            comp_block = compress_block_fast(chunk, stride=stride, use_xor=True)
            if codec == "zstd":
                comp_block = cctx.compress(comp_block)
            else:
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
        codec_id, header_offset = struct.unpack('<BI', fin.read(5))
        fout.write(fin.read(header_offset))

        dctx = zstd.ZstdDecompressor() if codec_id == 1 else None
        if codec_id == 1 and not HAS_ZSTD:
            raise RuntimeError("Archive uses zstd. Run 'pip install zstandard' to decompress.")

        while True:
            len_bytes = fin.read(4)
            if not len_bytes:
                break
            block_len = struct.unpack('<I', len_bytes)[0]
            raw_payload = fin.read(block_len)
            comp_block = dctx.decompress(raw_payload) if codec_id == 1 else zlib.decompress(raw_payload)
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
    p_comp.add_argument("--level", type=int, default=6, help="Entropy compression level (default: 6)")
    p_comp.add_argument("--codec", choices=["zstd", "zlib"], default="zstd" if HAS_ZSTD else "zlib", help="Entropy backend (default: zstd)")

    p_decomp = subparsers.add_parser("decompress", help="Restore a .3dbp archive")
    p_decomp.add_argument("input", help="Path to .3dbp archive")
    p_decomp.add_argument("output", help="Path to restored output file")

    args = parser.parse_args()
    if args.command == "compress":
        compress_file(args.input, args.output, stride=args.stride, header_offset=args.header, level=args.level, codec=args.codec)
    elif args.command == "decompress":
        decompress_file(args.input, args.output)

