# 3D Bit-Plane Volumetric Lossless Compressor (`3DBP`)

A streaming, format-agnostic lossless compression engine designed for multi-dimensional, strided, and volumetric binary datasets (such as raw video streams, 3D scientific radar cubes, and multi-channel telemetry).

## The Core Idea

Standard general-purpose compressors (`ZIP`, `Gzip`, `Zstd`) treat files as flat 1D byte streams and rely on limited backward sliding windows. When a file consists of repeating 2D frames or 3D volumetric slices that span megabytes per layer, related bytes sit millions of bytes apart—invisible to standard sliding windows.

`3DBP` solves this through a five-stage structural pre-processing pipeline before entropy coding:

1. **Automatic Stride & Header Detection:** Uses delimiter scanning (such as Y4M `FRAME\n` markers) and Fast Fourier Transform (FFT) autocorrelation on most-significant bits to discover the natural repeating layer width (`stride`) of unknown binary files.
2. **3D Volumetric Folding & Z-Axis Transposition:** Reshapes `64 MB` streaming chunks (`DEFAULT_CHUNK_SIZE = 64 * 1024 * 1024`) into aligned 3D stacks `(Layers, Slice_Bytes)` and transposes memory so the Z-axis (depth/time) becomes contiguous.
3. **Inter-Layer XOR Delta Coding:** Computes bitwise `XOR` differences between consecutive stacked layers (`arr_2d[1:] ^= arr_2d[:-1]`), turning static regions and slow gradients across time or space into long runs of zeros.
4. **8-Plane Bit Decomposition + Selective Alternating RLE:** Separates each byte into 8 independent bit-planes (MSB to LSB). On the top 4 structural planes (`bit_pos >= 4`), applies Alternating Bit-Run RLE (storing `start_bit` + Base-128 `varint` run lengths) whenever `num_runs * 2 < len(raw_packed)`, automatically falling back to raw packed bits on noisy lower planes.
5. **Multi-Threaded Entropy Coding:** Passes the resulting bit-plane streams to multi-threaded `zstandard` (`level=6`, `enable_ldm=True`, `threads=-1`) by default, with a zero-dependency standard-library `zlib` fallback (`--codec zlib`).

## Real-World Benchmarks

### Full-File Multi-Gigabyte Benchmarks
Tested on uncompressed datasets with 100% bit-for-bit lossless restoration:

| Dataset | Data Type | Backend & Chunk Window | Stride Geometry | Original Size | Compressed Size | Space Saved | Reduction |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Blender *Sintel* Trailer (720p24)** | Raw `YUV420p` (`.y4m`) | Hybrid RLE + `zstd` (`64 MB`) | Auto-detected (`1,382,406 B`) | 1.73 GB (`1,732,154,762 B`) | **397.4 MB (`397,383,193 B`)** | **1.33 GB** | **77.06%** *(in `36.89s`)* |
| **Blender *Sintel* Trailer (720p24)** | Raw `YUV420p` (`.y4m`) | Hybrid RLE + `zlib` (`64 MB`) | Auto-detected (`1,382,406 B`) | 1.73 GB (`1,732,154,762 B`) | **396.3 MB (`396,348,256 B`)** | **1.34 GB** | **77.10%** *(in `94.96s`)* |
| **Blender *Sintel* Trailer (720p24)** | Raw `YUV420p` (`.y4m`) | Hybrid RLE + `zstd` (`128 MB`) | Auto-detected (`1,382,406 B`) | 1.73 GB (`1,732,154,762 B`) | 459.2 MB (`459,194,228 B`) | 1.27 GB | 73.49% |
| **NASA MRO SHARAD Mars 3D Volume** | Raw `IEEE754 float32` (`.dat`) | `zlib` (`level=3`) | Vertical Trace (`14,400 B`) | 24.38 GB (`26,173,440,000 B`) | **18.04 GB (`18,039,850,901 B`)** | **8.13 GB** | **31.08%** |
| **NASA MRO SHARAD Mars 3D Volume** | Raw `IEEE754 float32` (`.dat`) | `zlib` (`level=3`) | 2D Cross-Section (`20,448,000 B`) | 24.38 GB (`26,173,440,000 B`) | 21.29 GB (`21,286,432,955 B`) | 4.89 GB | 18.70% |

*Note: On the NASA Mars Reconnaissance Orbiter `east_deuteronilus_mensae_3d_v2_time.dat` dataset (`1280 × 1420 × 3600` `float32`), `3DBP` operated with zero domain-specific floating-point parsers. Aligning along the vertical radar trace (`14,400` bytes) outperformed wide 2D cross-section slicing (`20.45 MB`) by over 12 percentage points because adjacent subsurface depth traces correlate far more tightly than slices kilometers apart.*

### Stride Geometry & IEEE 754 Float32 Ablation Study (`chunk_bench.py`)
To isolate how physical stride alignment and floating-point bit layouts affect compression, a controlled ablation benchmark was run on the first **128 MB (`134,217,728` bytes)** chunk of the NASA Mars radar volume across `zstd` (`level=6`) and `zlib` (`level=6`):

| Method / Stride Geometry | Backend | Compressed Size | Space Saved | Reduction | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard `zstd` (level 6)** | `zstd -6` | `53.15 MB` (`55,731,814 B`) | 74.85 MB | **60.40%** | Collapses outer-swath zero padding in **`0.20s`** |
| **32-Bit Float Split (`hi16` vs `lo16`)** | `zstd -6` | `57.01 MB` (`59,779,318 B`) | 70.99 MB | **57.52%** | Top 16-bit (Exp+MSB) crushed by **76.5%** (`15.76 MB`); bottom 16-bit hits thermal noise floor (`41.25 MB`) in **`0.43s`** |
| **Standard `zlib` (level 6)** | `zlib -6` | `51,906,254 B` | 82.31 MB | **61.33%** | Collapses large `0x00000000` outer-swath padding blocks via LZ77 |
| **32-Bit Float Split + Plane Shift** | `zlib -6` | `54,634,794 B` | 79.58 MB | **59.29%** | Top 16-bit (Exp+MSB) crushed by **74.9%** (`16.86 MB`); bottom 16-bit hits thermal noise floor (`37.77 MB`) |
| **Byte-Shuffle (4B) + `zlib`** | `zlib -6` | `61,657,094 B` | 72.56 MB | **54.06%** | Groups whole exponent/mantissa bytes without bit-level scattering |
| **`3DBP` Depth Sample (`--stride 4`)** | `zlib -6` | `67,428,365 B` | 66.79 MB | **49.76%** | Aligns single 32-bit float elements along the vertical trace |
| **`3DBP` 4-Sample Window (`--stride 16`)** | `zlib -6` | `83,582,203 B` | 50.64 MB | **37.73%** | 4-float sliding depth alignment |
| **`3DBP` Vertical Trace (`--stride 14400`)** | `zlib -6` | `83,748,465 B` | 50.47 MB | **37.60%** | Full 3,600-sample vertical radar column alignment |
| **`3DBP` 2D Cross-Section (`--stride 20448000`)** | `zlib -6` | `109,613,264 B` | 24.60 MB | **18.33%** | Wide spatial cross-section alignment |

## Quick Start

### Requirements
* Python 3.9+
* `numpy` (`pip install numpy`)
* `zstandard` (`pip install zstandard`) — *recommended for multi-threaded speed; falls back to built-in `zlib` if unavailable*

### Usage

**Auto-detect alignment with multi-threaded `zstd` (ideal for raw video `.y4m` or repeating binary streams):**
```bash
python codec_3dbp.py compress input.y4m output.3dbp
```

**Specify exact trace or slice stride, or force zero-dependency `zlib` fallback:**
```bash
python codec_3dbp.py compress east_deuteronilus_mensae_3d_v2_time.dat mars_trace.3dbp --stride 14400 --codec zlib --level 3
```

**Decompress back to exact original file:**
```bash
python codec_3dbp.py decompress output.3dbp restored.y4m
```

**Run the single-chunk stride & float32 ablation benchmark:**
```bash
python chunk_bench.py east_deuteronilus_mensae_3d_v2_time.dat --mb 128
```

### CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--stride <bytes>` | Auto-detect | Repeating layer or frame byte width (bypasses FFT/header sniffing). |
| `--codec <zstd\|zlib>` | `zstd` | Entropy coding backend (`zstd` uses multi-threading + LDM; `zlib` requires zero external dependencies). |
| `--level <int>` | `6` | Compression effort level (`1–22` for `zstd`, `1–9` for `zlib`). |
| `--chunk-mb <int>` | `64` | Streaming chunk window in megabytes; `64 MB` is tuned for ~2-second video scene alignment. |
| `--header-bytes <int>` | Auto-detect | Fixed file header length in bytes to pass through uncompressed before 3D folding. |


## Architecture Trade-Offs & Lessons Learned

* **Temporal Window Sizing (`64 MB` vs `128 MB`):** Keeping the default streaming chunk size at `64 MB` (`48` frames at 720p24, or ~2.0 seconds of footage) beats `128 MB` (`97` frames) by **3.57 percentage points** (`77.06%` vs `73.49%`). Smaller temporal Z-stacks align naturally with scene cuts without mixing unrelated scenes across Z-planes, while also bounding peak RAM usage during 8-plane unpacking.
* **Selective Hybrid RLE on Structural Planes:** Applying Alternating Bit-Run RLE strictly to the top 4 bit-planes (`bit_pos >= 4`) collapses long runs of XOR-zeroed static pixels and exponent bits into compact Base-128 `varint` lengths, while bypassing RLE on lower bit-planes avoids expanding random sensor noise.
* **Integer/Pixel Grids vs. `IEEE 754 float32` Entropy Limits:** `3DBP` shines brightest on uncompressed integer and pixel volumes (`.y4m` video, bitmaps, voxel maps), where neighboring frames share nearly identical upper bit-planes across megabyte-wide strides (**77.06% reduction in `36.89s`**). On 32-bit floating-point radar volumes, separating the top 16 bits (sign + exponent + MSB) achieves a **76.5% reduction** under `zstd` (**74.9%** under `zlib`) on structural reflection values, while the lower 16 bits hit the physical Shannon entropy floor of instrument thermal noise.
* **Format-Agnostic vs. Domain-Specific Codecs:** Dedicated video codecs (`x264 --qp 0`, `FFV1`) achieve higher compression on video (~90% on CGI) by computing 2D spatial motion vectors. `3DBP` trades motion-vector search complexity for format universality—allowing it to compress non-video scientific volumes, telemetry logs, and raw binary arrays that video encoders cannot open.
