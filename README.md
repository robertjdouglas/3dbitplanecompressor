# 3D Bit-Plane Volumetric Lossless Compressor (`3DBP`)

A streaming, format-agnostic lossless compression engine designed for multi-dimensional, strided, and volumetric binary datasets (such as raw video streams, 3D scientific radar cubes, and multi-channel telemetry).

## The Core Idea

Standard general-purpose compressors (`ZIP`, `Gzip`, `Zstd`) treat files as flat 1D byte streams and rely on limited backward sliding windows. When a file consists of repeating 2D frames or 3D volumetric slices that span megabytes per layer, related bytes sit millions of bytes apart—invisible to standard sliding windows.

`3DBP` solves this through a four-stage structural pre-processing pipeline before entropy coding:

1. **Automatic Stride & Alignment Detection:** Uses delimiter scanning and Fast Fourier Transform (FFT) autocorrelation on most-significant bits to discover the natural repeating layer width (`stride`) of unknown binary files.
2. **3D Volumetric Folding & Z-Axis Transposition:** Reshapes 1D chunks into aligned 3D stacks `(Layers, Slice_Bytes)` and transposes memory so the Z-axis (depth/time) becomes contiguous.
3. **Inter-Layer XOR Delta Coding:** Computes bitwise `XOR` differences between consecutive stacked layers, turning static regions and slow gradients across time or space into long runs of zeros.
4. **Bit-Plane Decomposition:** Separates each byte into 8 independent bit-planes (MSB to LSB), isolating stable high-order sign/exponent bits from low-order sensor or mantissa noise before passing the stream to an entropy coder (`zlib`).

## Real-World Benchmarks

Tested on multi-gigabyte uncompressed datasets with 100% bit-for-bit lossless restoration:

| Dataset | Data Type | Original Size | Compressed Size | Space Saved | Reduction |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Blender *Sintel* Trailer (720p24)** | Raw `YUV420p` (`.y4m`) | 1.73 GB (`1,732,154,762 B`) | 396.3 MB (`396,348,256 B`) | **1.27 GB** | **77.1%** |
| **NASA MRO SHARAD Mars 3D Volume** | Raw `IEEE754 float32` (`.dat`) | 24.38 GB (`26,173,440,000 B`) | 19.82 GB (`21,286,432,955 B`) | **4.55 GB** | **18.7%** |

*Note: On the NASA Mars Reconnaissance Orbiter `east_deuteronilus_mensae_3d_v2_time.dat` dataset, `3DBP` operated with zero domain-specific floating-point parsers—relying purely on 2D slice alignment (`20,448,000` bytes/slice), Z-axis XOR, and bit-plane separation.*

## Quick Start

### Requirements
* Python 3.9+
* `numpy` (`pip install numpy`)

### Usage

**Auto-detect alignment (ideal for raw video `.y4m` or repeating binary streams):**
```bash
python codec_3dbp.py compress input.y4m output.3dbp
```

**Specify exact slice stride (ideal for raw 3D scientific volumes):**
```bash
python codec_3dbp.py compress east_deuteronilus_mensae_3d_v2_time.dat mars.3dbp --stride 20448000 --level 3
```

**Decompress back to exact original file:**
```bash
python codec_3dbp.py decompress output.3dbp restored.y4m
```

## Architecture Trade-Offs & Lessons Learned

* **Streaming Memory Bounds:** Unpacking 8 bit-planes across multi-gigabyte files in a single pass causes an 8x memory expansion. Processing in aligned chunks (`128 MB–256 MB`) keeps peak RAM usage flat regardless of whether the input file is 1 GB or 100 GB.
* **Format-Agnostic vs. Domain-Specific Codecs:** Dedicated video codecs (`x264 --qp 0`, `FFV1`) achieve higher compression on video (~90% on CGI) by computing 2D spatial motion vectors. `3DBP` trades motion-vector search complexity for format universality—allowing it to compress non-video scientific volumes, telemetry logs, and raw binary arrays that video encoders cannot open.
