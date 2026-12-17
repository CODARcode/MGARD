/*
 * Copyright 2026, Oak Ridge National Laboratory.
 * MGARD-X: MultiGrid Adaptive Reduction of Data Portable across GPUs and CPUs
 * Author: Jieyang Chen (jieyang@uoregon.edu)
 */

#ifndef MGARD_X_160_LZ4_HPP
#define MGARD_X_160_LZ4_HPP

#include "../../RuntimeX/Utilities/Serializer.hpp"
#include "LZ4Fused.hpp" // CUDA warp-per-chunk compress kernel (optional fast path)
#include "LZ4Kernels.hpp"

namespace mgard_x_160 {

// Portable, nvcomp-free LZ4 (warp-cooperative on GPU via LZ4Fused, the size-1
// SubGroupScalar functor on CPU). In-place Compress/Decompress(Array<1,Byte>&):
// the composed pipeline feeds it the Huffman output (Huffman_LZ4) or the raw
// quantized byte stream (standalone LZ4), and gets it back. The buffer is
// fully self-describing -- Compress writes the header; Decompress parses it --
// so there is no separate Serialize stage (unlike BlockDelta, the upstream
// caller already serializes Huffman before handing us the byte stream).
//
// Container layout written by Compress:
//   signature(8) | uncompressed_total:size_t | chunk_size:size_t |
//   nchunks:size_t | comp_bytes[nchunks]:size_t | packed_bytes:size_t |
//   packed[]
// comp_bytes[] is the per-chunk compressed length.
//
// In this MGARD 1.6.0 compatibility tree, Decompress instead reads the nvCOMP
// 2.x LZ4 container that MGARD 1.6.x wrote (see Decompress).
template <typename DeviceType> class LZ4 {
public:
  LZ4() : initialized(false) {}

  // The warp-per-chunk CUDA compress kernel (LZ4Fused) replaces the portable
  // 1-thread-per-chunk functor when available; it keeps its hash table in
  // shared memory, so the global htable_array is not needed on that path. True
  // for the GPU backend (CUDA/HIP) that has the fused warp-per-chunk path
  // compiled in this TU. SERIAL/OpenMP/other always use the portable functor.
  static constexpr bool fused_backend() {
    bool r = false;
#if defined(MGARDX_COMPILE_CUDA)
    r = r || std::is_same<DeviceType, CUDA>::value;
#endif
#if defined(MGARDX_COMPILE_HIP)
    r = r || std::is_same<DeviceType, HIP>::value;
#endif
#if defined(MGARDX_COMPILE_SYCL)
    r = r || std::is_same<DeviceType, SYCL>::value;
#endif
    return r;
  }

  bool uses_fused() const {
#if defined(MGARDX_COMPILE_CUDA) || defined(MGARDX_COMPILE_HIP) ||             \
    defined(MGARDX_COMPILE_SYCL)
    return fused_backend() && lz4_fused::fused_ok(chunk_size);
#else
    return false;
#endif
  }

  LZ4(SIZE n, SIZE chunk_size) {
    Resize(n, chunk_size, 0);
    DeviceRuntime<DeviceType>::SyncQueue(0);
  }

  void Resize(SIZE n, SIZE chunk_size, int queue_idx) {
    this->initialized = true;
    this->max_size = n;
    this->chunk_size = chunk_size;
    SIZE max_nchunks = (n - 1) / chunk_size + 1;
    this->max_chunk_out = (SIZE)lz4::compress_bound(chunk_size);

    input_data = Array<1, Byte, DeviceType>({n});
    // Global per-chunk hash table only feeds the portable functor path; the
    // fused CUDA kernel uses shared memory instead, so skip the (large) alloc.
    if (!uses_fused())
      htable_array = Array<1, uint16_t, DeviceType>(
          {(SIZE)((size_t)max_nchunks * lz4::HASH_SIZE)});
    scratch_array = Array<1, Byte, DeviceType>(
        {(SIZE)((size_t)max_nchunks * max_chunk_out)});
    comp_bytes_array = Array<1, size_t, DeviceType>({max_nchunks});
    byte_offset_array = Array<1, size_t, DeviceType>({max_nchunks + 1});
    DeviceCollective<DeviceType>::ScanSumExtended(
        max_nchunks, SubArray<1, size_t, DeviceType>(),
        SubArray<1, size_t, DeviceType>(), scan_workspace, false, queue_idx);
  }

  static size_t EstimateMemoryFootprint(SIZE n, SIZE chunk_size) {
    SIZE max_nchunks = (n - 1) / chunk_size + 1;
    size_t max_chunk_out = lz4::compress_bound(chunk_size);
    size_t size = n;                                                 // input
    size += (size_t)max_nchunks * lz4::HASH_SIZE * sizeof(uint16_t); // htable
    size += (size_t)max_nchunks * max_chunk_out;                     // scratch
    size += (size_t)max_nchunks * sizeof(size_t);       // comp_bytes
    size += (size_t)(max_nchunks + 1) * sizeof(size_t); // offsets
    return size;
  }

  void Compress(Array<1, Byte, DeviceType> &data, int queue_idx) {
    Timer timer;
    if (log::level & log::TIME) {
      DeviceRuntime<DeviceType>::SyncQueue(queue_idx);
      timer.start();
    }

    // Snapshot the input; `data` is reused as the compressed output.
    SIZE input_count = data.shape(0);
    n = input_count;
    nchunks = (n - 1) / chunk_size + 1;
    input_data.resize({n}, queue_idx);
    MemoryManager<DeviceType>::Copy1D(input_data.data(), data.data(), n,
                                      queue_idx);

    SubArray<1, Byte, DeviceType> input_subarray({(SIZE)n}, input_data.data());
    SubArray<1, Byte, DeviceType> scratch_subarray(
        {(SIZE)((size_t)nchunks * max_chunk_out)}, scratch_array.data());
    SubArray<1, size_t, DeviceType> comp_bytes_subarray(
        {(SIZE)nchunks}, comp_bytes_array.data());
    SubArray<1, size_t, DeviceType> byte_offset_subarray(
        {(SIZE)nchunks + 1}, byte_offset_array.data());

    // 1) compress each chunk into its scratch slot; record per-chunk size.
    //    CUDA: warp-per-chunk fused kernel (shared-memory hash, parallel match
    //    scan). Other backends / oversized chunks: portable 1-thread functor.
    bool did_fused = false;
#if defined(MGARDX_COMPILE_CUDA) || defined(MGARDX_COMPILE_HIP) ||             \
    defined(MGARDX_COMPILE_SYCL)
    if constexpr (fused_backend()) {
      if (lz4_fused::fused_ok(chunk_size)) {
        auto stream = DeviceRuntime<DeviceType>::GetQueue(queue_idx);
        lz4_fused::launch_compress(input_subarray.data(), (SIZE)n,
                                   (int)chunk_size, (SIZE)nchunks,
                                   (SIZE)max_chunk_out, scratch_subarray.data(),
                                   comp_bytes_subarray.data(), stream);
        did_fused = true;
      }
    }
#endif
    if (!did_fused) {
      SubArray<1, uint16_t, DeviceType> htable_subarray(
          {(SIZE)((size_t)nchunks * lz4::HASH_SIZE)}, htable_array.data());
      DeviceLauncher<DeviceType>::Execute(
          LZ4ChunkCompressKernel<DeviceType>(
              input_subarray, (SIZE)n, (SIZE)chunk_size, (SIZE)nchunks,
              (SIZE)max_chunk_out, htable_subarray, scratch_subarray,
              comp_bytes_subarray),
          queue_idx);
    }

    // 2) exclusive scan of per-chunk sizes -> offsets into packed[] (+ total).
    DeviceCollective<DeviceType>::ScanSumExtended(
        (SIZE)nchunks, comp_bytes_subarray, byte_offset_subarray,
        scan_workspace, true, queue_idx);
    MemoryManager<DeviceType>::Copy1D(
        &packed_bytes, byte_offset_subarray.data() + nchunks, 1, queue_idx);
    DeviceRuntime<DeviceType>::SyncQueue(queue_idx);

    // 3) size the output and 4) gather chunks into the packed region.
    SIZE packed_byte_offset;
    SIZE compressed_size =
        ComputeLayout(nchunks, packed_bytes, packed_byte_offset);
    data.resize({compressed_size}, queue_idx);
    SubArray<1, Byte, DeviceType> out_subarray(data);
    SubArray<1, Byte, DeviceType> packed_subarray(
        {(SIZE)packed_bytes}, (Byte *)out_subarray(packed_byte_offset));
    DeviceLauncher<DeviceType>::Execute(
        LZ4CondenseKernel<DeviceType>(scratch_subarray, (SIZE)nchunks,
                                      (SIZE)max_chunk_out, comp_bytes_subarray,
                                      byte_offset_subarray, packed_subarray),
        queue_idx);

    // Header (everything except packed[], which the condense kernel wrote).
    size_t n_v = n, chunk_v = chunk_size, nchunks_v = nchunks,
           packed_v = packed_bytes;
    SIZE byte_offset = 0;
    SerializeArray<Byte>(out_subarray, signature, kSignatureLen, byte_offset,
                         queue_idx);
    SerializeArray<size_t>(out_subarray, &n_v, 1, byte_offset, queue_idx);
    SerializeArray<size_t>(out_subarray, &chunk_v, 1, byte_offset, queue_idx);
    SerializeArray<size_t>(out_subarray, &nchunks_v, 1, byte_offset, queue_idx);
    SerializeArray<size_t>(out_subarray, comp_bytes_array.data(), nchunks,
                           byte_offset, queue_idx);
    SerializeArray<size_t>(out_subarray, &packed_v, 1, byte_offset, queue_idx);
    DeviceRuntime<DeviceType>::SyncQueue(queue_idx);

    log::info("LZ4 compress ratio: " + std::to_string(input_count) + "/" +
              std::to_string(compressed_size) + " (" +
              std::to_string((double)input_count / compressed_size) + ")");
    if (log::level & log::TIME) {
      DeviceRuntime<DeviceType>::SyncQueue(queue_idx);
      timer.end();
      timer.print("LZ4 compress", input_count);
      timer.clear();
    }
  }

  // MGARD 1.6.x compressed Huffman+LZ4 with NVIDIA nvCOMP 2.x's high-level
  // LZ4Manager, so its LZ4 stream is an nvCOMP container rather than the
  // container written by Compress above. Decompress parses that container on
  // the host and decodes its chunks -- standard LZ4 blocks -- with the same
  // per-chunk decoders. nvCOMP 2.x container layout (offsets in bytes):
  //   CommonHeader (64 bytes):
  //      0 magic_number:u32        4 major_version:u8   5 minor_version:u8
  //      6 format:u8 (0 = LZ4)     8 comp_data_size:u64
  //     16 decomp_data_size:u64   24 num_chunks:u64
  //     48 uncomp_chunk_size:u64  56 comp_data_offset:u32
  //   LZ4FormatSpecHeader (4 bytes): data_type
  //   (padding to 8 bytes)
  //   comp_chunk_offsets[num_chunks]:u64 | comp_chunk_sizes[num_chunks]:u64 |
  //   comp_chunk_checksums[num_chunks]:u32 |
  //   decomp_chunk_checksums[num_chunks]:u32 |
  //   compressed chunks (comp_data_size bytes, at comp_data_offset)
  // Chunk c decompresses to bytes [c * uncomp_chunk_size, ...) of the output,
  // and starts at comp_data_offset + comp_chunk_offsets[c] in the container.
  // Chunks are not stored in order (nvCOMP assigns offsets with atomicAdd).
  void Decompress(Array<1, Byte, DeviceType> &data, int queue_idx) {
    Timer timer;
    if (log::level & log::TIME) {
      DeviceRuntime<DeviceType>::SyncQueue(queue_idx);
      timer.start();
    }

    // Snapshot the compressed input; `data` is reused as the output.
    SIZE container_size = data.shape(0);
    input_data.resize({container_size}, queue_idx);
    MemoryManager<DeviceType>::Copy1D(input_data.data(), data.data(),
                                      container_size, queue_idx);

    // Parse and validate the nvCOMP CommonHeader.
    if (container_size < kNvcompHeaderSize)
      throw std::runtime_error("nvCOMP LZ4 container is truncated.");
    Byte header[kNvcompHeaderSize];
    MemoryManager<DeviceType>::Copy1D(header, input_data.data(),
                                      kNvcompHeaderSize, queue_idx);
    DeviceRuntime<DeviceType>::SyncQueue(queue_idx);
    uint8_t major_version = header[4], format = header[6];
    uint64_t comp_data_size, decomp_data_size, num_chunks, uncomp_chunk_size;
    uint32_t comp_data_offset;
    std::memcpy(&comp_data_size, header + 8, sizeof(uint64_t));
    std::memcpy(&decomp_data_size, header + 16, sizeof(uint64_t));
    std::memcpy(&num_chunks, header + 24, sizeof(uint64_t));
    std::memcpy(&uncomp_chunk_size, header + 48, sizeof(uint64_t));
    std::memcpy(&comp_data_offset, header + 56, sizeof(uint32_t));
    if (major_version != 2 || format != kNvcompFormatLZ4)
      throw std::runtime_error("unsupported nvCOMP LZ4 container (nvCOMP " +
                               std::to_string(major_version) + ".x, format " +
                               std::to_string(format) + ").");
    // The chunk tables (24 bytes per chunk) sit between the headers and the
    // compressed chunks; they start at the first 8-byte boundary after them.
    const uint64_t table_size = num_chunks * 24;
    const uint64_t tables_start = (kNvcompHeaderSize + 7) / 8 * 8;
    if (uncomp_chunk_size == 0 ||
        num_chunks !=
            (decomp_data_size + uncomp_chunk_size - 1) / uncomp_chunk_size ||
        comp_data_offset != tables_start + table_size ||
        comp_data_offset + comp_data_size > container_size)
      throw std::runtime_error("corrupted nvCOMP LZ4 container header.");

    // Read the per-chunk offsets and sizes; every chunk must lie inside the
    // compressed data region.
    std::vector<uint64_t> chunk_tables(2 * num_chunks);
    MemoryManager<DeviceType>::Copy1D(
        (Byte *)chunk_tables.data(), input_data.data() + tables_start,
        2 * num_chunks * sizeof(uint64_t), queue_idx);
    DeviceRuntime<DeviceType>::SyncQueue(queue_idx);
    for (uint64_t c = 0; c < num_chunks; c++) {
      uint64_t offset = chunk_tables[c], size = chunk_tables[num_chunks + c];
      if (offset > comp_data_size || size > comp_data_size - offset)
        throw std::runtime_error("corrupted nvCOMP LZ4 chunk table.");
    }

    n = decomp_data_size;
    nchunks = num_chunks;
    chunk_size_runtime = uncomp_chunk_size;
    packed_bytes = comp_data_size;
    byte_offset_array.resize({(SIZE)nchunks}, queue_idx);
    MemoryManager<DeviceType>::Copy1D(byte_offset_array.data(),
                                      (size_t *)chunk_tables.data(), nchunks,
                                      queue_idx);
    SubArray<1, size_t, DeviceType> byte_offset_subarray(
        {(SIZE)nchunks}, byte_offset_array.data());
    SubArray<1, Byte, DeviceType> packed_subarray(
        {(SIZE)packed_bytes}, input_data.data() + comp_data_offset);

    data.resize({(SIZE)n}, queue_idx);
    SubArray<1, Byte, DeviceType> out_subarray(data);
    // CUDA: warp-per-chunk fused decoder (cooperative literal/match copy).
    // Other backends / oversized chunks: portable 1-thread decode functor.
    bool did_fused = false;
#if defined(MGARDX_COMPILE_CUDA) || defined(MGARDX_COMPILE_HIP) ||             \
    defined(MGARDX_COMPILE_SYCL)
    if constexpr (fused_backend()) {
      if (lz4_fused::fused_ok(chunk_size_runtime)) {
        auto stream = DeviceRuntime<DeviceType>::GetQueue(queue_idx);
        lz4_fused::launch_decompress(packed_subarray.data(),
                                     byte_offset_subarray.data(), (SIZE)n,
                                     (int)chunk_size_runtime, (SIZE)nchunks,
                                     out_subarray.data(), stream);
        did_fused = true;
      }
    }
#endif
    if (!did_fused) {
      DeviceLauncher<DeviceType>::Execute(
          LZ4ChunkDecompressKernel<DeviceType>(
              packed_subarray, byte_offset_subarray, (SIZE)n,
              (SIZE)chunk_size_runtime, (SIZE)nchunks, out_subarray),
          queue_idx);
    }
    DeviceRuntime<DeviceType>::SyncQueue(queue_idx);

    if (log::level & log::TIME) {
      DeviceRuntime<DeviceType>::SyncQueue(queue_idx);
      timer.end();
      timer.print("LZ4 decompress", n);
      timer.clear();
    }
  }

private:
  // Layout walker; mirrors the header order written by Compress. Returns the
  // total compressed size and, via the out-param, where packed[] begins.
  SIZE ComputeLayout(size_t nchunks, size_t packed_bytes,
                     SIZE &packed_byte_offset) {
    SIZE off = 0;
    advance_with_align<Byte>(off, kSignatureLen); // signature
    advance_with_align<size_t>(off, 1);           // n
    advance_with_align<size_t>(off, 1);           // chunk_size
    advance_with_align<size_t>(off, 1);           // nchunks
    advance_with_align<size_t>(off, nchunks);     // comp_bytes[]
    advance_with_align<size_t>(off, 1);           // packed_bytes
    align_byte_offset<Byte>(off);
    packed_byte_offset = off;
    advance_with_align<Byte>(off, packed_bytes); // packed[]
    return off;
  }

public:
  bool initialized;
  SIZE max_size;
  SIZE chunk_size;
  SIZE max_chunk_out;
  size_t n = 0;
  size_t nchunks = 0;
  size_t packed_bytes = 0;
  size_t chunk_size_runtime = 0; // chunk_size read back on Decompress

private:
  // nvCOMP 2.x CommonHeader (64 bytes) + LZ4FormatSpecHeader (4 bytes).
  static constexpr SIZE kNvcompHeaderSize = 68;
  static constexpr uint8_t kNvcompFormatLZ4 = 0;
  static constexpr int kSignatureLen = 8;
  Byte signature[8] = {'M', 'G', 'X', 'L', 'Z', '4', 'P', '\0'};
  Byte signature_verify[8] = {0};

  Array<1, Byte, DeviceType> input_data;
  Array<1, uint16_t, DeviceType> htable_array;
  Array<1, Byte, DeviceType> scratch_array;
  Array<1, size_t, DeviceType> comp_bytes_array;
  Array<1, size_t, DeviceType> byte_offset_array;
  Array<1, Byte, DeviceType> scan_workspace;
};

} // namespace mgard_x_160

#endif
