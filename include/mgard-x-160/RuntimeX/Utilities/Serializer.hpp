/*
 * Copyright 2026, Oak Ridge National Laboratory.
 * MGARD-X: MultiGrid Adaptive Reduction of Data Portable across GPUs and CPUs
 * Author: Jieyang Chen (jieyang@uoregon.edu)
 * Date: September 21, 2026
 */

#ifndef MGARD_X_160_SERIALIZER_HH
#define MGARD_X_160_SERIALIZER_HH

namespace mgard_x_160 {
template <typename T>
MGARDX_CONT_EXEC void align_byte_offset(SIZE &byte_offset) {
  if (byte_offset % sizeof(T) != 0) {
    byte_offset = ((byte_offset - 1) / sizeof(T) + 1) * sizeof(T);
  }
}

template <typename T>
MGARDX_CONT_EXEC void advance_with_align(SIZE &byte_offset, SIZE count) {
  align_byte_offset<T>(byte_offset);
  byte_offset += count * sizeof(T);
}

template <typename T, typename DeviceType>
void SerializeArray(SubArray<1, Byte, DeviceType> &array, T *data_ptr,
                    SIZE count, SIZE &byte_offset, int queue_idx) {
  using Mem = MemoryManager<DeviceType>;
  align_byte_offset<T>(byte_offset);
  Mem::Copy1D(array(byte_offset), (Byte *)data_ptr, count * sizeof(T),
              queue_idx);
  byte_offset += count * sizeof(T);
}

template <typename T, typename DeviceType>
void DeserializeArray(SubArray<1, Byte, DeviceType> &array, T *&data_ptr,
                      SIZE count, SIZE &byte_offset, bool zero_copy,
                      int queue_idx) {
  using Mem = MemoryManager<DeviceType>;
  align_byte_offset<T>(byte_offset);
  if (zero_copy) {
    data_ptr = (T *)array(byte_offset);
  } else {
    Mem::Copy1D((Byte *)data_ptr, array(byte_offset), count * sizeof(T),
                queue_idx);
  }
  byte_offset += count * sizeof(T);
}

template <typename T, typename DeviceType>
void Serialize(Byte *serialize_ptr, T *data_ptr, SIZE count, SIZE &byte_offset,
               int queue_idx) {
  using Mem = MemoryManager<DeviceType>;
  // MGARD 1.6.0 packs these records without alignment padding; keep it so.
  Mem::Copy1D(serialize_ptr + byte_offset, (Byte *)data_ptr, count * sizeof(T),
              queue_idx);
  byte_offset += count * sizeof(T);
}

template <typename T, typename DeviceType>
void Deserialize(Byte *serialize_ptr, T *&data_ptr, SIZE count,
                 SIZE &byte_offset, bool zero_copy, int queue_idx) {
  using Mem = MemoryManager<DeviceType>;
  // MGARD 1.6.0 packed these records without alignment padding, so a record
  // whose byte count is not a multiple of 8 (an nvCOMP LZ4 stream, a subdomain
  // stored uncompressed) is followed directly by the next one.
  if (zero_copy) {
    data_ptr = (T *)(serialize_ptr + byte_offset);
  } else {
    Mem::Copy1D((Byte *)data_ptr, serialize_ptr + byte_offset,
                count * sizeof(T), queue_idx);
  }
  byte_offset += count * sizeof(T);
}

} // namespace mgard_x_160

#endif