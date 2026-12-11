/**
 * This code is part of Qiskit.
 *
 * (C) Copyright IBM 2018, 2019, 2020, 2021, 2022.
 *
 * This code is licensed under the Apache License, Version 2.0. You may
 * obtain a copy of this license in the LICENSE.txt file in the root directory
 * of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
 *
 * Any modifications or derivative works of this code must retain this
 * copyright notice, and modified files need to carry a notice indicating
 * that they have been altered from the originals.
 */

#ifndef _qv_device_chunk_container_hpp_
#define _qv_device_chunk_container_hpp_

#include <cstring>

#include "simulators/statevector/chunk/chunk_container.hpp"
#include "simulators/statevector/chunk/thrust_kernels.hpp"

#include "misc/gpu_static_properties.hpp"

#ifdef AER_THRUST_CUDA
#include <cooperative_groups.h>
#endif

#ifdef AER_THRUST_CUDA
namespace thrust_gpu = thrust::cuda;
#endif
#ifdef AER_THRUST_ROCM
namespace thrust_gpu = thrust::hip;
#endif

namespace AER {
namespace QV {
namespace Chunk {

// reserve 512MB of memory for Thrust internal use
#define RESERVE_FOR_THRUST (1ull << 28)

// max storage reserved for sampling measure
#define AER_MAX_SAMPLING_SHOTS 1024

//============================================================================
// device chunk container class
//============================================================================
template <typename data_t>
class DeviceChunkContainer : public ChunkContainer<data_t> {
protected:
  // device vector to chunks and buffers
  AERDeviceVector<thrust::complex<data_t>> data_;
  // storage for large matrix
  mutable AERDeviceVector<thrust::complex<double>> matrix_;
  // storage for additional parameters
  mutable AERDeviceVector<uint_t> params_;
  // buffer for reduction
  AERDeviceVector<double> reduce_buffer_;
  // buffer used for measure probability
  AERDeviceVector<double> probability_buffer_;

  AERDeviceVector<uint_t> cregs_;
  AERHostVector<uint_t> cregs_host_;
  int device_id_;                 // device index
  std::vector<bool> peer_access_; // to which device accepts peer access
  uint_t matrix_buffer_size_;     // matrix buffer size per chunk
  uint_t params_buffer_size_;     // params buffer size per chunk
  uint_t num_matrices_; // number of matrices for chunks (1 shared matrix for
                        // multi-chunk execution)
  uint_t reduce_buffer_size_;

  bool multi_shots_; // multi-shot parallelization

  bool creg_host_update_;
  bool creg_dev_update_;

  // for register blocking
  thrust::host_vector<uint_t> blocked_qubits_holder_;
  uint_t max_blocked_gates_;
  reg_t num_blocked_gates_;
  reg_t num_blocked_matrix_;
  reg_t num_blocked_qubits_;
  std::vector<std::vector<BlockedGateParams>> blocked_params_host_;
  std::vector<std::vector<std::complex<double>>> blocked_matrix_host_;


  bool mega_active_ = false;
  bool mega_dataflow_ = false;     
  unsigned *mega_flags_ = nullptr; 
  size_t mega_flags_cap_ = 0;      
  int mega_coop_supported_ = -1;  
  std::vector<MegaRegion> mega_regions_;
  std::vector<BlockedGateParams> mega_gates_;
  std::vector<std::complex<double>> mega_coeffs_;
  void *mega_dev_buf_ = nullptr; 
  size_t mega_dev_cap_ = 0;

#ifdef AER_THRUST_GPU
  std::vector<cudaStream_t> stream_; // asynchronous execution
#endif

public:
  DeviceChunkContainer() {
    device_id_ = 0;
    matrix_buffer_size_ = 0;
    params_buffer_size_ = 0;
    num_matrices_ = 1;
    multi_shots_ = false;
    creg_host_update_ = true;
    creg_dev_update_ = false;
  }
  ~DeviceChunkContainer();

  uint_t size(void) { return data_.size(); }
  int device(void) { return device_id_; }

  AERDeviceVector<thrust::complex<data_t>> &vector(void) { return data_; }

  bool peer_access(int i_dest) {
    if (i_dest < 0) {
#ifdef AER_ATS
      // for IBM AC922
      return true;
#else
      return false;
#endif
    }
    return peer_access_[i_dest];
  }

  thrust::complex<data_t> &operator[](uint_t i) {
    return raw_reference_cast(data_[i]);
  }

  uint_t Allocate(int idev, int chunk_bits, int num_qubits, uint_t chunks,
                  uint_t buffers, bool multi_shots, int matrix_bit,
                  int max_shots, bool density_matrix) override;
  void Deallocate(void) override;

  void StoreMatrix(const std::vector<std::complex<double>> &mat,
                   uint_t iChunk) const override;
  void StoreMatrix(const std::complex<double> *mat, uint_t iChunk,
                   uint_t size) const override;
  void StoreUintParams(const std::vector<uint_t> &prm,
                       uint_t iChunk) const override;
  void ResizeMatrixBuffers(int bits, int max_shots) override;

  void calculate_matrix_buffer_size(int bits, int shots);

  void set_device(void) const {
#ifdef AER_THRUST_GPU
    cudaSetDevice(device_id_);
#endif
  }

#ifdef AER_THRUST_GPU
  cudaStream_t stream(uint_t iChunk) const {
    if (iChunk >= this->num_chunks_)
      return stream_[(num_matrices_ + iChunk - this->num_chunks_)];
    if (num_matrices_ == 1)
      return stream_[0];
    return stream_[iChunk];
  }
#endif

  void Set(uint_t i, const thrust::complex<data_t> &t) { data_[i] = t; }
  thrust::complex<data_t> Get(uint_t i) const { return data_[i]; }

  void CopyIn(Chunk<data_t> &src, uint_t iChunk) override;
  void CopyOut(Chunk<data_t> &src, uint_t iChunk) override;
  void CopyIn(thrust::complex<data_t> *src, uint_t iChunk,
              uint_t size) override;
  void CopyOut(thrust::complex<data_t> *dest, uint_t iChunk,
               uint_t size) override;
  void Swap(Chunk<data_t> &src, uint_t iChunk, uint_t dest_offset = 0,
            uint_t src_offset = 0, uint_t size = 0,
            bool write_back = true) override;

  void Zero(uint_t iChunk, uint_t count) override;

  reg_t sample_measure(uint_t iChunk, const std::vector<double> &rnds,
                       uint_t stride = 1, bool dot = true,
                       uint_t count = 1) const override;

  thrust::complex<data_t> *chunk_pointer(uint_t iChunk) const {
    return (thrust::complex<data_t> *)thrust::raw_pointer_cast(data_.data()) +
           (iChunk << this->chunk_bits_);
  }
  thrust::complex<data_t> *buffer_pointer(void) const {
    return (thrust::complex<data_t> *)thrust::raw_pointer_cast(data_.data()) +
           (this->num_chunks_ << this->chunk_bits_);
  }

  thrust::complex<double> *matrix_pointer(uint_t iChunk) const {
    if (iChunk >= this->num_chunks_) { // for buffer chunks
      return ((thrust::complex<double> *)thrust::raw_pointer_cast(
                 matrix_.data())) +
             ((num_matrices_ + iChunk - this->num_chunks_) *
              matrix_buffer_size_);
    } else {
      if (num_matrices_ == 1)
        return ((thrust::complex<double> *)thrust::raw_pointer_cast(
            matrix_.data()));
      else
        return ((thrust::complex<double> *)thrust::raw_pointer_cast(
                   matrix_.data())) +
               (iChunk * matrix_buffer_size_);
    }
  }

  uint_t *param_pointer(uint_t iChunk) const {
    if (iChunk >= this->num_chunks_) { // for buffer chunks
      return ((uint_t *)thrust::raw_pointer_cast(params_.data())) +
             ((num_matrices_ + iChunk - this->num_chunks_) *
              params_buffer_size_);
    } else {
      if (num_matrices_ == 1)
        return ((uint_t *)thrust::raw_pointer_cast(params_.data()));
      else
        return ((uint_t *)thrust::raw_pointer_cast(params_.data())) +
               (iChunk * params_buffer_size_);
    }
  }

  double *reduce_buffer(uint_t iChunk) const {
    return ((double *)thrust::raw_pointer_cast(reduce_buffer_.data()) +
            iChunk * reduce_buffer_size_);
  }
  uint_t reduce_buffer_size() const { return reduce_buffer_size_; }
  double *probability_buffer(uint_t iChunk) const {
    return ((double *)thrust::raw_pointer_cast(probability_buffer_.data()) +
            iChunk * QV_PROBABILITY_BUFFER_SIZE);
  }

  void copy_to_probability_buffer(std::vector<double> &buf, int pos);
  void copy_reduce_buffer(std::vector<double> &ret, uint_t iChunk,
                          uint_t num_val) const override;

  void allocate_creg(uint_t num_mem, uint_t num_reg);
  int measured_cbit(uint_t iChunk, int qubit) {
    uint_t n64, i64, ibit;
    if ((uint_t)qubit >= this->num_creg_bits_)
      return -1;
    n64 = (this->num_creg_bits_ + 63) >> 6;
    i64 = qubit >> 6;
    ibit = qubit & 63;
    if (iChunk == 0 && creg_host_update_) {
      creg_host_update_ = false;
#ifdef AER_THRUST_GPU
      cudaMemcpyAsync(thrust::raw_pointer_cast(cregs_host_.data()),
                      thrust::raw_pointer_cast(cregs_.data()),
                      sizeof(uint_t) * num_matrices_ * n64,
                      cudaMemcpyDeviceToHost, stream_[0]);
      cudaStreamSynchronize(stream_[0]);
#else
      thrust::copy_n(cregs_.begin(), this->num_chunks_ * n64,
                     cregs_host_.begin());
#endif
    }

    return (cregs_host_[iChunk * n64 + i64] >> ibit) & 1;
  }

  void write_cbit(uint_t iChunk, int qubit, int val) {
    uint_t n64, i64, ibit;
    if (qubit >= this->num_creg_bits_)
      return;
    n64 = (this->num_creg_bits_ + 63) >> 6;
    i64 = qubit >> 6;
    ibit = qubit & 63;
    if (iChunk == 0 && creg_host_update_) {
      creg_host_update_ = false;
#ifdef AER_THRUST_GPU
      cudaMemcpyAsync(thrust::raw_pointer_cast(cregs_host_.data()),
                      thrust::raw_pointer_cast(cregs_.data()),
                      sizeof(uint_t) * num_matrices_ * n64,
                      cudaMemcpyDeviceToHost, stream_[0]);
      cudaStreamSynchronize(stream_[0]);
#else
      thrust::copy_n(cregs_.begin(), this->num_chunks_ * n64,
                     cregs_host_.begin());
#endif
    }

    cregs_host_[iChunk * n64 + i64] =
        (cregs_host_[iChunk * n64 + i64] & (~(1ull << ibit))) |
        (((uint_t)val & 1) << ibit);
    creg_dev_update_ = true;
  }
  void store_cbits(void) {
    if (creg_dev_update_) {
      uint_t n64;
      n64 = (this->num_creg_bits_ + 63) >> 6;
      creg_dev_update_ = false;
      creg_host_update_ = false;
#ifdef AER_THRUST_GPU
      cudaMemcpyAsync(thrust::raw_pointer_cast(cregs_.data()),
                      thrust::raw_pointer_cast(cregs_host_.data()),
                      sizeof(uint_t) * num_matrices_ * n64,
                      cudaMemcpyHostToDevice, stream_[0]);
#else
      thrust::copy_n(cregs_host_.begin(), this->num_chunks_ * n64,
                     cregs_.begin());
#endif
    }
  }

  uint_t *creg_buffer(uint_t iChunk) const {
    uint_t n64;
    n64 = (this->num_creg_bits_ + 63) >> 6;
    return ((uint_t *)thrust::raw_pointer_cast(cregs_.data()) + iChunk * n64);
  }
  void request_creg_update(void) { creg_host_update_ = true; }

  void synchronize(uint_t iChunk) const {
#ifdef AER_THRUST_GPU
    set_device();
    cudaStreamSynchronize(stream(iChunk));
#endif
  }

  // set qubits to be blocked
  void set_blocked_qubits(uint_t iChunk, const reg_t &qubits);

  // do all gates stored in queue
  void apply_blocked_gates(uint_t iChunk);

  void begin_megakernel(uint_t iChunk, bool dataflow);
  void end_megakernel(uint_t iChunk);

  // queue gate for blocked execution
  void queue_blocked_gate(uint_t iChunk, char gate, uint_t qubit, uint_t mask,
                          const std::complex<double> *pMat = NULL);

protected:
  void launch_blocked_gates(uint_t iChunk, uint_t nq, const uint_t *qubits,
                            const BlockedGateParams *gates, uint_t ngates,
                            const std::complex<double> *coeffs, uint_t ncoeffs);
  void close_mega_region(uint_t iBlock);
  void run_mega_regions(uint_t iChunk, size_t first);
  void launch_megakernel(uint_t iChunk);
};

template <typename data_t>
DeviceChunkContainer<data_t>::~DeviceChunkContainer(void) {
  Deallocate();
}

template <typename data_t>
uint_t DeviceChunkContainer<data_t>::Allocate(int idev, int chunk_bits,
                                              int num_qubits, uint_t chunks,
                                              uint_t buffers, bool multi_shots,
                                              int matrix_bit, int max_shots,
                                              bool density_matrix) {
  uint_t nc = chunks;
  uint_t i;

  this->chunk_bits_ = chunk_bits;
  this->num_qubits_ = num_qubits;

  this->density_matrix_ = density_matrix;

  device_id_ = idev;
  set_device();

#ifdef AER_THRUST_GPU
  int ip, nd;
  cudaGetDeviceCount(&nd);
  peer_access_.resize(nd);
  for (i = 0; i < nd; i++) {
    ip = 1;
    if (i != device_id_) {
      cudaDeviceCanAccessPeer(&ip, device_id_, i);
    }
    if (ip) {
      if (cudaDeviceEnablePeerAccess(i, 0) != cudaSuccess)
        cudaGetLastError();
      peer_access_[i] = true;
    } else
      peer_access_[i] = false;
  }
#else
  peer_access_.resize(1);
  peer_access_[0] = true;
#endif

  this->num_buffers_ = buffers;

  if (multi_shots) { // mult-shot parallelization for small qubits
    multi_shots_ = true;
    nc = chunks;
    num_matrices_ = chunks;
  } else {
    multi_shots_ = false;
    num_matrices_ = 1;
    nc = chunks;
  }

  matrix_buffer_size_ = 0;
  params_buffer_size_ = 0;
  max_blocked_gates_ = QV_MAX_BLOCKED_GATES;
  calculate_matrix_buffer_size(matrix_bit, max_shots);

  reduce_buffer_size_ = 2;

#ifdef AER_THRUST_GPU
  size_t param_size = sizeof(thrust::complex<double>) * matrix_buffer_size_ +
                      sizeof(uint_t) * params_buffer_size_;

  if (chunk_bits < 10)
    reduce_buffer_size_ = 1;
  else
    reduce_buffer_size_ = (1ull << (chunk_bits - 10));
  reduce_buffer_size_ *= 2;

  param_size += sizeof(double) * reduce_buffer_size_;
  if (multi_shots)
    param_size += sizeof(double) * QV_PROBABILITY_BUFFER_SIZE +
                  sizeof(uint_t) * ((this->num_creg_bits_ + 63) >> 6);

  size_t freeMem, totalMem;
  cudaMemGetInfo(&freeMem, &totalMem);
  freeMem -= RESERVE_FOR_THRUST;
  while (freeMem <= ((((nc + buffers) * (uint_t)sizeof(thrust::complex<data_t>))
                      << chunk_bits) +
                     sizeof(double) * reduce_buffer_size_ * nc +
                     param_size * (num_matrices_ + buffers))) {
    nc--;
    if (num_matrices_ > 1)
      num_matrices_--;
    if (nc == 0) {
      break;
    }
  }

#endif
  ResizeMatrixBuffers(matrix_bit, max_shots);

  this->num_chunks_ = nc;
  data_.resize((nc + buffers) << chunk_bits);

  // init number of bits for chunk count
  uint_t nc_tmp = this->num_chunks_;
  this->num_pow2_qubits_ = this->chunk_bits_;
  while ((nc_tmp & 1) == 0) {
    this->num_pow2_qubits_++;
    nc_tmp >>= 1;
  }

  uint_t size = num_matrices_ + this->num_buffers_;

#ifdef AER_THRUST_GPU
  stream_.resize(size);
  for (int i = 0; i < size; i++)
    cudaStreamCreateWithFlags(&stream_[i], cudaStreamNonBlocking);

  if (chunk_bits < 10) {
    reduce_buffer_size_ = 1;
  } else {
    reduce_buffer_size_ = (1ull << (chunk_bits - 10));
  }
#else
  reduce_buffer_size_ = 1;
#endif

  reduce_buffer_size_ *= 2;
  reduce_buffer_.resize(reduce_buffer_size_ * nc);
  probability_buffer_.resize(nc * QV_PROBABILITY_BUFFER_SIZE);

  creg_host_update_ = false;
  this->num_creg_bits_ = num_qubits;

  num_blocked_gates_.resize(size);
  num_blocked_matrix_.resize(size);
  num_blocked_qubits_.resize(size);
  blocked_params_host_.resize(size);
  blocked_matrix_host_.resize(size);
  for (i = 0; i < size; i++) {
    num_blocked_gates_[i] = 0;
    num_blocked_matrix_[i] = 0;
  }
  blocked_qubits_holder_.resize(QV_MAX_REGISTERS * size);

  // allocate chunk classes
  ChunkContainer<data_t>::allocate_chunks();

  return nc;
}

template <typename data_t>
void DeviceChunkContainer<data_t>::allocate_creg(uint_t num_mem,
                                                 uint_t num_reg) {
  // allocate memory + register in the same array (reg first)
  this->num_creg_bits_ = num_mem + num_reg + QV_NUM_INTERNAL_REGS;
  this->num_cregisters_ = num_reg;
  this->num_cmemory_ = num_mem;

  uint_t n64 = (this->num_creg_bits_ + 63) >> 6;
  if (cregs_.size() != num_matrices_ * n64) {
    cregs_.resize(num_matrices_ * n64);
    cregs_host_.resize(num_matrices_ * n64);
  }
}

template <typename data_t>
void DeviceChunkContainer<data_t>::Deallocate(void) {
  set_device();

  data_.clear();
  data_.shrink_to_fit();
  matrix_.clear();
  matrix_.shrink_to_fit();
  params_.clear();
  params_.shrink_to_fit();
  reduce_buffer_.clear();
  reduce_buffer_.shrink_to_fit();
  probability_buffer_.clear();
  probability_buffer_.shrink_to_fit();
  cregs_.clear();
  cregs_.shrink_to_fit();
  cregs_host_.clear();
  cregs_host_.shrink_to_fit();

  peer_access_.clear();
  num_blocked_gates_.clear();
  num_blocked_matrix_.clear();
  num_blocked_qubits_.clear();
  blocked_params_host_.clear();
  blocked_matrix_host_.clear();
  blocked_qubits_holder_.clear();
  mega_active_ = false;
  mega_regions_.clear();
  mega_gates_.clear();
  mega_coeffs_.clear();

#ifdef AER_THRUST_GPU
  if (mega_dev_buf_) {
    set_device();
    cudaFree(mega_dev_buf_);
    mega_dev_buf_ = nullptr;
    mega_dev_cap_ = 0;
  }
  if (mega_flags_) {
    set_device();
    cudaFree(mega_flags_);
    mega_flags_ = nullptr;
    mega_flags_cap_ = 0;
  }
  for (int i = 0; i < stream_.size(); i++)
    cudaStreamDestroy(stream_[i]);
  stream_.clear();
#endif
  ChunkContainer<data_t>::deallocate_chunks();
}

template <typename data_t>
void DeviceChunkContainer<data_t>::calculate_matrix_buffer_size(int bits,
                                                                int shots) {
  uint_t size;

  // matrix buffer size
  this->matrix_bits_ = bits;
  // adjust matrix_bits_ so that all shots can be stored on GPU
  if (shots > 1) {
    if (shots > AER_MAX_SAMPLING_SHOTS)
      shots = AER_MAX_SAMPLING_SHOTS;
    uint_t b = this->matrix_bits_;
    while ((1ull << (b * 2)) < (uint_t)shots) {
      b++;
    }
    this->matrix_bits_ = b;
  }
  size = 1ull << (this->matrix_bits_ * 2);

  if (max_blocked_gates_ * 4 > size) {
    size = max_blocked_gates_ * 4;
  }
  matrix_buffer_size_ = size;

  // param buffer size
  size = bits * 3;
  uint_t qb = this->num_qubits_ * 4;
  if (this->density_matrix_)
    qb /= 2;
  if (size < qb)
    size = qb;
  if (size < 4)
    size = 4;
  if (QV_MAX_REGISTERS + max_blocked_gates_ * 4 > size) {
    size = QV_MAX_REGISTERS + max_blocked_gates_ * 4;
  }
  params_buffer_size_ = size;

  if (shots > 1 && params_buffer_size_ < (uint_t)shots) {
    params_buffer_size_ = shots;
  }
}

template <typename data_t>
void DeviceChunkContainer<data_t>::ResizeMatrixBuffers(int bits,
                                                       int max_shots) {
  uint_t n = num_matrices_ + this->num_buffers_;

  if ((uint_t)bits != this->matrix_bits_) {
    calculate_matrix_buffer_size(bits, max_shots);
  }

  if (matrix_.size() < n * matrix_buffer_size_)
    matrix_.resize(n * matrix_buffer_size_);

  if (params_.size() < n * params_buffer_size_)
    params_.resize(n * params_buffer_size_);
}

template <typename data_t>
void DeviceChunkContainer<data_t>::StoreMatrix(
    const std::vector<std::complex<double>> &mat, uint_t iChunk) const {
  set_device();

#ifdef AER_THRUST_GPU
  cudaMemcpyAsync(matrix_pointer(iChunk), &mat[0],
                  mat.size() * sizeof(thrust::complex<double>),
                  cudaMemcpyHostToDevice, stream(iChunk));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::stringstream str;
    str << "ChunkContainer::StoreMatrix size = " << mat.size()
        << " iChunk = " << iChunk << " : " << cudaGetErrorName(err);
    throw std::runtime_error(str.str());
  }
#else
  uint_t offset;
  if (iChunk >= this->num_chunks_)
    offset = (num_matrices_ + iChunk - this->num_chunks_) * matrix_buffer_size_;
  else {
    if (num_matrices_ == 1)
      offset = 0;
    else
      offset = iChunk * matrix_buffer_size_;
  }
  thrust::copy_n(mat.begin(), mat.size(), matrix_.begin() + offset);
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::StoreMatrix(const std::complex<double> *mat,
                                               uint_t iChunk,
                                               uint_t size) const {
  set_device();

#ifdef AER_THRUST_GPU
  cudaMemcpyAsync(matrix_pointer(iChunk), mat,
                  size * sizeof(thrust::complex<double>),
                  cudaMemcpyHostToDevice, stream(iChunk));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::stringstream str;
    str << "ChunkContainer::StoreMatrix size = " << size
        << " iChunk = " << iChunk << " : " << cudaGetErrorName(err);
    throw std::runtime_error(str.str());
  }

#else
  uint_t offset;
  if (iChunk >= this->num_chunks_)
    offset = (num_matrices_ + iChunk - this->num_chunks_) * matrix_buffer_size_;
  else {
    if (num_matrices_ == 1)
      offset = 0;
    else
      offset = iChunk * matrix_buffer_size_;
  }
  thrust::copy_n(mat, mat + size, matrix_.begin() + offset);
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::StoreUintParams(
    const std::vector<uint_t> &prm, uint_t iChunk) const {
  set_device();

#ifdef AER_THRUST_GPU
  cudaMemcpyAsync(param_pointer(iChunk), &prm[0], prm.size() * sizeof(uint_t),
                  cudaMemcpyHostToDevice, stream(iChunk));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::stringstream str;
    str << "ChunkContainer::StoreUintParams size = " << prm.size() << "/"
        << params_.size() << " iChunk = " << iChunk << " : "
        << cudaGetErrorName(err);
    throw std::runtime_error(str.str());
  }
#else
  uint_t offset;
  if (iChunk >= this->num_chunks_)
    offset = (num_matrices_ + iChunk - this->num_chunks_) * params_buffer_size_;
  else {
    if (num_matrices_ == 1)
      offset = 0;
    else
      offset = iChunk * params_buffer_size_;
  }
  thrust::copy_n(prm.begin(), prm.size(), params_.begin() + offset);
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::CopyIn(Chunk<data_t> &src, uint_t iChunk) {
  uint_t size = 1ull << this->chunk_bits_;
#ifdef AER_THRUST_GPU
  if (src.device() >= 0) {
    if (peer_access(src.device())) {
      cudaMemcpyAsync(chunk_pointer(iChunk), src.pointer(),
                      size * sizeof(thrust::complex<data_t>),
                      cudaMemcpyDeviceToDevice, stream(iChunk));
    } else {
      cudaMemcpyPeerAsync(chunk_pointer(iChunk), device_id_, src.pointer(),
                          src.device(), size, stream(iChunk));
    }
  } else {
    cudaMemcpyAsync(chunk_pointer(iChunk), src.pointer(),
                    size * sizeof(thrust::complex<data_t>),
                    cudaMemcpyHostToDevice, stream(iChunk));
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::stringstream str;
    str << "DeviceChunkContainer::CopyIn : " << cudaGetErrorName(err);
    throw std::runtime_error(str.str());
  }

#else
  thrust::copy_n(src.pointer(), size,
                 data_.begin() + (iChunk << this->chunk_bits_));
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::CopyOut(Chunk<data_t> &dest, uint_t iChunk) {
  uint_t size = 1ull << this->chunk_bits_;

#ifdef AER_THRUST_GPU
  if (dest.device() >= 0) {
    if (peer_access(dest.device())) {
      cudaMemcpyAsync(dest.pointer(), chunk_pointer(iChunk),
                      size * sizeof(thrust::complex<data_t>),
                      cudaMemcpyDeviceToDevice, stream(iChunk));
    } else {
      cudaMemcpyPeerAsync(dest.pointer(), dest.device(), chunk_pointer(iChunk),
                          device_id_, size, stream(iChunk));
    }
  } else {
    cudaMemcpyAsync(dest.pointer(), chunk_pointer(iChunk),
                    size * sizeof(thrust::complex<data_t>),
                    cudaMemcpyDeviceToHost, stream(iChunk));
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::stringstream str;
    str << "DeviceChunkContainer::CopyOut " << dest.pointer() << ","
        << chunk_pointer(iChunk) << " size = " << size << " : "
        << cudaGetErrorName(err);
    throw std::runtime_error(str.str());
  }

#else
  thrust::copy_n(data_.begin() + (iChunk << this->chunk_bits_), size,
                 dest.pointer());
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::CopyIn(thrust::complex<data_t> *src,
                                          uint_t iChunk, uint_t size) {
  uint_t this_size = 1ull << this->chunk_bits_;
  if (this_size < size) {
    std::stringstream str;
    str << "DeviceChunkContainer::CopyIn chunk size " << this_size
        << " is less than " << size;
    throw std::runtime_error(str.str());
  }

  synchronize(iChunk);
  thrust::copy_n(src, size, data_.begin() + (iChunk << this->chunk_bits_));
}

template <typename data_t>
void DeviceChunkContainer<data_t>::CopyOut(thrust::complex<data_t> *dest,
                                           uint_t iChunk, uint_t size) {
  uint_t this_size = 1ull << this->chunk_bits_;
  if (this_size < size) {
    std::stringstream str;
    str << "DeviceChunkContainer::CopyOut chunk size " << this_size
        << " is less than " << size;
    throw std::runtime_error(str.str());
  }
  synchronize(iChunk);
  thrust::copy_n(data_.begin() + (iChunk << this->chunk_bits_), size, dest);
}

template <typename data_t>
void DeviceChunkContainer<data_t>::Swap(Chunk<data_t> &src, uint_t iChunk,
                                        uint_t dest_offset, uint_t src_offset,
                                        uint_t size_in, bool write_back) {
  uint_t size = size_in;
  if (size == 0)
    size = 1ull << this->chunk_bits_;

  set_device();
#ifdef AER_THRUST_GPU
  if (src.device() >= 0) {
    if (peer_access(src.device())) {
      this->Execute(BufferSwap_func<data_t>(chunk_pointer(iChunk) + dest_offset,
                                            src.pointer() + src_offset, size,
                                            write_back),
                    iChunk, 0, 1);
    } else {
      thrust::complex<data_t> *pBuffer = buffer_pointer();
      thrust::complex<data_t> *pSrc = src.pointer();
      cudaMemcpyPeerAsync(pBuffer + dest_offset, device_id_, pSrc + src_offset,
                          src.device(), size * sizeof(thrust::complex<data_t>),
                          stream(iChunk));
      this->Execute(BufferSwap_func<data_t>(chunk_pointer(iChunk) + dest_offset,
                                            pBuffer + dest_offset, size, true),
                    iChunk, 0, 1);
      cudaMemcpyPeerAsync(
          pSrc + src_offset, src.device(), pBuffer + dest_offset, device_id_,
          size * sizeof(thrust::complex<data_t>), stream(iChunk));
    }
  } else {
    thrust::complex<data_t> *pBuffer = buffer_pointer();
    thrust::complex<data_t> *pSrc = src.pointer();
    cudaMemcpyAsync(pBuffer + dest_offset, pSrc + src_offset,
                    size * sizeof(thrust::complex<data_t>),
                    cudaMemcpyHostToDevice, stream(this->num_chunks_));
    this->Execute(BufferSwap_func<data_t>(chunk_pointer(iChunk) + dest_offset,
                                          pBuffer + dest_offset, size, true),
                  iChunk, 0, 1);
    cudaMemcpyAsync(pSrc + src_offset, pBuffer + dest_offset,
                    size * sizeof(thrust::complex<data_t>),
                    cudaMemcpyDeviceToHost, stream(this->num_chunks_));
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::stringstream str;
    str << "DeviceChunkContainer::Swap : " << cudaGetErrorName(err);
    throw std::runtime_error(str.str());
  }

#else
  thrust::swap_ranges(thrust::device, chunk_pointer(iChunk) + dest_offset,
                      chunk_pointer(iChunk) + dest_offset + size,
                      src.pointer() + src_offset);
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::Zero(uint_t iChunk, uint_t count) {
  set_device();
#ifdef AER_THRUST_GPU
  thrust::fill_n(thrust_gpu::par.on(stream(iChunk)),
                 data_.begin() + (iChunk << this->chunk_bits_), count, 0.0);
#else
  if (this->omp_threads_ > 1)
    thrust::fill_n(thrust::device,
                   data_.begin() + (iChunk << this->chunk_bits_), count, 0.0);
  else
    thrust::fill_n(thrust::seq, data_.begin() + (iChunk << this->chunk_bits_),
                   count, 0.0);
#endif
}

template <typename data_t>
reg_t DeviceChunkContainer<data_t>::sample_measure(
    uint_t iChunk, const std::vector<double> &rnds, uint_t stride, bool dot,
    uint_t count) const {
  const int_t SHOTS = rnds.size();
  reg_t samples(SHOTS, 0);

  set_device();

  strided_range<thrust::complex<data_t> *> iter(
      chunk_pointer(iChunk), chunk_pointer(iChunk + count), stride);

#ifdef AER_THRUST_GPU

  if (dot)
    thrust::transform_inclusive_scan(thrust_gpu::par.on(stream(iChunk)),
                                     iter.begin(), iter.end(), iter.begin(),
                                     complex_dot_scan<data_t>(),
                                     thrust::plus<thrust::complex<data_t>>());
  else
    thrust::inclusive_scan(thrust_gpu::par.on(stream(iChunk)), iter.begin(),
                           iter.end(), iter.begin(),
                           thrust::plus<thrust::complex<data_t>>());

  uint_t i, nshots, size;
  uint_t iBuf = 0;
  if (multi_shots_ && count == 1) {
    iBuf = iChunk;
    size = matrix_buffer_size_ * 2;
    if (size > params_buffer_size_)
      size = params_buffer_size_;
  } else {
    size = matrix_.size() * 2;
    if (size > params_.size())
      size = params_.size();
  }

  double *pRnd = (double *)matrix_pointer(iBuf);
  uint_t *pSmp = param_pointer(iBuf);
  thrust::device_ptr<double> rnd_dev_ptr = thrust::device_pointer_cast(pRnd);

  for (i = 0; i < SHOTS; i += size) {
    nshots = size;
    if (i + nshots > SHOTS)
      nshots = SHOTS - i;

    cudaMemcpyAsync(pRnd, &rnds[i], nshots * sizeof(double),
                    cudaMemcpyHostToDevice, stream(iChunk));

    thrust::lower_bound(thrust_gpu::par.on(stream(iChunk)), iter.begin(),
                        iter.end(), rnd_dev_ptr, rnd_dev_ptr + nshots,
                        params_.begin() + (iBuf * params_buffer_size_),
                        complex_less<data_t>());

    cudaMemcpyAsync(&samples[i], pSmp, nshots * sizeof(uint_t),
                    cudaMemcpyDeviceToHost, stream(iChunk));
  }
  cudaStreamSynchronize(stream(iChunk));
#else
  if (this->omp_threads_ > 1) {
    if (dot)
      thrust::transform_inclusive_scan(thrust::device, iter.begin(), iter.end(),
                                       iter.begin(), complex_dot_scan<data_t>(),
                                       thrust::plus<thrust::complex<data_t>>());
    else
      thrust::inclusive_scan(thrust::device, iter.begin(), iter.end(),
                             iter.begin(),
                             thrust::plus<thrust::complex<data_t>>());

    thrust::lower_bound(thrust::device, iter.begin(), iter.end(), rnds.begin(),
                        rnds.begin() + SHOTS, samples.begin(),
                        complex_less<data_t>());
  } else {
    if (dot)
      thrust::transform_inclusive_scan(thrust::seq, iter.begin(), iter.end(),
                                       iter.begin(), complex_dot_scan<data_t>(),
                                       thrust::plus<thrust::complex<data_t>>());
    else
      thrust::inclusive_scan(thrust::seq, iter.begin(), iter.end(),
                             iter.begin(),
                             thrust::plus<thrust::complex<data_t>>());

    thrust::lower_bound(thrust::seq, iter.begin(), iter.end(), rnds.begin(),
                        rnds.begin() + SHOTS, samples.begin(),
                        complex_less<data_t>());
  }
#endif

  return samples;
}

// set qubits to be blocked
template <typename data_t>
void DeviceChunkContainer<data_t>::set_blocked_qubits(uint_t iChunk,
                                                      const reg_t &qubits) {
  if (num_matrices_ == 1 && iChunk > 1 && iChunk < this->num_chunks_) {
    // only the first chunk can store (multi-chunk mode)
    return;
  }
  uint_t iBlock;
  if (iChunk >= this->num_chunks_) { // for buffer chunks
    iBlock = num_matrices_ + iChunk - this->num_chunks_;
  } else {
    iBlock = iChunk;
  }

  if (num_blocked_gates_[iBlock] > 0) {
    apply_blocked_gates(iChunk);
  }

  auto qubits_sorted = qubits;
  std::sort(qubits_sorted.begin(), qubits_sorted.end());

  uint_t i;
  for (i = 0; i < qubits.size(); i++) {
    blocked_qubits_holder_[iBlock * QV_MAX_REGISTERS + i] = qubits_sorted[i];
  }
#ifdef AER_THRUST_GPU
  set_device();
  cudaMemcpyAsync(param_pointer(iChunk), (uint_t *)&qubits_sorted[0],
                  qubits.size() * sizeof(uint_t), cudaMemcpyHostToDevice,
                  stream(iChunk));
#endif

  num_blocked_gates_[iBlock] = 0;
  num_blocked_matrix_[iBlock] = 0;
  num_blocked_qubits_[iBlock] = qubits.size();
}

template <typename data_t>
class GeneralMatrixMult2x2 : public GateFuncBase<data_t> {
protected:
  thrust::complex<double> m0_, m1_, m2_, m3_;
  uint_t mask_;
  uint_t offset_;

public:
  GeneralMatrixMult2x2(const cvector_t<double> &mat, int q, uint_t mask) {
    m0_ = mat[0];
    m1_ = mat[1];
    m2_ = mat[2];
    m3_ = mat[3];

    mask_ = mask;

    offset_ = 1ull << q;
  }

  __host__ __device__ void operator()(const uint_t &i) const {
    uint_t i0, i1;
    thrust::complex<data_t> q0, q1;
    thrust::complex<data_t> *vec;

    vec = this->data_;

    i1 = i & (offset_ - 1);
    i0 = (i - i1) << 1;
    i0 += i1;
    i1 = i0 + offset_;

    q0 = vec[i0];
    q1 = vec[i1];

    if ((i0 & mask_) == mask_)
      vec[i0] = m0_ * q0 + m2_ * q1;
    if ((i1 & mask_) == mask_)
      vec[i1] = m1_ * q0 + m3_ * q1;
  }
  const char *name(void) { return "general_mult2x2"; }
};

// queue gate for blocked execution
template <typename data_t>
void DeviceChunkContainer<data_t>::queue_blocked_gate(
    uint_t iChunk, char gate, uint_t qubit, uint_t mask,
    const std::complex<double> *pMat) {
  if (num_matrices_ == 1 && iChunk > 1 && iChunk < this->num_chunks_) {
    // only the first chunk can store (multi-chunk mode)
    return;
  }

  cvector_t<double> mat(4, 0.0);
  uint_t iBlock;
  if (iChunk >= this->num_chunks_) { // for buffer chunks
    iBlock = num_matrices_ + iChunk - this->num_chunks_;
  } else {
    iBlock = iChunk;
  }

  if (num_blocked_gates_[iBlock] >= max_blocked_gates_ && !mega_active_) {
    apply_blocked_gates(iChunk);
  }

#ifdef AER_THRUST_GPU
  BlockedGateParams params;

  params.mask_ = mask;
  params.gate_ = gate;
  if (gate == 'u' && pMat != NULL) {
    bool real_matrix = true;
    for (int i = 0; i < 4; i++)
      real_matrix &= (pMat[i].imag() == 0.0);
    if (real_matrix)
      params.gate_ = 'r';
  }
  params.qubit_ = 0;
  for (uint_t i = 0; i < num_blocked_qubits_[iBlock]; i++) {
    if (blocked_qubits_holder_[iBlock * QV_MAX_REGISTERS + i] == qubit) {
      params.qubit_ = i;
      break;
    }
  }
  blocked_params_host_[iBlock].push_back(params);

  if (pMat != NULL) {
    auto &staged = blocked_matrix_host_[iBlock];
    if (gate == 'd') { // diagonal matrix
      staged.push_back(pMat[0]);
      staged.push_back(pMat[1]);
      num_blocked_matrix_[iBlock] += 2;
    } else if (gate == 'p') { // phase
      staged.push_back(pMat[0]);
      num_blocked_matrix_[iBlock] += 1;
    } else {
      staged.push_back(pMat[0]);
      staged.push_back(pMat[2]);
      staged.push_back(pMat[3]);
      staged.push_back(pMat[1]);
      num_blocked_matrix_[iBlock] += 4;
    }
  }
  num_blocked_gates_[iBlock]++;

#else
  switch (gate) {
  case 'x':
    mat[1] = 1.0;
    mat[2] = 1.0;
    break;
  case 'y':
    mat[1] = std::complex<double>(0.0, -1.0);
    mat[2] = std::complex<double>(0.0, 1.0);
    break;
  case 'p':
    if (pMat) {
      mat[0] = 1.0;
      mat[3] = pMat[0];
    }
    break;
  case 'd':
    if (pMat) {
      mat[0] = pMat[0];
      mat[3] = pMat[1];
    }
    break;
  default:
    if (pMat) {
      mat[0] = pMat[0];
      mat[1] = pMat[1];
      mat[2] = pMat[2];
      mat[3] = pMat[3];
    }
    break;
  }
  uint_t count = 1;
  if (num_matrices_ == 1)
    count = this->chunk_bits_;
  this->Execute(GeneralMatrixMult2x2<data_t>(mat, qubit, mask), iChunk, 0,
                count);

#endif
}

#ifdef AER_THRUST_GPU

__host__ __device__ inline int blocked_gate_num_coeffs(char gate) {
  switch (gate) {
  case 'x':
  case 'y':
    return 0;
  case 'p':
    return 1;
  case 'd':
    return 2;
  default:
    return 4;
  }
}

__host__ __device__ inline bool blocked_gate_needs_partner(char gate) {
  return gate != 'p' && gate != 'd';
}

template <typename data_t>
__device__ __forceinline__ thrust::complex<data_t>
blocked_coeff(const thrust::complex<double> &c) {
  return thrust::complex<data_t>(static_cast<data_t>(c.real()),
                                 static_cast<data_t>(c.imag()));
}

template <typename data_t>
__device__ __forceinline__ thrust::complex<data_t>
blocked_gate_apply(const thrust::complex<data_t> &q,
                   const thrust::complex<data_t> &qp, char gate, bool bit1,
                   const thrust::complex<double> *m) {
  switch (gate) {
  case 'x':
    return qp;
  case 'y': 
    return bit1 ? thrust::complex<data_t>(-qp.imag(), qp.real())
                : thrust::complex<data_t>(qp.imag(), -qp.real());
  case 'p': 
    return bit1 ? q * blocked_coeff<data_t>(m[0]) : q;
  case 'd':
    return q * blocked_coeff<data_t>(m[bit1 ? 1 : 0]);
  case 'r': { 
    const data_t a = static_cast<data_t>(m[bit1 ? 2 : 0].real());
    const data_t b = static_cast<data_t>(m[bit1 ? 3 : 1].real());
    return thrust::complex<data_t>(a * q.real() + b * qp.real(),
                                   a * q.imag() + b * qp.imag());
  }
  default:
    return blocked_coeff<data_t>(m[bit1 ? 2 : 0]) * q +
           blocked_coeff<data_t>(m[bit1 ? 3 : 1]) * qp;
  }
}

template <typename qubit_t>
__device__ __forceinline__ uint_t blocked_gate_index(uint_t i, uint_t lane,
                                                     int num_qubits,
                                                     const qubit_t *qubits) {
  uint_t idx = 0;
  uint_t ii = i >> num_qubits;
  for (int j = 0; j < num_qubits; j++) {
    const uint_t offset = (1ull << qubits[j]);
    const uint_t t = ii & (offset - 1);
    idx += t;
    ii = (ii - t) << 1;

    if (((lane >> j) & 1) != 0) {
      idx += offset;
    }
  }
  return idx + ii;
}


template <typename data_t>
__device__ __forceinline__ thrust::complex<data_t>
blocked_gates_exchange(thrust::complex<data_t> q, uint_t idx, uint_t tid,
                       int num_gates, const BlockedGateParams *params,
                       const thrust::complex<double> *matrix,
                       thrust::complex<data_t> *buf) {
  for (int j = 0; j < num_gates; j++) {
    const BlockedGateParams p = params[j];
    const bool active = (idx & p.mask_) == p.mask_; // control bits
    const bool bit1 = ((tid >> p.qubit_) & 1) != 0;

    if (!blocked_gate_needs_partner(p.gate_)) {
      if (active)
        q = blocked_gate_apply<data_t>(q, q, p.gate_, bit1, matrix);
    } else if (p.qubit_ < 5) {
      if (__any_sync(0xffffffff, active)) {
        const data_t qr = __shfl_xor_sync(0xffffffff, q.real(), 1u << p.qubit_);
        const data_t qi = __shfl_xor_sync(0xffffffff, q.imag(), 1u << p.qubit_);
        if (active)
          q = blocked_gate_apply<data_t>(q, thrust::complex<data_t>(qr, qi),
                                         p.gate_, bit1, matrix);
      }
    } else if (__syncthreads_or(active)) {
      buf[tid] = q;
      __syncthreads();
      const thrust::complex<data_t> qp = buf[tid ^ (1u << p.qubit_)];
      if (active)
        q = blocked_gate_apply<data_t>(q, qp, p.gate_, bit1, matrix);
    }
    matrix += blocked_gate_num_coeffs(p.gate_);
  }
  return q;
}

template <typename data_t>
__global__ void
dev_apply_register_blocked_gates(thrust::complex<data_t> *data, int num_gates,
                                 int num_qubits, const uint_t *qubits,
                                 const BlockedGateParams *params,
                                 const thrust::complex<double> *matrix) {
  const uint_t i = blockIdx.x * (uint_t)blockDim.x + threadIdx.x;
  const uint_t lane = threadIdx.x & (_WS - 1);
  const uint_t idx = blocked_gate_index(i, lane, num_qubits, qubits);

  thrust::complex<data_t> q = data[idx];

  for (int j = 0; j < num_gates; j++) {
    const BlockedGateParams p = params[j];
    const bool active = (idx & p.mask_) == p.mask_; // control bits
    const bool bit1 = ((lane >> p.qubit_) & 1) != 0;

    if (blocked_gate_needs_partner(p.gate_)) {
      if (__any_sync(0xffffffff, active)) {
        const data_t qr = __shfl_xor_sync(0xffffffff, q.real(), 1u << p.qubit_);
        const data_t qi = __shfl_xor_sync(0xffffffff, q.imag(), 1u << p.qubit_);
        if (active)
          q = blocked_gate_apply<data_t>(q, thrust::complex<data_t>(qr, qi),
                                         p.gate_, bit1, matrix);
      }
    } else if (active) {
      q = blocked_gate_apply<data_t>(q, q, p.gate_, bit1, matrix);
    }
    matrix += blocked_gate_num_coeffs(p.gate_);
  }

  data[idx] = q;
}

// Same as above for 6-10 blocked qubits.
template <typename data_t>
__global__ void dev_apply_shared_memory_blocked_gates(
    thrust::complex<data_t> *data, int num_gates, int num_qubits,
    const uint_t *qubits, const BlockedGateParams *params,
    const thrust::complex<double> *matrix) {
  __shared__ thrust::complex<data_t> buf[1024];
  const uint_t tid = threadIdx.x;
  const uint_t i = blockIdx.x * (uint_t)blockDim.x + tid;
  const uint_t idx = blocked_gate_index(i, tid, num_qubits, qubits);

  thrust::complex<data_t> q = data[idx];
  q = blocked_gates_exchange<data_t>(q, idx, tid, num_gates, params, matrix,
                                     buf);
  data[idx] = q;
}

#ifdef AER_THRUST_CUDA

__device__ __forceinline__ void mega_wait_flag(const unsigned *flag) {
  unsigned v;
  do {
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(flag)
                 : "memory");
  } while (v == 0);
}

__device__ __forceinline__ void mega_set_flag(unsigned *flag) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(flag), "r"(1u)
               : "memory");
}


__device__ __forceinline__ uint_t mega_tile_of(uint_t idx,
                                               const MegaRegion &reg,
                                               int log_threads) {
  uint_t x = idx;
  for (int j = (int)reg.nq - 1; j >= 0; j--) {
    const uint_t q = reg.qubits[j];
    x = ((x >> (q + 1)) << q) | (x & ((1ull << q) - 1));
  }
  return x >> (log_threads - (int)reg.nq);
}

template <typename data_t>
__global__ void __launch_bounds__(1024)
    dev_apply_megakernel(thrust::complex<data_t> *data, uint_t size,
                         int num_regions, const MegaRegion *regions,
                         const BlockedGateParams *gates,
                         const thrust::complex<double> *coeffs,
                         unsigned *flags) {
  namespace cg = cooperative_groups;
  __shared__ thrust::complex<data_t> buf[1024];
  const uint_t tid = threadIdx.x;
  const uint_t num_blocks = size / blockDim.x;
  const int log_threads = __ffs(blockDim.x) - 1;

  for (int r = 0; r < num_regions; r++) {
    const MegaRegion &reg = regions[r];
    for (uint_t b = blockIdx.x; b < num_blocks; b += gridDim.x) {
      const uint_t i = b * blockDim.x + tid;
      const uint_t idx = blocked_gate_index(i, tid, (int)reg.nq, reg.qubits);
      if (flags && r > 0) {
        const uint_t tile = mega_tile_of(idx, regions[r - 1], log_threads);
        const unsigned same = __match_any_sync(0xffffffffu, tile);
        if ((unsigned)(__ffs(same) - 1) == (tid & 31))
          mega_wait_flag(flags + (uint_t)(r - 1) * num_blocks + tile);
        __syncwarp();
      }
      thrust::complex<data_t> q = data[idx];
      q = blocked_gates_exchange<data_t>(q, idx, tid, (int)reg.num_gates,
                                         gates + reg.gate_off,
                                         coeffs + reg.coeff_off, buf);
      data[idx] = q;
      if (flags && r + 1 < num_regions) {
        __syncthreads();
        if (tid == 0) {
          __threadfence();
          mega_set_flag(flags + (uint_t)r * num_blocks + b);
        }
      }
    }
    if (!flags && r + 1 < num_regions)
      cg::this_grid().sync();
  }
}
#endif // AER_THRUST_CUDA

#endif // AER_THRUST_GPU


template <typename data_t>
void DeviceChunkContainer<data_t>::launch_blocked_gates(
    uint_t iChunk, uint_t nq, const uint_t *qubits,
    const BlockedGateParams *gates, uint_t ngates,
    const std::complex<double> *coeffs, uint_t ncoeffs) {
#ifdef AER_THRUST_GPU
  set_device();

  uint_t *pQubits = param_pointer(iChunk);
  BlockedGateParams *pParams = (BlockedGateParams *)(pQubits + nq);
  thrust::complex<double> *pMatrix = matrix_pointer(iChunk);


  cudaMemcpyAsync(pQubits, qubits, nq * sizeof(uint_t), cudaMemcpyHostToDevice,
                  stream(iChunk));
  cudaMemcpyAsync(pParams, gates, ngates * sizeof(BlockedGateParams),
                  cudaMemcpyHostToDevice, stream(iChunk));
  if (ncoeffs > 0) {
    cudaMemcpyAsync(pMatrix, coeffs, ncoeffs * sizeof(thrust::complex<double>),
                    cudaMemcpyHostToDevice, stream(iChunk));
  }

  uint_t size;
  if (num_matrices_ == 1) {
    size = this->num_chunks_ << this->chunk_bits_;
  } else {
    size = 1ull << this->chunk_bits_;
  }

  uint_t nt = (nq < 6) ? 256 : std::max<uint_t>(256, 1ull << nq);
  uint_t nb = 1;
  if (nt > size) {
    nt = size;
  } else {
    nb = (size + nt - 1) / nt;
  }

  if (nq < 6) {
    dev_apply_register_blocked_gates<data_t><<<nb, nt, 0, stream(iChunk)>>>(
        chunk_pointer(iChunk), ngates, nq, pQubits, pParams, pMatrix);
  } else {
    dev_apply_shared_memory_blocked_gates<data_t>
        <<<nb, nt, 0, stream(iChunk)>>>(chunk_pointer(iChunk), ngates, nq,
                                        pQubits, pParams, pMatrix);
  }
#endif
}

// do all gates stored in queue
template <typename data_t>
void DeviceChunkContainer<data_t>::apply_blocked_gates(uint_t iChunk) {
  if (num_matrices_ == 1 && iChunk > 1 && iChunk < this->num_chunks_) {
    // only the first chunk can apply
    return;
  }
  uint_t iBlock;
  if (iChunk >= this->num_chunks_) { // for buffer chunks
    iBlock = num_matrices_ + iChunk - this->num_chunks_;
  } else {
    iBlock = iChunk;
  }

  if (mega_active_ && iChunk == 0) {
    close_mega_region(iBlock);
    return;
  }

  if (num_blocked_gates_[iBlock] == 0)
    return;

#ifdef AER_THRUST_GPU
  auto &staged_params = blocked_params_host_[iBlock];
  auto &staged_matrix = blocked_matrix_host_[iBlock];
  launch_blocked_gates(iChunk, num_blocked_qubits_[iBlock],
                       &blocked_qubits_holder_[iBlock * QV_MAX_REGISTERS],
                       staged_params.data(), staged_params.size(),
                       staged_matrix.data(), staged_matrix.size());
  staged_params.clear();
  staged_matrix.clear();
#endif

  num_blocked_gates_[iBlock] = 0;
  num_blocked_matrix_[iBlock] = 0;
}

template <typename data_t>
void DeviceChunkContainer<data_t>::close_mega_region(uint_t iBlock) {
  if (num_blocked_gates_[iBlock] == 0)
    return;

  auto &staged_params = blocked_params_host_[iBlock];
  auto &staged_matrix = blocked_matrix_host_[iBlock];

  MegaRegion region;
  region.nq = num_blocked_qubits_[iBlock];
  region.num_gates = staged_params.size();
  region.gate_off = mega_gates_.size();
  region.coeff_off = mega_coeffs_.size();
  for (uint_t i = 0; i < QV_MAX_REGISTERS; i++) {
    region.qubits[i] =
        (i < region.nq) ? blocked_qubits_holder_[iBlock * QV_MAX_REGISTERS + i]
                        : 0;
  }
  mega_regions_.push_back(region);
  mega_gates_.insert(mega_gates_.end(), staged_params.begin(),
                     staged_params.end());
  mega_coeffs_.insert(mega_coeffs_.end(), staged_matrix.begin(),
                      staged_matrix.end());

  staged_params.clear();
  staged_matrix.clear();
  num_blocked_gates_[iBlock] = 0;
  num_blocked_matrix_[iBlock] = 0;
}

template <typename data_t>
void DeviceChunkContainer<data_t>::begin_megakernel(uint_t iChunk,
                                                    bool dataflow) {
  mega_active_ = false;
  mega_dataflow_ = dataflow;
#ifdef AER_THRUST_CUDA
  if (iChunk != 0 || this->num_chunks_ != 1 || this->chunk_bits_ < 5)
    return;
  if (mega_coop_supported_ < 0) {
    int value = 0;
    set_device();
    if (cudaDeviceGetAttribute(&value, cudaDevAttrCooperativeLaunch,
                               device_id_) != cudaSuccess) {
      cudaGetLastError();
      value = 0;
    }
    mega_coop_supported_ = (value != 0);
  }
  if (!mega_coop_supported_)
    return;
  mega_regions_.clear();
  mega_gates_.clear();
  mega_coeffs_.clear();
  mega_active_ = true;
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::end_megakernel(uint_t iChunk) {
  if (!mega_active_)
    return;
  close_mega_region(0);
  mega_active_ = false;

  if (!mega_regions_.empty()) {
    launch_megakernel(iChunk);
  }
  mega_regions_.clear();
  mega_gates_.clear();
  mega_coeffs_.clear();
}

template <typename data_t>
void DeviceChunkContainer<data_t>::run_mega_regions(uint_t iChunk,
                                                    size_t first) {
#ifdef AER_THRUST_GPU
  for (size_t r = first; r < mega_regions_.size(); r++) {
    const MegaRegion &region = mega_regions_[r];
    uint_t qubits[QV_MAX_REGISTERS];
    for (uint_t i = 0; i < region.nq; i++)
      qubits[i] = region.qubits[i];

    uint_t gate = region.gate_off;
    uint_t coeff = region.coeff_off;
    uint_t remaining = region.num_gates;
    while (remaining > 0) {
      const uint_t n = std::min<uint_t>(remaining, max_blocked_gates_);
      uint_t ncoeffs = 0;
      for (uint_t g = 0; g < n; g++)
        ncoeffs += blocked_gate_num_coeffs(mega_gates_[gate + g].gate_);
      launch_blocked_gates(iChunk, region.nq, qubits, &mega_gates_[gate], n,
                           mega_coeffs_.data() + coeff, ncoeffs);
      gate += n;
      coeff += ncoeffs;
      remaining -= n;
    }
  }
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::launch_megakernel(uint_t iChunk) {
#ifdef AER_THRUST_CUDA
  set_device();

  const size_t num_regions = mega_regions_.size();
  auto align = [](size_t x) { return (x + 15) & ~(size_t)15; };
  const size_t off_gates = align(num_regions * sizeof(MegaRegion));
  const size_t off_coeffs =
      align(off_gates + mega_gates_.size() * sizeof(BlockedGateParams));
  const size_t total =
      off_coeffs + mega_coeffs_.size() * sizeof(thrust::complex<double>);

  if (total > mega_dev_cap_) {
    if (mega_dev_buf_)
      cudaFree(mega_dev_buf_);
    mega_dev_buf_ = nullptr;
    mega_dev_cap_ = 0;
    const size_t cap = std::max<size_t>(total, 4096);
    if (cudaMalloc(&mega_dev_buf_, cap) != cudaSuccess) {
      cudaGetLastError();
      mega_dev_buf_ = nullptr;
      run_mega_regions(iChunk, 0);
      return;
    }
    mega_dev_cap_ = cap;
  }

  std::vector<unsigned char> packed(total);
  memcpy(packed.data(), mega_regions_.data(), num_regions * sizeof(MegaRegion));
  memcpy(packed.data() + off_gates, mega_gates_.data(),
         mega_gates_.size() * sizeof(BlockedGateParams));
  if (!mega_coeffs_.empty())
    memcpy(packed.data() + off_coeffs, mega_coeffs_.data(),
           mega_coeffs_.size() * sizeof(thrust::complex<double>));
  if (cudaMemcpyAsync(mega_dev_buf_, packed.data(), total,
                      cudaMemcpyHostToDevice, stream(iChunk)) != cudaSuccess) {
    cudaGetLastError();
    run_mega_regions(iChunk, 0);
    return;
  }

  const uint_t size = 1ull << this->chunk_bits_;
  uint_t nt = 256;
  for (const auto &region : mega_regions_)
    nt = std::max<uint_t>(nt, 1ull << region.nq);
  nt = std::min<uint_t>(nt, size);

  int blocks_per_sm = 0;
  int num_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, dev_apply_megakernel<data_t>, (int)nt, 0);
  cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, device_id_);
  const uint_t grid =
      std::min<uint_t>((uint_t)blocks_per_sm * num_sm, size / nt);
  if (grid == 0) {
    cudaGetLastError();
    run_mega_regions(iChunk, 0);
    return;
  }

  const uint_t state_bytes = size * sizeof(thrust::complex<data_t>);
  size_t per_launch =
      std::max<uint_t>(1, (32ull << 30) / std::max<uint_t>(state_bytes, 1));

  const uint_t num_tiles = size / nt;
  bool use_flags = mega_dataflow_;
  if (use_flags) {
    constexpr size_t kMaxFlagBytes = 64ull << 20;
    const size_t regions_fit = kMaxFlagBytes / (num_tiles * sizeof(unsigned));
    if (regions_fit < 2) {
      use_flags = false; // too many tiles: use grid synchronization
    } else {
      per_launch = std::min<size_t>(per_launch, regions_fit);
      const size_t need = std::min<size_t>(per_launch, num_regions) *
                          num_tiles * sizeof(unsigned);
      if (need > mega_flags_cap_) {
        if (mega_flags_)
          cudaFree(mega_flags_);
        mega_flags_ = nullptr;
        mega_flags_cap_ = 0;
        if (cudaMalloc((void **)&mega_flags_, need) != cudaSuccess) {
          cudaGetLastError();
          mega_flags_ = nullptr;
          use_flags = false;
        } else {
          mega_flags_cap_ = need;
        }
      }
    }
  }

  thrust::complex<data_t> *data = chunk_pointer(iChunk);
  const MegaRegion *dev_regions = (const MegaRegion *)mega_dev_buf_;
  const BlockedGateParams *dev_gates =
      (const BlockedGateParams *)((char *)mega_dev_buf_ + off_gates);
  const thrust::complex<double> *dev_coeffs =
      (const thrust::complex<double> *)((char *)mega_dev_buf_ + off_coeffs);

  for (size_t first = 0; first < num_regions; first += per_launch) {
    uint_t arg_size = size;
    int arg_num = (int)std::min<size_t>(per_launch, num_regions - first);
    const MegaRegion *arg_regions = dev_regions + first;
    unsigned *arg_flags = use_flags ? mega_flags_ : nullptr;
    if (use_flags) {
      cudaMemsetAsync(mega_flags_, 0,
                      (size_t)arg_num * num_tiles * sizeof(unsigned),
                      stream(iChunk));
    }
    void *args[] = {&data,      &arg_size,   &arg_num,  &arg_regions,
                    &dev_gates, &dev_coeffs, &arg_flags};
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<const void *>(&dev_apply_megakernel<data_t>),
        dim3(grid), dim3(nt), args, 0, stream(iChunk));
    if (err != cudaSuccess) {
      cudaGetLastError();
      run_mega_regions(iChunk, first);
      return;
    }
  }
#else
  run_mega_regions(iChunk, 0);
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::copy_to_probability_buffer(
    std::vector<double> &buf, int pos) {
#ifdef AER_THRUST_GPU
  set_device();
  cudaMemcpyAsync(probability_buffer(0) + pos * this->num_chunks_, &buf[0],
                  buf.size() * sizeof(double), cudaMemcpyHostToDevice,
                  stream_[0]);
#else
  thrust::copy_n(buf.begin(), buf.size(), probability_buffer_.begin());
#endif
}

template <typename data_t>
void DeviceChunkContainer<data_t>::copy_reduce_buffer(std::vector<double> &ret,
                                                      uint_t iChunk,
                                                      uint_t num_val) const {
  uint_t count = ret.size();
  std::vector<double> tmp(count * reduce_buffer_size_);
#ifdef AER_THRUST_CUDA
  set_device();
  cudaMemcpyAsync(&tmp[0], reduce_buffer(iChunk),
                  reduce_buffer_size_ * count * sizeof(double),
                  cudaMemcpyDeviceToHost, stream(iChunk));
  cudaStreamSynchronize(stream(iChunk));
#else
  thrust::copy_n(reduce_buffer_.begin() + iChunk * reduce_buffer_size_,
                 count * reduce_buffer_size_, tmp.begin());
#endif

  for (uint_t i = 0; i < count; i++) {
    for (uint_t j = 0; j < num_val; j++)
      ret[i * num_val + j] = tmp[i * reduce_buffer_size_ + j];
  }
}

//------------------------------------------------------------------------------
} // end namespace Chunk
} // end namespace QV
} // end namespace AER
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
#endif // end module
