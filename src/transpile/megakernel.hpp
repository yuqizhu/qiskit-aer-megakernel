#ifndef _aer_transpile_megakernel_hpp_
#define _aer_transpile_megakernel_hpp_

#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>

#include "framework/config.hpp"
#include "framework/results/experiment_result.hpp"
#include "transpile/circuitopt.hpp"

namespace AER {
namespace Transpile {
class Megakernel : public CircuitOptimization {
public:
  Megakernel() = default;

  void optimize_circuit(Circuit &circ, Noise::NoiseModel &noise,
                        const Operations::OpSet &opset,
                        ExperimentResult &result) const override;

  void set_config(const Config &config) override;

  enum : uint_t { kMaxQubits = 10, kMinCircuitQubits = 5 };

  uint_t max_qubits = kMaxQubits;
  bool cooperative = true;
  bool dataflow = false;
  uint_t min_gates = 2;

private:
  bool is_blockable(const Operations::Op &op, uint_t &target) const;
};

void Megakernel::set_config(const Config &config) {
  CircuitOptimization::set_config(config);
  max_qubits = std::min<uint_t>(
      std::max<uint_t>(config.megakernel_max_qubits, 1), kMaxQubits);
  cooperative = config.megakernel_cooperative;
  dataflow = config.megakernel_dataflow;
}

bool Megakernel::is_blockable(const Operations::Op &op, uint_t &target) const {
  using Operations::OpType;
  switch (op.type) {
  case OpType::matrix:
    if (op.qubits.size() != 1 || op.mats.empty() || op.mats[0].size() != 4)
      return false;
    break;
  case OpType::diagonal_matrix:
    if (op.qubits.size() != 1 || op.params.size() != 2)
      return false;
    break;
  case OpType::gate: {
    static const std::unordered_set<std::string> single_qubit_gates = {
        "x",  "y",  "z", "h", "s", "sdg", "t",  "tdg", "p",  "u1",
        "u2", "u3", "u", "U", "r", "rx",  "ry", "rz",  "sx", "sxdg"};
    static const std::unordered_set<std::string> controlled_gates = {
        "cx",  "CX",  "cy",    "cz",   "cp",      "cu1",  "cu2",   "cu3",
        "cu",  "csx", "csxdg", "crx",  "cry",     "crz",  "ccx",   "ccz",
        "mcx", "mcy", "mcz",   "mcp",  "mcphase", "mcu1", "mcu2",  "mcu3",
        "mcu", "mcr", "mcrx",  "mcry", "mcrz",    "mcsx", "mcsxdg"};
    if (op.qubits.empty())
      return false;
    if (op.qubits.size() == 1) {
      if (single_qubit_gates.count(op.name) == 0 &&
          controlled_gates.count(op.name) == 0)
        return false;
    } else if (controlled_gates.count(op.name) == 0) {
      return false;
    }
    break;
  }
  default:
    return false;
  }
  target = op.qubits.back();
  return true;
}

inline void insert_sim_op(std::vector<Operations::Op> &out, const char *name,
                          const reg_t &qubits) {
  Operations::Op op;
  op.type = Operations::OpType::sim_op;
  op.name = name;
  op.string_params = {op.name};
  op.qubits = qubits;
  out.push_back(std::move(op));
}

void Megakernel::optimize_circuit(Circuit &circ, Noise::NoiseModel &noise,
                                  const Operations::OpSet &opset,
                                  ExperimentResult &result) const {
  // the kernels need at least one full warp of amplitudes
  if (circ.num_qubits < kMinCircuitQubits)
    return;

  const auto &ops = circ.ops;
  const size_t num_ops = ops.size();
  std::vector<Operations::Op> out;
  out.reserve(num_ops + num_ops / 4);

  uint_t num_regions = 0;
  uint_t num_gates = 0;
  uint_t num_launches = 0;
  size_t i = 0;
  while (i < num_ops) {
    // maximal run [i, end) of operations that can be queued
    uint_t target;
    size_t end = i;
    while (end < num_ops && is_blockable(ops[end], target))
      ++end;

    if (end - i < min_gates) {
      const size_t next = std::max<size_t>(end, i + 1);
      out.insert(out.end(), ops.begin() + i, ops.begin() + next);
      i = next;
      continue;
    }

    // split the run into regions of at most max_qubits distinct targets;
    // each region is one pass over the state vector
    std::vector<size_t> begins;
    std::vector<reg_t> region_targets;
    size_t j = i;
    while (j < end) {
      reg_t targets;
      size_t k = j;
      while (k < end) {
        is_blockable(ops[k], target);
        if (std::find(targets.begin(), targets.end(), target) ==
            targets.end()) {
          if (targets.size() >= max_qubits)
            break;
          targets.push_back(target);
        }
        ++k;
      }
      std::sort(targets.begin(), targets.end());
      begins.push_back(j);
      region_targets.push_back(std::move(targets));
      j = k;
    }
    begins.push_back(end);

    // several regions can share one cooperative launch
    const bool use_launch = this->cooperative && region_targets.size() > 1;
    if (use_launch)
      insert_sim_op(out,
                    dataflow ? "begin_megakernel_dataflow" : "begin_megakernel",
                    reg_t());
    for (size_t r = 0; r < region_targets.size(); ++r) {
      insert_sim_op(out, "begin_register_blocking", region_targets[r]);
      out.insert(out.end(), ops.begin() + begins[r],
                 ops.begin() + begins[r + 1]);
      insert_sim_op(out, "end_register_blocking", region_targets[r]);
    }
    if (use_launch)
      insert_sim_op(out, "end_megakernel", reg_t());

    num_regions += region_targets.size();
    num_gates += end - i;
    num_launches += use_launch ? 1 : region_targets.size();
    i = end;
  }

  if (num_regions == 0)
    return;

  circ.ops = std::move(out);
  circ.set_params(false);

  result.metadata.add(true, "megakernel", "enabled");
  result.metadata.add(num_regions, "megakernel", "num_regions");
  result.metadata.add(num_gates, "megakernel", "num_gates");
  result.metadata.add(num_launches, "megakernel", "num_launches");
  result.metadata.add(max_qubits, "megakernel", "max_qubits");
  result.metadata.add(this->cooperative, "megakernel", "cooperative");
  result.metadata.add(this->cooperative && this->dataflow, "megakernel",
                      "dataflow");
}
} // namespace Transpile
} // namespace AER
#endif
