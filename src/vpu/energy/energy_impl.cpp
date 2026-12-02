// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the "Software Package")
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the "third-party-programs.txt" or other similarly-named text file included with the
// Software Package for additional details.

#include "vpu/energy/energy_interface.h"
#include "vpu_cost_model.h"
#include "vpu_shave_cost_model.h"

namespace VPUNN {
float IEnergy::mac_hw_utilization(const DPUWorkload& wl,
                                  decltype(&HWPerformanceModel::DPU_Efficency_IdealCycles) CalculateCycles) const {
    std::string dummy_info{};
    DPUWorkload w{wl};
    const auto nn_output_cycles = getDPUprovider().DPU(w, dummy_info);      // might change W, considers sparsities
    const auto ideal_cycles = (getPerformanceModel().*CalculateCycles)(w);  //< this is independent of NN cycles

    return relative_mac_hw_utilization(nn_output_cycles, ideal_cycles);
}

float IEnergy::SHAVEEnergy(const SHAVEWorkload& swl) const {
    constexpr float activity_factor{0.5f};      //<assume a constant activity factor of 0.5
    const float max_power_ratio_to_DPU{0.05f};  //<assume a max power of 5% of the DPU max power.

    std::string infoOut;
    const auto shave_raw_time{getSHAVEprovider().computeCycles(swl, infoOut)};
    const float shave_ftime{Cycles::isErrorCode(shave_raw_time) ? 0.0f : (float)(shave_raw_time)};
    const float energy = (activity_factor * max_power_ratio_to_DPU) * shave_ftime;

    return energy;
}

const HWPerformanceModel& IEnergy::getPerformanceModel() const {
    return performance;
}
}  // namespace VPUNN
