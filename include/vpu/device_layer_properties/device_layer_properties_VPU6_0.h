// Copyright © 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the "Software Package")
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the "third-party-programs.txt" or other similarly-named text file included with the
// Software Package for additional details.

#ifndef LAYER_PROPERTIES_VPU6_0_H
#define LAYER_PROPERTIES_VPU6_0_H

#include "device_layer_properties_base.h"
#include "interface_device_layer_properties.h"
#include "vpu/layer.h"
#include "vpu/types.h"

namespace VPUNN {

/// @brief Internal static data holder for VPU 6.0 layer properties.
///
/// This struct encapsulates device-specific static configuration data for VPU 6.0.
/// Its main purpose is to provide a central definition of valid tiling strategies,
/// operation-to-execution-mode mappings, and the default execution mode for this device.
///
/// @note
/// - This struct is not intended for direct use by client code.
/// - It is used as a template parameter for higher-level property classes (such as LayerProperties_All_Devices)
///   that implement the actual device-specific logic and interface for layer property queries.
/// - The scope of this struct is internal to the layer properties implementation for VPU 6.0.
struct VPU6_0_LayerPropertiesData {
    inline static const std::vector<VPUTilingStrategy> valid_tiling_strategies{
            VPUTilingStrategy::NONE,          VPUTilingStrategy::SOH_Overlapped, VPUTilingStrategy::SOK,
            VPUTilingStrategy::SOW,           VPUTilingStrategy::SOHW,           VPUTilingStrategy::SOHK,
            VPUTilingStrategy::SOHO_K_SWITCH, VPUTilingStrategy::SOK_H_SWITCH,   VPUTilingStrategy::SOK_W_SWITCH,
    };  ///< list of valid tiling strategies, if here doesn't mean all of them are
        ///< implemented, it just means they are valid for the device

    inline static const std::unordered_map<Operation, std::vector<ExecutionMode>> op_to_exec_mode{
            {Operation::CONVOLUTION,
             {ExecutionMode::CUBOID_16x16, ExecutionMode::CUBOID_8x16, ExecutionMode::CUBOID_4x16}},
            {Operation::CM_CONVOLUTION,
             {ExecutionMode::CUBOID_16x16, ExecutionMode::CUBOID_8x16, ExecutionMode::CUBOID_4x16}},
            {Operation::DW_CONVOLUTION, {ExecutionMode::CUBOID_16x16}},
            {Operation::AVEPOOL, {ExecutionMode::CUBOID_16x16}},
            {Operation::MAXPOOL, {ExecutionMode::CUBOID_16x16}},
            {Operation::ELTWISE, {ExecutionMode::CUBOID_8x16}},
            {Operation::ELTWISE_MUL, {ExecutionMode::CUBOID_8x16}},
            {Operation::LAYER_NORM,
             {ExecutionMode::CUBOID_16x16, ExecutionMode::CUBOID_8x16,
              ExecutionMode::CUBOID_4x16}}};  ///< map of operation to valid execution modes. if not in map will use the
                                              ///< default from impl that normally is all

    /// dCIM on NPU6 supports only the 32x128 tile size. Proper name:   IC=128 OC=32
    inline static const std::vector<ExecutionMode> dcim_exec_modes{ExecutionMode::dCIM_32x128};

    inline static const ExecutionMode default_execution_mode{
            ExecutionMode::CUBOID_16x16};  ///< default execution mode for layers
};

/// used by LayerPropertiesHolder to get the proper layer properties for a certain device
using VPU6_0_LayerProperties = LayerProperties_All_Devices<TilingExecutionMode<VPU6_0_LayerPropertiesData>,
                                                           DefaultExecutionMode<VPU6_0_LayerPropertiesData>,
                                                           TilingStrategies<VPU6_0_LayerPropertiesData>>;

}  // namespace VPUNN

#endif
