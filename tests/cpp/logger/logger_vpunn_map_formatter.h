// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the “Software Package”)
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the “third-party-programs.txt” or other similarly-named text file included with the
// Software Package for additional details.

#ifndef VPUNN_UTEST_LOGGER_VPUNN_MAP_FORMATTER_H
#define VPUNN_UTEST_LOGGER_VPUNN_MAP_FORMATTER_H

#include <ostream>
#include <sstream>
#include <string>
#include <utility>

#include <spdlog/fmt/fmt.h>

#include "vpu/dpu_types.h"

namespace VPUNN_unit_tests {
namespace utest_log {

/**
 * @brief fmt::formatter base for the VPUNN std::map aliases, printing them with their VPUNN::operator<<.
 *
 * The operator is called qualified because ADL cannot find it for a std::map.
 *
 * @tparam Map VPUNN::EnumMap or VPUNN::EnumInverseMap.
 */
template <typename Map>
struct VPUNNMapFormatter : fmt::formatter<fmt::string_view> {
    auto format(const Map& map, fmt::format_context& ctx) const {
        std::ostringstream stream;
        VPUNN::operator<<(stream, map);
        return fmt::formatter<fmt::string_view>::format(stream.str(), ctx);
    }
};

}  // namespace utest_log
}  // namespace VPUNN_unit_tests

// EnumMap and EnumInverseMap are aliases of std::map, so their associated namespace is std. ADL therefore cannot
// find VPUNN's stream operators or the generic format_as adapter for these arguments. Register an explicit fmt
// formatter for each alias and delegate both to the shared stream-based formatter above.
template <>
struct fmt::formatter<VPUNN::EnumMap> : VPUNN_unit_tests::utest_log::VPUNNMapFormatter<VPUNN::EnumMap> {};

template <>
struct fmt::formatter<VPUNN::EnumInverseMap> : VPUNN_unit_tests::utest_log::VPUNNMapFormatter<VPUNN::EnumInverseMap> {};

#endif  // VPUNN_UTEST_LOGGER_VPUNN_MAP_FORMATTER_H
