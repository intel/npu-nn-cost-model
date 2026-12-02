// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the “Software Package”)
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the “third-party-programs.txt” or other similarly-named text file included with the
// Software Package for additional details.

#ifndef VPUNN_UTEST_LOGGER_GENERIC_FORMATTER_H
#define VPUNN_UTEST_LOGGER_GENERIC_FORMATTER_H

#include <ostream>
#include <sstream>
#include <string>
#include <utility>

namespace VPUNN_unit_tests {
namespace utest_log {

/**
 * @brief Converts @p value to text with its operator<<, so fmt can format it as a string.
 *
 * Only participates for types where `std::ostream& << const T&` compiles; other types stay "not formattable".
 * Declared once here and brought into each namespace with a using-declaration, so a type associated with several of
 * these namespaces still finds a single function instead of ambiguous copies.
 *
 * @tparam T Type with a reachable operator<<.
 * @param value Value to convert.
 * @return The text written by operator<<.
 */
template <typename T, typename = decltype(std::declval<std::ostream&>() << std::declval<const T&>())>
std::string format_as(const T& value) {
    std::ostringstream stream;
    stream << value;
    return stream.str();
}

}  // namespace utest_log

// fmt discovers format_as with argument-dependent lookup (ADL), which searches the argument type's associated
// namespaces. Since format_as is defined in the nested utest_log namespace, types declared directly in
// VPUNN_unit_tests would not find it without this using-declaration. This imports the same function; it does not
// define another adapter or create a competing overload.
using utest_log::format_as;

}  // namespace VPUNN_unit_tests

namespace VPUNN {
// Types declared in VPUNN also need the adapter in their own associated namespace: ADL does not search sibling or
// parent namespaces for format_as. Importing the original function here lets fmt adapt streamable VPUNN types while
// keeping one shared implementation.
using VPUNN_unit_tests::utest_log::format_as;
}  // namespace VPUNN

#endif  // VPUNN_UTEST_LOGGER_GENERIC_FORMATTER_H
