// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the “Software Package”)
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the “third-party-programs.txt” or other similarly-named text file included with the
// Software Package for additional details.

#ifndef VPUNN_UTEST_TOUT_H
#define VPUNN_UTEST_TOUT_H

#include "logger/logger_level.h"
#include "logger/logger_stream.h"

namespace VPUNN_unit_tests {
namespace utest_log {

/**
 * @brief Entry point for `std::cout`-like logging: `tout << ... ;` or `tout << level << ... ;`.
 *
 * Every `<<` off of `tout` starts a new `Stream` (default severity, or the
 * streamed-in severity), which is then chained and flushed exactly like the
 * existing `trace()`/`debug()`/... functions: at the end of the full
 * expression, when the temporary `Stream` is destroyed.
 */
class TOut {
public:
    /// Returns the severity used when `tout` starts a stream without an explicit level.
    static constexpr Level::level_enum get_default_level() {
        return Level::debug;
    }

    /**
     * @brief Starts a stream at the default severity with an initial value.
     *
     * The default T resolves manipulators such as std::endl when deduction cannot.
     * Returning the local stream uses NRVO or the move constructor.
     *
     * @tparam T Type of the value being streamed.
     * @param value Value to append to the message.
     * @return A stream that flushes at the default severity when the statement ends.
     */
    template <typename T = std::ostream&(std::ostream&)>
    Stream operator<<(const T& value) const {
        Stream stream(get_default_level());
        stream << value;
        return stream;  // move constructor happens here if RVO is not active
    }
};

/// Global entry point, usable exactly like `std::cout`.
extern const TOut tout;

}  // namespace utest_log
}  // namespace VPUNN_unit_tests

#endif  // VPUNN_UTEST_TOUT_H
