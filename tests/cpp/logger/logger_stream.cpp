// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the "Software Package")
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the "third-party-programs.txt" or other similarly-named text file included with the
// Software Package for additional details.

#include "logger/logger_stream.h"
#include "logger/global_utest_logger.h"

#include <ios>
#include <ostream>
#include <string>
#include <utility>

namespace VPUNN_unit_tests {
namespace utest_log {

/// Creates a buffered stream for the requested severity.
Stream::Stream(Level::level_enum level): level_(level) {
}

Stream::Stream(Stream&& other): level_(other.level_), buffer_(std::move(other.buffer_)) {
    other.buffer_ = std::ostringstream{};  // reinitialize the moved-from buffer (valid but unspecified state)
}

/// Flushes the buffered message to the shared logger when it has content and the current threshold allows it.
Stream::~Stream() {
    // str() always returns a copy of the buffer (C++17 has no non-copying accessor), so the message would be copied
    // anyway when logged. Storing it in a local adds no extra copy (guaranteed elision) and allows the empty check.
    const std::string message = buffer_.str();
    if (!message.empty()) {
        GlobalUTestLogger::instance().log(level_, message);
    }
}

/// Flushes the buffer under the current severity, then switches to the new one.
Stream& Stream::operator<<(Level::level_enum level) {
    GlobalUTestLogger::instance().log(level_, buffer_.str());
    buffer_.str("");
    buffer_.clear();
    level_ = level;
    return *this;
}

}  // namespace utest_log
}  // namespace VPUNN_unit_tests