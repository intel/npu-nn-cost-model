// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the "Software Package")
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the "third-party-programs.txt" or other similarly-named text file included with the
// Software Package for additional details.

#ifndef VPUNN_UTEST_LOGGER_H
#define VPUNN_UTEST_LOGGER_H

#include <utility>

#include "global_utest_logger.h"
#include "logger_generic_formatter.h"
#include "logger_stream.h"
#include "tout.h"

namespace VPUNN_unit_tests {
namespace utest_log {

/**
 * @brief Creates a stream configured for trace-level output.
 *
 * @return A stream object that emits messages only when the configured logger
 *         level allows trace entries.
 */
Stream trace();

/**
 * @brief Creates a stream configured for debug-level output.
 *
 * @return A stream object that emits messages only when debug logging is enabled.
 */
Stream debug();

/**
 * @brief Creates a stream configured for info-level output.
 *
 * @return A stream object that emits messages when info-level logging is active.
 */
Stream info();

/**
 * @brief Creates a stream configured for warning-level output.
 *
 * @return A stream object that emits messages when warnings are enabled.
 */
Stream warn();

/**
 * @brief Creates a stream configured for error-level output.
 *
 * @return A stream object that emits messages when error logging is active.
 */
Stream err();

/**
 * @brief Creates a stream configured for critical-level output.
 *
 * @return A stream object that emits messages only for critical failures.
 */
Stream critical();

/**
 * @brief Emits a trace-level message using spdlog's native format-string + args logging.
 * @param fmt Format string in fmt/spdlog syntax.
 * @param args Values substituted into the format string.
 * @note Classes and enums with a reachable `operator<<` can be passed directly to `{}`; they are
 *       adapted automatically by logger_generic_formatter.h. For custom types without a suitable
 *       `operator<<`, or when custom formatting is needed, provide an explicit fmt::formatter specialization.
 */
template <typename... Args>
void trace(spdlog::format_string_t<Args...> fmt, Args&&... args) {
    GlobalUTestLogger::instance().log(Level::trace, fmt, std::forward<Args>(args)...);
}

/**
 * @brief Emits a debug-level message using spdlog's native format-string + args logging.
 * @param fmt Format string in fmt/spdlog syntax.
 * @param args Values substituted into the format string.
 * @note Classes and enums with a reachable `operator<<` can be passed directly to `{}`; they are
 *       adapted automatically by logger_generic_formatter.h. For custom types without a suitable
 *       `operator<<`, or when custom formatting is needed, provide an explicit fmt::formatter specialization.
 */
template <typename... Args>
void debug(spdlog::format_string_t<Args...> fmt, Args&&... args) {
    GlobalUTestLogger::instance().log(Level::debug, fmt, std::forward<Args>(args)...);
}

/**
 * @brief Emits an info-level message using spdlog's native format-string + args logging.
 * @param fmt Format string in fmt/spdlog syntax.
 * @param args Values substituted into the format string.
 * @note Classes and enums with a reachable `operator<<` can be passed directly to `{}`; they are
 *       adapted automatically by logger_generic_formatter.h. For custom types without a suitable
 *       `operator<<`, or when custom formatting is needed, provide an explicit fmt::formatter specialization.
 */
template <typename... Args>
void info(spdlog::format_string_t<Args...> fmt, Args&&... args) {
    GlobalUTestLogger::instance().log(Level::info, fmt, std::forward<Args>(args)...);
}

/**
 * @brief Emits a warning-level message using spdlog's native format-string + args logging.
 * @param fmt Format string in fmt/spdlog syntax.
 * @param args Values substituted into the format string.
 * @note Classes and enums with a reachable `operator<<` can be passed directly to `{}`; they are
 *       adapted automatically by logger_generic_formatter.h. For custom types without a suitable
 *       `operator<<`, or when custom formatting is needed, provide an explicit fmt::formatter specialization.
 */
template <typename... Args>
void warn(spdlog::format_string_t<Args...> fmt, Args&&... args) {
    GlobalUTestLogger::instance().log(Level::warn, fmt, std::forward<Args>(args)...);
}

/**
 * @brief Emits an error-level message using spdlog's native format-string + args logging.
 * @param fmt Format string in fmt/spdlog syntax.
 * @param args Values substituted into the format string.
 * @note Classes and enums with a reachable `operator<<` can be passed directly to `{}`; they are
 *       adapted automatically by logger_generic_formatter.h. For custom types without a suitable
 *       `operator<<`, or when custom formatting is needed, provide an explicit fmt::formatter specialization.
 */
template <typename... Args>
void err(spdlog::format_string_t<Args...> fmt, Args&&... args) {
    GlobalUTestLogger::instance().log(Level::err, fmt, std::forward<Args>(args)...);
}

/**
 * @brief Emits a critical-level message using spdlog's native format-string + args logging.
 * @param fmt Format string in fmt/spdlog syntax.
 * @param args Values substituted into the format string.
 * @note Classes and enums with a reachable `operator<<` can be passed directly to `{}`; they are
 *       adapted automatically by logger_generic_formatter.h. For custom types without a suitable
 *       `operator<<`, or when custom formatting is needed, provide an explicit fmt::formatter specialization.
 */
template <typename... Args>
void critical(spdlog::format_string_t<Args...> fmt, Args&&... args) {
    GlobalUTestLogger::instance().log(Level::critical, fmt, std::forward<Args>(args)...);
}

}  // namespace utest_log
}  // namespace VPUNN_unit_tests

#endif  // VPUNN_UTEST_LOGGER_H
