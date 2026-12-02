// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the “Software Package”)
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the “third-party-programs.txt” or other similarly-named text file included with the
// Software Package for additional details.

#include <gtest/gtest.h>

#include <iostream>
#include <sstream>
#include <streambuf>
#include <string>

#include <spdlog/fmt/ostr.h>

#include "logger/log_level_scope.h"
#include "logger/logger.h"
#include "logger/logger_vpunn_map_formatter.h"
#include "vpu/dpu_types.h"

namespace VPUNN_unit_tests {

class TestLoggerEnumMap : public ::testing::Test {
protected:
	struct CoutCapture {
		std::ostringstream captured;
		std::streambuf* previous;
		CoutCapture() : previous(std::cout.rdbuf(captured.rdbuf())) {}
		~CoutCapture() { std::cout.rdbuf(previous); }
		std::string str() const { return captured.str(); }
	};
};

TEST_F(TestLoggerEnumMap, NativeFormat_LogsEnumMaps) {
	utest_log::LogLevelScope guard(utest_log::Level::info);
	const VPUNN::EnumMap map{{0, "ZERO"}, {1, "ONE"}};
	const VPUNN::EnumInverseMap inverse_map = VPUNN::createInverseMap(map);
	std::ostringstream expected;
	// std::map aliases do not find VPUNN's operator<< through ADL.
	VPUNN::operator<<(expected, map);
	expected << " ";
	VPUNN::operator<<(expected, inverse_map);
	std::string logged_output;

	{
		CoutCapture capture;
		utest_log::info("{} {}", map, inverse_map);
		logged_output = capture.str();
	}

	EXPECT_EQ(logged_output, expected.str());
}

}  // namespace VPUNN_unit_tests
