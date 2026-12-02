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

#include "logger/log_level_scope.h"
#include "logger/logger.h"
#include "vpu/shave_workload.h"

namespace VPUNN_unit_tests {
using namespace utest_log;

class LoggerWithUsingNamespaceTest : public ::testing::Test {
protected:
	/// Swaps std::cout's stream buffer for the object's lifetime to capture what's printed.
    /// Replacement for gtest's CaptureStdout() that redirects the file descriptor instead, which can invalidate
    /// the console handle cached by the logger and silently kill utest_log output for the rest of the run.
    struct CoutCapture {
        std::ostringstream captured;
        std::streambuf* previous;
        CoutCapture(): previous(std::cout.rdbuf(captured.rdbuf())) {}
        ~CoutCapture() { std::cout.rdbuf(previous); }
        std::string str() const { return captured.str(); }
    };
};

TEST_F(LoggerWithUsingNamespaceTest, FreeFunctionsAtInfoAndOffLevels) {
    // Logging at info level
	{
		LogLevelScope guard(Level::info);
		std::string logged_output;

		{
			CoutCapture capture;
			trace() << "trace message\n";
			debug() << "debug message\n";
			info() << "info message\n";
			warn() << "warning message\n";
			err() << "error message\n";
			critical() << "critical message\n";
			logged_output = capture.str();
		}

		EXPECT_EQ(logged_output.find("trace message"), std::string::npos);
		EXPECT_EQ(logged_output.find("debug message"), std::string::npos);
		EXPECT_NE(logged_output.find("info message"), std::string::npos);
		EXPECT_NE(logged_output.find("warning message"), std::string::npos);
		EXPECT_NE(logged_output.find("error message"), std::string::npos);
		EXPECT_NE(logged_output.find("critical message"), std::string::npos);
	}

    // Logging at off level
	{
		LogLevelScope guard(Level::off);
		std::string logged_output;

		{
			CoutCapture capture;
			trace() << "trace message\n";
			debug() << "debug message\n";
			info() << "info message\n";
			warn() << "warning message\n";
			err() << "error message\n";
			critical() << "critical message\n";
			logged_output = capture.str();
		}

		EXPECT_TRUE(logged_output.empty());
	}
}

TEST_F(LoggerWithUsingNamespaceTest, ToutLevelsAtInfoAndOffLevels) {
    // Logging at info level
	{
		LogLevelScope guard(Level::info);
		std::string logged_output;

		{
			CoutCapture capture;
			tout << Level::trace << "trace message\n";
			tout << Level::debug << "debug message\n";
			tout << Level::info << "info message\n";
			tout << Level::warn << "warning message\n";
			tout << Level::err << "error message\n" << Level::critical << "critical message\n";
			logged_output = capture.str();
		}

		EXPECT_EQ(logged_output.find("trace message"), std::string::npos);
		EXPECT_EQ(logged_output.find("debug message"), std::string::npos);
		EXPECT_NE(logged_output.find("info message"), std::string::npos);
		EXPECT_NE(logged_output.find("warning message"), std::string::npos);
		EXPECT_NE(logged_output.find("error message"), std::string::npos);
		EXPECT_NE(logged_output.find("critical message"), std::string::npos);
	}

    // Logging at off level
	{
		LogLevelScope guard(Level::off);
		std::string logged_output;

		{
			CoutCapture capture;
			tout << Level::trace << "trace message\n";
			tout << Level::debug << "debug message\n";
			tout << Level::info << "info message\n";
			tout << Level::warn << "warning message\n";
			tout << Level::err << "error message\n" << Level::critical << "critical message\n";
			logged_output = capture.str();
		}

		EXPECT_TRUE(logged_output.empty());
	}
}

TEST_F(LoggerWithUsingNamespaceTest, NativeFormatAtInfoAndOffLevels) {
    // Logging at info level
	{
		LogLevelScope guard(Level::info);
		std::string logged_output;

		{
			CoutCapture capture;
			trace("trace {}\n", 1);
			debug("debug {}\n", 2);
			info("info {}\n", 3);
			warn("warning {}\n", 4);
			err("error {}\n", 5);
			critical("critical {}\n", 6);
			logged_output = capture.str();
		}

		EXPECT_EQ(logged_output.find("trace 1"), std::string::npos);
		EXPECT_EQ(logged_output.find("debug 2"), std::string::npos);
		EXPECT_NE(logged_output.find("info 3"), std::string::npos);
		EXPECT_NE(logged_output.find("warning 4"), std::string::npos);
		EXPECT_NE(logged_output.find("error 5"), std::string::npos);
		EXPECT_NE(logged_output.find("critical 6"), std::string::npos);
	}

    // Logging at off level
	{
		LogLevelScope guard(Level::off);
		std::string logged_output;

		{
			CoutCapture capture;
			trace("trace {}\n", 1);
			debug("debug {}\n", 2);
			info("info {}\n", 3);
			warn("warning {}\n", 4);
			err("error {}\n", 5);
			critical("critical {}\n", 6);
			logged_output = capture.str();
		}

		EXPECT_TRUE(logged_output.empty());
	}
}

TEST_F(LoggerWithUsingNamespaceTest, ToutLogsShaveWorkload) {
	LogLevelScope guard(TOut::get_default_level());
	const VPUNN::VPUTensor tensor{128, 64, 64, 1, VPUNN::DataType::FLOAT16, VPUNN::Layout::XYZ};
	const VPUNN::SHAVEWorkload workload{"MVN_2Ax", VPUNN::VPUDevice::NPU_5_0, {tensor}, {tensor}};
	std::string logged_output;

	{
		CoutCapture capture;
		tout << Level::info << workload << '\n';
		logged_output = capture.str();
	}
    
	EXPECT_NE(logged_output.find("SHAVEWorkload"), std::string::npos);
	EXPECT_NE(logged_output.find("MVN_2Ax"), std::string::npos);
}

TEST_F(LoggerWithUsingNamespaceTest, NativeFormatLogsShaveWorkload) {
	LogLevelScope guard(TOut::get_default_level());
	const VPUNN::VPUTensor tensor{128, 64, 64, 1, VPUNN::DataType::FLOAT16, VPUNN::Layout::XYZ};
	const VPUNN::SHAVEWorkload workload{"MVN_2Ax", VPUNN::VPUDevice::NPU_5_0, {tensor}, {tensor}};
	std::string logged_output;

	{
		CoutCapture capture;
		info("{}", workload);
		logged_output = capture.str();
	}
    
	EXPECT_NE(logged_output.find("SHAVEWorkload"), std::string::npos);
	EXPECT_NE(logged_output.find("MVN_2Ax"), std::string::npos);
}

}  // namespace VPUNN_unit_tests
