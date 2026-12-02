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
#include <iomanip>
#include <sstream>
#include <streambuf>
#include <string>
#include <vector>

#include <spdlog/fmt/ostr.h>

#include "logger/log_level_scope.h"
#include "logger/logger.h"
#include "core/tensors.h"
#include "vpu/validation/memory_calculator.h"

namespace VPUNN_unit_tests {

struct LoggableObject {
    int id;
    std::string name;

    /**
     * Returns the same human-readable representation emitted by operator<<.
     *
     * Use this when an API accepts a string. Native-format logging can use the
     * object directly because logger_generic_formatter.h adapts operator<<.
     */
    std::string toString() const {
        std::ostringstream stream;
        stream << *this;
        return stream.str();
    }

    /**
     * Writes a multiline diagnostic representation of this object to a stream.
     *
     * This is the canonical text representation used by toString() and, through
     * the format_as adapter in logger_generic_formatter.h, by native-format logging of LoggableObject.
     */
    friend std::ostream& operator<<(std::ostream& stream, const LoggableObject& object) {
        stream << "LoggableObject:\n" << " id: \t" << object.id << " ;\n" << " name: \t" << object.name
               << " ;\n";
        return stream;
    }
};



class TestLogger : public ::testing::Test {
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

TEST_F(TestLogger, TraceLevelEmitsAllMessages) {
    utest_log::LogLevelScope guard(utest_log::Level::trace);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::trace() << "trace message\n";
        utest_log::debug() << "debug message\n";
        utest_log::info() << "info message\n";
        utest_log::warn() << "warning message\n";
        utest_log::err() << "error message\n";
        utest_log::critical() << "critical message\n";
        logged_output = capture.str();
    }

    EXPECT_NE(logged_output.find("trace message"), std::string::npos);
    EXPECT_NE(logged_output.find("debug message"), std::string::npos);
    EXPECT_NE(logged_output.find("info message"), std::string::npos);
    EXPECT_NE(logged_output.find("warning message"), std::string::npos);
    EXPECT_NE(logged_output.find("error message"), std::string::npos);
    EXPECT_NE(logged_output.find("critical message"), std::string::npos);
}

TEST_F(TestLogger, WarnLevelSuppressesLowerPriorityMessages) {
    utest_log::LogLevelScope guard(utest_log::Level::warn);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::trace() << "trace message\n";
        utest_log::debug() << "debug message\n";
        utest_log::info() << "info message\n";
        utest_log::warn() << "warning message\n";
        utest_log::err() << "error message\n";
        utest_log::critical() << "critical message\n";
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output.find("trace message"), std::string::npos);
    EXPECT_EQ(logged_output.find("debug message"), std::string::npos);
    EXPECT_EQ(logged_output.find("info message"), std::string::npos);
    EXPECT_NE(logged_output.find("warning message"), std::string::npos);
    EXPECT_NE(logged_output.find("error message"), std::string::npos);
    EXPECT_NE(logged_output.find("critical message"), std::string::npos);
}

TEST_F(TestLogger, OffLevelSuppressesAllMessages) {
    utest_log::LogLevelScope guard(utest_log::Level::off);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::trace() << "trace message\n";
        utest_log::debug() << "debug message\n";
        utest_log::info() << "info message\n";
        utest_log::warn() << "warning message\n";
        utest_log::err() << "error message\n";
        utest_log::critical() << "critical message\n";
        logged_output = capture.str();
    }

    EXPECT_TRUE(logged_output.empty());
}

TEST_F(TestLogger, OnePrintedLineWithMultipleLogs) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info() << "info ";
        utest_log::info() << "message\n";
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "info message\n");
}

TEST_F(TestLogger, InfoLogsChainedValuesAndManipulator) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info() << "something " << "something " << 12 << ' ' << std::setw(4) << 34 << '\n';
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "something something 12   34\n");
}

TEST_F(TestLogger, Part2_NativeFormat_LogsFormattedArgs) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info("value={}, string={}", 42, "string");
        logged_output = capture.str();
    }

    EXPECT_NE(logged_output.find("value=42"), std::string::npos);
    EXPECT_NE(logged_output.find("string=string"), std::string::npos);
}

TEST_F(TestLogger, Part2_NativeFormat_SuppressedBelowThreshold) {
    utest_log::LogLevelScope guard(utest_log::Level::warn);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info("value={}, string={}", 42, "string");
        logged_output = capture.str();
    }

    EXPECT_TRUE(logged_output.empty());
}

TEST_F(TestLogger, Part2_NativeFormat_LogsClassWithOperator) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    const LoggableObject object{7, "seven"};
    std::ostringstream expected;
    expected << object;
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info("{}", object);
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, expected.str());
}

TEST_F(TestLogger, Part2_NativeFormat_LogsVPUNNClassWithOperator) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    const VPUNN::MemorySize memory{100, 40, 30, 30, false, 16, true};
    std::ostringstream expected;
    expected << memory;
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info("{}", memory);
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, expected.str());
}

TEST_F(TestLogger, Part2_NativeFormat_LogsTensor) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    const VPUNN::Tensor<float> tensor = VPUNN::zeros<float>({3});
    std::ostringstream expected;
    //::operator<<(expected, tensor);  // Tensor's operator<< is global, so it is called qualified
    expected << tensor;
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info("{}", tensor);
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, expected.str());
}

TEST_F(TestLogger, Part2_NativeFormat_AppliesFormatSpecsToObjects) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    const VPUNN::Tensor<float> tensor = VPUNN::zeros<float>({3});
    std::ostringstream tensor_text;
    //::operator<<(tensor_text, tensor);  // Tensor's operator<< is global, so it is called qualified
    tensor_text << tensor;
    // padding is applied to the whole operator<< text, so the expected value pads that text as one string
    std::ostringstream expected;
    expected << "[" << std::right << std::setw(12) << tensor_text.str() << "]"  //
             << "[" << std::left << std::setw(12) << tensor_text.str() << "]";
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::info("[{:>12}][{:<12}]", tensor, tensor);
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, expected.str());
}

TEST_F(TestLogger, Part2_Tout_LogsAtDefaultLevel) {
    utest_log::LogLevelScope guard(utest_log::TOut::get_default_level());
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << "plain " << 7 << '\n';
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "plain 7\n");
}

TEST_F(TestLogger, Part2_Tout_LogsAtExplicitLevel) {
    utest_log::LogLevelScope guard(utest_log::Level::warn);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << utest_log::Level::warn << "warned " << 7 << '\n';
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "warned 7\n");
}

TEST_F(TestLogger, Part2_Tout_SuppressesExplicitLevelBelowThreshold) {
    utest_log::LogLevelScope guard(utest_log::Level::err);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << utest_log::Level::warn << "warned\n";
        logged_output = capture.str();
    }

    EXPECT_TRUE(logged_output.empty());
}

TEST_F(TestLogger, Part2_Tout_LevelSwitchAppliesPerSegment) {
    utest_log::LogLevelScope guard(utest_log::Level::warn);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << utest_log::Level::warn << "warned " << utest_log::Level::info << "suppressed\n";
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "warned ");
}

TEST_F(TestLogger, Part2_Tout_MultipleLevelsPreserveSourceOrder) {
    utest_log::LogLevelScope guard(utest_log::Level::trace);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << utest_log::Level::warn << "a" << utest_log::Level::info << "b" << utest_log::Level::debug << "c";
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "abc");
}

TEST_F(TestLogger, Part2_Tout_MiddleLevelSuppression) {
    utest_log::LogLevelScope guard(utest_log::Level::info);
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << utest_log::Level::warn << "a" << utest_log::Level::debug << "b" << utest_log::Level::info << "c";
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "ac");
}

TEST_F(TestLogger, Part2_Tout_DefaultLevelGoesBackAfterMultipleModifications) {
    utest_log::LogLevelScope guard(utest_log::TOut::get_default_level());
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << utest_log::Level::warn << "a" << utest_log::Level::info << "b" << utest_log::Level::warn << "c";
        utest_log::tout << "x";
        logged_output = capture.str();
    }

    EXPECT_NE(logged_output.find('x'), std::string::npos);
}

/**
 * `std::endl` is an overloaded function template, so its type cannot be deduced directly.
 * This puts the manipulator first (before any `Stream` exists), exercising the default
 * template argument of `TOut::operator<<` that resolves it to the narrow ostream overload.
 */
TEST_F(TestLogger, Part2_Tout_ManipulatorAsFirstToken) {
    utest_log::LogLevelScope guard(utest_log::TOut::get_default_level());
    std::string logged_output;

    {
        CoutCapture capture;
        utest_log::tout << std::endl;
        logged_output = capture.str();
    }

    EXPECT_EQ(logged_output, "\n");
}

}  // namespace VPUNN_unit_tests
