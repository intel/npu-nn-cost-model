// Copyright © 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the "Software Package")
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the "third-party-programs.txt" or other similarly-named text file included with the
// Software Package for additional details.

#include "vpu/shave/activation.h"
#include "vpu/shave/data_movement.h"
#include "vpu/shave/elementwise.h"

#include "vpu/shave/layers.h"
#include "vpu/shave/shave_cost_providers/shave_provider_bundles.h"

#include <gtest/gtest.h>
#include "common/common_helpers.h"
#include "vpu_cost_model.h"
#include "vpu_shave_cost_model.h"

#include "logger/logger.h"
#include <filesystem>
#include <memory>
#include <set>
#include <unordered_map>

/// @brief namespace for Unit tests of the C++ library
namespace VPUNN_unit_tests {
using namespace VPUNN;

/// @brief Tests that the Shave objects can be created. Not covering every functionality/shave
class TestSHAVE : public ::testing::Test {
public:
protected:
    VPUNN::SHAVECostModel empty_model{};
    VPUNN::SHAVECostModel model_with_cache{std::string{"../../../models/shave_5_1.cachebin"}, 16384};

    Shared_IShaveCostProvider only_new_provider{ShaveCostProviderBundles::createNewShaveOnlyProvider()};

    class SHAVECostModelTest : public VPUNN::SHAVECostModel {
    public:
        SHAVECostModelTest(Shared_IShaveCostProvider provider): VPUNN::SHAVECostModel(std::move(provider)) {
        }
    };

    SHAVECostModelTest model_with_new_provider{only_new_provider};

    const VPUNN::VPUTensor input_0{56, 56, 16, 1, VPUNN::DataType::FLOAT16};   // input dimensions
    const VPUNN::VPUTensor output_0{56, 56, 16, 1, VPUNN::DataType::FLOAT16};  // output dimensions

    void SetUp() override {
    }

private:
};

TEST_F(TestSHAVE, DISABLED_CheckTheCacheTest) {
    const VPUNN::VPUTensor input_tensor{128, 64, 64, 1, VPUNN::DataType::FLOAT16, Layout::XYZ};
    const VPUNN::VPUTensor out_tensor{128, 64, 64, 1, VPUNN::DataType::FLOAT16, Layout::XYZ};

    SHAVEWorkload::Param param = 2;
    SHAVEWorkload::Parameters params = {param};
    SHAVEWorkload::ExtraParameters extra_params = {};

    std::string false_string = "False";
    std::string true_string = "True";
    std::string level = "VPU";
    float eps = 0.000010f;

    extra_params["across_channels"] = false_string;
    extra_params["eps"] = eps;
    extra_params["high_precision_normalize"] = false_string;
    extra_params["normalize_variance"] = true_string;

    SHAVEWorkload swwl{"MVN_2Ax", VPUDevice::NPU_5_0, {input_tensor}, {out_tensor}, params, extra_params};

    std::string info;
    auto shave_cycles = model_with_cache.computeCycles(swwl, info);
    EXPECT_GT(shave_cycles, 251000);
    EXPECT_LT(shave_cycles, 252000);
}

TEST_F(TestSHAVE, ShavePresentOldNotNew) {
    SHAVEWorkload swwl{
            "HardSigmoid",
            VPUDevice::VPU_4_0,
            {input_0},
            {output_0},
    };
    EXPECT_EQ(swwl.get_device(), VPUNN::VPUDevice::VPU_4_0);
    ASSERT_EQ(swwl.get_inputs().size(), 1);
    ASSERT_EQ(swwl.get_outputs().size(), 1);
    ASSERT_EQ(swwl.get_params().size(), 0);

    std::string info;
    auto shave_cycles = empty_model.computeCycles(swwl, info);
    EXPECT_GT(shave_cycles, Cycles::NO_ERROR);
    EXPECT_LE(shave_cycles, Cycles::START_ERROR_RANGE);
}

/// @brief tests that V2 prototypeinterface s usable
TEST_F(TestSHAVE, SHAVE_v2_Smoke) {
    {
        SHAVEWorkload swwl{
                "UnspecifiedName",
                VPUDevice::VPU_2_7,
                {input_0},
                {output_0},
        };
        EXPECT_EQ(swwl.get_device(), VPUNN::VPUDevice::VPU_2_7);
        ASSERT_EQ(swwl.get_inputs().size(), 1);
        ASSERT_EQ(swwl.get_outputs().size(), 1);
        ASSERT_EQ(swwl.get_params().size(), 0);

        std::string info;
        auto shave_cycles = empty_model.computeCycles(swwl, info);
        EXPECT_EQ(shave_cycles, V(Cycles::ERROR_SHAVE_OPERATOR_MISSING));
    }

    {
        const SHAVEWorkload::Param p2{2.9f};
        // p2.f = 2.9f;
        const SHAVEWorkload::Param p3{p2};

        // SHAVEWorkload::Parameters p{{1}, {.f=2.1f}};//only C++20

        SHAVEWorkload swwl{"UnspecifiedName2", VPUDevice::VPU_4_0, {input_0}, {output_0}, {{1}, p2, p3}};
        EXPECT_EQ(swwl.get_device(), VPUNN::VPUDevice::VPU_4_0);
        ASSERT_EQ(swwl.get_inputs().size(), 1);
        ASSERT_EQ(swwl.get_outputs().size(), 1);
        ASSERT_EQ(swwl.get_params().size(), 3);

        std::string info;
        auto shave_cycles = empty_model.computeCycles(swwl, info);
        EXPECT_EQ(shave_cycles, V(Cycles::ERROR_SHAVE_OPERATOR_MISSING));
    }
}

TEST_F(TestSHAVE, SHAVE_v2_Cache_Smoke) {
    const SHAVEWorkload wlp7{
            "sigmoid",
            VPUDevice::VPU_4_0,
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
            {{7}},
    };

    const SHAVEWorkload wlp10{
            "sigmoid",
            VPUDevice::VPU_4_0,
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
            {{10}},
    };

    const SHAVEWorkload wls{
            "sigmoid",
            VPUDevice::VPU_4_0,
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},

    };

    const std::string temp_cache_file{"SHAVE_v2_Cache_Smoke.cache_bin"};
    const ScopedFileCleanup cleanup{temp_cache_file};

    // Ensure the temp cache file does not exist before the test, and if it exists remove it
    std::error_code ec;
    std::filesystem::remove(temp_cache_file, ec);  // never throws

    FixedCache shave_cacheToBe{temp_cache_file};

    shave_cacheToBe.insert(wlp7.hash(), 1.0f);
    shave_cacheToBe.insert(wlp10.hash(), 2.0f);

    shave_cacheToBe.write_cache(temp_cache_file);

    // need to load a cache that contains 1 & 2  values already cached
    SHAVECostModel model_shave_cache{temp_cache_file, 16384};

    {
        std::string info;
        auto shave_cycles = model_shave_cache.computeCycles(wlp7, info);
        EXPECT_EQ(shave_cycles, V(1));
    }
    {
        std::string info;
        auto shave_cycles = model_shave_cache.computeCycles(wlp10, info);
        EXPECT_EQ(shave_cycles, V(2));
    }
    {  // not in oracolo cache
        std::string info;
        auto shave_cycles = model_shave_cache.computeCycles(wls, info);
        EXPECT_GT(shave_cycles, V(100)) << wls << info;
    }
    {  // not in oracolo cache
        std::string info;
        auto shave_cycles = empty_model.computeCycles(wls, info);
        EXPECT_GT(shave_cycles, V(100)) << wls << info;
    }
}

TEST_F(TestSHAVE, SHAVE_v2_ListOfOperators) {
    // EXPECT_TRUE(false);
    {
        const auto d{VPUDevice::VPU_2_7};
        auto ops = model_with_new_provider.getShaveSupportedOperations(d);

        EXPECT_EQ(ops.size(), 71 + 3);

        utest_log::info() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                         << "  has # SHAVE operators : " << ops.size() << " -----------------------------------";
        for (const auto& o : ops) {
            utest_log::debug() << "\n  : " << o;
        }
    }

    {
        const auto d{VPUDevice::VPU_4_0};
        auto ops = model_with_new_provider.getShaveSupportedOperations(d);

        EXPECT_EQ(ops.size(), 80);

        utest_log::info() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                         << "  has # SHAVE operators : " << ops.size() << " -----------------------------------";
        for (const auto& o : ops) {
            utest_log::debug() << "\n  : " << o;
        }
    }
    {
        const auto d{VPUDevice::NPU_5_0};
        auto ops = model_with_new_provider.getShaveSupportedOperations(d);

        EXPECT_EQ(ops.size(), 80);

        utest_log::info() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                         << "  has # SHAVE operators : " << ops.size() << " -----------------------------------";
        for (const auto& o : ops) {
            utest_log::debug() << "\n  : " << o;
        }
    }
    {
        const auto d{VPUDevice::NPU_5_0_W};
        auto ops = model_with_new_provider.getShaveSupportedOperations(d);

        EXPECT_EQ(ops.size(), 80);

        utest_log::info() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                         << "  has # SHAVE operators : " << ops.size() << " -----------------------------------";
        for (const auto& o : ops) {
            utest_log::debug() << "\n  : " << o;
        }
    }
    {   // special in-existing
        const auto d{VPUDevice::__size};
        auto ops = model_with_new_provider.getShaveSupportedOperations(d);
        EXPECT_EQ(ops.size(), 0);

        utest_log::info() << "\n -------------------------- DEVICE : OUT of RANGE "
                         << "  has # SHAVE operators : " << ops.size() << " -----------------------------------";
        for (const auto& o : ops) {
            utest_log::debug() << "\n  : " << o;
        }
    }
}

TEST_F(TestSHAVE, SHAVE_v2_ListOfOperatorsDetails_27) {
    //  EXPECT_TRUE(false);
    {
        const auto d{VPUDevice::VPU_2_7};
        auto ops = empty_model.getShaveSupportedOperations(d);

        const auto ops_cnt{ops.size()};
        EXPECT_GT(ops_cnt, 1);

        utest_log::debug() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                          << "  has # SHAVE operators : " << ops_cnt << " -----------------------------------";
        int i{1};
        for (const auto& o : ops) {
            utest_log::debug() << "\n*** ----------- " << i++ << " of " << ops_cnt << " : " << o << " ---------\n";
            const auto& shv = empty_model.getShaveInstance(o, d);
            EXPECT_TRUE(shv.has_value());
            const auto& shave_instance = shv.value().get();
            utest_log::debug() << "Shave instance details: " << shave_instance.toString() << "\n";

            EXPECT_GT(shave_instance.toString().length(), 50);
        }
    }
}
TEST_F(TestSHAVE, SHAVE_v2_ListOfOperatorsDetails_40) {
    // EXPECT_TRUE(false);
    {
        const auto d{VPUDevice::VPU_4_0};
        auto ops = empty_model.getShaveSupportedOperations(d);

        const auto ops_cnt{ops.size()};
        EXPECT_GT(ops_cnt, 1);

        utest_log::debug() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                          << "  has # SHAVE operators : " << ops_cnt << " -----------------------------------";
        int i{1};
        for (const auto& o : ops) {
            utest_log::debug() << "\n*** ----------- " << i++ << " of " << ops_cnt << " : " << o << " ---------\n";
            const auto& shv = empty_model.getShaveInstance(o, d);

            EXPECT_TRUE(shv.has_value());
            const auto& shave_instance = shv.value().get();
            utest_log::debug() << "Shave instance details: " << shave_instance.toString() << "\n";

            EXPECT_GT(shave_instance.toString().length(), 50);
        }
    }
}
TEST_F(TestSHAVE, SHAVE_v2_ListOfOperatorsDetails_5x) {
    {
        const auto d{VPUDevice::NPU_5_0};
        auto ops = empty_model.getShaveSupportedOperations(d);

        const auto ops_cnt{ops.size()};
        EXPECT_GT(ops_cnt, 1);

        utest_log::debug() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                          << "  has # SHAVE operators : " << ops_cnt << " -----------------------------------";
        int i{1};
        for (const auto& o : ops) {
            utest_log::debug() << "\n*** ----------- " << i++ << " of " << ops_cnt << " : " << o << " ---------\n";
            const auto& shv = empty_model.getShaveInstance(o, d);
            EXPECT_TRUE(shv.has_value());
            const auto& shave_instance = shv.value().get();
            utest_log::debug() << "Shave instance details: " << shave_instance.toString() << "\n";

            EXPECT_GT(shave_instance.toString().length(), 50);
        }
    }
    {
        const auto d{VPUDevice::NPU_5_0_W};
        auto ops = empty_model.getShaveSupportedOperations(d);

        const auto ops_cnt{ops.size()};
        EXPECT_GT(ops_cnt, 1);

        utest_log::debug() << "\n -------------------------- DEVICE : " << VPUDevice_ToText.at((int)d)
                          << "  has # SHAVE operators : " << ops_cnt << " -----------------------------------";
        int i{1};
        for (const auto& o : ops) {
            utest_log::debug() << "\n*** ----------- " << i++ << " of " << ops_cnt << " : " << o << " ---------\n";
            const auto& shv = empty_model.getShaveInstance(o, d);
            EXPECT_TRUE(shv.has_value());
            const auto& shave_instance = shv.value().get();
            utest_log::debug() << "Shave instance details: " << shave_instance.toString() << "\n";

            EXPECT_GT(shave_instance.toString().length(), 50);
        }
    }
}

TEST_F(TestSHAVE, SHAVE_v2_Cache_InvalidOperatorName_HitAndMiss) {
    // Validate that SHAVECostModel cache lookup is done purely on the workload cache key (hash) and takes precedence
    // over operator validation/resolution.
    //
    // - Cache-hit case:
    //   We pre-populate a cache file with an entry for a SHAVEWorkload whose operator name is intentionally invalid.
    //   When computeCycles() is called with the exact same workload, the model should return the cached cycles without
    //   consulting the provider, proving that a cache hit short-circuits operator lookup.
    //
    // - Cache-miss case:
    //   We then query a similar workload but with a small change that alters the hash (different params). This must not
    //   hit the cache; therefore, the model falls back to the provider, which cannot resolve the invalid operator name
    //   and should return ERROR_SHAVE_OPERATOR_MISSING.
    const SHAVEWorkload swl_invalid_in_cache{
            "NotARealOp",
            VPUDevice::VPU_4_0,
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
            {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
            {{7}},
    };

    const int expected_cycles{1234};

    const std::string temp_cache_file{"SHAVE_v2_InvalidOperatorName.cache_bin"};

    const ScopedFileCleanup cleanup{temp_cache_file};

    // Ensure the temp cache file does not exist before the test, and if it exists remove it
    std::error_code ec;
    std::filesystem::remove(temp_cache_file, ec);  // never throws

    FixedCache cache_to_be{temp_cache_file};

    cache_to_be.insert(swl_invalid_in_cache.hash(), static_cast<float>(expected_cycles));
    cache_to_be.write_cache(temp_cache_file);

    SHAVECostModel model_with_custom_cache{temp_cache_file, 16384};

    // Cache hit: invalid operator name still returns cached value.
    {
        std::string info;
        const auto cycles = model_with_custom_cache.computeCycles(swl_invalid_in_cache, info);
        EXPECT_EQ(cycles, V(expected_cycles)) << swl_invalid_in_cache << info;
    }

    // Cache miss: similar workload (different params) -> provider path -> operator missing.
    {
        const SHAVEWorkload swl_invalid_not_in_cache{
                "NotARealOp",
                VPUDevice::VPU_4_0,
                {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
                {VPUTensor(10, 100, 5, 1, DataType::FLOAT16)},
                {{8}},  // differs from {{7}} -> different hash -> not in cache
        };

        std::string info;
        const auto cycles = model_with_custom_cache.computeCycles(swl_invalid_not_in_cache, info);
        EXPECT_EQ(cycles, V(Cycles::ERROR_SHAVE_OPERATOR_MISSING)) << swl_invalid_not_in_cache << info;
    }
}

TEST_F(TestSHAVE, StaticQueryMatchesInstanceQueryForDefaultModel) {
    std::vector<VPUDevice> devices = {
            VPUDevice::VPU_2_7,
            VPUDevice::VPU_4_0,
            VPUDevice::NPU_5_0,
    };
    devices.push_back(VPUDevice::NPU_5_0_W);
    devices.push_back(VPUDevice::NPU_6_0);

    for (const auto d : devices) {
        const auto instance_ops = empty_model.getShaveSupportedOperations(d);
        const auto static_ops = VPUCostModel::queryDeviceMappedSupportedOperations(d);

        const std::set<std::string> instance_set(instance_ops.begin(), instance_ops.end());
        const std::set<std::string> static_set(static_ops.begin(), static_ops.end());
        EXPECT_EQ(instance_set, static_set) << "Mismatch for device: " << VPUDevice_ToText.at((int)d);
    }
}

}  // namespace VPUNN_unit_tests