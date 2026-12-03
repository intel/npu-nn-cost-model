// Copyright © 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the "Software Package")
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the "third-party-programs.txt" or other similarly-named text file included with the
// Software Package for additional details.

#ifndef VPUNN_PERSISTENT_CACHE
#define VPUNN_PERSISTENT_CACHE

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <string>
#include <vector>
#include <mutex>

#include "core/logger.h"
#include "core/utils.h"
#include "cycles_cache_generated.h"

namespace VPUNN {
// A counter to measure the accesses and hits plus misses for a cache
// It is used to measure the efficiency of the cache
// Has a reset mechanism , to restart all counters, and a print method to show the results
/* coverity[rule_of_three_violation:FALSE] */
class AccessCounter {
private:
    // mutable because the reset is const
    // atomic to make it thread safe (very small perf hit)
    mutable std::atomic<size_t> accesses{0};
    mutable std::atomic<size_t> hits{0};
    mutable std::atomic<size_t> misses{0};

    std::string name{"unnamed"};
    mutable std::mutex mtx;

public:
    AccessCounter() = default;
    AccessCounter(std::string desiredName): name{std::move(desiredName)} {
    }

    std::string getName() const {
        return name;
    }

    // destructor with status printing
    ~AccessCounter() {
        try {
            printToLog(" At destructor: ");
            // std::cout << "\n At destructor: " << printString();
        } catch (...) {
            // ignore
        }
    }

    // copy constructor
    AccessCounter(const AccessCounter&) = delete;

    // copy assignment operator
    AccessCounter& operator=(const AccessCounter&) = delete;

    void access(bool hit = true) {  // not really thread safe
        accesses.fetch_add(1, std::memory_order_relaxed);
        if (hit) {
            hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            misses.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void hit() {
        access(true);
    }

    void miss() {
        access(false);
    }

    void reset() const {
        std::lock_guard<std::mutex> lock(mtx);
        accesses.store(0, std::memory_order_relaxed);
        hits.store(0, std::memory_order_relaxed);
        misses.store(0, std::memory_order_relaxed);
    }

    void printToLog(std::string_view prefix = {}) const {
        Logger::info() << "\n" << prefix << printString() << "\n";
    }

    void printToCout() const {
        std::cout << "\n" << printString() << "\n";
    }

    // print to a string all the details, including the hit and miss ratios in percentage
    std::string printString() const {
        std::lock_guard<std::mutex> lock(mtx);
        size_t a = accesses.load(std::memory_order_relaxed);
        size_t h = hits.load(std::memory_order_relaxed);
        size_t m = misses.load(std::memory_order_relaxed);
        std::string result;
        result += "Cache Object: " + std::to_string((unsigned long long int)this) +
                  " stats: Accesses: " + std::to_string(a) + ", Hits: " + std::to_string(h) +
                  ", Misses: " + std::to_string(m);
        result += "\t, Hit ratio: " + std::to_string(getHitRatioUnlocked() * 100) +
                  "%, Miss ratio: " + std::to_string(getMissRatioUnlocked() * 100) + "%";
        return result;
    }

    size_t getAccesses() const {
        return accesses;
    }

    size_t getHits() const {
        return hits;
    }

    size_t getMisses() const {
        return misses;
    }

    // calc hit ratio
    double getHitRatio() const {
        std::lock_guard<std::mutex> lock(mtx);
        size_t a = accesses.load(std::memory_order_relaxed);
        size_t h = hits.load(std::memory_order_relaxed);
        return (a == 0) ? 0.0 : (static_cast<double>(h) / a);
    }
    // calc miss ratio
    double getMissRatio() const {
        std::lock_guard<std::mutex> lock(mtx);
        size_t a = accesses.load(std::memory_order_relaxed);
        size_t m = misses.load(std::memory_order_relaxed);
        return (a == 0) ? 0.0 : (static_cast<double>(m) / a);
    }

private:

    // these are unlocked versions, to be used only when the mutex is already locked
    double getHitRatioUnlocked() const {
        size_t a = accesses.load(std::memory_order_relaxed);
        size_t h = hits.load(std::memory_order_relaxed);
        return (a == 0) ? 0.0 : (static_cast<double>(h) / a);
    }

    // these are unlocked versions, to be used only when the mutex is already locked
    double getMissRatioUnlocked() const {
        size_t a = accesses.load(std::memory_order_relaxed);
        size_t m = misses.load(std::memory_order_relaxed);
        return (a == 0) ? 0.0 : (static_cast<double>(m) / a);
    }
};

// for the moment is caching a key of type uint32_t and a value of type float
class FixedCache : protected ThreadSafeMap<uint32_t, float> {
private:
    mutable AccessCounter counter{};

public:
    FixedCache(): FixedCache("") {
    }

    FixedCache(const std::string& filename) {
        read_cache(filename);
    }

    FixedCache(const char* file_data, size_t file_data_length) {
        read_cache(file_data, file_data_length);
    }

    // get debug access to the counter
    const AccessCounter& getCounter() const {
        return counter;
    }

    /// special getter to increment access counter
    std::optional<float> get(const uint32_t& wl) const {
        float value = 0;
        if (ThreadSafeMap::find(wl, value)) {
            counter.hit();
            return value;
        } else {
            counter.miss();
            return std::nullopt;
        }
    }

protected:
public:
    // for debug mainly
    const MapType& getMap() const {
        return _map;
    }

public:
    // expose public from base the following
    using ThreadSafeMap::contains;  // read only
    using ThreadSafeMap::insert;    // writes

    bool read_cache(const std::string& filename) {
        std::ifstream file;

        file.open(filename, std::ios::binary | std::ios::in);
        if (file.fail()) {
            return false;
        }
        file.seekg(0, std::ios::end);
        const auto length = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<char> buf;

        buf.resize(static_cast<size_t>(length));

        file.read(buf.data(), length);
        file.close();

        flatbuffers::Verifier verifier(reinterpret_cast<const uint8_t*>(buf.data()), buf.size());
        if (!(VPUNN_SCHEMA::VerifyCyclesCacheBuffer(verifier))) {
            return false;
        }

        auto* cache_content = VPUNN_SCHEMA::GetCyclesCache(buf.data());
        if (cache_content == nullptr) {
            return false;
        }

        for (const auto& entry : *cache_content->cache_map()) {
            insert(entry->key(), entry->value());
        }

        return true;
    }

    bool read_cache(const char* file_data, size_t file_data_length) {
        flatbuffers::Verifier verifier(reinterpret_cast<const uint8_t*>(file_data), file_data_length);
        if (!(VPUNN_SCHEMA::VerifyCyclesCacheBuffer(verifier))) {
            return false;
        }
        auto* cache_content = VPUNN_SCHEMA::GetCyclesCache(file_data);
        if (cache_content == nullptr) {
            return false;
        }
        for (const auto& entry : *cache_content->cache_map()) {
            insert(entry->key(), entry->value());
        }
        return true;
    }

    bool write_cache(const std::string& filename) {
        flatbuffers::FlatBufferBuilder fbb;
        std::vector<flatbuffers::Offset<VPUNN_SCHEMA::Entry>> entries;
        for (const auto& [key, value] : _map) {
            auto entry = VPUNN_SCHEMA::CreateEntry(fbb, key, value);
            entries.push_back(entry);
        }
        auto cache_map = fbb.CreateVector(entries);
        auto cache = VPUNN_SCHEMA::CreateCyclesCache(fbb, cache_map);
        VPUNN_SCHEMA::FinishCyclesCacheBuffer(fbb, cache);
        std::ofstream file;
        file.open(filename, std::ios::binary | std::ios::out);
        if (file.fail()) {
            return false;
        }
        file.write(reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());
        file.close();
        return true;
    }

    size_t getCacheSize() const {
        return _map.size();
    }
};

// template <typename KeyType, typename ValueType>
// class FixedCache {
// public:
//     typedef std::map<KeyType, ValueType> PreloadedMap;
//
// private:
//     /// loaded from file, must be loaded from a file with the same descriptor signature
//     PreloadedMap deserialized_table;
//     const size_t interface_size_active{0};
//
//     mutable AccessCounter counter{};  // mutable to allow "get" const methods to update it
//
// public:
//     FixedCache(size_t interface_size): FixedCache(interface_size, "") {
//     }
//
//     FixedCache(size_t interface_size = 0, const std::string& filename = ""): interface_size_active{interface_size} {
//         deserializeCacheFromFile(filename);
//     }
//
//     FixedCache(size_t interface_size = 0, const char* file_data = nullptr, size_t file_data_length = 0)
//             : interface_size_active{interface_size} {
//         deserializeCacheFromData(file_data, file_data_length);
//     }
//
//     /// test for presence
//     bool contains(const std::vector<T>& wl) const {
//         return deserialized_table.find(wl) != deserialized_table.end();
//     }
//
//     /// getter
//     std::optional<T> get(const std::vector<T>& wl) const {
//         auto it = deserialized_table.find(wl);
//         if (it != deserialized_table.end()) {
//             counter.hit();
//             return it->second;
//         } else {
//             counter.miss();
//             return std::nullopt;
//         }
//     }
//
//     /// setter
//     void set(const std::vector<T>& wl, const T& value) {
//         if (wl.size() != interface_size_active) {
//             std::cerr << "Workload is with different size:  " << wl.size() << ", expecting : " <<
//             interface_size_active
//                       << ", ignoring" << std::endl;
//             return;
//         }
//         deserialized_table[wl] = value;
//     }
//
//     const T* get_pointer(const std::vector<T>& wl) const {
//         auto it = deserialized_table.find(wl);
//         if (it != deserialized_table.end()) {
//             counter.hit();
//             return &(it->second);
//         } else {
//             counter.miss();
//             return nullptr;
//         }
//     }
//
//     // for debug mainly
//     const PreloadedMap& getMap() const {
//         return deserialized_table;
//     }
//
//     /**
//      * @brief Deserialize the cache from a binary file
//      *
//      * @param filename the name of the binary file
//      * @param interface_size the size of the workload descriptor
//      */
//     bool deserializeCacheFromFile(const std::string& filename) {
//         if (filename == "") {
//             return false;
//         }
//
//         if (!std::filesystem::exists(filename)) {
//             std::cerr << "Cache file does NOT exists: " << filename << ", ignoring..." << std::endl;
//             return false;
//         }
//
//         std::ifstream file(filename, std::ios::binary);
//         if (!file.is_open()) {
//             std::cerr << "Failed to open cache file for reading: " << filename << ", ignoring..." << std::endl;
//             return false;
//         }
//
//         const size_t interface_size{interface_size_active};
//
//         while (file.peek() != EOF) {
//             std::vector<T> key(interface_size);
//             T value{};
//
//             // Read the key (interface_size values)
//             file.read(reinterpret_cast<char*>(key.data()), interface_size * sizeof(T));
//
//             // Read the value (interface_size+1-th value)
//             file.read(reinterpret_cast<char*>(&value), sizeof(T));
//
//             // Add the item to the deserialized table
//             deserialized_table[key] = value;
//         }
//
//         file.close();
//         return true;
//     }
//
//     bool deserializeCacheFromData(const char* file_data = nullptr, size_t file_data_length = 0) {
//         if (file_data == nullptr) {  // null
//             return false;
//         }
//
//         if (file_data_length == 0) {
//             std::cerr << "Failed to open cache file for reading: size is zero "
//                       << ", ignoring..." << std::endl;
//             return false;
//         }
//
//         const size_t interface_size{interface_size_active};
//         const size_t key_size{interface_size * sizeof(T)};  // bytes
//         const size_t value_size{sizeof(T)};                 // bytes
//         const size_t element_size{key_size + value_size};   // bytes
//
//         {
//             std::vector<T> key(interface_size);
//             T value{};
//
//             size_t crt_pos = 0;
//             while ((crt_pos + element_size) <= file_data_length) {
//                 // copy to vector
//                 std::memcpy(reinterpret_cast<char*>(key.data()), file_data + crt_pos, key_size);
//                 // Read the value (interface_size+1-th value)
//                 std::memcpy(reinterpret_cast<char*>(&value), file_data + crt_pos + key_size, value_size);
//
//                 // Add the item to the deserialized table
//                 deserialized_table[key] = value;
//
//                 crt_pos += element_size;  // next element
//             }
//         }
//
//         return true;
//     }
//
//     void readElement(std::ifstream& file, std::vector<T>& key, T& value) const {
//         key.resize(interface_size_active);  // ensure space
//         file.read(reinterpret_cast<char*>(key.data()), interface_size_active * sizeof(T));
//         file.read(reinterpret_cast<char*>(&value), sizeof(T));
//     }
//
//     bool writeElement(std::ofstream& file, const std::vector<T>& key, const T& value) const {
//         if (key.size() != interface_size_active) {
//             std::cerr << "Workload is with different size:  " << key.size() << ", expecting : " <<
//             interface_size_active
//                       << ", ignoring" << std::endl;
//             return false;
//         }
//
//         file.write(reinterpret_cast<const char*>(key.data()), interface_size_active * sizeof(T));
//         file.write(reinterpret_cast<const char*>(&value), sizeof(T));
//
//         return true;
//     }
//
//     /// serialize the cache to a binary file
//     bool serializeCacheToFile(const std::string& filename, bool appendIfExists = false) const {
//         if (filename == "") {
//             return false;
//         }
//
//         if (std::filesystem::exists(filename) && !appendIfExists) {
//             std::cerr << "Cache file already exists: " << filename << ", ignoring..." << std::endl;
//             return false;
//         }
//
//         const auto appendOrNew{appendIfExists ? std::ios::app : std::ios::trunc};
//
//         std::ofstream file(filename, std::ios::binary | std::ios::out | appendOrNew);
//         if (!file.is_open()) {
//             std::cerr << "Failed to open cache file for writing: " << filename << ", ignoring..." << std::endl;
//             return false;
//         }
//
//         // iterate and save
//         for (auto const& [key, value] : deserialized_table) {
//             writeElement(file, key, value);
//         }
//
//         file.close();
//         return true;
//     }
//
//     // get debug access to the counter
//     const AccessCounter& getCounter() const {
//         return counter;
//     }
// };

}  // namespace VPUNN

#endif  // VPUNN_CACHE
