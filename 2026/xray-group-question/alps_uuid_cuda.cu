// CUDA brute-force search for:
//   <prefix>-xxxx-4xxx-[89ab]xxx-xxxx<suffix>
// whose SHA-512 over the UUID's raw 16 bytes has N leading zero bits.
//
// SHA-512 comes from https://github.com/BilawalAhmed0900/CudaSHA512 (sha512.cuh).
//
// Build (CUDA 12+ / recent nvcc):
//   nvcc -O3 -std=c++17 -arch=native alps_uuid_cuda.cu -o alps_uuid_cuda
//
// Quick test:
//   ./alps_uuid_cuda --suffix 8e8eac0d --bits 20
// Full search:
//   ./alps_uuid_cuda --suffix 8e8eac0d --bits 33

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sha512.cuh"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::ostringstream oss__;                                            \
            oss__ << "CUDA error at " << __FILE__ << ':' << __LINE__ << ": "   \
                  << cudaGetErrorString(err__);                                  \
            throw std::runtime_error(oss__.str());                               \
        }                                                                       \
    } while (0)

static constexpr uint64_t kSpaceMask = (1ULL << 58) - 1ULL;

// Lay out the 58 free bits as an RFC 4122 UUIDv4 between the fixed prefix and
// suffix: 16 bits in group 2, 12 in group 3 (version nibble is 4), 14 in
// group 4 (variant bits are 10), 16 in the group 5 prefix.
__host__ __device__ __forceinline__ void counter_to_uuid(uint64_t value,
                                                         uint32_t prefix,
                                                         uint32_t suffix,
                                                         BYTE out[16]) {
    value &= kSpaceMask;
    const uint16_t group2 = static_cast<uint16_t>(value & 0xffffULL);
    value >>= 16;
    const uint16_t group3 = static_cast<uint16_t>(0x4000U | (value & 0x0fffULL));
    value >>= 12;
    const uint16_t group4 = static_cast<uint16_t>(0x8000U | (value & 0x3fffULL));
    value >>= 14;
    const uint16_t group5_prefix = static_cast<uint16_t>(value & 0xffffULL);

    out[0] = static_cast<BYTE>(prefix >> 24);
    out[1] = static_cast<BYTE>(prefix >> 16);
    out[2] = static_cast<BYTE>(prefix >> 8);
    out[3] = static_cast<BYTE>(prefix);
    out[4] = static_cast<BYTE>(group2 >> 8);
    out[5] = static_cast<BYTE>(group2);
    out[6] = static_cast<BYTE>(group3 >> 8);
    out[7] = static_cast<BYTE>(group3);
    out[8] = static_cast<BYTE>(group4 >> 8);
    out[9] = static_cast<BYTE>(group4);
    out[10] = static_cast<BYTE>(group5_prefix >> 8);
    out[11] = static_cast<BYTE>(group5_prefix);
    out[12] = static_cast<BYTE>(suffix >> 24);
    out[13] = static_cast<BYTE>(suffix >> 16);
    out[14] = static_cast<BYTE>(suffix >> 8);
    out[15] = static_cast<BYTE>(suffix);
}

__host__ __device__ __forceinline__ bool leading_zero_bits(const BYTE hash[64],
                                                           int full_bytes,
                                                           BYTE partial_mask) {
    for (int i = 0; i < full_bytes; ++i) {
        if (hash[i] != 0) {
            return false;
        }
    }
    return partial_mask == 0 || (hash[full_bytes] & partial_mask) == 0;
}

__global__ void hash_kernel(const BYTE* data, size_t length, BYTE* out) {
    SHA512_CTX ctx;
    sha512_init(&ctx);
    sha512_update(&ctx, data, length);
    sha512_final(&ctx, out);
}

__global__ void search_kernel(uint64_t start,
                              uint32_t iterations_per_thread,
                              uint32_t prefix,
                              uint32_t suffix,
                              int full_bytes,
                              BYTE partial_mask,
                              unsigned int* found,
                              uint64_t* found_counter) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint32_t iteration = 0; iteration < iterations_per_thread; ++iteration) {
        const uint64_t offset = tid + static_cast<uint64_t>(iteration) * stride;
        const uint64_t counter = (start + offset) & kSpaceMask;

        BYTE message[16];
        counter_to_uuid(counter, prefix, suffix, message);

        SHA512_CTX ctx;
        sha512_init(&ctx);
        sha512_update(&ctx, message, 16);
        BYTE hash[64];
        sha512_final(&ctx, hash);

        if (leading_zero_bits(hash, full_bytes, partial_mask) &&
            atomicCAS(found, 0U, 1U) == 0U) {
            *found_counter = counter;
        }
    }
}

// Upstream keeps its round constants in a __device__ array (named
// sha512_host_k despite living on the device), so seed the __constant__ copy
// with a device-to-device memcpy instead of duplicating the table here.
static void upload_round_constants() {
    void* source = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&source, sha512_host_k));
    CUDA_CHECK(cudaMemcpyToSymbol(sha512_dev_k,
                                  source,
                                  80 * sizeof(QWORD),
                                  0,
                                  cudaMemcpyDeviceToDevice));
}

class DeviceHasher {
public:
    DeviceHasher() {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&input_), 256));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&output_), 64));
    }

    ~DeviceHasher() {
        cudaFree(input_);
        cudaFree(output_);
    }

    std::array<BYTE, 64> operator()(const BYTE* data, size_t length) const {
        if (length > 256) {
            throw std::runtime_error("DeviceHasher supports at most 256 bytes");
        }
        if (length > 0) {
            CUDA_CHECK(cudaMemcpy(input_, data, length, cudaMemcpyHostToDevice));
        }
        hash_kernel<<<1, 1>>>(input_, length, output_);
        CUDA_CHECK(cudaGetLastError());
        std::array<BYTE, 64> digest{};
        CUDA_CHECK(cudaMemcpy(digest.data(), output_, 64, cudaMemcpyDeviceToHost));
        return digest;
    }

private:
    BYTE* input_ = nullptr;
    BYTE* output_ = nullptr;
};

static std::string digest_hex(const std::array<BYTE, 64>& digest) {
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (BYTE byte : digest) {
        out << std::setw(2) << static_cast<unsigned>(byte);
    }
    return out.str();
}

static std::string uuid_text(uint64_t value, uint32_t prefix, uint32_t suffix) {
    BYTE bytes[16];
    counter_to_uuid(value, prefix, suffix, bytes);

    char buffer[64];
    std::snprintf(buffer,
                  sizeof(buffer),
                  "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                  "%02x%02x%02x%02x%02x%02x",
                  bytes[0], bytes[1], bytes[2], bytes[3],
                  bytes[4], bytes[5], bytes[6], bytes[7],
                  bytes[8], bytes[9], bytes[10], bytes[11],
                  bytes[12], bytes[13], bytes[14], bytes[15]);
    return buffer;
}

struct Options {
    int bits = 33;
    int device = 0;
    int blocks = 0;   // 0 = automatic
    int threads = 128;
    uint32_t iterations = 64;
    uint32_t prefix = 0xeb366895U;
    uint32_t suffix = 0;
    bool suffix_given = false;
    bool start_given = false;
    uint64_t start = 0;
};

[[noreturn]] static void usage(const char* program, int exit_code) {
    std::cerr
        << "Usage: " << program << " --suffix HEX8 [options]\n\n"
        << "Options:\n"
        << "  --suffix HEX8     Last 4 UUID bytes as 8 hex digits (required)\n"
        << "  --prefix HEX8     First 4 UUID bytes (default: eb366895)\n"
        << "  --bits N          Leading zero bits, 1..512 (default: 33)\n"
        << "  --device N        CUDA device index (default: 0)\n"
        << "  --blocks N        CUDA blocks; 0 = 8 x SM count (default: 0)\n"
        << "  --threads N       Threads per block (default: 128)\n"
        << "  --iters N         Candidates per thread per launch (default: 64)\n"
        << "  --start VALUE     Reproducible 58-bit start, decimal or 0x...\n"
        << "  --help            Show this help\n";
    std::exit(exit_code);
}

static uint64_t parse_u64(const char* value, const char* option) {
    try {
        std::size_t consumed = 0;
        const std::string text(value);
        const uint64_t result = std::stoull(text, &consumed, 0);
        if (consumed != text.size()) {
            throw std::invalid_argument("trailing characters");
        }
        return result;
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("invalid value for ") + option +
                                 ": " + value);
    }
}

static uint32_t parse_hex8(const char* value, const char* option) {
    std::string text(value);
    if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text.erase(0, 2);
    }
    if (text.size() != 8) {
        throw std::runtime_error(std::string(option) +
                                 " must be exactly 8 hex digits, got: " + value);
    }
    uint32_t result = 0;
    for (char character : text) {
        const int digit = std::isxdigit(static_cast<unsigned char>(character))
                              ? (std::isdigit(static_cast<unsigned char>(character))
                                     ? character - '0'
                                     : std::tolower(character) - 'a' + 10)
                              : -1;
        if (digit < 0) {
            throw std::runtime_error(std::string(option) +
                                     " must be hex digits only, got: " + value);
        }
        result = (result << 4) | static_cast<uint32_t>(digit);
    }
    return result;
}

static Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto require_value = [&](const char* option) -> const char* {
            if (++i >= argc) {
                throw std::runtime_error(std::string("missing value for ") + option);
            }
            return argv[i];
        };

        if (arg == "--suffix") {
            options.suffix = parse_hex8(require_value("--suffix"), "--suffix");
            options.suffix_given = true;
        } else if (arg == "--prefix") {
            options.prefix = parse_hex8(require_value("--prefix"), "--prefix");
        } else if (arg == "--bits") {
            options.bits = static_cast<int>(parse_u64(require_value("--bits"), "--bits"));
        } else if (arg == "--device") {
            options.device = static_cast<int>(parse_u64(require_value("--device"), "--device"));
        } else if (arg == "--blocks") {
            options.blocks = static_cast<int>(parse_u64(require_value("--blocks"), "--blocks"));
        } else if (arg == "--threads") {
            options.threads = static_cast<int>(parse_u64(require_value("--threads"), "--threads"));
        } else if (arg == "--iters") {
            options.iterations = static_cast<uint32_t>(
                parse_u64(require_value("--iters"), "--iters"));
        } else if (arg == "--start") {
            options.start = parse_u64(require_value("--start"), "--start") & kSpaceMask;
            options.start_given = true;
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0], 0);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    if (!options.suffix_given) {
        throw std::runtime_error("--suffix is required (8 hex digits)");
    }
    if (options.bits < 1 || options.bits > 512) {
        throw std::runtime_error("--bits must be between 1 and 512");
    }
    if (options.device < 0) {
        throw std::runtime_error("--device must be non-negative");
    }
    if (options.blocks < 0) {
        throw std::runtime_error("--blocks must be non-negative");
    }
    if (options.threads < 32 || options.threads > 1024 ||
        options.threads % 32 != 0) {
        throw std::runtime_error("--threads must be a multiple of 32 in [32, 1024]");
    }
    if (options.iterations == 0) {
        throw std::runtime_error("--iters must be at least 1");
    }
    return options;
}

static uint64_t random_start() {
    std::random_device rd;
    uint64_t value = static_cast<uint64_t>(rd()) << 32;
    value ^= static_cast<uint64_t>(rd());
    value ^= static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    return value & kSpaceMask;
}

// FIPS 180-4 test vectors. These prove the SHA-512 implementation itself; the
// winner is re-hashed with the same code, so a bad GPU could still fool us.
static void run_self_test(const DeviceHasher& hash) {
    struct Vector {
        const char* message;
        size_t length;
        const char* expected;
    };
    static const Vector vectors[] = {
        {"", 0,
         "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce"
         "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"},
        {"abc", 3,
         "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
         "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"},
    };

    for (const Vector& vector : vectors) {
        const auto digest =
            hash(reinterpret_cast<const BYTE*>(vector.message), vector.length);
        if (digest_hex(digest) != vector.expected) {
            throw std::runtime_error("SHA-512 self-test failed on a known vector");
        }
    }
}

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);

        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));
        if (device_count <= 0) {
            throw std::runtime_error("no CUDA device found");
        }
        if (options.device >= device_count) {
            throw std::runtime_error("--device is outside the available device range");
        }

        CUDA_CHECK(cudaSetDevice(options.device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, options.device));

        const int blocks = options.blocks == 0
                               ? std::max(1, properties.multiProcessorCount * 8)
                               : options.blocks;
        if (options.threads > properties.maxThreadsPerBlock) {
            throw std::runtime_error("--threads exceeds this GPU's maxThreadsPerBlock");
        }

        upload_round_constants();
        const DeviceHasher hash;
        run_self_test(hash);

        const int full_bytes = options.bits / 8;
        const BYTE partial_mask = static_cast<BYTE>(
            (0xFF << (8 - options.bits % 8)) & 0xFF);

        uint64_t start = options.start_given ? options.start : random_start();
        const uint64_t candidates_per_launch =
            static_cast<uint64_t>(blocks) * options.threads * options.iterations;

        unsigned int* device_found = nullptr;
        uint64_t* device_counter = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_found), sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_counter), sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(device_found, 0, sizeof(unsigned int)));

        char pattern[64];
        std::snprintf(pattern,
                      sizeof(pattern),
                      "%08x-xxxx-4xxx-[89ab]xxx-xxxx%08x",
                      options.prefix,
                      options.suffix);

        std::cout << "GPU          : " << properties.name << "\n"
                  << "SHA-512      : CudaSHA512 (sha512.cuh)\n"
                  << "UUID pattern : " << pattern << "\n"
                  << "Hash input   : raw 16 UUID bytes\n"
                  << "Target       : SHA-512 leading " << options.bits
                  << " bits = 0\n"
                  << "Start        : 0x" << std::hex << std::setw(15)
                  << std::setfill('0') << start << std::dec << "\n"
                  << "Launch       : " << blocks << " blocks x "
                  << options.threads << " threads x " << options.iterations
                  << " candidates/thread\n"
                  << "Self-test    : passed\n\n";

        const auto begin = std::chrono::steady_clock::now();
        auto last_report = begin;
        uint64_t total_attempts = 0;
        unsigned int found = 0;

        while (!found) {
            search_kernel<<<blocks, options.threads>>>(start,
                                                       options.iterations,
                                                       options.prefix,
                                                       options.suffix,
                                                       full_bytes,
                                                       partial_mask,
                                                       device_found,
                                                       device_counter);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&found,
                                  device_found,
                                  sizeof(unsigned int),
                                  cudaMemcpyDeviceToHost));

            total_attempts += candidates_per_launch;
            start = (start + candidates_per_launch) & kSpaceMask;

            const auto now = std::chrono::steady_clock::now();
            const double report_interval =
                std::chrono::duration<double>(now - last_report).count();
            if (report_interval >= 1.0 || found) {
                const double elapsed =
                    std::chrono::duration<double>(now - begin).count();
                const double attempts = static_cast<double>(total_attempts);
                const double rate = attempts / std::max(elapsed, 1e-9);
                const double work_factor = std::ldexp(1.0, std::min(options.bits, 1023));
                const double probability = -std::expm1(-attempts / work_factor);
                const double mean_seconds = work_factor / std::max(rate, 1e-9);

                std::cout << '\r' << "Tried " << total_attempts << " | "
                          << std::fixed << std::setprecision(2)
                          << rate / 1.0e6 << " MH/s | success probability ~ "
                          << probability * 100.0 << "% | mean time at this rate "
                          << mean_seconds << " s" << std::flush;
                last_report = now;
            }
        }

        uint64_t winner = 0;
        CUDA_CHECK(cudaMemcpy(&winner,
                              device_counter,
                              sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(device_found));
        CUDA_CHECK(cudaFree(device_counter));

        BYTE winner_bytes[16];
        counter_to_uuid(winner, options.prefix, options.suffix, winner_bytes);
        const auto digest = hash(winner_bytes, 16);
        if (!leading_zero_bits(digest.data(), full_bytes, partial_mask)) {
            throw std::runtime_error("re-hashing the winner did not match the target");
        }

        const auto finish = std::chrono::steady_clock::now();
        const double elapsed =
            std::chrono::duration<double>(finish - begin).count();

        std::cout << "\n\nFOUND\n"
                  << "UUID         : "
                  << uuid_text(winner, options.prefix, options.suffix) << "\n"
                  << "SHA-512      : " << digest_hex(digest) << "\n"
                  << "Leading bits : " << options.bits << " zero bits verified\n"
                  << "Batch upper bound on attempts: " << total_attempts << "\n"
                  << "Elapsed      : " << std::fixed << std::setprecision(2)
                  << elapsed << " s\n";

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
