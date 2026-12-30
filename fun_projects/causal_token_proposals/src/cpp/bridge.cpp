// SPDX-License-Identifier: MIT
// Forgekeeper Studios / grtninja. Windows x64, SDK 2.1, shared device 0.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <memx/accl/MxAcclMT.h>
#include <memx/memx.h>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <vector>

namespace {
using Device = MX::Runtime::MxAcclMT;
constexpr int width = 768;

bool check_chips(bool identity) {
    for (uint8_t chip = 0; chip < 4; ++chip) {
        std::array<uint32_t, 16> value{};
        auto read = [&](memx_get_feature_opcode type) {
            value.fill(0);
            return memx_get_feature(0, chip, type, value.data()) == 0;
        };
        if (identity && (!read(OPCODE_GET_FW_COMMIT) || value[0] != 0xa3bbe449u ||
                         !read(OPCODE_GET_DATE_CODE) || value[0] != 0x68c76411u))
            return false;
        if (!read(OPCODE_GET_TEMPERATURE) || value[0] < 273 || value[0] > 348)
            return false;
    }
    return true;
}
}  // namespace

// Calls are serialized by the Python example. Abort the run on a nonzero code.
extern "C" __declspec(dllexport)
int mx_open(const wchar_t* path, void** handle) noexcept {
    if (!path || !handle || *handle) return 1;
    try {
        if (!check_chips(true)) return 2;
        auto dev = std::make_unique<Device>(
            std::filesystem::path(path), std::vector<int>{0},
            std::array<bool, 2>{false, false}, false,
            MX::RPC::SchedulerOptions{20, 250, false, 16, 21},
            MX::RPC::ClientOptions{false, 0}, "127.0.0.1", 10000, false);
        if (!dev->is_ready()) return 3;
        const auto info = dev->get_model_info(0);
        if (info.num_in_featuremaps != 1 || info.num_out_featuremaps != 1 ||
            info.in_featuremap_sizes.at(0) != width ||
            info.out_featuremap_sizes.at(0) != width) return 4;
        *handle = dev.release();
        return 0;
    } catch (...) { return 5; }
}

extern "C" __declspec(dllexport)
int mx_frame(void* handle, float* input, float* output) noexcept {
    if (!handle || !input || !output) return 1;
    try {
        if (!check_chips(false)) return 2;
        auto* dev = static_cast<Device*>(handle);
        std::vector<float*> in{input}, out{output};
        if (!dev->send_input(in, 0, 0, 10000)) return 6;
        if (!dev->receive_output(out, 0, 0, 10000)) return 7;
        for (int i = 0; i < width; ++i)
            if (!std::isfinite(output[i])) return 8;
        return 0;
    } catch (...) { return 5; }
}

extern "C" __declspec(dllexport)
void mx_close(void* handle) noexcept {
    delete static_cast<Device*>(handle);
}
