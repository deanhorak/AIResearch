#pragma once

// Optional live adapter for Phase 8. The dense PyTorch data plane emits
// UtilityControlEvents; SNNFrame receives them as ordinary ActionPotentials so
// its existing temporal scheduler can observe utility/state boundaries without
// requiring a second representation of the dense vectors.
#include "snnframe_control_plane.hpp"

#include <snnfw/ActionPotential.h>
#include <snnfw/SpikeProcessor.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ughm_native {

class LiveSNNFrameBridge {
public:
    struct CompactControlEvent {
        std::uint8_t kind;
        std::uint8_t active;
        float score;
        std::uint32_t module;
    };

    std::size_t dispatch(const ControlPlane& plane, snnfw::SpikeProcessor& processor,
                         double delivery_time_ms) const {
        std::size_t scheduled = 0;
        for (const auto& event : plane.events()) {
            auto action = std::make_shared<snnfw::ActionPotential>(
                static_cast<std::uint64_t>(event.module()),
                static_cast<std::uint64_t>(event.module()),
                delivery_time_ms, static_cast<double>(event.score()), 0.0,
                static_cast<std::uint64_t>(event.module()), 0,
                static_cast<double>(event.kind()), 0);
            scheduled += processor.scheduleSpike(action) ? 1U : 0U;
        }
        return scheduled;
    }

    std::size_t dispatch_compact(
            const std::vector<CompactControlEvent>& events,
            snnfw::SpikeProcessor& processor, double delivery_time_ms) const {
        std::size_t scheduled = 0;
        for (const auto& event : events) {
            if (!event.active) continue;
            auto action = std::make_shared<snnfw::ActionPotential>(
                static_cast<std::uint64_t>(event.module),
                static_cast<std::uint64_t>(event.module), delivery_time_ms,
                static_cast<double>(event.score), 0.0,
                static_cast<std::uint64_t>(event.module), 0,
                static_cast<double>(event.kind), 0);
            scheduled += processor.scheduleSpike(action) ? 1U : 0U;
        }
        return scheduled;
    }
};

}  // namespace ughm_native
