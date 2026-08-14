#pragma once

// Compile-time bridge for the plan's dense-vector data plane -> event-driven
// SNNFrame control plane. It intentionally depends only on SNNFrame's stable
// EventObject header; the optional live SpikeProcessor adapter is in
// snnframe_live_bridge.hpp so the reference control plane stays header-only.
#include <snnfw/EventObject.h>

#include <cstdint>
#include <vector>

namespace ughm_native {

enum class ControlEventKind : std::uint8_t {
    Utility,
    Uncertainty,
    PredictionFailure,
    MemoryWrite,
    StateBoundary,
};

class UtilityControlEvent final : public snnfw::EventObject {
public:
    UtilityControlEvent(double scheduled_time_ms, ControlEventKind kind,
                        float score, std::uint32_t module)
        : snnfw::EventObject(scheduled_time_ms), kind_(kind), score_(score), module_(module) {}

    const char* getEventType() const override { return "UtilityControlEvent"; }
    ControlEventKind kind() const { return kind_; }
    float score() const { return score_; }
    std::uint32_t module() const { return module_; }

private:
    ControlEventKind kind_;
    float score_;
    std::uint32_t module_;
};

class ControlPlane {
public:
    void emit(double time_ms, ControlEventKind kind, float score, std::uint32_t module) {
        events_.emplace_back(time_ms, kind, score, module);
    }

    const std::vector<UtilityControlEvent>& events() const { return events_; }
    void clear() { events_.clear(); }

private:
    std::vector<UtilityControlEvent> events_;
};

}  // namespace ughm_native
