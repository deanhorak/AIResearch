#include "snnframe_live_bridge.hpp"

#include <cassert>

int main() {
    snnfw::SpikeProcessor processor(32, 1);
    ughm_native::ControlPlane plane;
    plane.emit(1.0, ughm_native::ControlEventKind::MemoryWrite, 0.9F, 3);
    plane.emit(2.0, ughm_native::ControlEventKind::StateBoundary, 0.7F, 4);

    ughm_native::LiveSNNFrameBridge bridge;
    const auto scheduled = bridge.dispatch(plane, processor, 1.0);
    assert(scheduled == 2);
    assert(processor.getPendingSpikeCount() == 2);
    return 0;
}
