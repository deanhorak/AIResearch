#include "snnframe_live_bridge.hpp"

#include <cassert>
#include <vector>

int main() {
    snnfw::SpikeProcessor processor(32, 1);
    std::vector<ughm_native::LiveSNNFrameBridge::CompactControlEvent> events{
        {0, 1, 0.91F, 3},
        {2, 0, 0.99F, 4},
        {3, 1, 0.83F, 7},
    };
    ughm_native::LiveSNNFrameBridge bridge;
    const auto scheduled = bridge.dispatch_compact(events, processor, 1.0);
    assert(scheduled == 2);
    assert(processor.getPendingSpikeCount() == 2);
    return 0;
}
