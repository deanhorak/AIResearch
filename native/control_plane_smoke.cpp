#include "snnframe_control_plane.hpp"

#include <cassert>

int main() {
    ughm_native::ControlPlane plane;
    plane.emit(1.0, ughm_native::ControlEventKind::MemoryWrite, 0.9F, 3);
    assert(plane.events().size() == 1);
    assert(plane.events().front().getEventType()[0] == 'U');
    plane.clear();
    assert(plane.events().empty());
    return 0;
}
