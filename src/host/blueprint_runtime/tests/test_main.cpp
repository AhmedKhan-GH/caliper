// The doctest main of the blueprint runtime's tests.
#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>
#include "../../../../tests/test_notice.h"

// Keep the Windows near macro out of the canvas helpers.
#undef near
#include "blueprint_test_canvas.h"

#include "../../../../tests/ui_piece/test_clock.h"
namespace { ScopedUiClock test_clock; }

int main(int argc, char** argv) {
    const int result = doctest::Context(argc, argv).run();
    blueprint_test::reset_canvas();
    return result;
}
