// The wave-size table, printed so a test can compare it with the capability model.
//
// `rllConvWaveFromArch` decides whether a target gets a wave64 or a wave32 tile, and it decides it
// from the device's `gcnArchName` string. Its first version read `gfx803` as major "80", so Polaris
// -- the target this project exists for -- came out as *unknown* and every launch on it was refused.
// A hand-written table of expectations inside the C++ test did not catch that, because the table was
// written from the same reading of the names as the parser.
//
// So this binary prints what the parser says, and `tests/test_wave_table.py` compares it with
// `tools/arch_caps.py`, which is the project's authoritative per-target model. Two independent
// statements of the same fact, checked against each other; drift in either one fails.
//
//   build: g++ -std=c++17 -O2 -I compat tests/wave_table_check.cpp -o wave_table
//   use:   ./wave_table gfx803 gfx1031 "gfx90a:xnack-" gfx9999

#include <cstdio>

#include "rocmlite/conv.hpp"

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::fprintf(stderr, "usage: %s <arch> [arch ...]\n", argv[0]);
        return 2;
    }
    for(int i = 1; i < argc; ++i)
        std::printf("%s %d\n", argv[i], rocmlite::rllConvWaveFromArch(argv[i]));
    return 0;
}
