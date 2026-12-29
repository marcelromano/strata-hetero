// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/sh_stream_default_test.cpp - STRATA_SH_STREAM default and env override per build family (no GPU needed).
#include "strata/core/sh_stream_default.hpp"

#include <cstdio>

#if !defined(EXPECT_SH_STREAM_DEFAULT)
#error "EXPECT_SH_STREAM_DEFAULT must be 0 or 1"
#endif

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    const bool expect_default = EXPECT_SH_STREAM_DEFAULT != 0;

    CHECK(strata::core::sh_stream_default_on() == expect_default);
    CHECK(strata::core::sh_stream_env_on(nullptr) == expect_default);
    // explicit env: =1 forks and =0 does not, in every build
    CHECK(strata::core::sh_stream_env_on("1"));
    CHECK(!strata::core::sh_stream_env_on("0"));

    if (fails) {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("sh_stream_default_test: ok (default %s)\n", expect_default ? "on" : "off");
    return 0;
}
