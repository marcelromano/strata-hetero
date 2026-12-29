// tests/program/layer_range_test.cpp - the layer window of a diagnostic run (include/strata/program/layer_range.hpp).
//
// What this locks down: STRATA_LAYER_RANGE=lb:le is the only way to run the engine on a slice of the layers, and a
// malformed value must be refused before anything loads - never read as "every layer", which would make a bisection
// run silently the whole model.  The inverted, out-of-model, non-numeric and empty forms are the ones a bisection
// script gets wrong at 3 a.m.
//
// Plain asserts-style checks, no GPU and no model: builds with MSVC and GCC.
#include <cstdint>
#include <cstdio>
#include <string>

#include "strata/program/layer_range.hpp"

namespace lr = strata::program::layer_range;

static int fails = 0;
#define CHECK(x)                                                                   \
    do {                                                                           \
        if (!(x)) {                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++fails;                                                               \
        }                                                                          \
    } while (0)

static bool parses(const char* text, int lb, int le) {
    lr::Range r;
    std::string why;
    return lr::parse(text, r, why) && r.set && r.lb == lb && r.le == le && why.empty();
}

static bool refuses(const char* text) {
    lr::Range r;
    std::string why;
    const bool ok = lr::parse(text, r, why);
    return !ok && !r.set && !why.empty();
}

int main() {
    // valid: a plain window, the whole model, one layer, and the largest layer numbers an int holds
    CHECK(parses("8:16", 8, 16));
    CHECK(parses("0:8", 0, 8));
    CHECK(parses("0:48", 0, 48));
    CHECK(parses("47:48", 47, 48));
    CHECK(parses("0:1", 0, 1));
    // inverted and empty ranges are refused, with the reason naming the numbers
    CHECK(refuses("16:8"));
    CHECK(refuses("8:8"));
    {
        lr::Range r;
        std::string why;
        CHECK(!lr::parse("16:8", r, why));
        CHECK(why.find("16") != std::string::npos && why.find("8") != std::string::npos);
    }
    // not a pair of decimal layer numbers
    CHECK(refuses(""));
    CHECK(refuses("8"));
    CHECK(refuses(":8"));
    CHECK(refuses("8:"));
    CHECK(refuses("8:16:24"));
    CHECK(refuses("a:b"));
    CHECK(refuses("8:16x"));
    CHECK(refuses("x8:16"));
    CHECK(refuses("+8:16"));
    CHECK(refuses("-8:16"));
    CHECK(refuses(" 8:16"));
    CHECK(refuses("8: 16"));
    CHECK(refuses("8.0:16"));
    CHECK(refuses("1e1:16"));
    CHECK(refuses("99999999999999999999:16"));   // overflows an int

    // against the model: a range inside it, the whole model, and one that names no layer or passes the last
    {
        lr::Range r;
        std::string why;
        CHECK(lr::from_env("8:16", r, why));
        CHECK(lr::in_model(r, 48, why));
        CHECK(r.partial(48));
        // a window starting at layer 0 is still a window: partial does not depend on lb
        CHECK(lr::from_env("0:8", r, why));
        CHECK(lr::in_model(r, 48, why));
        CHECK(r.partial(48));
        // an intermediate range, the one a bisection walks
        CHECK(lr::from_env("16:24", r, why));
        CHECK(lr::in_model(r, 48, why));
        CHECK(r.partial(48));
        CHECK(lr::from_env("0:48", r, why));
        CHECK(lr::in_model(r, 48, why));
        CHECK(!r.partial(48));                   // the whole model trims nothing
        CHECK(lr::from_env("48:49", r, why));
        CHECK(!lr::in_model(r, 48, why) && !why.empty());   // lb is past the last layer
        CHECK(lr::from_env("0:49", r, why));
        CHECK(!lr::in_model(r, 48, why));                   // le passes it
        CHECK(lr::from_env("40:41", r, why));
        CHECK(lr::in_model(r, 48, why) && r.partial(48));
    }

    // the environment forms: unset is "every layer" and not an error, a set-but-empty value is a mistake
    {
        lr::Range r;
        std::string why;
        CHECK(lr::from_env(nullptr, r, why));
        CHECK(!r.set && !r.partial(48) && why.empty());
        CHECK(!lr::from_env("", r, why));
        CHECK(!r.set && !why.empty());
        CHECK(!lr::from_env("8", r, why));
        CHECK(lr::from_env("8:16", r, why));
        CHECK(r.set && r.lb == 8 && r.le == 16);
    }

    // a partial window runs on the prompt path only: what the window run uses passes, the rest is refused with a reason
    {
        std::string why;
        CHECK(lr::prompt_only(4096, 128, 1, 0, false, why) && why.empty());
        CHECK(!lr::prompt_only(0, 128, 1, 0, false, why) && why.find("--prefill") != std::string::npos);
        CHECK(!lr::prompt_only(4096, 1, 1, 0, false, why) && !why.empty());
        CHECK(!lr::prompt_only(4096, 128, 2, 0, false, why) && why.find("--max-new") != std::string::npos);
        CHECK(!lr::prompt_only(4096, 128, 1, 64, false, why) && why.find("--prefill-until") != std::string::npos);
        CHECK(!lr::prompt_only(4096, 128, 1, 0, true, why) && why.find("--dump-layers") != std::string::npos);
    }

    if (fails != 0) {
        std::printf("layer_range_test: %d failure(s)\n", fails);
        return 1;
    }
    std::puts("layer_range_test: ok");
    return 0;
}
