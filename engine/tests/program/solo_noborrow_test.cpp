// tests/program/solo_noborrow_test.cpp - STRATA_SOLO_NOBORROW (include/strata/program/solo_noborrow.hpp): the opt-in and the
// per-request loan counter.  No GPU.
#include "strata/program/solo_noborrow.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++fails;                                                     \
        }                                                                \
    } while (0)

int main() {
    using strata::program::solo_noborrow_wanted;
    // off unless exactly "1"
    CHECK(!solo_noborrow_wanted(nullptr, true, 0, false));
    CHECK(!solo_noborrow_wanted("", true, 0, false));
    CHECK(!solo_noborrow_wanted("0", true, 0, false));
    CHECK(!solo_noborrow_wanted("10", true, 0, false));
    CHECK(!solo_noborrow_wanted("yes", true, 0, false));
    CHECK(solo_noborrow_wanted("1", true, 0, false));
    CHECK(solo_noborrow_wanted("1", true, 1, false));
    // only --serve, one user, not the Q4S route
    CHECK(!solo_noborrow_wanted("1", false, 0, false));
    CHECK(!solo_noborrow_wanted("1", true, 2, false));
    CHECK(!solo_noborrow_wanted("1", true, 8, false));
    CHECK(!solo_noborrow_wanted("1", true, 0, true));

    using strata::program::solo_noborrow_keep_mib;
    CHECK(solo_noborrow_keep_mib(nullptr, 3072) == 3072);
    CHECK(solo_noborrow_keep_mib("", 3072) == 3072);
    CHECK(solo_noborrow_keep_mib("1024", 3072) == 1024);
    CHECK(solo_noborrow_keep_mib("0", 3072) == 0);
    CHECK(solo_noborrow_keep_mib("-5", 3072) == 3072);
    CHECK(solo_noborrow_keep_mib("1k", 3072) == 3072);
    CHECK(solo_noborrow_keep_mib("99999", 3072) == 3072);

    strata::program::LoanCounter c;
    CHECK(c.take_request() == 0);
    c.refilled(0);
    c.refilled(-3);
    CHECK(c.session_refills == 0 && c.session_slots == 0);
    c.refilled(1699);
    c.refilled(1);
    CHECK(c.take_request() == 1700);
    CHECK(c.take_request() == 0);
    c.refilled(1699);
    CHECK(c.session_slots == 3399 && c.session_refills == 3);
    CHECK(c.take_request() == 1699);

    if (fails == 0) std::printf("OK solo_noborrow_test\n");
    return fails == 0 ? 0 : 1;
}
