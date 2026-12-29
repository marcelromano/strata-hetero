// Host-only unit test for include/strata/core/dflash2_glimmer_plan.hpp:
// default OFF, single '1' switch, draft_k validation/fallback, --suffix-draft 0,
// acceptance summary wording/rounding and drafter-active telemetry gate.
#include <cstdio>
#include <limits>
#include <string>

#include "strata/core/dflash2_glimmer_plan.hpp"

using namespace strata::core::dflash2_glimmer;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // Switch: default OFF (unset/empty/"0"/other) and ON only with leading '1'.
    CHECK(!flag_on(nullptr));
    CHECK(!flag_on(""));
    CHECK(!flag_on("0"));
    CHECK(!flag_on("off"));
    CHECK(!flag_on("true"));
    CHECK(flag_on("1"));
    CHECK(flag_on("1x"));

    // draft_k: only 4, 7, 8, 15 are valid; normalization falls back to 15.
    CHECK(draft_k_valid(4));
    CHECK(draft_k_valid(7));
    CHECK(draft_k_valid(8));
    CHECK(draft_k_valid(15));
    CHECK(!draft_k_valid(0));
    CHECK(!draft_k_valid(1));
    CHECK(!draft_k_valid(6));
    CHECK(!draft_k_valid(16));
    CHECK(!draft_k_valid(-7));
    CHECK(normalize_draft_k(7) == 7);
    CHECK(normalize_draft_k(0) == kDefaultDraftK);
    CHECK(normalize_draft_k(99) == kDefaultDraftK);

    // --suffix-draft 0 disables suffix; positive values enable it.
    CHECK(!suffix_draft_enabled(0));
    CHECK(!suffix_draft_enabled(-1));
    CHECK(suffix_draft_enabled(1));
    CHECK(suffix_draft_enabled(3));

    // --suffix-draft is only recognized/effective when the flag is ON; OFF leaves the
    // engine suffix_mode untouched for the legacy unknown-argument handling.
    CHECK(!suffix_draft_option_enabled(nullptr));
    CHECK(!suffix_draft_option_enabled(""));
    CHECK(!suffix_draft_option_enabled("0"));
    CHECK(!suffix_draft_option_enabled("off"));
    CHECK(suffix_draft_option_enabled("1"));
    int suffix_mode = -1;
    CHECK(!apply_suffix_draft_option(nullptr, 0, suffix_mode));
    CHECK(suffix_mode == -1);
    CHECK(!apply_suffix_draft_option("0", 0, suffix_mode));
    CHECK(suffix_mode == -1);
    CHECK(!apply_suffix_draft_option("off", 3, suffix_mode));
    CHECK(suffix_mode == -1);
    CHECK(apply_suffix_draft_option("1", 0, suffix_mode));
    CHECK(suffix_mode == 0);
    suffix_mode = -1;
    CHECK(apply_suffix_draft_option("1", 3, suffix_mode));
    CHECK(suffix_mode == 1);

    // Acceptance percentage: rounded half up, 0/0 = 0%, full = 100%.
    CHECK(acceptance_percent(0, 0) == 0);
    CHECK(acceptance_percent(0, 10) == 0);
    CHECK(acceptance_percent(3, 10) == 30);
    CHECK(acceptance_percent(7, 12) == 58);
    CHECK(acceptance_percent(20, 28) == 71);
    CHECK(acceptance_percent(1, 2) == 50);
    CHECK(acceptance_percent(10, 10) == 100);
    CHECK(acceptance_percent(12, 10) == 100);
    // Wide intermediate: no signed-int overflow near INT_MAX.
    constexpr int kIntMax = std::numeric_limits<int>::max();
    CHECK(acceptance_percent(30000000, 60000000) == 50);
    CHECK(acceptance_percent(kIntMax / 2, kIntMax) == 50);
    CHECK(acceptance_percent(kIntMax - 1, kIntMax) == 100);
    CHECK(acceptance_percent(kIntMax, kIntMax) == 100);
    CHECK(acceptance_percent(kIntMax - 1, kIntMax - 2) == 100);

    // Summary wording parity with the Qwen4 MTP log.
    CHECK(format_acceptance(0, 0) == "drafts accepted 0 of 0 (0%)");
    CHECK(format_acceptance(7, 12) == "drafts accepted 7 of 12 (58%)");
    CHECK(format_acceptance(20, 28) == "drafts accepted 20 of 28 (71%)");
    CHECK(format_acceptance(12, 12) == "drafts accepted 12 of 12 (100%)");
    CHECK(format_acceptance(kIntMax - 1, kIntMax) ==
          "drafts accepted 2147483646 of 2147483647 (100%)");

    // Telemetry: OFF by default, requires loaded drafter and valid draft_k.
    CHECK(!telemetry_enabled(nullptr, true, 7));
    CHECK(!telemetry_enabled("0", true, 7));
    CHECK(!telemetry_enabled("1", false, 7));
    CHECK(!telemetry_enabled("1", true, 6));
    CHECK(telemetry_enabled("1", true, 7));

    // Plan builder: default OFF keeps existing behavior; --suffix-draft 0 only applies ON.
    const Plan off = make_plan(nullptr, 15, 3);
    CHECK(!off.enabled);
    CHECK(off.draft_k == 15);
    CHECK(off.suffix_enabled);
    const Plan off_suffix0 = make_plan(nullptr, 15, 0);
    CHECK(!off_suffix0.enabled);
    CHECK(off_suffix0.draft_k == 15);
    CHECK(off_suffix0.suffix_enabled);
    const Plan off_zero_flag = make_plan("0", 7, 0);
    CHECK(!off_zero_flag.enabled);
    CHECK(off_zero_flag.draft_k == 7);
    CHECK(off_zero_flag.suffix_enabled);
    const Plan on = make_plan("1", 7, 0);
    CHECK(on.enabled);
    CHECK(on.draft_k == 7);
    CHECK(!on.suffix_enabled);
    const Plan on_suffix3 = make_plan("1", 7, 3);
    CHECK(on_suffix3.enabled);
    CHECK(on_suffix3.suffix_enabled);
    const Plan bad_k = make_plan("1", 6, 3);
    CHECK(!bad_k.enabled);
    CHECK(bad_k.draft_k == kDefaultDraftK);
    CHECK(bad_k.suffix_enabled);

    if (failed) {
        std::fprintf(stderr, "dflash2_glimmer_plan_test: %d failed\n", failed);
        return 1;
    }
    std::printf("dflash2_glimmer_plan_test: ok\n");
    return 0;
}
