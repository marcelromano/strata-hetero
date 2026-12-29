// include/strata/program/layer_range.hpp - the layer window of a diagnostic run: STRATA_LAYER_RANGE=lb:le (--layer-range).
//
// `NativeDense::set_layer_range(lb, le)` (src/core/native_dense.cpp) already trims which `blk.<l>.` projections are
// uploaded, but nothing in the program ever parsed a range for it from the command line: only the layer split's own
// stage ranges used it.  Bisecting a KLD by layer needs exactly that - a run that holds layers [lb, le) and nothing
// else - so this header is the parse and the rules, pure and GPU-free, and src/program/generate.cpp reads the switch,
// validates it against the model's layer count and prints the line.  tests/program/layer_range_test.cpp pins it.
//
// The range is HALF-OPEN, `lb:le`, as every layer range in the engine is.  It is a DIAGNOSTIC, never a production
// setting: with a partial range the model is not the model, and the final logits are not its logits (the head runs on
// a residual that skipped the layers outside the window), so a run that dumps them is for per-layer bisection only and
// generate.cpp refuses a partial range that is not dumping.
#pragma once

#include <charconv>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace strata::program::layer_range {

/// A parsed `lb:le`.  `set` is false when the switch is absent, which is "every layer" and changes nothing.
struct Range {
    bool set = false;
    int lb = 0;
    int le = 0;
    /// Is this a window narrower than the whole model?  A full `0:<n_layers>` is not: it trims nothing.
    bool partial(int64_t n_layers) const { return set && !(lb == 0 && le == n_layers); }
};

namespace detail {
/// A decimal layer number: digits only (no sign, space or suffix), and it must fit an int.
inline bool number(std::string_view text, int& out) {
    if (text.empty() || text.front() < '0' || text.front() > '9') return false;
    int64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value > (int64_t) std::numeric_limits<int>::max()) return false;
    out = (int) value;
    return true;
}
} // namespace detail

/// `lb:le` from exactly one ':' and two decimal layer numbers, with lb < le.  False with `why` otherwise - an empty
/// text included (an empty STRATA_LAYER_RANGE is a mistake, not "every layer": the switch was meant to say something).
inline bool parse(std::string_view text, Range& out, std::string& why) {
    out = Range{};
    if (text.empty()) { why = "expected lb:le, the value is empty"; return false; }
    const size_t colon = text.find(':');
    if (colon == std::string_view::npos || text.find(':', colon + 1) != std::string_view::npos) {
        why = "expected exactly one ':' between two layer numbers (lb:le)";
        return false;
    }
    int lb = 0, le = 0;
    if (!detail::number(text.substr(0, colon), lb) || !detail::number(text.substr(colon + 1), le)) {
        why = "expected two decimal layer numbers (lb:le), no sign, space or suffix";
        return false;
    }
    if (lb >= le) {
        why = "the range is empty or inverted: lb (" + std::to_string(lb) + ") must be < le (" + std::to_string(le) + ")";
        return false;
    }
    out.set = true;
    out.lb = lb;
    out.le = le;
    return true;
}

/// The environment form.  `text` is std::getenv()'s answer: nullptr (unset) leaves `out` unset and is not an error;
/// anything else is `parse`d, so a set-but-empty variable is refused like any other malformed range.
inline bool from_env(const char* text, Range& out, std::string& why) {
    if (text == nullptr) { out = Range{}; return true; }
    return parse(text, out, why);
}

/// The range against the model's trunk layer count: le may not pass the last layer, and lb must name one.  A range no
/// layer survives would load nothing and say nothing about it, so it is an error.  Unset is always fine.
inline bool in_model(const Range& r, int64_t n_layers, std::string& why) {
    if (!r.set) return true;
    if (r.lb >= n_layers || r.le > n_layers) {
        why = "layers " + std::to_string(r.lb) + ":" + std::to_string(r.le) + " are outside the model's " +
              std::to_string(n_layers) + " layers (a valid range is 0:" + std::to_string(n_layers) + " or narrower)";
        return false;
    }
    return true;
}

/// A PARTIAL window runs on the prompt path ONLY.  The verify window and the token path walk every layer, and the
/// layers outside [lb, le) have no weights loaded (`fused_gr_read_multi: invalid arguments`, w_norm = 0).  So the
/// prompt path reads the whole prompt - the last position included, one dump row per position - and the run ends
/// there.  False with `why` for a run that would still need a later path.
inline bool prompt_only(int64_t prefill_chunk, int64_t n_prompt, int64_t max_new, int64_t prefill_until,
                        bool layer_or_half_dump, std::string& why) {
    if (prefill_chunk <= 0) why = "needs --prefill (the token path walks every layer)";
    else if (n_prompt < 2) why = "needs a prompt of at least 2 tokens";
    else if (max_new != 1) why = "needs --max-new 1 (every further token walks every layer)";
    else if (prefill_until > 0) why = "does not combine with --prefill-until";
    else if (layer_or_half_dump) why = "does not combine with --dump-layers or --dump-halves (the token path writes them)";
    else return true;
    return false;
}

} // namespace strata::program::layer_range
