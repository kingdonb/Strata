// metal/tests/prefix_plan_test.cpp - the serve loop's prefix-cache decision as pure host logic (no Metal): the
// divergence restore's decision function and the checkpoint chain's bookkeeping (q36_prefix_plan.hpp).  This is
// T8-r1's sandbox gate - what the real engine does with the plan (the restore copies, the reuse counts) is the
// M2 session's check; this file pins the logic that decides it, including the cases the ladder never reaches.
//
//   cd metal/tests && g++ -std=c++20 -Wall -Wextra prefix_plan_test.cpp && ./a.out
//
// The last part drives the planner with the serve loop's own sequence of (live tokens, position), on a stand-in
// model.  `./a.out old-rule` runs it with the bookkeeping the loop had before the fix: that run must FAIL.
//
// (The metal CMake glob also builds it on the Mac, where it links mtl_rt it never calls.)

#include "../src/engine/q36_prefix_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using strata::qwen35::PrefixCheckpoint;
using strata::qwen35::PrefixPlan;
using strata::qwen35::drop_deeper_than;
using strata::qwen35::plan_prefix;
using strata::qwen35::push_checkpoint;

static int failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

template <typename... Ts>
static std::vector<int> V(Ts... t) {
    return std::vector<int>{t...};
}

// The serve loop's entries carry more than the decision reads - the template must take them as they are.
struct Snap {
    size_t pos = 0;
    std::vector<int> tokens;
    int extra = 7;
};

// ---- the serve loop on a stand-in model (q36_metal.cpp run(), serve loop; keep the two in step) ----
//
// The stand-in keeps what the engine keeps: rows by position (the KV cache), a rolling value (S/conv) and the next
// token, which only a decode step writes (s.logits).  The next token depends on every row below pos and on the
// rolling value, so a skipped token, a shifted row or a stale row changes the reply.
constexpr int kStop = 1000, kDrafts = 2;

struct Rules {               // where a reply ends
    int max_new = 6;
    int cancel_at = 1 << 20; // the count of shown tokens at which STOP arrives
    size_t stop_pos = 1 << 20;   // the model picks the stop token at this position
    size_t ctx = 1 << 20;
    int accept = -1;         // the drafts a verify window accepts; -1: no MTP
    bool old_rule = false;   // the sampled token enters live when it is shown, not when the model reads it
};

struct Toy {
    std::vector<int> kv = std::vector<int>(96, -1);
    uint64_t roll = 7;
    size_t pos = 0;
    int next = -1;

    int read_row(int tok, size_t stop_pos) {   // one row: writes the cache and the rolling value, returns the pick
        kv[pos++] = tok;
        roll = roll * 1099511628211ull + (uint64_t) tok + 1;
        if (pos == stop_pos) return kStop;
        uint64_t h = roll;
        for (size_t i = 0; i < pos; ++i) h = (h ^ (uint64_t) kv[i]) * 1099511628211ull;
        return (int) ((h >> 20) % 900);
    }
    void step(int tok, const Rules& r) { next = read_row(tok, r.stop_pos); }   // forward_token
};

struct Session {
    Toy m;
    std::vector<int> live;
    std::vector<PrefixCheckpoint> chain;
    Toy saved[2];            // the slots' snapshots: rolling value and next token (never the rows)
};

struct Reply {
    std::vector<int> toks;
    std::string end;         // the exit the loop took
    size_t read = 0;
};

static Reply serve(Session& s, const std::vector<int>& ids, const Rules& r) {
    Reply out;
    const PrefixPlan plan = plan_prefix(s.live, s.chain, ids);
    if (plan.full_reset) {
        s.m = Toy{};
        s.live.clear();
        s.chain.clear();
    }
    if (plan.restore_idx >= 0) {
        const PrefixCheckpoint cp = s.chain[(size_t) plan.restore_idx];
        s.m.roll = s.saved[cp.slot].roll;
        s.m.next = s.saved[cp.slot].next;
        s.m.pos = cp.pos;
        drop_deeper_than(s.chain, cp.pos);
    }
    for (size_t i = plan.eval_start; i < ids.size(); ++i) s.m.step(ids[i], r);
    out.read = ids.size() - plan.eval_start;
    s.live = ids;
    s.saved[push_checkpoint(s.chain, 2, ids.size(), ids)] = s.m;

    int produced = 0, cur = s.m.next;
    auto show = [&](int tok) { out.toks.push_back(tok); ++produced; };
    auto ends = [&](int tok, size_t pos, const char* where) {   // the four stop checks, in the loop's order
        const char* why = tok == kStop ? "stop token" : produced >= r.max_new ? "length limit"
                        : produced >= r.cancel_at ? "cancel" : pos + 1 >= r.ctx ? "context limit" : nullptr;
        if (why) out.end = std::string(why) + where;
        return why != nullptr;
    };
    for (bool window = false;;) {
        show(cur);
        if (r.old_rule) s.live.push_back(cur);
        if (ends(cur, s.m.pos, window ? ", token after a window" : ", plain decode")) break;
        if (!r.old_rule) s.live.push_back(cur);
        if (r.accept >= 0 && s.m.pos + kDrafts + 1 <= r.ctx) {
            window = true;
            Toy w = s.m;   // mtp_verify: scratch rolling state, but the window's rows land in the real cache
            int row[kDrafts + 1] = {cur}, picks[kDrafts + 1];
            for (int i = 0; i <= kDrafts; ++i) {
                picks[i] = w.read_row(row[i], r.stop_pos);
                if (i < kDrafts) row[i + 1] = i < r.accept ? picks[i] : picks[i] + 1;
            }
            s.m.kv = w.kv;
            int a = 0, shown = 0;
            while (a < kDrafts && picks[a] == row[a + 1]) ++a;
            bool stopped = false;
            while (shown < a && !stopped) {
                show(row[shown + 1]);
                s.live.push_back(row[shown + 1]);
                ++shown;
                stopped = ends(row[shown], s.m.pos + (size_t) shown, ", inside a window");
            }
            for (int i = 0; i <= shown; ++i) s.m.read_row(row[i], r.stop_pos);   // mtp_commit: `next` stays
            cur = picks[shown];
            if (stopped) break;
            continue;
        }
        s.m.step(cur, r);
        cur = s.m.next;
    }
    return out;
}

// The state is exactly a read of the live tokens, and every checkpoint exactly a read of its own.
static bool in_step(const Session& s, const Rules& r) {
    Toy t;
    for (int tok : s.live) t.read_row(tok, r.stop_pos);
    if (t.pos != s.m.pos || t.roll != s.m.roll) return false;
    if (!std::equal(t.kv.begin(), t.kv.begin() + (long) t.pos, s.m.kv.begin())) return false;
    for (const auto& cp : s.chain) {
        Toy c;
        for (int tok : cp.tokens) c.next = c.read_row(tok, r.stop_pos);
        if (c.pos != cp.pos || c.roll != s.saved[cp.slot].roll || c.next != s.saved[cp.slot].next) return false;
    }
    return true;
}

static void serve_loop_exits(bool old_rule) {
    struct Seen { int runs = 0; std::string drift, wrong; };
    std::map<std::string, Seen> seen;   // by exit
    const std::vector<int> P = V(11, 12, 13, 14, 15);
    for (int why = 0; why < 4; ++why)
        for (int accept = -1; accept <= kDrafts; ++accept)
            for (int n = 1; n <= 7; ++n) {
                Rules first;
                first.accept = accept;
                first.old_rule = old_rule;
                first.max_new = 40;
                if (why == 0) first.stop_pos = P.size() + (size_t) n - 1;
                if (why == 1) first.max_new = n;
                if (why == 2) first.cancel_at = n;
                if (why == 3) first.ctx = P.size() + (size_t) n;
                Session s;
                const Reply r1 = serve(s, P, first);
                Seen& at = seen[r1.end];
                ++at.runs;
                const std::string tag = " [" + std::to_string(accept) + " accepted, " + std::to_string(n) + "]";
                if (s.live.size() != s.m.pos || !in_step(s, first))
                    if (at.drift.empty()) at.drift = ": live " + std::to_string(s.live.size()) + ", position " +
                                                     std::to_string(s.m.pos) + tag;

                // what a client sends next: each must get the reply a new session gives to the same prompt
                Rules next = first;
                next.max_new = 6;
                next.cancel_at = 1 << 20;
                Rules plain = next;
                plain.accept = -1;
                plain.old_rule = false;
                std::vector<int> pg = P;
                pg.insert(pg.end(), r1.toks.begin(), r1.toks.end());
                std::vector<int> cut(pg.begin(), pg.end() - 1), more = pg, cut_more = cut, edit = P;
                more.insert(more.end(), {21, 22, 23});
                cut_more.insert(cut_more.end(), {21, 22, 23});
                edit.insert(edit.end(), r1.toks.begin(), r1.toks.begin() + (long) (r1.toks.size() / 2));
                edit.insert(edit.end(), {31, 32});
                const std::vector<std::pair<const char*, std::vector<int>>> asks = {
                    {"the reply and more", more}, {"the reply, nothing more", pg},
                    {"the reply without its last token", cut}, {"the reply without its last token, and more", cut_more},
                    {"the same prompt again", P}, {"an edit inside the reply", edit}};
                for (const auto& [what, ids] : asks) {
                    if (ids.size() > next.ctx) continue;   // the server never sends a prompt past the context
                    Session t = s, fresh;
                    const Reply want = serve(fresh, ids, plain);
                    bool ok = true;
                    for (int again = 0; again < 2; ++again) {   // then the exact re-send, from the new checkpoint
                        const Reply got = serve(t, ids, next);
                        ok = ok && got.toks == want.toks && in_step(t, next) && (again == 0 || got.read == 0);
                    }
                    if (!ok && at.wrong.empty()) at.wrong = std::string(": ") + what + tag;
                }
            }
    for (const auto& [end, at] : seen) {
        check(at.drift.empty(), end + ": live tokens == the state's position" + at.drift);
        check(at.wrong.empty(), end + ": the next request and its re-send reply as a new session does" + at.wrong);
    }
    check(seen.size() == 12, "every exit was reached: 4 reasons x (plain, inside a window, token after a window)");
}

int main(int argc, char** argv) {
    const bool old_rule = argc > 1 && std::string(argv[1]) == "old-rule";
    std::printf("prefix_plan_test\n");

    std::printf(" extension (the T0 path, unchanged)\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{3, V(1, 2, 3), 0}};
        const auto plan = plan_prefix(V(1, 2, 3), chain, V(1, 2, 3, 4, 5));
        check(plan.reuse == 3 && plan.eval_start == 3 && plan.restore_idx == -1 && !plan.full_reset,
              "a request continuing live evaluates only its delta from the live state");
    }

    std::printf(" fresh session's first request\n");
    {
        const auto plan = plan_prefix({}, std::vector<PrefixCheckpoint>{}, V(9, 9, 9));
        check(plan.reuse == 0 && plan.eval_start == 0 && !plan.full_reset,
              "empty live extends from the zero state: evaluate all, no reset copy");
    }

    std::printf(" divergence at the checkpoint index (the ticket's scenario)\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{3, V(1, 2, 3), 0}};
        const auto plan = plan_prefix(V(1, 2, 3, 4, 5), chain, V(1, 2, 3, 7, 8));
        check(plan.reuse == 3 && plan.eval_start == 3 && plan.restore_idx == 0 && !plan.full_reset,
              "resume from the checkpoint; the divergent tail alone is read");
    }

    std::printf(" divergence deeper in the generated region\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{3, V(1, 2, 3), 1}};
        const auto plan = plan_prefix(V(1, 2, 3, 4, 5), chain, V(1, 2, 3, 4, 9));
        check(plan.reuse == 4 && plan.eval_start == 3 && plan.restore_idx == 0 && !plan.full_reset,
              "the shared part between the checkpoint and the divergence point is re-evaluated (4 != 3)");
    }

    std::printf(" divergence before every checkpoint\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{3, V(1, 2, 3), 0}};
        const auto plan = plan_prefix(V(1, 2, 3, 4, 5), chain, V(1, 2, 9, 9));
        check(plan.full_reset && plan.eval_start == 0 && plan.restore_idx == -1 && plan.reuse == 2,
              "no usable state that far back: the old full reset");
    }

    std::printf(" the depth-2 win: an edit between the two checkpoints\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{2, V(1, 2), 0}, PrefixCheckpoint{4, V(1, 2, 3, 4), 1}};
        const auto plan = plan_prefix(V(1, 2, 3, 4, 5, 6), chain, V(1, 2, 9, 9));
        check(plan.reuse == 2 && plan.eval_start == 2 && plan.restore_idx == 0 && !plan.full_reset,
              "the older checkpoint still prefixes the edited request: resume from it");
    }

    std::printf(" ids shorter than a checkpoint\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{4, V(1, 2, 3, 4), 0}};
        const auto plan = plan_prefix(V(1, 2, 3, 4, 5), chain, V(1, 2));
        check(plan.full_reset && plan.eval_start == 0,
              "a checkpoint deeper than the request itself cannot serve it");
        const auto plan2 = plan_prefix(V(1, 2, 3, 4, 5),
                                       std::vector<PrefixCheckpoint>{PrefixCheckpoint{2, V(1, 2), 0},
                                                                     PrefixCheckpoint{4, V(1, 2, 3, 4), 1}},
                                       V(1, 2, 9));
        check(!plan2.full_reset && plan2.eval_start == 2 && plan2.restore_idx == 0,
              "the shallower checkpoint still serves it");
    }

    std::printf(" exact re-send (the re-roll, empty tail)\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{3, V(1, 2, 3), 1}};
        const auto plan = plan_prefix(V(1, 2, 3, 4, 5), chain, V(1, 2, 3));
        check(plan.reuse == 3 && plan.eval_start == 3 && plan.restore_idx == 0 && !plan.full_reset,
              "ids.size() - eval_start == 0: sample straight from the checkpoint's logits");
    }

    std::printf(" the chain's bookkeeping\n");
    {
        std::vector<PrefixCheckpoint> chain;
        check(push_checkpoint(chain, 2, 2, V(1, 2)) == 0, "first push takes slot 0");
        check(push_checkpoint(chain, 2, 5, V(1, 2, 3, 4, 5)) == 1, "second push takes slot 1");
        check(push_checkpoint(chain, 2, 9, V(1, 2, 3, 4, 5, 6, 7, 8, 9)) == 0,
              "third push recycles the oldest entry's slot 0");
        check(chain.size() == 2 && chain[0].pos == 5 && chain[1].pos == 9,
              "cap 2 keeps the last two prompt ends, oldest first");
        check(push_checkpoint(chain, 2, 9, V(7, 7, 7, 7, 7, 7, 7, 7, 7)) == 0 && chain.size() == 2 &&
                  chain[1].pos == 9 && chain[1].tokens.size() == 9,
              "same-position push replaces the entry in place, same slot, no growth");
        drop_deeper_than(chain, 5);
        check(chain.size() == 1 && chain[0].pos == 5, "post-restore pruning drops the deeper entries");
        drop_deeper_than(chain, 0);
        check(chain.empty(), "pruning below every position empties the chain");
        drop_deeper_than(chain, 5);
        check(chain.empty(), "pruning an empty chain is a no-op");
    }

    std::printf(" the guard rails\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{2, V(1, 9), 0}};   // breaks the invariant
        const auto plan = plan_prefix(V(1, 2, 3), chain, V(1, 2, 7));
        check(plan.full_reset,
              "an entry whose tokens do not prefix the request is rejected, not restored");
        auto unfilled = std::vector<PrefixCheckpoint>{PrefixCheckpoint{}};
        const auto plan2 = plan_prefix(V(1, 2), unfilled, V(9, 9));
        check(plan2.full_reset,
              "an unfilled (empty-token) entry is never selected as a restore point");
        auto rich = std::vector<Snap>{Snap{3, V(1, 2, 3), 4}};
        const auto plan3 = plan_prefix(V(1, 2, 3, 4, 5), rich, V(1, 2, 3, 8));
        check(plan3.restore_idx == 0 && plan3.eval_start == 3,
              "the decision reads only .pos and .tokens: a richer serve-side entry type works");
        chain.clear();   // the caller's full-reset action
        const auto plan4 = plan_prefix({}, chain, V(4, 4));
        check(plan4.reuse == 0 && plan4.eval_start == 0 && !plan4.full_reset,
              "after a full reset the session starts over: next request extends from the zero state");
    }

    std::printf(" a request equal to the live tokens\n");
    {
        auto chain = std::vector<PrefixCheckpoint>{PrefixCheckpoint{3, V(1, 2, 3), 0}};
        const auto plan = plan_prefix(V(1, 2, 3, 4, 5), chain, V(1, 2, 3, 4, 5));
        check(plan.reuse == 5 && plan.eval_start == 3 && plan.restore_idx == 0 && !plan.full_reset,
              "nothing to read means no new next token: resume from the checkpoint, not from the live end");
        const auto plan2 = plan_prefix(V(1, 2, 3), chain, V(1, 2, 3));
        check(plan2.eval_start == 3 && plan2.restore_idx == 0 && !plan2.full_reset,
              "a reply of one unread token, then the same prompt: the checkpoint serves it, reads 0");
    }

    std::printf(" the serve loop's exits, then the next request%s\n", old_rule ? " (OLD RULE: must fail)" : "");
    serve_loop_exits(old_rule);

    std::printf("%s (%d failure%s)\n", failures == 0 ? "all green" : "FAILURES", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
