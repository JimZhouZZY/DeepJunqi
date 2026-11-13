#include "junqi/batch.hpp"
#include "junqi/observation.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

namespace {

using namespace junqi;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kGameSeed = 240611;
constexpr std::uint64_t kActionSeed = 417293;
constexpr std::size_t kHistoryLength = 40;

struct Trace {
    std::vector<ActionId> actions;
    std::vector<std::vector<std::size_t>> resets;
};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void reset_terminated(Batch& batch, std::span<const std::size_t> indices, std::size_t round) {
    for (const auto index : indices) {
        batch.reset_at(index, kGameSeed + (round + 1) * batch.games().size() + index);
    }
}

Trace make_trace(std::size_t size, std::size_t rounds) {
    Batch batch(size, kGameSeed);
    std::mt19937_64 rng(kActionSeed);
    Trace trace;
    trace.actions.reserve(size * rounds);
    trace.resets.resize(rounds);
    for (std::size_t round = 0; round < rounds; ++round) {
        const auto legal = batch.legal_actions();
        for (std::size_t index = 0; index < size; ++index) {
            const auto begin = static_cast<std::size_t>(legal.offsets[index]);
            const auto end = static_cast<std::size_t>(legal.offsets[index + 1]);
            if (begin == end) {
                throw std::logic_error("trace contains a live game without an action");
            }
            trace.actions.push_back(legal.ids[begin + rng() % (end - begin)]);
        }
        batch.step(std::span<const ActionId>(trace.actions).subspan(round * size, size));
        for (std::size_t index = 0; index < size; ++index) {
            if (batch.games()[index].done()) {
                trace.resets[round].push_back(index);
            }
        }
        reset_terminated(batch, trace.resets[round], round);
    }
    return trace;
}

void report(std::string_view workload, std::size_t size, std::size_t rounds, double seconds,
            std::uint64_t checksum) {
    std::cout << workload << ',' << size << ',' << rounds << ',' << size * rounds << ','
              << std::fixed << std::setprecision(6) << seconds << ','
              << std::setprecision(0) << static_cast<double>(size * rounds) / seconds << ','
              << checksum << '\n';
}

void benchmark_transitions(std::size_t size, const Trace& trace, bool collect) {
    Batch batch(size, kGameSeed);
    double seconds = 0;
    std::uint64_t checksum = 0;
    for (std::size_t round = 0; round < trace.resets.size(); ++round) {
        const auto actions = std::span<const ActionId>(trace.actions).subspan(round * size, size);
        const auto start = Clock::now();
        if (collect) {
            const auto legal = batch.legal_actions();
            checksum += legal.ids.size();
            for (const auto& game : batch.games()) {
                const auto observation = observe(game, game.turn(), kHistoryLength, true);
                checksum += static_cast<std::uint64_t>(observation.global[10]);
                const auto cell = (round * 29 + game.turn()) % kCells;
                checksum += static_cast<std::uint64_t>(observation.cells[cell * kCellFeatures + 1] + 1);
            }
        }
        batch.step(actions);
        seconds += elapsed(start);
        reset_terminated(batch, trace.resets[round], round);
    }
    for (const auto& game : batch.games()) {
        checksum += game.ply();
    }
    report(collect ? "legal_observe_step" : "validated_step", size, trace.resets.size(), seconds,
           checksum);
}

void benchmark_branching(std::size_t size, const Trace& trace) {
    // Warm parent positions with a deterministic prefix before measuring fork.
    Batch parents(size, kGameSeed);
    const auto warmup = std::min<std::size_t>(32, trace.resets.size());
    for (std::size_t round = 0; round < warmup; ++round) {
        parents.step(std::span<const ActionId>(trace.actions).subspan(round * size, size));
        reset_terminated(parents, trace.resets[round], round);
    }
    std::vector<std::size_t> indices(size);
    std::vector<ActionId> actions(size);
    const auto legal = parents.legal_actions();
    for (std::size_t index = 0; index < size; ++index) {
        // Repeated parent indices emulate multiple search rollouts from one position.
        indices[index] = index / 4;
        const auto parent = indices[index];
        const auto first = static_cast<std::size_t>(legal.offsets[parent]);
        const auto count = static_cast<std::size_t>(legal.offsets[parent + 1]) - first;
        actions[index] = legal.ids[first + index % count];
    }

    const auto rounds = trace.resets.size();
    std::uint64_t checksum = 0;
    const auto start = Clock::now();
    for (std::size_t round = 0; round < rounds; ++round) {
        auto branches = parents.fork(indices);
        branches.step(actions);
        checksum += branches.games().front().ply();
    }
    report("fork_and_step", size, rounds, elapsed(start), checksum);
}

std::size_t parse_size(std::string_view text) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0) {
        throw std::invalid_argument("expected a positive integer");
    }
    return value;
}

void report_peak_rss() {
#if defined(__APPLE__) || defined(__linux__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        const auto bytes = static_cast<std::uint64_t>(usage.ru_maxrss);
#else
        const auto bytes = static_cast<std::uint64_t>(usage.ru_maxrss) * 1024;
#endif
        std::cout << "# peak_process_rss_bytes=" << bytes << '\n';
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 3 || (argc > 1 && std::string_view(argv[1]) == "--help")) {
            std::cout << "Usage: junqi_benchmark [rounds=128] [batch_size=32,256,1024]\n";
            return argc > 3 ? 1 : 0;
        }
        const auto rounds = argc > 1 ? parse_size(argv[1]) : 128;
        const auto sizes = argc > 2 ? std::vector{parse_size(argv[2])}
                                    : std::vector<std::size_t>{32, 256, 1024};
        std::cout << "# single CPU thread, k=" << kHistoryLength
                  << ", game_seed=" << kGameSeed << ", action_seed=" << kActionSeed << '\n';
        std::cout << "workload,batch_size,rounds,advances,seconds,advances_per_second,checksum\n";
        for (const auto size : sizes) {
            if (size > std::numeric_limits<std::size_t>::max() / rounds) {
                throw std::invalid_argument("batch size times round count is too large");
            }
            const auto trace = make_trace(size, rounds);
            benchmark_transitions(size, trace, false);
            benchmark_transitions(size, trace, true);
            benchmark_branching(size, trace);
        }
        report_peak_rss();
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
