#include "environment.hpp"

#include <algorithm>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <set>
#include <vector>

using namespace junqi::twodark;

int main() {
    Environment environment;
    environment.seed(20261120);
    environment.reset_random();

    const auto perfect = environment.get_perfect_state();
    const auto observation = environment.get_observation(RED);
    for (int position = 0; position < BOARD_SIZE; ++position) {
        if (perfect[position] < 0) assert(observation[position] == UNKNOWN);
    }

    const auto actions = environment.get_legal_actions(RED);
    assert(std::set<int>(actions.begin(), actions.end()).size() == actions.size());
    for (int position = 0; position < BOARD_SIZE; ++position) {
        if (perfect[position] == MINE || perfect[position] == FLAG) {
            assert(environment.get_possible_moves(position).empty());
        }
    }

    const auto support = environment.get_piece_support(RED);
    assert(support.size() == BOARD_SIZE);
    assert(environment.get_feature_planes(RED).size() ==
           Environment::kFeatureChannels * BOARD_SIZE);
    return 0;
}
