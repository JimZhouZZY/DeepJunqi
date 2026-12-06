#pragma once

#ifdef __CUDACC__
#define JUNQI_RULE_HD __host__ __device__
#else
#define JUNQI_RULE_HD
#endif

namespace junqi::twodark {

enum class RepetitionRule : int { threefold, two_square, off };

inline constexpr int default_no_combat_limit = 200;
inline constexpr int max_game_plies = 1000;
inline constexpr int threefold_limit = 3;

JUNQI_RULE_HD inline bool valid_draw_rules(int mode, int no_combat_limit, int ply_limit) {
  return mode >= static_cast<int>(RepetitionRule::threefold) &&
         mode <= static_cast<int>(RepetitionRule::off) &&
         no_combat_limit >= 0 && ply_limit >= 1 && ply_limit <= max_game_plies;
}

// Last three consecutive moves by the same surviving piece, newest first.
struct TwoSquareTrail {
  static constexpr unsigned char missing = 255;
  unsigned char latest = missing, previous = missing, middle = missing, oldest = missing;

  JUNQI_RULE_HD void record(int from, int to) {
    oldest = from == latest ? middle : missing;
    middle = from == latest ? previous : missing;
    previous = from;
    latest = to;
  }

  JUNQI_RULE_HD void forget(int square) {
    if (latest == square) *this = {};
  }

  JUNQI_RULE_HD bool restricts_source(int from) const {
    return from == latest && oldest != missing;
  }

  JUNQI_RULE_HD bool blocks(int from, int to) const {
    if (!restricts_source(from))
      return false;
    // This also covers exact oscillation on diagonal camp edges and rail turns.
    if (latest == middle && previous == oldest && to == previous) return true;

    constexpr int files = 5;
    bool vertical = latest % files == previous % files && latest % files == middle % files &&
                    latest % files == oldest % files && latest % files == to % files;
    bool horizontal = latest / files == previous / files && latest / files == middle / files &&
                      latest / files == oldest / files && latest / files == to / files;
    if (!vertical && !horizontal) return false;
    // Compare absolute square indices, which are monotone along either line.
    // The cutoff permits shorter returns when the far endpoint has advanced.
    if (oldest < middle && middle > previous && previous < latest && oldest < latest) {
      return to < (latest < middle ? latest : middle);
    }
    if (oldest > middle && middle < previous && previous > latest && oldest > latest) {
      return to > (latest > middle ? latest : middle);
    }
    return false;
  }
};

}  // namespace junqi::twodark

#undef JUNQI_RULE_HD
