#include "batch.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace junqi {
namespace {

std::uint64_t seed_for_index(std::uint64_t seed, std::size_t index) {
  auto value = seed + 0x9e3779b97f4a7c15ULL * (index + 1);
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

} // namespace

Batch::Batch(std::size_t size, std::uint64_t seed, bool allow_pass) : allow_pass_(allow_pass) {
  games_.reserve(size);
  for (std::size_t i = 0; i < size; ++i) {
    games_.push_back(
      Game::random(seed_for_index(seed, i), static_cast<Seat>(i % kSeats), 1, allow_pass_));
  }
}

Batch Batch::from_games(std::span<const Game> games) {
  Batch result;
  result.allow_pass_ = !games.empty() && games.front().allow_pass();
  result.games_.reserve(games.size());
  for (const Game &game : games) {
    if (game.is_reported()) {
      throw std::invalid_argument("batched simulation requires complete games");
    }
    if (game.allow_pass() != result.allow_pass_) {
      throw std::invalid_argument("batched games must share the pass rule");
    }
    result.games_.push_back(game);
  }
  return result;
}

void Batch::reset(std::uint64_t seed) {
  *this = Batch(games_.size(), seed, allow_pass_);
}

void Batch::reset(std::span<const Layouts> layouts) {
  if (layouts.size() != games_.size()) {
    throw std::invalid_argument("expected one layout set per environment");
  }
  std::vector<Game> replacement;
  replacement.reserve(games_.size());
  for (std::size_t i = 0; i < layouts.size(); ++i) {
    replacement.emplace_back(layouts[i], static_cast<Seat>(i % kSeats), true, 1, true, allow_pass_);
  }
  games_.swap(replacement);
}

void Batch::reset_at(std::size_t index, std::uint64_t seed, Seat first) {
  games_.at(index) = Game::random(seed, first, 1, allow_pass_);
}

// 批量环境允许已结束的槽位提交 NO_ACTION，单局 step 仍不接受空动作。
ActionError Batch::check_action(std::size_t index, ActionId action) const {
  const auto &game = games_.at(index);
  return game.done() && action == kNoAction ? ActionError::None : game.check_action(action);
}

// 先验证整批动作，再统一推进；非法输入不会让部分棋局提前走子。
void Batch::step(std::span<const ActionId> actions) {
  if (actions.size() != games_.size()) {
    throw std::invalid_argument("expected one action per environment");
  }
  for (std::size_t i = 0; i < actions.size(); ++i) {
    if (const auto reason = check_action(i, actions[i]); reason != ActionError::None) {
      throw std::invalid_argument("illegal batch action at environment " + std::to_string(i) +
                                  ": " + std::string(reason_code(reason)));
    }
  }
  for (std::size_t i = 0; i < actions.size(); ++i) {
    if (actions[i] != kNoAction) {
      games_[i].apply(actions[i]);
    }
  }
}

LegalBatch Batch::legal_actions() const {
  LegalBatch batch;
  batch.offsets.reserve(games_.size() + 1);
  batch.offsets.push_back(0);
  std::vector<ActionId> actions;
  for (const Game &game : games_) {
    game.legal_actions(actions);
    batch.ids.insert(batch.ids.end(), actions.begin(), actions.end());
    batch.offsets.push_back(static_cast<std::int64_t>(batch.ids.size()));
  }
  return batch;
}

Batch Batch::fork(std::span<const std::size_t> indices) const {
  Batch result;
  result.allow_pass_ = allow_pass_;
  result.games_.reserve(indices.size());
  for (const auto index : indices) {
    result.games_.push_back(games_.at(index));
  }
  return result;
}

} // namespace junqi
