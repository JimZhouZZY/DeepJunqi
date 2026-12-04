#pragma once

#include "engine.hpp"

namespace junqi {

struct LegalBatch {
  std::vector<ActionId> ids;
  std::vector<std::int64_t> offsets;
};

class Batch {
public:
  Batch(std::size_t size, std::uint64_t seed, bool allow_pass = false);
  [[nodiscard]] const std::vector<Game> &games() const { return games_; }
  [[nodiscard]] bool allow_pass() const { return allow_pass_; }

  void reset(std::uint64_t seed);
  void reset(std::span<const Layouts> layouts);
  void reset_at(std::size_t index, std::uint64_t seed, Seat first = 0);
  void step(std::span<const ActionId> actions);
  [[nodiscard]] ActionError check_action(std::size_t index, ActionId action) const;

  [[nodiscard]] LegalBatch legal_actions() const;
  [[nodiscard]] Batch fork(std::span<const std::size_t> indices) const;

private:
  Batch() = default;
  bool allow_pass_{};
  std::vector<Game> games_;
};

} // namespace junqi
