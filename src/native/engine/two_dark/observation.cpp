#include "environment.hpp"

#include <algorithm>
#include <stdexcept>

namespace junqi::twodark {
namespace {
int feature_channel_for_piece(PieceType type) {
  if (type == FIELD_MARSHAL || type == ARMY_CMDR || type == GENERAL) {
    return 0;
  }
  if (type == BRIGADIER || type == COLONEL || type == MAJOR) {
    return 1;
  }
  if (type == CAPTAIN || type == LIEUTENANT || type == SAPPER) {
    return 2;
  }
  if (type == BOMB) {
    return 3;
  }
  if (type == MINE) {
    return 4;
  }
  if (type == FLAG) {
    return 5;
  }
  return -1;
}

} // namespace

std::vector<int> Environment::get_observation(int player_id) {
  std::vector<int> observation(BOARD_SIZE);
  PlayerId player = static_cast<PlayerId>(player_id);
  if (player != RED && player != BLACK) {
    throw std::invalid_argument("player_id must be RED (1) or BLACK (-1)");
  }

  for (int i = 0; i < BOARD_SIZE; ++i) {
    const Piece &piece = state_.get_piece(i);

    if (piece.is_empty()) {
      observation[i] = EMPTY;
    } else if (piece.is_owned_by(player)) {
      // 己方棋子：显示真实类型
      observation[i] = static_cast<int>(piece.type);
    } else {
      // 敌方棋子
      if (piece.type == FLAG && state_.is_flag_revealed(piece.owner)) {
        // 军旗已被揭示
        observation[i] = FLAG;
      } else {
        // 暗棋：显示UNKNOWN
        observation[i] = UNKNOWN;
      }
    }
  }

  return observation;
}

std::vector<std::uint16_t> Environment::get_piece_support(int player_id) const {
  const PlayerId player = static_cast<PlayerId>(player_id);
  if (player != RED && player != BLACK) {
    throw std::invalid_argument("player_id must be RED (1) or BLACK (-1)");
  }
  const PlayerId enemy = opposite_player(player);
  std::uint16_t all = static_cast<std::uint16_t>((1u << PIECE_KIND_COUNT) - 1u);
  if (state_.is_flag_revealed(enemy)) {
    all = static_cast<std::uint16_t>(all & ~(1u << piece_kind_index(FLAG)));
  }
  if (state_.is_field_marshal_dead(enemy)) {
    all = static_cast<std::uint16_t>(all & ~(1u << piece_kind_index(FIELD_MARSHAL)));
  }
  std::vector<std::uint16_t> support(BOARD_SIZE, 0);
  for (int position = 0; position < BOARD_SIZE; ++position) {
    const Piece &piece = state_.get_piece(position);
    if (piece.is_empty())
      continue;
    if (piece.owner == player) {
      support[position] = static_cast<std::uint16_t>(1u << piece_kind_index(piece.type));
    } else if (state_.is_known_engineer(position)) {
      support[position] = static_cast<std::uint16_t>(1u << piece_kind_index(SAPPER));
    } else if (piece.type == FLAG && state_.is_flag_revealed(piece.owner)) {
      support[position] = static_cast<std::uint16_t>(1u << piece_kind_index(FLAG));
    } else {
      support[position] = all;
    }
  }
  return support;
}

std::vector<float> Environment::get_feature_planes(int player_id) {
  std::vector<float> planes(kFeatureChannels * BOARD_SIZE);
  fill_feature_planes(planes.data(), player_id);
  return planes;
}

void Environment::fill_feature_planes(float *planes, int player_id) {
  std::fill(planes, planes + kFeatureChannels * BOARD_SIZE, 0.0f);
  PlayerId player = static_cast<PlayerId>(player_id);
  if (player != RED && player != BLACK) {
    throw std::invalid_argument("player_id must be RED (1) or BLACK (-1)");
  }

  // Keep terrain features sourced from the board oracle.  A historical
  // hard-coded list contained the wrong black-side camp coordinates.
  for (int pos = 0; pos < BOARD_SIZE; ++pos) {
    if (state_.get_board().is_camp(pos)) {
      planes[13 * BOARD_SIZE + pos] = 1.0f;
    }
  }

  for (int i = 0; i < BOARD_SIZE; ++i) {
    const Piece &piece = state_.get_piece(i);
    if (piece.is_empty()) {
      continue;
    }

    int piece_channel = feature_channel_for_piece(piece.type);
    if (piece_channel < 0) {
      continue;
    }

    if (piece.owner == player) {
      planes[piece_channel * BOARD_SIZE + i] = 1.0f;
    } else if (state_.is_known_engineer(i)) {
      planes[(feature_channel_for_piece(SAPPER) + 6) * BOARD_SIZE + i] = 1.0f;
    } else if (piece.type == FLAG && state_.is_flag_revealed(piece.owner)) {
      planes[(piece_channel + 6) * BOARD_SIZE + i] = 1.0f;
    } else {
      planes[12 * BOARD_SIZE + i] = 1.0f;
    }
  }
}

} // namespace junqi::twodark
