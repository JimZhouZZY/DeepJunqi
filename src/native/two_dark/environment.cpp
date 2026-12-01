#include "environment.hpp"
#include <cstring>
#include <stdexcept>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <cstdlib>

namespace junqi::twodark {

namespace {

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

std::uint64_t piece_position_key(int position, const Piece& piece) {
    if (piece.is_empty()) return 0;
    const int signed_type = static_cast<int>(piece.owner) * static_cast<int>(piece.type);
    const std::uint64_t encoded = static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(signed_type));
    return splitmix64(
        0x4a554e51495a4f42ULL
        ^ (static_cast<std::uint64_t>(position + 1) << 32U)
        ^ encoded);
}

std::uint64_t player_position_key(PlayerId player) {
    return splitmix64(
        0x504c415945525a4fULL
        ^ static_cast<std::uint64_t>(static_cast<int>(player) + 2));
}

void validate_loaded_board(const std::vector<int>& board_state, int current_player,
                           const Board& board) {
    if (board_state.size() != BOARD_SIZE) {
        throw std::invalid_argument("board_state must contain exactly 60 cells");
    }
    if (current_player != RED && current_player != BLACK) {
        throw std::invalid_argument("current_player must be RED (1) or BLACK (-1)");
    }
    static constexpr int piece_types[] = {
        MINE, BOMB, FLAG, SAPPER, LIEUTENANT, CAPTAIN,
        MAJOR, COLONEL, BRIGADIER, GENERAL, ARMY_CMDR, FIELD_MARSHAL
    };
    static constexpr int maximum_counts[] = {3, 2, 1, 3, 3, 3, 2, 2, 2, 2, 1, 1};
    int counts[2][12] = {};
    for (int position = 0; position < BOARD_SIZE; ++position) {
        const int value = board_state[static_cast<std::size_t>(position)];
        if (value == EMPTY) continue;
        const int owner_index = value > 0 ? 0 : 1;
        const int type = std::abs(value);
        int type_index = -1;
        for (int index = 0; index < 12; ++index) {
            if (piece_types[index] == type) {
                type_index = index;
                break;
            }
        }
        if (type_index < 0) {
            throw std::invalid_argument("board_state contains an unknown piece type");
        }
        if (++counts[owner_index][type_index] > maximum_counts[type_index]) {
            throw std::invalid_argument("board_state exceeds a side's piece inventory");
        }
        if (type == FLAG && !board.is_hq(position)) {
            throw std::invalid_argument("a flag must remain in a headquarters");
        }
    }
}

float piece_material_value(PieceType type) {
    switch (type) {
        case FIELD_MARSHAL: return 9.0f;
        case ARMY_CMDR: return 8.0f;
        case GENERAL: return 7.0f;
        case BRIGADIER: return 6.0f;
        case COLONEL: return 5.0f;
        case MAJOR: return 4.0f;
        case CAPTAIN: return 3.0f;
        case LIEUTENANT: return 2.0f;
        case SAPPER: return 5.0f;
        case BOMB: return 8.0f;
        case MINE: return 8.0f;
        case FLAG: return 15.0f;
        default: return 0.0f;
    }
}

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

}  // namespace

// ==================== 位置转换函数 ====================
int Environment::pos_to_index(int row, int col) {
    return row * BOARD_COLS + col;
}

std::pair<int, int> Environment::index_to_pos(int index) {
    return std::make_pair(index / BOARD_COLS, index % BOARD_COLS);
}

int Environment::get_action_index(int from, int to) {
    return from * BOARD_SIZE + to;
}

std::pair<int, int> Environment::decode_action_index(int action_index) {
    return std::make_pair(action_index / BOARD_SIZE, action_index % BOARD_SIZE);
}

Environment::Environment()
    : validator_(state_.get_board())
    , move_generator_(state_.get_board())
    , setup_generator_(state_.get_board()) {
    combat_resolver_ = std::make_unique<CombatResolver>(state_);
}

Environment::Environment(const Environment& other)
    : state_(other.state_.clone())
    , validator_(state_.get_board())
    , move_generator_(state_.get_board())
    , setup_generator_(state_.get_board(), 0)
    , repetition_counts_(other.repetition_counts_)
    , no_capture_ply_(other.no_capture_ply_)
    , repetition_limit_(other.repetition_limit_)
    , no_capture_ply_limit_(other.no_capture_ply_limit_)
    , max_ply_(other.max_ply_)
    , terminal_reason_(other.terminal_reason_) {
    setup_generator_.copy_state_from(other.setup_generator_);
    combat_resolver_ = std::make_unique<CombatResolver>(state_);
}

void Environment::reset(const std::vector<int>& red_setup,
                               const std::vector<int>& black_setup) {
    // 验证布阵
    std::string error_message;
    if (!validator_.validate_both_setups(red_setup, black_setup, error_message)) {
        throw std::runtime_error("Invalid setup: " + error_message);
    }

    // 重置游戏状态
    state_.reset(red_setup, black_setup);
    reset_draw_tracking();
    refresh_terminal();

    // 重新创建战斗结算器（因为state已经重置）
    combat_resolver_ = std::make_unique<CombatResolver>(state_);
}

void Environment::refresh_terminal() {
    if (state_.is_game_over()) return;
    const bool red_flag = get_piece_count(RED, FLAG) != 0;
    const bool black_flag = get_piece_count(BLACK, FLAG) != 0;
    if (red_flag != black_flag) {
        state_.set_game_over(true);
        state_.set_winner(red_flag ? RED : BLACK);
        terminal_reason_ = "FLAG_CAPTURE";
        state_.set_current_player(NONE);
        return;
    }
    const bool red_alive = !get_player_pieces(RED).empty();
    const bool black_alive = !get_player_pieces(BLACK).empty();
    if (!red_alive || !black_alive) {
        state_.set_game_over(true);
        state_.set_winner(red_alive == black_alive ? NONE : (red_alive ? RED : BLACK));
        terminal_reason_ = "NO_LEGAL_MOVE";
        state_.set_current_player(NONE);
        return;
    }
    const PlayerId current = state_.get_current_player();
    if ((current == RED || current == BLACK) && !state_.has_movable_pieces(current)) {
        state_.set_game_over(true);
        state_.set_winner(opposite_player(current));
        terminal_reason_ = "NO_LEGAL_MOVE";
        state_.set_current_player(NONE);
    }
}

void Environment::reset_random() {
    // 生成随机布阵
    std::vector<int> red_setup = setup_generator_.generate_random_setup(RED);
    std::vector<int> black_setup = setup_generator_.generate_random_setup(BLACK);

    // 重置游戏
    reset(red_setup, black_setup);
}

CombatResult Environment::step(int from_pos, int to_pos) {
    // 检查游戏是否已经结束
    if (state_.is_game_over()) {
        throw std::runtime_error("Game is already over");
    }

    // 检查移动是否合法
    if (!move_generator_.is_move_valid(state_, from_pos, to_pos)) {
        throw std::runtime_error("Invalid move");
    }

    // 记录当前玩家
    PlayerId current_player = state_.get_current_player();

    const Piece& to_piece = state_.get_piece(to_pos);
    const bool captured_flag = !to_piece.is_empty() && to_piece.type == FLAG;
    const Piece& attacker = state_.get_piece(from_pos);
    bool reveal_engineer = false;
    if (attacker.type == SAPPER) {
        reveal_engineer = state_.is_known_engineer(from_pos);
        if (!reveal_engineer) {
            State regular = state_.clone();
            regular.set_piece(from_pos, Piece(LIEUTENANT, current_player));
            reveal_engineer = !move_generator_.is_move_valid(regular, from_pos, to_pos);
        }
    }

    CombatResult result;

    // 检查目标位置是否是空位
    if (to_piece.is_empty()) {
        // 空位：直接移动，不触发战斗
        state_.move_piece(from_pos, to_pos, reveal_engineer);
        state_.switch_turn();
        state_.increment_turn_count();
        result = static_cast<CombatResult>(MOVE_ONLY); // 使用MOVE_ONLY表示成功移动到空位
    } else {
        // 有敌方棋子：触发战斗
        result = combat_resolver_->resolve_combat(from_pos, to_pos, reveal_engineer);
        if (state_.is_game_over()) {
            // CombatResolver returns early on a flag capture.
            state_.increment_turn_count();
        }
    }

    state_.add_move_to_history(from_pos, to_pos, current_player,
                               static_cast<int>(result));

    // 检查是否需要揭示军旗（司令死亡）
    check_reveal_flag(result, current_player);

    // 检查当前玩家是否有可移动的棋子
    PlayerId new_current_player = state_.get_current_player();
    if (!state_.is_game_over() && !combat_resolver_->has_movable_pieces(new_current_player)) {
        state_.set_game_over(true);
        state_.set_winner(opposite_player(new_current_player));
        state_.set_current_player(NONE);
    }

    if (state_.is_game_over() && terminal_reason_ == "NONE") {
        terminal_reason_ = captured_flag
            ? "FLAG_CAPTURE"
            : "NO_LEGAL_MOVE";
    }
    if (!state_.is_game_over()) {
        update_draw_tracking(result != MOVE_ONLY);
    }
    return result;
}

std::vector<int> Environment::get_perfect_state() const {
    std::vector<int> result(BOARD_SIZE);
    fill_perfect_state(result.data());
    return result;
}

void Environment::fill_perfect_state(int* out) const {
    for (int i = 0; i < BOARD_SIZE; ++i) {
        const Piece& piece = state_.get_piece(i);
        out[i] = piece.is_empty() ? EMPTY :
            (piece.owner == RED ? static_cast<int>(piece.type) : -static_cast<int>(piece.type));
    }
}

std::vector<int> Environment::get_observation(int player_id) {
    std::vector<int> observation(BOARD_SIZE);
    PlayerId player = static_cast<PlayerId>(player_id);
    if (player != RED && player != BLACK) {
        throw std::invalid_argument("player_id must be RED (1) or BLACK (-1)");
    }

    for (int i = 0; i < BOARD_SIZE; ++i) {
        const Piece& piece = state_.get_piece(i);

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
        const Piece& piece = state_.get_piece(position);
        if (piece.is_empty()) continue;
        if (piece.owner == player) {
            support[position] = static_cast<std::uint16_t>(
                1u << piece_kind_index(piece.type));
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

std::vector<bool> Environment::get_legal_action_mask(int player_id) {
    PlayerId player = static_cast<PlayerId>(player_id);

    // 如果游戏已经结束，返回全false
    if (state_.is_game_over()) {
        return std::vector<bool>(BOARD_SIZE * BOARD_SIZE, false);
    }

    // 如果不是当前玩家的回合，返回全false
    if (state_.get_current_player() != player) {
        return std::vector<bool>(BOARD_SIZE * BOARD_SIZE, false);
    }

    return move_generator_.get_legal_action_mask(state_, player);
}

void Environment::fill_legal_action_mask(std::uint8_t* out, int player_id) {
    const PlayerId player = static_cast<PlayerId>(player_id);
    if (state_.is_game_over() || state_.get_current_player() != player) {
        std::memset(out, 0, kActionSpaceSize * sizeof(std::uint8_t));
        return;
    }
    move_generator_.fill_legal_action_mask(state_, player, out);
}

std::vector<int> Environment::get_legal_actions(int player_id) {
    std::vector<int> actions;
    PlayerId player = static_cast<PlayerId>(player_id);
    if (state_.is_game_over() || state_.get_current_player() != player) {
        return actions;
    }

    const auto moves = move_generator_.generate_legal_moves(state_);
    actions.reserve(moves.size());
    std::vector<bool> seen(kActionSpaceSize, false);
    for (const auto& move : moves) {
        const int action = get_action_index(move.first, move.second);
        if (!seen[action]) {
            seen[action] = true;
            actions.push_back(action);
        }
    }
    return actions;
}

LegalityResult Environment::check_move(int from_pos, int to_pos) const {
    auto invalid = [](const char* code, const char* message_key) {
        LegalityResult result;
        result.code = code;
        result.message_key = message_key;
        return result;
    };

    if (state_.is_game_over()) {
        return invalid("GAME_ALREADY_FINISHED", "move.game_already_finished");
    }
    if (from_pos < 0 || from_pos >= BOARD_SIZE || to_pos < 0 || to_pos >= BOARD_SIZE) {
        return invalid("SQUARE_OUT_OF_RANGE", "move.square_out_of_range");
    }
    if (from_pos == to_pos) {
        return invalid("SAME_SOURCE_DESTINATION", "move.same_source_destination");
    }

    const Piece& source = state_.get_piece(from_pos);
    const Piece& target = state_.get_piece(to_pos);
    if (source.is_empty()) {
        return invalid("NO_PIECE_AT_SOURCE", "move.no_piece_at_source");
    }
    if (!source.is_owned_by(state_.get_current_player())) {
        return invalid("NOT_SIDE_TO_MOVE", "move.not_side_to_move");
    }
    if (!is_movable_piece(source.type)) {
        return invalid("PIECE_IMMOBILE", "move.piece_immobile");
    }
    if (state_.get_board().is_hq(from_pos)) {
        return invalid("HEADQUARTERS_EXIT_FORBIDDEN", "move.headquarters_exit_forbidden");
    }
    if (target.is_owned_by(source.owner)) {
        return invalid("DEST_OWN_OCCUPIED", "move.dest_own_occupied");
    }
    if (!target.is_empty() && state_.get_board().is_camp(to_pos)) {
        return invalid("CAMP_ATTACK_FORBIDDEN", "move.camp_attack_forbidden");
    }
    if (!move_generator_.is_move_valid(state_, from_pos, to_pos)) {
        return invalid("NO_BOARD_EDGE", "move.no_board_edge");
    }

    LegalityResult result;
    result.legal = true;
    result.code = "OK";
    result.message_key = "move.ok";
    return result;
}

std::vector<float> Environment::get_feature_planes(int player_id) {
    std::vector<float> planes(kFeatureChannels * BOARD_SIZE);
    fill_feature_planes(planes.data(), player_id);
    return planes;
}

void Environment::fill_feature_planes(float* planes, int player_id) {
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
        const Piece& piece = state_.get_piece(i);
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

float Environment::get_material_score(int player_id) const {
    PlayerId player = static_cast<PlayerId>(player_id);
    float total = 0.0f;
    for (int i = 0; i < BOARD_SIZE; ++i) {
        const Piece& piece = state_.get_piece(i);
        if (piece.is_owned_by(player)) {
            total += piece_material_value(piece.type);
        }
    }
    return total;
}

bool Environment::is_field_marshal_dead(int player_id) const {
    PlayerId player = static_cast<PlayerId>(player_id);
    return state_.is_field_marshal_dead(player);
}

int Environment::get_turn_count() const {
    return state_.get_turn_count();
}

int Environment::get_current_player() const {
    return static_cast<int>(state_.get_current_player());
}

bool Environment::is_game_over() const {
    return state_.is_game_over();
}

int Environment::get_winner() const {
    return static_cast<int>(state_.get_winner());
}

bool Environment::set_red_setup(const std::vector<int>& setup,
                                       std::string& error_message) {
    return setup_generator_.set_custom_setup(setup, RED, error_message);
}

bool Environment::set_black_setup(const std::vector<int>& setup,
                                        std::string& error_message) {
    return setup_generator_.set_custom_setup(setup, BLACK, error_message);
}

const std::vector<int>& Environment::get_red_setup() {
    return setup_generator_.get_setup(RED);
}

const std::vector<int>& Environment::get_black_setup() {
    return setup_generator_.get_setup(BLACK);
}

std::vector<int> Environment::generate_red_setup() {
    return setup_generator_.generate_random_setup(RED);
}

std::vector<int> Environment::generate_black_setup() {
    return setup_generator_.generate_random_setup(BLACK);
}

void Environment::check_reveal_flag(CombatResult result, PlayerId player) {
    (void)result;
    (void)player;
    // 在战斗后，检查双方玩家是否都有司令
    // 如果某个玩家的司令已经死亡，就揭示该玩家的军旗

    PlayerId players[] = {RED, BLACK};

    for (PlayerId p : players) {
        // 检查该玩家是否有司令
        bool has_field_marshal = false;

        int start_row = 0;
        int end_row = BOARD_ROWS - 1;

        for (int row = start_row; row <= end_row; ++row) {
            for (int col = 0; col < BOARD_COLS; ++col) {
                const Piece& piece = state_.get_piece(row, col);

                if (piece.is_owned_by(p) && piece.type == FIELD_MARSHAL) {
                    has_field_marshal = true;
                    break;
                }
            }

            if (has_field_marshal) {
                break;
            }
        }

        // 如果司令已经死亡，设置状态
        if (!has_field_marshal) {
            state_.set_field_marshal_dead(p);
            // 揭示该玩家的军旗
            state_.set_flag_revealed(p);
        }
    }
}

// ==================== 棋子信息查询 ====================
PieceInfo Environment::get_piece_at(int pos) const {
    const Piece& piece = state_.get_piece(pos);
    PieceInfo info;
    info.type = static_cast<int>(piece.type);
    info.owner = static_cast<int>(piece.owner);
    return info;
}

std::vector<int> Environment::get_player_pieces(int player_id) const {
    PlayerId player = static_cast<PlayerId>(player_id);
    std::vector<int> positions;

    for (int i = 0; i < BOARD_SIZE; ++i) {
        const Piece& piece = state_.get_piece(i);
        if (piece.is_owned_by(player)) {
            positions.push_back(i);
        }
    }

    return positions;
}

int Environment::get_piece_count(int player_id, int piece_type) const {
    PlayerId player = static_cast<PlayerId>(player_id);
    PieceType type = static_cast<PieceType>(piece_type);
    int count = 0;

    for (int i = 0; i < BOARD_SIZE; ++i) {
        const Piece& piece = state_.get_piece(i);
        if (piece.is_owned_by(player) && piece.type == type) {
            ++count;
        }
    }

    return count;
}

// ==================== 移动验证 ====================
bool Environment::can_move(int from_pos, int to_pos) const {
    return move_generator_.is_move_valid(state_, from_pos, to_pos);
}

std::vector<int> Environment::get_possible_moves(int from_pos) const {
    return move_generator_.get_possible_moves(state_, from_pos);
}

std::vector<int> Environment::get_movable_pieces(int player_id) const {
    PlayerId player = static_cast<PlayerId>(player_id);
    std::vector<int> movable_pieces;

    for (int from = 0; from < BOARD_SIZE; ++from) {
        const Piece& piece = state_.get_piece(from);
        if (!piece.is_owned_by(player) || piece.is_empty() ||
            !is_movable_piece(piece.type) || state_.get_board().is_hq(from)) {
            continue;
        }

        // 检查是否有可移动的位置
        std::vector<int> possible_moves = move_generator_.get_possible_moves(state_, from);
        if (!possible_moves.empty()) {
            movable_pieces.push_back(from);
        }
    }

    return movable_pieces;
}

// ==================== 棋盘渲染 ====================
std::string Environment::render() const {
    std::ostringstream oss;
    oss << "\n";
    oss << "   0  1  2  3  4\n";

    for (int row = BOARD_ROWS - 1; row >= 0; --row) {
        oss << std::setw(2) << row << ": ";
        for (int col = 0; col < BOARD_COLS; ++col) {
            int pos = row * BOARD_COLS + col;
            const Piece& piece = state_.get_piece(pos);

            if (piece.is_empty()) {
                oss << " .  ";
            } else if (piece.type == UNKNOWN) {
                oss << " ?  ";
            } else {
                int val = static_cast<int>(piece.type);
                if (piece.owner == BLACK) {
                    val = -val;
                }
                oss << std::setw(3) << val << " ";
            }
        }
        oss << "\n";
    }

    oss << "\n图例: . = 空位, ? = 暗棋, 正数 = 红方, 负数 = 黑方\n";
    oss << "      1=地雷 2=炸弹 3=军旗 10=工兵 20=排长 30=连长\n";
    oss << "      40=营长 50=团长 60=旅长 70=师长 80=军长 90=司令\n";

    return oss.str();
}

void Environment::print_board() const {
    std::cout << render();
}

// ==================== 游戏历史 ====================
MoveRecord Environment::get_last_move() const {
    const auto& history = state_.get_move_history();
    if (history.empty()) {
        MoveRecord record = { -1, -1, 0, 0 };
        return record;
    }

    const auto& last = history.back();
    MoveRecord record;
    record.from_pos = last.from_pos;
    record.to_pos = last.to_pos;
    record.player_id = last.player_id;
    record.result = last.result;
    return record;
}

std::vector<MoveRecord> Environment::get_game_history() const {
    const auto& history = state_.get_move_history();
    std::vector<MoveRecord> records;
    records.reserve(history.size());

    for (const auto& move : history) {
        MoveRecord record;
        record.from_pos = move.from_pos;
        record.to_pos = move.to_pos;
        record.player_id = move.player_id;
        record.result = move.result;
        records.push_back(record);
    }

    return records;
}

void Environment::clear_history() {
    state_.clear_history();
}

// ==================== 从给定局面加载 ====================
void Environment::load_board_state(const std::vector<int>& board_state, int current_player) {
    validate_loaded_board(board_state, current_player, state_.get_board());
    state_.reset(std::vector<int>(30, EMPTY), std::vector<int>(30, EMPTY));

    // 设置棋盘状态
    for (int i = 0; i < BOARD_SIZE && i < static_cast<int>(board_state.size()); ++i) {
        int val = board_state[i];
        Piece piece;

        if (val == 0) {
            // 空位
            piece = Piece(EMPTY, NONE);
        } else if (val > 0) {
            // 红方棋子（正数）
            piece = Piece(static_cast<PieceType>(val), RED);
        } else {
            // 黑方棋子（负数）
            piece = Piece(static_cast<PieceType>(-val), BLACK);
        }

        state_.set_piece(i, piece);
    }

    // 设置当前玩家
    if (current_player == 1) {
        state_.set_current_player(RED);
    } else if (current_player == -1) {
        state_.set_current_player(BLACK);
    }

    // 重置其他状态
    state_.set_game_over(false);
    state_.set_winner(NONE);
    for (PlayerId player : {RED, BLACK}) {
        bool has_marshal = false;
        for (int position = 0; position < BOARD_SIZE; ++position) {
            const Piece& piece = state_.get_piece(position);
            if (piece.owner == player && piece.type == FIELD_MARSHAL) {
                has_marshal = true;
                break;
            }
        }
        if (!has_marshal) state_.set_field_marshal_dead(player);
    }
    state_.clear_history();
    reset_draw_tracking();
    refresh_terminal();
}


std::uint64_t Environment::position_key() const {
    std::uint64_t hash = player_position_key(state_.get_current_player());
    for (int position = 0; position < BOARD_SIZE; ++position) {
        hash ^= piece_position_key(position, state_.get_piece(position));
    }
    return hash;
}

std::uint64_t Environment::preview_position_key(int from_pos, int to_pos) const {
    const Piece& attacker = state_.get_piece(from_pos);
    const Piece& defender = state_.get_piece(to_pos);
    std::uint64_t key = position_key();
    key ^= player_position_key(state_.get_current_player());
    key ^= player_position_key(opposite_player(state_.get_current_player()));
    key ^= piece_position_key(from_pos, attacker);

    bool attacker_survives = false;
    bool defender_survives = false;
    if (defender.is_empty() || defender.type == FLAG) {
        attacker_survives = true;
    } else if (attacker.type == BOMB || defender.type == BOMB) {
        // Both pieces are removed.
    } else if (attacker.type == SAPPER && defender.type == MINE) {
        attacker_survives = true;
    } else if (defender.type == MINE) {
        defender_survives = true;
    } else {
        const int attacker_rank = get_piece_rank(attacker.type);
        const int defender_rank = get_piece_rank(defender.type);
        attacker_survives = attacker_rank > defender_rank;
        defender_survives = attacker_rank < defender_rank;
    }

    if (!defender.is_empty()) key ^= piece_position_key(to_pos, defender);
    if (attacker_survives) key ^= piece_position_key(to_pos, attacker);
    if (defender_survives) key ^= piece_position_key(to_pos, defender);
    return key;
}

std::uint64_t Environment::full_state_key() const {
    std::uint64_t hash = position_key();
    auto mix = [&hash](std::uint64_t value) {
        hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6U) + (hash >> 2U);
    };
    mix(static_cast<std::uint64_t>(state_.get_turn_count()));
    mix(static_cast<std::uint64_t>(no_capture_ply_));
    mix(static_cast<std::uint64_t>(state_.is_game_over()));
    mix(static_cast<std::uint64_t>(state_.get_winner() + 2));
    mix(static_cast<std::uint64_t>(state_.is_field_marshal_dead(RED)));
    mix(static_cast<std::uint64_t>(state_.is_field_marshal_dead(BLACK)));
    mix(static_cast<std::uint64_t>(state_.is_flag_revealed(RED)));
    mix(static_cast<std::uint64_t>(state_.is_flag_revealed(BLACK)));
    for (unsigned char byte : terminal_reason_) mix(static_cast<std::uint64_t>(byte));
    std::vector<std::pair<std::uint64_t, int>> repetitions(
        repetition_counts_.begin(), repetition_counts_.end());
    std::sort(repetitions.begin(), repetitions.end());
    for (const auto& entry : repetitions) {
        mix(entry.first);
        mix(static_cast<std::uint64_t>(entry.second));
    }
    return hash;
}

std::uint64_t Environment::get_state_key() const {
    return full_state_key();
}

int Environment::get_current_repetition_count() const {
    const auto it = repetition_counts_.find(position_key());
    return it == repetition_counts_.end() ? 0 : it->second;
}

std::uint8_t Environment::get_successor_repetition_context(
    int from_pos, int to_pos) const {
    const Piece& defender = state_.get_piece(to_pos);
    if (defender.type == FLAG) return 0;
    const std::uint64_t successor = preview_position_key(from_pos, to_pos);
    const auto found = repetition_counts_.find(successor);
    if (found == repetition_counts_.end()) return 0;

    // Only potentially repeated successors pay for an exact transition. This
    // keeps the common unseen-position path O(1) while correctly excluding a
    // decisive no-legal-move terminal before repetition tracking.
    Environment preview(*this);
    preview.step(from_pos, to_pos);
    if (preview.is_game_over()) {
        return preview.get_terminal_reason() == "REPETITION" ? 2 : 0;
    }
    return static_cast<std::uint8_t>(std::min(found->second, 2));
}

void Environment::reset_draw_tracking() {
    no_capture_ply_ = 0;
    terminal_reason_ = "NONE";
    repetition_counts_.clear();
    repetition_counts_[position_key()] = 1;
}

void Environment::set_draw(const char* reason) {
    state_.set_game_over(true);
    state_.set_winner(NONE);
    terminal_reason_ = reason;
    state_.set_current_player(NONE);
}

void Environment::update_draw_tracking(bool capture) {
    no_capture_ply_ = capture ? 0 : no_capture_ply_ + 1;

    if (state_.get_turn_count() >= max_ply_) {
        set_draw("MAX_PLY");
        return;
    }
    if (no_capture_ply_limit_ > 0 && no_capture_ply_ >= no_capture_ply_limit_) {
        set_draw("NO_CAPTURE_LIMIT");
        return;
    }

    int& count = repetition_counts_[position_key()];
    ++count;
    if (repetition_limit_ > 0 && count >= repetition_limit_) {
        set_draw("REPETITION");
    }
}

} // namespace junqi::twodark
