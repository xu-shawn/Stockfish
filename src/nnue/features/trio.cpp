/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "trio.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <vector>

#include "../../attacks.h"
#include "../../bitboard.h"
#include "../../position.h"

namespace Stockfish::Eval::NNUE::Features {

namespace {

constexpr unsigned piece_square(Piece pc, Square s) { return unsigned(pc) * SQUARE_NB + s; }

// Every row has four variants: colours and ranks swapped or not, mirrored files or not. They are
// kept in a block of four, ordered so that the row a perspective sees is the row White sees
// without mirroring, xor the perspective's variant.
unsigned variant(Color perspective, Square ksq) {
    return unsigned(perspective) | (OrientTBL[ksq] & 2);
}

// Files and ranks from a white knight, pawn or bishop to the enemy pieces it can share a row with.
// For a black piece the ranks are the other way round.
constexpr int PairLanes = 11, TriangleLanes = 4;
constexpr i8  Offsets[PairLanes + TriangleLanes][2] = {
  {0, 1},                                                                        // Knight_Blockade
  {0, -1}, {-1, 0}, {1, 0},  {-3, 0}, {3, 0},                                    // Knight_MobCover
  {-3, 2}, {3, 2},  {-2, 3}, {0, 3},  {2, 3}, {0, 1}, {-1, 2}, {0, 2}, {1, 2}};  // Bishop_Triangle

// SQ_NONE if there is none
Square partner_square(Piece pc, Square s, int lane) {
    const int df = Offsets[lane][0];
    const int f  = file_of(s) + df;
    const int r  = rank_of(s) + (color_of(pc) == WHITE ? Offsets[lane][1] : -Offsets[lane][1]);

    // The squares are the same for a knight and for a pawn, with one exception: if they stand side
    // by side, the pawn attacks a square two files from the knight, which has to be on the board
    const int attacked = type_of(pc) == PAWN ? f - 2 * df : f + df;
    if ((lane == 2 || lane == 3) && (attacked < 0 || attacked > 7))
        return SQ_NONE;

    return f < 0 || f > 7 || r < 0 || r > 7 ? SQ_NONE : make_square(File(f), Rank(r));
}

#ifndef USE_AVX512ICL
// All about a piece on a square, in one cache line
struct alignas(CacheLineSize) PieceSquare {
    // Where its partners are, in the order of DirtyTrio::types: the pawns of a knight or bishop, and
    // the knights and bishops of a pawn
    Bitboard pawns, knights, bishops, none;

    // Rows of a knight or pawn with its pawns or knights, in the order of their squares, or of a
    // bishop by the pattern of enemy pawns ahead (see triangle_pattern)
    u16 rows[16];
};
#endif

struct alignas(CacheLineSize) Tables {
#ifdef USE_AVX512ICL
    // The partners' squares, by lane. Outside the board: the square itself.
    alignas(CacheLineSize) u8 squares[PIECE_NB * SQUARE_NB][16]{};

    // The piece a piece is looking for, by lane
    alignas(16) u8 wanted[PIECE_NB][16]{};

    // Rows of a knight with enemy pawns, or a pawn with enemy knights, by lane
    alignas(CacheLineSize) u16 pairRows[PIECE_NB * SQUARE_NB][16]{};

    // Rows of a bishop, by the pattern of enemy pawns ahead
    u16 triangleRows[COLOR_NB][SQUARE_NB][16]{};
#else
    PieceSquare pieces[PIECE_NB * SQUARE_NB]{};
#endif

    std::array<IndexType, Trio::Dimensions> memoryRow;

    Tables();
};

#ifndef USE_AVX512ICL
// Which of the squares ahead of a bishop hold enemy pawns
unsigned triangle_pattern([[maybe_unused]] Color  c,
                          [[maybe_unused]] Square s,
                          Bitboard                enemyPawns,
                          Bitboard                zone) {
    #if defined(USE_PEXT)
    return unsigned(pext(enemyPawns, zone));
    #else
    // Bit 0 is one ahead, bits 1 to 3 are two ahead, by file
    Bitboard b = enemyPawns & zone;
    if (c == BLACK)
    {
        s = flip_rank(s);
        b = Attacks::byteswap_bb(b);
    }
    b >>= (int(s) + 8) & 63;
    return unsigned(b & 1) | unsigned((b >> 6) & 14);
    #endif
}
#endif

Tables::Tables() {
#ifdef USE_AVX512ICL
    std::fill_n(&wanted[0][0], sizeof(wanted), 0xFF);
#endif
    memoryRow.fill(Trio::NoRow);
    IndexType next = 0;

    // Gives a row and its variants their places. index(v) is the row's index in the file, seen
    // from variant v.
    auto place = [&](auto index) {
        if (memoryRow[index(0)] == Trio::NoRow)
        {
            for (unsigned v = 0; v < 4; ++v)
                memoryRow[index(v)] = next + v;
            next += 4;
        }
        return u16(memoryRow[index(0)]);
    };
    auto orient = [](Square s, unsigned v) { return unsigned(s) ^ (v & 1) * 56 ^ (v >> 1) * 7; };
    auto on_pawn_rank = [](Square s) { return s >= SQ_A2 && s <= SQ_H7; };

    // Row of a knight of color c and an enemy pawn
    auto pair_row = [&](Color c, Square knight, Square pawn, bool blockade) {
        return place([&](unsigned v) {
            const IndexType color = c ^ (v & 1), p = orient(pawn, v) - SQ_A2;
            return blockade ? Trio::MobCoverDimensions + (color ^ 1) * 48 + p
                            : (color * 64 + orient(knight, v)) * 48 + p;
        });
    };

    for (Color c : {WHITE, BLACK})
    {
        const Piece knight = make_piece(c, KNIGHT), bishop = make_piece(c, BISHOP);
        const Piece pawn = make_piece(c, PAWN);

#ifdef USE_AVX512ICL
        const Piece enemyPawn = make_piece(~c, PAWN);
        for (int lane = 0; lane < 16; ++lane)
        {
            const bool pair = lane < PairLanes, triangle = !pair && lane < 15;
            wanted[pawn][lane]   = pair     ? make_piece(~c, KNIGHT)
                                 : triangle ? make_piece(~c, BISHOP)
                                            : 0xFF;
            wanted[knight][lane] = pair ? enemyPawn : 0xFF;
            wanted[bishop][lane] = triangle ? enemyPawn : 0xFF;
        }
#endif

        for (Square s = SQ_A1; s <= SQ_H8; ++s)
        {
            const auto each_lane = [&](Piece pc, int first, int last, auto&& f) {
                for (int lane = first; lane < last; ++lane)
                    if (const Square to = partner_square(pc, s, lane); to != SQ_NONE)
                        f(lane, to);
            };
            constexpr int End = PairLanes + TriangleLanes;

#ifdef USE_AVX512ICL
            for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING})
            {
                u8* to = squares[piece_square(make_piece(c, pt), s)];
                std::fill_n(to, 16, u8(s));
                each_lane(make_piece(c, pt), 0, pt <= BISHOP ? End : 0,
                          [&](int lane, Square partner) { to[lane] = partner; });
            }
#else
            PieceSquare &ofPawn   = pieces[piece_square(pawn, s)],
                        &ofKnight = pieces[piece_square(knight, s)],
                        &ofBishop = pieces[piece_square(bishop, s)];

            each_lane(knight, 0, PairLanes, [&](int, Square to) {
                ofKnight.pawns |= on_pawn_rank(to) ? square_bb(to) : 0;
            });
            each_lane(bishop, PairLanes, End, [&](int, Square to) {
                ofBishop.pawns |= on_pawn_rank(to) ? square_bb(to) : 0;
            });
            if (on_pawn_rank(s))
            {
                each_lane(pawn, 0, PairLanes,
                          [&](int, Square to) { ofPawn.knights |= square_bb(to); });
                each_lane(pawn, PairLanes, End,
                          [&](int, Square to) { ofPawn.bishops |= square_bb(to); });
            }
#endif

            const auto place_of = [](int lane, [[maybe_unused]] Bitboard zone,
                                     [[maybe_unused]] Square to) {
#ifdef USE_AVX512ICL
                return lane;
#else
                (void) lane;
                return popcount(zone & (square_bb(to) - 1));
#endif
            };
#ifdef USE_AVX512ICL
            const Bitboard    knightZone = 0, pawnZone = 0;
            u16 *const        knightRows = pairRows[piece_square(knight, s)],
                       *const pawnRows   = pairRows[piece_square(pawn, s)],
                       *const bishopRows = triangleRows[c][s];
#else
            const Bitboard knightZone = ofKnight.pawns, pawnZone = ofPawn.knights;
            u16 *const knightRows = ofKnight.rows, *const pawnRows = ofPawn.rows,
                       *const bishopRows = ofBishop.rows;
#endif
            each_lane(knight, 0, PairLanes, [&](int lane, Square to) {
                if (on_pawn_rank(to))
                    knightRows[place_of(lane, knightZone, to)] = pair_row(c, s, to, lane == 0);
            });
            each_lane(pawn, 0, PairLanes, [&](int lane, Square to) {
                if (on_pawn_rank(s))
                    pawnRows[place_of(lane, pawnZone, to)] = pair_row(~c, to, s, lane == 0);
            });

            // Patterns with pawns on each subset of the squares ahead: one ahead, then two ahead by
            // file
            for (unsigned sub = 1; sub < 16; ++sub)
            {
                Bitboard pawns = 0;
                each_lane(bishop, PairLanes, End, [&](int lane, Square to) {
                    if ((sub >> (lane - PairLanes) & 1) && on_pawn_rank(to))
                        pawns |= square_bb(to);
                });
                const bool valid = popcount(pawns) == popcount(sub);
                if (!valid)
                    continue;

#ifdef USE_AVX512ICL
                const unsigned pattern = sub;
#else
                const unsigned pattern = triangle_pattern(c, s, pawns, ofBishop.pawns);
#endif
                bishopRows[pattern] = place([&](unsigned v) {
                    const unsigned low = sub >> 1 & 1, mid = sub >> 2 & 1, high = sub >> 3;
                    const unsigned mirror = v >> 1;
                    const unsigned pat    = (sub & 1) | mid << 1 | (mirror ? high : low) << 2
                                       | (mirror ? low : high) << 3;
                    return Trio::MobCoverDimensions + Trio::BlockadeDimensions
                         + ((c ^ (v & 1)) * 64 + orient(s, v)) * 16 + pat;
                });
            }
        }
    }

    assert(next == Trio::RowCount);
}

const Tables T;

// More than the knights and bishops that Position::set() allows can have
constexpr int MaxRowsFound = 128;

// The functions below write rows as White sees them without mirroring, and return the end

#ifdef USE_AVX512ICL

// Bits of the lanes where a piece has a partner. board must not have an enemy of it on the square
// of the piece itself.
sf_always_inline unsigned partner_lanes(__m512i board, Piece pc, Square s) {
    const __m128i squares = _mm_load_si128((const __m128i*) T.squares[piece_square(pc, s)]);
    const __m512i pieces  = _mm512_permutexvar_epi8(_mm512_castsi128_si512(squares), board);
    return _mm_cmpeq_epi8_mask(_mm512_castsi512_si128(pieces),
                               _mm_load_si128((const __m128i*) T.wanted[pc]));
}

sf_always_inline u16* write_pairs(Piece pc, Square s, unsigned lanes, u16* out) {
    lanes &= (1 << PairLanes) - 1;
    const __m256i rows = _mm256_load_si256((const __m256i*) T.pairRows[piece_square(pc, s)]);
    _mm256_storeu_si256((__m256i*) out, _mm256_maskz_compress_epi16(__mmask16(lanes), rows));
    return out + popcount(lanes);
}

sf_never_inline void write_changes(const Dirties& d, u16*& removed, u16*& added) {
    const DirtyPiece& dp    = d.dirtyPiece;
    const auto&       lanes = d.dirtyThreats.trio;
    const unsigned    from = lanes[0], put = lanes[1], cap = lanes[2];

    const bool   other = dp.add_sq != SQ_NONE;
    const Piece  putPc = other ? dp.add_pc : dp.pc;
    const Square to    = other ? dp.add_sq : dp.to;

    removed = write_pairs(dp.pc, dp.from, from, removed);
    added   = write_pairs(putPc, to, put, added);

    if (cap)
        removed = write_pairs(dp.remove_pc, dp.remove_sq, cap, removed);

    if (!((from | put | cap) >> PairLanes))
        return;

    // Rows of the bishops moved or taken, and of those with a changed pawn ahead
    auto piece = [&](Piece pc, Square s, unsigned pattern, u16*& out) {
        if (type_of(pc) == BISHOP && pattern)
            *out++ = T.triangleRows[color_of(pc)][s][pattern];
    };
    piece(dp.pc, dp.from, from >> PairLanes, removed);
    piece(putPc, to, put >> PairLanes, added);

    auto watching = [&](Piece pc, Square s, unsigned l) {
        Bitboard b = 0;
        if (type_of(pc) == PAWN)
            for (l >>= PairLanes; l; l &= l - 1)
                b |= square_bb(Square(T.squares[piece_square(pc, s)][PairLanes + lsb(l)]));
        return b;
    };
    auto update = [&](Color c, Bitboard bishops) {
        const Bitboard before = d.dirtyPawnPairs.before[~c], after = d.dirtyPawnPairs.after[~c];
        while (bishops)
        {
            const Square s             = pop_lsb(bishops);
            unsigned     patternBefore = 0, patternAfter = 0;
            for (int i = 0; i < TriangleLanes; ++i)
            {
                const u8 sq = T.squares[piece_square(make_piece(c, BISHOP), s)][PairLanes + i];
                patternBefore |= unsigned(before >> sq & 1) << i;
                patternAfter |= unsigned(after >> sq & 1) << i;
            }
            *removed = T.triangleRows[c][s][patternBefore];
            removed += patternBefore != 0;
            *added = T.triangleRows[c][s][patternAfter];
            added += patternAfter != 0;
        }
    };

    const Color us = color_of(dp.pc);
    update(~us, watching(dp.pc, dp.from, from) | watching(putPc, to, put));

    if (cap)
    {
        piece(dp.remove_pc, dp.remove_sq, cap >> PairLanes, removed);
        update(us, watching(dp.remove_pc, dp.remove_sq, cap));
    }
}

sf_always_inline bool any_row(const Dirties& d) {
    u64 any;
    static_assert(sizeof(d.dirtyThreats.trio) == sizeof(any));
    std::memcpy(&any, d.dirtyThreats.trio.data(), sizeof(any));
    return any;
}

u16* write_active(const Position& pos, u16* out) {
    const __m512i board = _mm512_loadu_si512(pos.piece_array().data());

    for (Bitboard b = pos.pieces(KNIGHT, BISHOP); b;)
    {
        const Square   s     = pop_lsb(b);
        const Piece    pc    = pos.piece_on(s);
        const unsigned lanes = partner_lanes(board, pc, s);
        if (!lanes)
            continue;
        if (type_of(pc) == KNIGHT)
            out = write_pairs(pc, s, lanes, out);
        else
            *out++ = T.triangleRows[color_of(pc)][s][lanes >> PairLanes];
    }
    return out;
}

#else

// Index of a piece in the table. All pieces without partners share the first entry, which is empty.
sf_always_inline unsigned table_index(Piece pc, Square s) {
    return piece_square(pc, s) & ((unsigned(pc) >> 2 & 1) - 1);
}

// Writes the rows of a piece with its enemies as White sees them without mirroring, plus a tag, and
// returns the end
sf_always_inline u16*
write_rows(unsigned index, Bitboard pawns, Bitboard knights, unsigned tag, u16* out) {
    const PieceSquare& piece = T.pieces[index];
    const Piece        pc    = Piece(index / SQUARE_NB);

    if (type_of(pc) == BISHOP)
    {
        const unsigned pattern =
          triangle_pattern(color_of(pc), Square(index % SQUARE_NB), pawns, piece.pawns);
        *out = u16(piece.rows[pattern] | tag);
        return out + (pattern != 0);
    }

    const Bitboard zone = piece.pawns | piece.knights;
    for (Bitboard b = (piece.pawns & pawns) | (piece.knights & knights); b; b &= b - 1)
        *out++ = u16(piece.rows[popcount(zone & ((b & -b) - 1))] | tag);
    return out;
}

struct Moved {
    // Table indices. If nothing is captured, that of a white pawn on a1: it has no partners
    unsigned from, put, cap;

    sf_always_inline explicit Moved(const DirtyPiece& dp) :
        from(table_index(dp.pc, dp.from)),
        put(dp.add_sq == SQ_NONE ? table_index(dp.pc, dp.to) : table_index(dp.add_pc, dp.add_sq)),
        cap(table_index(dp.remove_pc, dp.remove_sq)) {}
};

// Most moves don't change any row
sf_always_inline bool any_row(const Dirties& d) {
    const Moved        m(d.dirtyPiece);
    const PieceSquare &from = T.pieces[m.from], &put = T.pieces[m.put], &cap = T.pieces[m.cap];
    #ifdef USE_AVX2
    const auto load = [](const PieceSquare& p) { return _mm256_load_si256((const __m256i*) &p); };

    const __m256i moved = _mm256_or_si256(load(from), load(put));
    const __m256i ours  = _mm256_set1_epi64x(i64(d.dirtyTrio.ours));
    // Our partners of the captured piece, and their partners of the moved one
    const __m256i zones =
      _mm256_xor_si256(_mm256_and_si256(_mm256_xor_si256(moved, load(cap)), ours), moved);
    return !_mm256_testz_si256(zones, _mm256_loadu_si256((const __m256i*) d.dirtyTrio.types));
    #else
    const auto in_zones = [&](int i, Bitboard moved, Bitboard captured) {
        return d.dirtyTrio.types[i] & (((moved ^ captured) & d.dirtyTrio.ours) ^ moved);
    };
    return in_zones(0, from.pawns | put.pawns, cap.pawns)
         | in_zones(1, from.knights | put.knights, cap.knights)
         | in_zones(2, from.bishops | put.bishops, cap.bishops);
    #endif
}

// Set for the rows to add, not for those to remove
constexpr unsigned AddTag = 1 << 15;
static_assert(Trio::RowCount <= AddTag);

sf_always_inline u16* write_changes(const Dirties& d, u16* out) {
    const DirtyPiece& dp = d.dirtyPiece;
    const Moved       m(dp);
    const auto&       types    = d.dirtyTrio.types;
    const bool        captured = dp.remove_sq != SQ_NONE;
    const Bitboard    ours     = d.dirtyTrio.ours;
    const Color       us       = color_of(dp.pc);

    // The row of the moved piece with the captured one is removed with the moved piece
    const unsigned index[]   = {m.from, m.put, m.cap};
    const Bitboard enemies[] = {~ours, ~ours & ~(captured ? square_bb(dp.remove_sq) : 0),
                                ours & ~square_bb(dp.from)};

    for (int i = 0; i < 2 + captured; ++i)
        out = write_rows(index[i], types[0] & enemies[i], types[1] & enemies[i],
                         i == 1 ? AddTag : 0, out);

    // Bishops with a changed pawn ahead
    Bitboard watching[] = {(T.pieces[m.from].bishops | T.pieces[m.put].bishops) & enemies[1]
                             & types[2],
                           T.pieces[m.cap].bishops & enemies[2] & types[2]};

    for (Color c : {~us, us})
        for (Bitboard b = watching[c == us]; b; b &= b - 1)
        {
            const unsigned bishop = piece_square(make_piece(c, BISHOP), lsb(b));
            out                   = write_rows(bishop, d.dirtyPawnPairs.before[~c], 0, 0, out);
            out                   = write_rows(bishop, d.dirtyPawnPairs.after[~c], 0, AddTag, out);
        }
    return out;
}

u16* write_active(const Position& pos, u16* out) {
    for (Bitboard b = pos.pieces(KNIGHT, BISHOP); b;)
    {
        const Square   s     = pop_lsb(b);
        const Piece    pc    = pos.piece_on(s);
        const Bitboard pawns = pos.pieces(~color_of(pc), PAWN);
        const unsigned index = piece_square(pc, s);
        if (T.pieces[index].pawns & pawns)
            out = write_rows(index, pawns, 0, 0, out);
    }
    return out;
}

#endif

}  // namespace

#ifdef USE_AVX512ICL
u32 Trio::partners(__m512i board, Piece pc, Square from, Square to) {
    const auto load = [&](Square s) {
        return _mm_load_si128((const __m128i*) T.squares[piece_square(pc, s)]);
    };
    const __m256i squares =
      _mm256_inserti128_si256(_mm256_castsi128_si256(load(from)), load(to), 1);
    const __m512i pieces = _mm512_permutexvar_epi8(_mm512_castsi256_si512(squares), board);
    return _mm256_cmpeq_epi8_mask(
      _mm512_castsi512_si256(pieces),
      _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*) T.wanted[pc])));
}
u16 Trio::partners(__m512i board, Piece pc, Square s) { return u16(partner_lanes(board, pc, s)); }
#endif

bool Trio::any_change(const DiffType& diff) { return any_row(diff); }

std::vector<u16> Trio::features_of_rows() {
    std::vector<u16> features(RowCount);
    for (IndexType i = 0; i < Dimensions; ++i)
        if (T.memoryRow[i] != NoRow)
            features[T.memoryRow[i]] = u16(i);
    return features;
}

void Trio::list_active_rows(Color                   perspective,
                            const Position&         pos,
                            const ThreatWeightType* weights,
                            RowLists&               lists) {
    u16            rows[MaxRowsFound];
    const u16*     end = write_active(pos, rows);
    const unsigned v   = variant(perspective, pos.square<KING>(perspective));

    for (const u16* row = rows; row != end; ++row)
        lists.push(RowLists::row(weights, IndexBase + (*row ^ v)), true);
}

void Trio::list_changed_rows(Color                   perspective,
                             Square                  ksq,
                             const DiffType&         diff,
                             const ThreatWeightType* weights,
                             RowLists&               lists,
                             bool                    takeBack) {
    const unsigned v = variant(perspective, ksq);

#ifndef USE_AVX512ICL
    u16        rows[2 * MaxRowsFound];
    const u16* end = write_changes(diff, rows);

    for (const u16* row = rows; row != end; ++row)
        lists.push(RowLists::fetched_row(weights, IndexBase + ((*row & ~AddTag) ^ v)),
                   bool(*row & AddTag) != takeBack);
#else
    u16  removed[MaxRowsFound], added[MaxRowsFound];
    u16 *removedEnd = removed, *addedEnd = added;
    write_changes(diff, removedEnd, addedEnd);

    for (const u16* row = removed; row != removedEnd; ++row)
        lists.push(RowLists::fetched_row(weights, IndexBase + (*row ^ v)), takeBack);
    for (const u16* row = added; row != addedEnd; ++row)
        lists.push(RowLists::fetched_row(weights, IndexBase + (*row ^ v)), !takeBack);
#endif
}

}  // namespace Stockfish::Eval::NNUE::Features
