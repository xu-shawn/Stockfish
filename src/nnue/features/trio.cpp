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

#include <array>
#include <cassert>

#include "../../attacks.h"
#include "../../bitboard.h"
#include "../../position.h"

namespace Stockfish::Eval::NNUE::Features {

namespace {

// Every row has four variants: mirrored files or not, colours and ranks swapped or not. They are
// kept in an aligned block of four, ordered so that the row a perspective sees is the row White
// sees without mirroring, xor the perspective's variant.
unsigned variant(Color perspective, Square ksq) {
    return (OrientTBL[ksq] & 1) | (unsigned(perspective) << 1);
}

// Squares where a piece finds the enemies it shares rows with: a knight's pawns, a pawn's knights and
// bishops, and a bishop's pawns
struct alignas(32) Partners {
    Bitboard knightPawns, pawnKnights, pawnBishops, bishopPawns;
};

constexpr unsigned piece_square(Piece pc, Square s) { return unsigned(pc) * SQUARE_NB + s; }

struct alignas(CacheLineSize) Tables {
    // By piece * 64 + square
    Partners partners[PIECE_NB * SQUARE_NB]{};

    // Rows of a knight with enemy pawns, or a pawn with enemy knights, ordered by the partner's square
    u16 pairRows[PIECE_NB * SQUARE_NB][16]{};

    // Rows of a bishop, by the enemy pawns on the squares ahead (see triangle_pattern)
    u16 triangleRows[COLOR_NB][SQUARE_NB][16]{};

    std::array<IndexType, Trio::Dimensions> memoryRow;

    Tables();
};

// Which of the squares ahead of a bishop hold enemy pawns
unsigned triangle_pattern([[maybe_unused]] Color  c,
                          [[maybe_unused]] Square s,
                          Bitboard                enemyPawns,
                          const Partners&         zone) {
#if defined(USE_PEXT)
    return unsigned(pext(enemyPawns, zone.bishopPawns));
#else
    // Bit 0 is one ahead, bits 1 to 3 are two ahead, by file
    Bitboard b = enemyPawns & zone.bishopPawns;
    if (c == BLACK)
    {
        s = flip_rank(s);
        b = Attacks::byteswap_bb(b);
    }
    b >>= (int(s) + 8) & 63;
    return unsigned(b & 1) | unsigned((b >> 6) & 14);
#endif
}

Tables::Tables() {
    memoryRow.fill(Trio::NoRow);

    // Free aligned blocks of four rows, in ascending order
    std::array<bool, PP_3Wide::Dimensions + Trio::ExtraRows> taken{};
    for (Square a = SQ_A2; a <= SQ_H7; ++a)
        for (Bitboard b = pawn_pair_bb(a); b;)
        {
            const Square to = pop_lsb(b);
            for (Color ca : {WHITE, BLACK})
                for (Color cb : {WHITE, BLACK})
                    taken[PP_3Wide::pair_index(ca, a, cb, to) - PP_3Wide::IndexBase] = true;
        }

    static_assert(PP_3Wide::IndexBase % 4 == 0 && taken.size() % 4 == 0);
    IndexType next      = 0;
    auto      new_block = [&] {
        while (taken[next] || taken[next + 1] || taken[next + 2] || taken[next + 3])
            next += 4;
        next += 4;
        assert(next <= taken.size());
        return PP_3Wide::IndexBase + next - 4;
    };

    // Gives a row and its variants their places. index(v) is the row's index in the file, seen
    // from variant v.
    auto place = [&](auto index) {
        if (memoryRow[index(0)] == Trio::NoRow)
        {
            const IndexType block = new_block();
            for (unsigned v = 0; v < 4; ++v)
                memoryRow[index(v)] = block + v;
        }
        return u16(memoryRow[index(0)]);
    };
    auto orient = [](Square s, unsigned v) { return unsigned(s) ^ (v & 1) * 7 ^ (v >> 1) * 56; };

    constexpr Bitboard PawnSquares = ~(Rank1BB | Rank8BB);

    for (Color c : {WHITE, BLACK})
        for (Square s = SQ_A1; s <= SQ_H8; ++s)
        {
            const Bitboard sb  = square_bb(s);
            const Bitboard att = Attacks::attacks_bb(KNIGHT, s);
            const Bitboard cover =
              (c == WHITE ? pawn_attacks_bb<WHITE>(att) & ~pawn_attacks_bb<WHITE>(sb)
                          : pawn_attacks_bb<BLACK>(att) & ~pawn_attacks_bb<BLACK>(sb))
              & ~att & PawnSquares;
            const Bitboard ahead  = c == WHITE ? shift(sb, NORTH) : shift(sb, SOUTH);
            const Bitboard ahead2 = c == WHITE ? shift(ahead, NORTH) : shift(ahead, SOUTH);

            auto& knight = partners[piece_square(make_piece(c, KNIGHT), s)];
            auto& bishop = partners[piece_square(make_piece(c, BISHOP), s)];

            knight.knightPawns = cover | (ahead & PawnSquares);
            bishop.bishopPawns =
              (ahead | ahead2 | shift(ahead2, EAST) | shift(ahead2, WEST)) & PawnSquares;

            for (Bitboard b = knight.knightPawns; b;)
                partners[piece_square(make_piece(~c, PAWN), pop_lsb(b))].pawnKnights |= sb;
            for (Bitboard b = bishop.bishopPawns; b;)
                partners[piece_square(make_piece(~c, PAWN), pop_lsb(b))].pawnBishops |= sb;

            int n = 0;
            for (Bitboard b = knight.knightPawns; b; ++n)
            {
                const Square pawn                                   = pop_lsb(b);
                pairRows[piece_square(make_piece(c, KNIGHT), s)][n] = place([&](unsigned v) {
                    const IndexType p = orient(pawn, v) - SQ_A2;
                    return ahead & pawn ? Trio::MobCoverDimensions + (~c ^ (v >> 1)) * 48 + p
                                        : ((c ^ (v >> 1)) * 64 + orient(s, v)) * 48 + p;
                });
            }

            // Patterns with pawns on each subset of the squares ahead
            for (Bitboard sub = bishop.bishopPawns; sub; sub = (sub - 1) & bishop.bishopPawns)
                triangleRows[c][s][triangle_pattern(c, s, sub, bishop)] = place([&](unsigned v) {
                    unsigned pat = bool(sub & ahead) | 2 * bool(sub & ahead2);
                    pat |= (sub & shift(ahead2, WEST)) ? (v & 1 ? 8 : 4) : 0;
                    pat |= (sub & shift(ahead2, EAST)) ? (v & 1 ? 4 : 8) : 0;
                    return Trio::MobCoverDimensions + Trio::BlockadeDimensions
                         + ((c ^ (v >> 1)) * 64 + orient(s, v)) * 16 + pat;
                });
        }

    // The same knight-pawn rows, found from the pawn
    for (Color c : {WHITE, BLACK})
        for (Square s = SQ_A2; s <= SQ_H7; ++s)
        {
            const unsigned pawn = piece_square(make_piece(c, PAWN), s);
            int            n    = 0;
            for (Bitboard b = partners[pawn].pawnKnights; b; ++n)
            {
                const unsigned knight = piece_square(make_piece(~c, KNIGHT), pop_lsb(b));
                const Bitboard zone   = partners[knight].knightPawns;
                pairRows[pawn][n]     = pairRows[knight][popcount(zone & (square_bb(s) - 1))];
            }
        }

    assert(next == taken.size());
}

constexpr int MaxActive = 112;

const Tables T;

// The functions below write rows as White sees them without mirroring, and return the end

// Rows of a knight or pawn with some of the partners in its zone
sf_always_inline u16* write_pairs(unsigned pcSq, Bitboard zone, Bitboard partners, u16* out) {
    const u16* rows = T.pairRows[pcSq];
#if defined(USE_AVX512ICL)
    const __m256i all = _mm256_load_si256(reinterpret_cast<const __m256i*>(rows));
    const auto    m   = __mmask16(pext(partners, zone));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_maskz_compress_epi16(m, all));
    return out + popcount(partners);
#else
    for (Bitboard b = partners; b; b &= b - 1)
        *out++ = rows[popcount(zone & ((b & -b) - 1))];
    return out;
#endif
}

sf_always_inline u16*
write_triangle(Color c, Square s, Bitboard enemyPawns, const Partners& zone, u16* out) {
    const unsigned pattern = triangle_pattern(c, s, enemyPawns, zone);
    *out                   = T.triangleRows[c][s][pattern];
    return out + (pattern != 0);
}

// Rows of one piece with its enemies. A piece other than a pawn, knight or bishop has empty zones.
sf_always_inline u16*
write_piece(unsigned pcSq, const Partners& zone, Bitboard pawns, Bitboard knights, u16* out) {
    out = write_pairs(pcSq, zone.knightPawns | zone.pawnKnights,
                      (zone.knightPawns & pawns) | (zone.pawnKnights & knights), out);
    return write_triangle(color_of(Piece(pcSq / SQUARE_NB)), Square(pcSq % SQUARE_NB), pawns, zone,
                          out);
}

// Most moves don't change any row, which is known after this. Finds the changed rows of the others.
struct Finder {
    const Dirties&  d;
    const unsigned  from, put, cap;
    const Bitboard  ours;
    const Partners &zFrom, &zPut, &zCap;

    static unsigned put_piece_square(const DirtyPiece& dp) {
        return dp.add_sq != SQ_NONE ? piece_square(dp.add_pc, dp.add_sq)
                                    : piece_square(dp.pc, dp.to);
    }

    sf_always_inline explicit Finder(const Dirties& dirties) :
        d(dirties),
        from(piece_square(d.dirtyPiece.pc, d.dirtyPiece.from)),
        put(put_piece_square(d.dirtyPiece)),
        // 0, a square of NO_PIECE, if nothing is captured
        cap(piece_square(d.dirtyPiece.remove_pc, d.dirtyPiece.remove_sq)
            & (unsigned(d.dirtyPiece.remove_sq) / SQUARE_NB - 1)),
        ours(d.dirtyTrio.white ^ -Bitboard(color_of(d.dirtyPiece.pc))),
        zFrom(T.partners[from]),
        zPut(T.partners[put]),
        zCap(T.partners[cap]) {}

    sf_always_inline bool any() const {
        const auto&    types   = d.dirtyTrio.types;
        const Bitboard moved[] = {
          zFrom.knightPawns | zPut.knightPawns | zFrom.bishopPawns | zPut.bishopPawns,
          zFrom.pawnKnights | zPut.pawnKnights, zFrom.pawnBishops | zPut.pawnBishops};
        return (types[0] & ((moved[0] & ~ours) | ((zCap.knightPawns | zCap.bishopPawns) & ours)))
             | (types[1] & ((moved[1] & ~ours) | (zCap.pawnKnights & ours)))
             | (types[2] & ((moved[2] & ~ours) | (zCap.pawnBishops & ours)));
    }

    sf_always_inline void write(u16*& removed, u16*& added) const {
        const auto&    types  = d.dirtyTrio.types;
        const auto&    after  = d.dirtyPawnPairs.after;
        const Color    us     = color_of(d.dirtyPiece.pc);
        const Bitboard fromBB = square_bb(d.dirtyPiece.from);
        const Bitboard capBB  = Bitboard(cap != 0) << (cap % SQUARE_NB);

        // The row of the moved piece with the captured one is removed with the moved piece
        removed = write_piece(from, zFrom, types[0] & ~ours, types[1] & ~ours, removed);
        added = write_piece(put, zPut, types[0] & ~ours & ~capBB, types[1] & ~ours & ~capBB, added);

        // Bishops with a changed pawn ahead
        auto bishops = [&](Color c, Bitboard b, Bitboard before) {
            for (; b; b &= b - 1)
            {
                const Square s    = lsb(b);
                const auto&  zone = T.partners[piece_square(make_piece(c, BISHOP), s)];
                removed           = write_triangle(c, s, before, zone, removed);
                added             = write_triangle(c, s, after[~c], zone, added);
            }
        };
        bishops(~us, (zFrom.pawnBishops | zPut.pawnBishops) & types[2] & ~ours & ~capBB,
                types[0] & ours);

        if (cap)
        {
            removed =
              write_piece(cap, zCap, types[0] & ours & ~fromBB, types[1] & ours & ~fromBB, removed);
            bishops(us, zCap.pawnBishops & types[2] & ours & ~fromBB, types[0] & ~ours);
        }
    }
};

constexpr int MaxChanges = 64;

// Appends the rows of a perspective with variant v
sf_always_inline void append_rows(const u16*                               row,
                                  const u16*                               end,
                                  unsigned                                 v,
                                  Trio::IndexList&                         list,
                                  [[maybe_unused]] const ThreatWeightType* prefetchBase,
                                  [[maybe_unused]] IndexType               prefetchStride) {
#if defined(USE_AVX512ICL)
    u16* out = list.make_space(end - row);
    do
    {
        const __m256i rows = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),
                            _mm256_xor_si256(rows, _mm256_set1_epi16(i16(v))));
        row += 16;
        out += 16;
    } while (row < end);
#else
    for (; row != end; ++row)
    {
        prefetch_row(prefetchBase, *row ^ v, prefetchStride);
        list.push_back(*row ^ v);
    }
#endif
}

[[gnu::noinline]] void append_changes(const Dirties&          dirties,
                                      unsigned                v,
                                      Trio::IndexList&        removed,
                                      Trio::IndexList&        added,
                                      const ThreatWeightType* prefetchBase,
                                      IndexType               prefetchStride) {
    u16  rem[MaxChanges], add[MaxChanges];
    u16 *remEnd = rem, *addEnd = add;
    Finder(dirties).write(remEnd, addEnd);

    append_rows(rem, remEnd, v, removed, prefetchBase, prefetchStride);
    append_rows(add, addEnd, v, added, prefetchBase, prefetchStride);
}

[[gnu::noinline]] void append_changes_both(const Dirties&          dirties,
                                           unsigned                w,
                                           unsigned                b,
                                           Trio::IndexList&        white_removed,
                                           Trio::IndexList&        white_added,
                                           Trio::IndexList&        black_removed,
                                           Trio::IndexList&        black_added,
                                           const ThreatWeightType* prefetchBase,
                                           IndexType               prefetchStride) {
    u16  rem[MaxChanges], add[MaxChanges];
    u16 *remEnd = rem, *addEnd = add;
    Finder(dirties).write(remEnd, addEnd);

    append_rows(rem, remEnd, w, white_removed, prefetchBase, prefetchStride);
    append_rows(add, addEnd, w, white_added, prefetchBase, prefetchStride);
    append_rows(rem, remEnd, b, black_removed, prefetchBase, prefetchStride);
    append_rows(add, addEnd, b, black_added, prefetchBase, prefetchStride);
}

}  // namespace

IndexType Trio::memory_row(IndexType fileRow) { return T.memoryRow[fileRow]; }

void Trio::append_active_indices(Color perspective, const Position& pos, IndexList& active) {
    u16  rows[MaxActive];
    u16* end = rows;

    for (Bitboard b = pos.pieces(KNIGHT, BISHOP); b;)
    {
        const Square   s     = pop_lsb(b);
        const Piece    pc    = pos.piece_on(s);
        const Bitboard pawns = pos.pieces(~color_of(pc), PAWN);
        const auto&    zone  = T.partners[piece_square(pc, s)];
        if ((zone.knightPawns | zone.bishopPawns) & pawns)
            end = write_piece(piece_square(pc, s), zone, pawns, 0, end);
    }

    const unsigned v = variant(perspective, pos.square<KING>(perspective));
    for (const u16* row = rows; row != end; ++row)
        active.push_back(*row ^ v);
}

void Trio::append_changed_indices(Color                   perspective,
                                  Square                  ksq,
                                  const DiffType&         diff,
                                  IndexList&              removed,
                                  IndexList&              added,
                                  const ThreatWeightType* prefetchBase,
                                  IndexType               prefetchStride) {
    if (Finder(diff).any())
        append_changes(diff, variant(perspective, ksq), removed, added, prefetchBase,
                       prefetchStride);
}

void Trio::append_changed_indices_both(Square                  white_ksq,
                                       Square                  black_ksq,
                                       const DiffType&         diff,
                                       IndexList&              white_removed,
                                       IndexList&              white_added,
                                       IndexList&              black_removed,
                                       IndexList&              black_added,
                                       const ThreatWeightType* prefetchBase,
                                       IndexType               prefetchStride) {
    if (Finder(diff).any())
        append_changes_both(diff, variant(WHITE, white_ksq), variant(BLACK, black_ksq),
                            white_removed, white_added, black_removed, black_added, prefetchBase,
                            prefetchStride);
}

}  // namespace Stockfish::Eval::NNUE::Features
