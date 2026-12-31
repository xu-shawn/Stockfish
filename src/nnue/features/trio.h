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

// Knight_MobCover, Knight_Blockade and Bishop_Triangle input features, concatenated in that order
//   Knight_MobCover: opponent pawns attacking one of a knight's attack squares, except pawns attacking
//   the knight and pawns it attacks (6144 rows)
//   Knight_Blockade: pawns whose stop square holds an enemy knight (96 rows)
//   Bishop_Triangle: per bishop, which of the four squares ahead of it hold enemy pawns (2048 rows)

#ifndef NNUE_FEATURES_TRIO_INCLUDED
#define NNUE_FEATURES_TRIO_INCLUDED

#include <vector>

#include "../../misc.h"
#include "../../types.h"
#include "../nnue_common.h"
#include "pp_3wide.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::Eval::NNUE::Features {

class Trio {
   public:
    static constexpr u32 MobCoverHashValue = 0x4b4d4332u;
    static constexpr u32 BlockadeHashValue = 0x4b424b32u;
    static constexpr u32 TriangleHashValue = 0x42545231u;

    // Rows in the evaluation file
    static constexpr IndexType MobCoverDimensions = 2 * 64 * 48;
    static constexpr IndexType BlockadeDimensions = 2 * 48;
    static constexpr IndexType TriangleDimensions = 2 * 64 * 16;
    static constexpr IndexType Dimensions =
      MobCoverDimensions + BlockadeDimensions + TriangleDimensions;

    // Only this many of them can ever be active and are kept in memory, behind the pawn pairs
    static constexpr IndexType RowCount  = 1772;
    static constexpr IndexType IndexBase = PP_3Wide::IndexBase + PP_3Wide::RowCount;
    static constexpr IndexType NoRow     = IndexType(-1);

    // The feature of every row kept
    static std::vector<u16> features_of_rows();

    using DiffType = Dirties;

#ifdef USE_AVX512ICL
    // Which of the pieces around a piece share a row with it, see DirtyThreats. The board must not
    // have an enemy of the piece on its square.
    static u16 partners(__m512i board, Piece pc, Square s);
    // The same for two squares, the second one in the upper half
    static u32 partners(__m512i board, Piece pc, Square from, Square to);
#endif

    // As in FullThreats
    static void list_active_rows(Color                   perspective,
                                 const Position&         pos,
                                 const ThreatWeightType* weights,
                                 RowLists&               lists);

    // Whether a move changes any row. If not, there is nothing to list
    static bool any_change(const DiffType& diff);

    static void list_changed_rows(Color                   perspective,
                                  Square                  ksq,
                                  const DiffType&         diff,
                                  const ThreatWeightType* weights,
                                  RowLists&               lists,
                                  bool                    takeBack);
};

}  // namespace Stockfish::Eval::NNUE::Features

#endif  // #ifndef NNUE_FEATURES_TRIO_INCLUDED
