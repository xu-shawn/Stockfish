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

// Definition of layer ClippedReLU of NNUE evaluation function

#ifndef NNUE_LAYERS_SQR_CLIPPED_RELU_H_INCLUDED
#define NNUE_LAYERS_SQR_CLIPPED_RELU_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <iosfwd>

#include "../nnue_common.h"
#include "../simd.h"

namespace Stockfish::Eval::NNUE::Layers {

// Clipped ReLU
template<IndexType InDims, int WeightScaleBitsLocal = WeightScaleBits>
class SqrClippedReLU {
   public:
    // Input/output type
    using InputType  = i32;
    using OutputType = u8;

    // Number of input/output dimensions
    static constexpr IndexType InputDimensions  = InDims;
    static constexpr IndexType OutputDimensions = InputDimensions;
    static constexpr IndexType PaddedOutputDimensions =
      ceil_to_multiple<IndexType>(OutputDimensions, 32);

    using OutputBuffer = OutputType[PaddedOutputDimensions];

    // Hash value embedded in the evaluation file
    static constexpr u32 get_hash_value(u32 prevHash) {
        u32 hashValue = 0x538D24C7u;
        hashValue += prevHash;
        // TODO: consider including WeightScaleBitsLocal in the hash value.
        // For now omitted on purpose because not written by trainer (yet)
        return hashValue;
    }

    // Read network parameters
    bool read_parameters(std::istream&) { return true; }

    usize get_content_hash() const {
        usize h = 0;
        hash_combine(h, get_hash_value(0));
        return h;
    }

#if defined(USE_PAIR_ACTIVATIONS)
    // Produce the squared and linear clipped activations together, sharing the input loads and
    // the initial signed 32-to-16-bit saturating narrowing. No shuffle is needed to fix up the
    // pack lane order because the next layer's weights were already reverse pre-permuted to match
    // by AffineTransform::get_weight_index_scrambled().
    void propagate_pair(const InputType* input, OutputType* squared, OutputType* clipped) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8,
                      "SqrClippedReLU only support WeightScaleBitsLocal between 5 and 8");
        static_assert(InputDimensions % 32 == 0,
                      "propagate_pair() needs a tail path if L2/L3 change to multiple of 16");

        constexpr IndexType NumChunks       = InputDimensions / 32;
        constexpr int       SimdShiftAmount = WeightScaleBitsLocal * 2 + 7 - 16;

    #if defined(USE_AVX512)
        const auto in      = reinterpret_cast<const __m512i*>(input);
        auto       sqrOut  = reinterpret_cast<__m256i*>(squared);
        auto       clipOut = reinterpret_cast<__m256i*>(clipped);

        const __m512i zero = _mm512_setzero_si512();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m512i words = _mm512_packs_epi32(_mm512_load_si512(&in[i * 2 + 0]),
                                                     _mm512_load_si512(&in[i * 2 + 1]));
            const __m512i sqrWords =
              _mm512_srli_epi16(_mm512_mulhi_epi16(words, words), SimdShiftAmount);
            _mm256_store_si256(&sqrOut[i], _mm512_cvtsepi16_epi8(sqrWords));

            const __m512i clipWords =
              _mm512_srli_epi16(_mm512_max_epi16(words, zero), WeightScaleBitsLocal);
            _mm256_store_si256(&clipOut[i], _mm512_cvtsepi16_epi8(clipWords));
        }

    #elif defined(USE_AVX2)
        const auto in      = reinterpret_cast<const __m256i*>(input);
        auto       sqrOut  = reinterpret_cast<__m256i*>(squared);
        auto       clipOut = reinterpret_cast<__m256i*>(clipped);

        const __m256i zero = _mm256_setzero_si256();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m256i words0 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 0]),
                                                      _mm256_load_si256(&in[i * 4 + 1]));
            const __m256i words1 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 2]),
                                                      _mm256_load_si256(&in[i * 4 + 3]));

            const __m256i sqr0 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words0, words0), SimdShiftAmount);
            const __m256i sqr1 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words1, words1), SimdShiftAmount);
            const __m256i sqrPacked = _mm256_packs_epi16(sqr0, sqr1);
            _mm256_store_si256(&sqrOut[i], sqrPacked);

            const __m256i clip0 =
              _mm256_srli_epi16(_mm256_max_epi16(words0, zero), WeightScaleBitsLocal);
            const __m256i clip1 =
              _mm256_srli_epi16(_mm256_max_epi16(words1, zero), WeightScaleBitsLocal);
            const __m256i clipPacked = _mm256_packs_epi16(clip0, clip1);
            _mm256_store_si256(&clipOut[i], clipPacked);
        }
    #else
        #error "propagate_pair() requires AVX2 or AVX512"
    #endif
    }

    // Produce squared, positive clipped, and negative clipped activations together,
    // sharing the input loads and signed 32-to-16-bit saturating narrowing.
    void propagate_triple(const InputType* input,
                          OutputType*      squared,
                          OutputType*      clipPos,
                          OutputType*      clipNeg) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8,
                      "SqrClippedReLU only support WeightScaleBitsLocal between 5 and 8");
        static_assert(InputDimensions % 32 == 0,
                      "propagate_triple() requires InputDimensions to be a multiple of 32");

        constexpr IndexType NumChunks       = InputDimensions / 32;
        constexpr int       SimdShiftAmount = WeightScaleBitsLocal * 2 + 7 - 16;

    #if defined(USE_AVX512)
        const auto in     = reinterpret_cast<const __m512i*>(input);
        auto       sqrOut = reinterpret_cast<__m256i*>(squared);
        auto       posOut = reinterpret_cast<__m256i*>(clipPos);
        auto       negOut = reinterpret_cast<__m256i*>(clipNeg);

        const __m512i zero = _mm512_setzero_si512();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m512i words = _mm512_packs_epi32(_mm512_load_si512(&in[i * 2 + 0]),
                                                     _mm512_load_si512(&in[i * 2 + 1]));
            const __m512i sqrWords =
              _mm512_srli_epi16(_mm512_mulhi_epi16(words, words), SimdShiftAmount);
            _mm256_store_si256(&sqrOut[i], _mm512_cvtsepi16_epi8(sqrWords));

            const __m512i posWords =
              _mm512_srli_epi16(_mm512_max_epi16(words, zero), WeightScaleBitsLocal);
            _mm256_store_si256(&posOut[i], _mm512_cvtsepi16_epi8(posWords));

            const __m512i negWords = _mm512_srli_epi16(
              _mm512_max_epi16(_mm512_subs_epi16(zero, words), zero), WeightScaleBitsLocal);
            _mm256_store_si256(&negOut[i], _mm512_cvtsepi16_epi8(negWords));
        }

    #elif defined(USE_AVX2)
        const auto in     = reinterpret_cast<const __m256i*>(input);
        auto       sqrOut = reinterpret_cast<__m256i*>(squared);
        auto       posOut = reinterpret_cast<__m256i*>(clipPos);
        auto       negOut = reinterpret_cast<__m256i*>(clipNeg);

        const __m256i zero = _mm256_setzero_si256();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m256i words0 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 0]),
                                                      _mm256_load_si256(&in[i * 4 + 1]));
            const __m256i words1 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 2]),
                                                      _mm256_load_si256(&in[i * 4 + 3]));

            const __m256i sqr0 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words0, words0), SimdShiftAmount);
            const __m256i sqr1 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words1, words1), SimdShiftAmount);
            _mm256_store_si256(&sqrOut[i], _mm256_packs_epi16(sqr0, sqr1));

            const __m256i pos0 =
              _mm256_srli_epi16(_mm256_max_epi16(words0, zero), WeightScaleBitsLocal);
            const __m256i pos1 =
              _mm256_srli_epi16(_mm256_max_epi16(words1, zero), WeightScaleBitsLocal);
            _mm256_store_si256(&posOut[i], _mm256_packs_epi16(pos0, pos1));

            const __m256i neg0 = _mm256_srli_epi16(
              _mm256_max_epi16(_mm256_subs_epi16(zero, words0), zero), WeightScaleBitsLocal);
            const __m256i neg1 = _mm256_srli_epi16(
              _mm256_max_epi16(_mm256_subs_epi16(zero, words1), zero), WeightScaleBitsLocal);
            _mm256_store_si256(&negOut[i], _mm256_packs_epi16(neg0, neg1));
        }
    #else
        #error "propagate_triple() requires AVX2 or AVX512"
    #endif
    }

    // Produce squared, positive CReLU, negative CReLU, and adjacent-pair signed cross-product
    // activations together: for each pair (a, b), crossOut[2k] = CReLU(a*b), crossOut[2k+1] = CReLU(-a*b).
    void propagate_triple_crossmul(const InputType* input,
                                   OutputType*      squared,
                                   OutputType*      clipPos,
                                   OutputType*      clipNeg,
                                   OutputType*      crossOut) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8,
                      "SqrClippedReLU only support WeightScaleBitsLocal between 5 and 8");
        static_assert(InputDimensions % 32 == 0,
                      "propagate_triple_crossmul() requires InputDimensions to be a multiple of 32");

        constexpr IndexType NumChunks       = InputDimensions / 32;
        constexpr int       SimdShiftAmount = WeightScaleBitsLocal * 2 + 7 - 16;

    #if defined(USE_AVX512)
        const auto in     = reinterpret_cast<const __m512i*>(input);
        auto       sqrOut = reinterpret_cast<__m256i*>(squared);
        auto       posOut = reinterpret_cast<__m256i*>(clipPos);
        auto       negOut = reinterpret_cast<__m256i*>(clipNeg);
        auto       crsOut = reinterpret_cast<__m256i*>(crossOut);

        const __m512i zero = _mm512_setzero_si512();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m512i words = _mm512_packs_epi32(_mm512_load_si512(&in[i * 2 + 0]),
                                                     _mm512_load_si512(&in[i * 2 + 1]));
            const __m512i sqrWords =
              _mm512_srli_epi16(_mm512_mulhi_epi16(words, words), SimdShiftAmount);
            _mm256_store_si256(&sqrOut[i], _mm512_cvtsepi16_epi8(sqrWords));

            const __m512i posWords =
              _mm512_srli_epi16(_mm512_max_epi16(words, zero), WeightScaleBitsLocal);
            _mm256_store_si256(&posOut[i], _mm512_cvtsepi16_epi8(posWords));

            const __m512i negWords = _mm512_srli_epi16(
              _mm512_max_epi16(_mm512_subs_epi16(zero, words), zero), WeightScaleBitsLocal);
            _mm256_store_si256(&negOut[i], _mm512_cvtsepi16_epi8(negWords));

            const __m512i swapWords =
              _mm512_shufflehi_epi16(_mm512_shufflelo_epi16(words, 0xB1), 0xB1);
            const __m512i sgnSwap =
              _mm512_mask_subs_epi16(swapWords, 0xAAAAAAAAu, zero, swapWords);
            const __m512i crsWords = _mm512_srli_epi16(
              _mm512_max_epi16(_mm512_mulhi_epi16(words, sgnSwap), zero), SimdShiftAmount);
            _mm256_store_si256(&crsOut[i], _mm512_cvtsepi16_epi8(crsWords));
        }

    #elif defined(USE_AVX2)
        const auto in     = reinterpret_cast<const __m256i*>(input);
        auto       sqrOut = reinterpret_cast<__m256i*>(squared);
        auto       posOut = reinterpret_cast<__m256i*>(clipPos);
        auto       negOut = reinterpret_cast<__m256i*>(clipNeg);
        auto       crsOut = reinterpret_cast<__m256i*>(crossOut);

        const __m256i zero = _mm256_setzero_si256();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m256i words0 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 0]),
                                                      _mm256_load_si256(&in[i * 4 + 1]));
            const __m256i words1 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 2]),
                                                      _mm256_load_si256(&in[i * 4 + 3]));

            const __m256i sqr0 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words0, words0), SimdShiftAmount);
            const __m256i sqr1 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words1, words1), SimdShiftAmount);
            _mm256_store_si256(&sqrOut[i], _mm256_packs_epi16(sqr0, sqr1));

            const __m256i pos0 =
              _mm256_srli_epi16(_mm256_max_epi16(words0, zero), WeightScaleBitsLocal);
            const __m256i pos1 =
              _mm256_srli_epi16(_mm256_max_epi16(words1, zero), WeightScaleBitsLocal);
            _mm256_store_si256(&posOut[i], _mm256_packs_epi16(pos0, pos1));

            const __m256i neg0 = _mm256_srli_epi16(
              _mm256_max_epi16(_mm256_subs_epi16(zero, words0), zero), WeightScaleBitsLocal);
            const __m256i neg1 = _mm256_srli_epi16(
              _mm256_max_epi16(_mm256_subs_epi16(zero, words1), zero), WeightScaleBitsLocal);
            _mm256_store_si256(&negOut[i], _mm256_packs_epi16(neg0, neg1));

            const __m256i sw0 =
              _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(words0, 0xB1), 0xB1);
            const __m256i sw1 =
              _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(words1, 0xB1), 0xB1);
            const __m256i sgn0 = _mm256_blend_epi16(sw0, _mm256_subs_epi16(zero, sw0), 0xAA);
            const __m256i sgn1 = _mm256_blend_epi16(sw1, _mm256_subs_epi16(zero, sw1), 0xAA);
            const __m256i crs0 = _mm256_srli_epi16(
              _mm256_max_epi16(_mm256_mulhi_epi16(words0, sgn0), zero), SimdShiftAmount);
            const __m256i crs1 = _mm256_srli_epi16(
              _mm256_max_epi16(_mm256_mulhi_epi16(words1, sgn1), zero), SimdShiftAmount);
            _mm256_store_si256(&crsOut[i], _mm256_packs_epi16(crs0, crs1));
        }
    #else
        #error "propagate_triple_crossmul() requires AVX2 or AVX512"
    #endif
    }
#endif

#if !defined(USE_PAIR_ACTIVATIONS)
    // Forward propagation
    void propagate(const InputType* input, OutputType* output) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8,
                      "SqrClippedReLU only support WeightScaleBitsLocal between 5 and 8");
        // After squaring we need to shift by WeightScaleBitsLocal * 2 + 7
        // MulHi strips the lower 16 bits (i.e. shift by 16) so we need to shift out the remaining.
        [[maybe_unused]] constexpr int SimdShiftAmount = WeightScaleBitsLocal * 2 + 7 - 16;

    #if defined(USE_SSE2)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const __m128i*>(input);
        const auto          out       = reinterpret_cast<__m128i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            __m128i words0 =
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 0]), _mm_load_si128(&in[i * 4 + 1]));
            __m128i words1 =
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 2]), _mm_load_si128(&in[i * 4 + 3]));

            words0 = _mm_srli_epi16(_mm_mulhi_epi16(words0, words0), SimdShiftAmount);
            words1 = _mm_srli_epi16(_mm_mulhi_epi16(words1, words1), SimdShiftAmount);

            _mm_store_si128(&out[i], _mm_packs_epi16(words0, words1));
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_LASX)
        constexpr IndexType NumChunks = InputDimensions / 32;
        const auto          in        = reinterpret_cast<const __m256i*>(input);
        const auto          out       = reinterpret_cast<__m256i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m256i words0 = __lasx_xvssrani_h_w(in[i * 4 + 1], in[i * 4 + 0], 0);
            const __m256i words1 = __lasx_xvssrani_h_w(in[i * 4 + 3], in[i * 4 + 2], 0);
            const __m256i sqr0   = __lasx_xvmuh_h(words0, words0);
            const __m256i sqr1   = __lasx_xvmuh_h(words1, words1);
            const __m256i packed = __lasx_xvssrlni_b_h(sqr1, sqr0, SimdShiftAmount);
            __lasx_xvst(packed, out + i, 0);
        }
        constexpr IndexType Start = NumChunks * 32;

    #elif defined(USE_LSX)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const __m128i*>(input);
        const auto          out       = reinterpret_cast<__m128i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m128i words0 = __lsx_vssrani_h_w(in[i * 4 + 1], in[i * 4 + 0], 0);
            const __m128i words1 = __lsx_vssrani_h_w(in[i * 4 + 3], in[i * 4 + 2], 0);
            const __m128i sqr0   = __lsx_vmuh_h(words0, words0);
            const __m128i sqr1   = __lsx_vmuh_h(words1, words1);
            out[i]               = __lsx_vssrlni_b_h(sqr1, sqr0, SimdShiftAmount);
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_NEON)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const int32x4_t*>(input);
        const auto          out       = reinterpret_cast<int8x16_t*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const int16x8_t words0 =
              vcombine_s16(vqmovn_s32(in[i * 4 + 0]), vqmovn_s32(in[i * 4 + 1]));
            const int16x8_t words1 =
              vcombine_s16(vqmovn_s32(in[i * 4 + 2]), vqmovn_s32(in[i * 4 + 3]));
            // Neon needs to shift by one more since the used simd instruction does
            // `Saturating Doubling Multiply High` (doubling before shift by 16).
            const int16x8_t r0 = vshrq_n_s16(vqdmulhq_s16(words0, words0), SimdShiftAmount + 1);
            const int16x8_t r1 = vshrq_n_s16(vqdmulhq_s16(words1, words1), SimdShiftAmount + 1);

            out[i] = vcombine_s8(vqmovn_s16(r0), vqmovn_s16(r1));
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_RVV)

        for (usize j = 0; j < InputDimensions;)
        {
            usize      vl = __riscv_vsetvl_e32m4(InputDimensions - j);
            vint32m4_t in = __riscv_vle32_v_i32m4(&input[j], vl);

            vint16m2_t words   = __riscv_vnclip_wx_i16m2(in, 0, __RISCV_VXRM_RDN, vl);
            vint16m2_t sqr     = __riscv_vmulh_vv_i16m2(words, words, vl);
            vint8m1_t narrowed = __riscv_vnclip_wx_i8m1(sqr, SimdShiftAmount, __RISCV_VXRM_RDN, vl);

            __riscv_vse8_v_u8m1(&output[j], __riscv_vreinterpret_v_i8m1_u8m1(narrowed), vl);
            j += vl;
        }
        constexpr IndexType Start = InputDimensions;

    #else
        constexpr IndexType Start = 0;
    #endif

        for (IndexType i = Start; i < InputDimensions; ++i)
        {
            output[i] = static_cast<OutputType>(
              // Really should be /127 but we need to make it fast so we right-shift
              // by an extra 7 bits instead. Needs to be accounted for in the trainer.
              std::min(127ll, ((long long) input[i] * input[i]) >> (2 * WeightScaleBitsLocal + 7)));
        }
    }

    // Signed cross-product of adjacent pairs (a, b): out[2k] = CReLU(a*b), out[2k+1] = CReLU(-a*b),
    // matching the i16 saturating narrow + mulhi semantics of propagate_triple_crossmul().
    void propagate_crossmul(const InputType* input, OutputType* output) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8,
                      "SqrClippedReLU only support WeightScaleBitsLocal between 5 and 8");
        static_assert(InputDimensions % 2 == 0,
                      "propagate_crossmul() requires even InputDimensions");
        constexpr int SimdShiftAmount = WeightScaleBitsLocal * 2 + 7 - 16;

    #if defined(USE_SSE2)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const __m128i*>(input);
        auto                out       = reinterpret_cast<__m128i*>(output);
        const __m128i       zero      = _mm_setzero_si128();
        #if !defined(USE_SSE41)
        const __m128i oddMask = _mm_set1_epi32(static_cast<int>(0xFFFF0000u));
        #endif
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m128i words0 =
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 0]), _mm_load_si128(&in[i * 4 + 1]));
            const __m128i words1 =
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 2]), _mm_load_si128(&in[i * 4 + 3]));

            const __m128i sw0 = _mm_shufflehi_epi16(_mm_shufflelo_epi16(words0, 0xB1), 0xB1);
            const __m128i sw1 = _mm_shufflehi_epi16(_mm_shufflelo_epi16(words1, 0xB1), 0xB1);
            const __m128i neg0 = _mm_subs_epi16(zero, sw0);
            const __m128i neg1 = _mm_subs_epi16(zero, sw1);
        #if defined(USE_SSE41)
            const __m128i sgn0 = _mm_blend_epi16(sw0, neg0, 0xAA);
            const __m128i sgn1 = _mm_blend_epi16(sw1, neg1, 0xAA);
        #else
            const __m128i sgn0 =
              _mm_or_si128(_mm_andnot_si128(oddMask, sw0), _mm_and_si128(oddMask, neg0));
            const __m128i sgn1 =
              _mm_or_si128(_mm_andnot_si128(oddMask, sw1), _mm_and_si128(oddMask, neg1));
        #endif
            const __m128i crs0 = _mm_srli_epi16(
              _mm_max_epi16(_mm_mulhi_epi16(words0, sgn0), zero), SimdShiftAmount);
            const __m128i crs1 = _mm_srli_epi16(
              _mm_max_epi16(_mm_mulhi_epi16(words1, sgn1), zero), SimdShiftAmount);
            _mm_store_si128(&out[i], _mm_packs_epi16(crs0, crs1));
        }
        constexpr IndexType Start = NumChunks * 16;
    #elif defined(USE_LASX)
        OutputType tmp[InputDimensions];
        for (IndexType i = 0; i < InputDimensions; i += 2)
        {
            const i16 a    = static_cast<i16>(std::clamp(input[i], -32768, 32767));
            const i16 b    = static_cast<i16>(std::clamp(input[i + 1], -32768, 32767));
            const i16 negA = (a == -32768) ? 32767 : static_cast<i16>(-a);
            const i32 pPos = (static_cast<i32>(a) * b) >> 16;
            const i32 pNeg = (static_cast<i32>(b) * negA) >> 16;
            tmp[i]         = static_cast<OutputType>(std::clamp(pPos >> SimdShiftAmount, 0, 127));
            tmp[i + 1]     = static_cast<OutputType>(std::clamp(pNeg >> SimdShiftAmount, 0, 127));
        }
        for (IndexType i = 0; i < InputDimensions; ++i)
        {
            const IndexType block = i / 32;
            const IndexType chunk = (i % 32) / 4;
            const IndexType dst   = block * 32 + ((chunk % 2) * 4 + chunk / 2) * 4 + i % 4;
            output[dst]           = tmp[i];
        }
        constexpr IndexType Start = InputDimensions;
    #else
        constexpr IndexType Start = 0;
    #endif

        for (IndexType i = Start; i < InputDimensions; i += 2)
        {
            const i16 a    = static_cast<i16>(std::clamp(input[i], -32768, 32767));
            const i16 b    = static_cast<i16>(std::clamp(input[i + 1], -32768, 32767));
            const i16 negA = (a == -32768) ? 32767 : static_cast<i16>(-a);
            const i32 pPos = (static_cast<i32>(a) * b) >> 16;
            const i32 pNeg = (static_cast<i32>(b) * negA) >> 16;
            output[i]      = static_cast<OutputType>(std::clamp(pPos >> SimdShiftAmount, 0, 127));
            output[i + 1]  = static_cast<OutputType>(std::clamp(pNeg >> SimdShiftAmount, 0, 127));
        }
    }
#endif
};

}  // namespace Stockfish::Eval::NNUE::Layers

#endif  // NNUE_LAYERS_SQR_CLIPPED_RELU_H_INCLUDED
