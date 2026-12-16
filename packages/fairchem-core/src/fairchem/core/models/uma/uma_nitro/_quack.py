"""
SPDX-License-Identifier: Apache-2.0

QuACK's grouped-GEMM and radial-MLP kernels as adapted by Meta for UMA Nitro's
sm100 (GB300, GB200) TF32 variant, ``_inference_sm100_tf32.py``, the only code
that imports this module.

Adapted from QuACK, https://github.com/Dao-AILab/quack, package
quack-kernels==0.6.5: "Copyright (c) 2025-2026, QuACK team." (quack/gemm_sm100.py)
and "Copyright (c) 2026, Tri Dao." (quack/gemm_base.py). Modifications Copyright
(c) Meta Platforms, Inc. and affiliates. This module is licensed under the Apache
License, Version 2.0 (the text is below and in licenses/LICENSE.quack), not the
MIT license that covers the rest of fairchem. QuACK ships no NOTICE file. See
UMA_NITRO_LICENSE_PROVENANCE.md.

Each section below, between ``# %% quack module:`` markers, is one module of the
variant, run as its own module (``<this module>.<section>``) by the loader at the
top; sections import each other as siblings. They hold 3007 lines:
grouped_gemm (1020), grouped_gemm2 (847), radial_fused (1140).

Each section keeps its provenance header: the upstream copyright notices and a
notice of each change Meta made. The code is the variant's, moved unchanged
except its imports and the two lines that open so2_grouped.json. Two facts
belong to the variant and are read from it at call time: the edge ladder's rungs
(memory.table.coarse_rung) and the grouped launches' dispatch table
(so2_grouped.json, one of the variant's resources).

The sections' headers cite two texts, given here.

THIRD_PARTY.md (the per-kernel change log):

# Third-party code in this tree

Copied or adapted third-party code (see also UMA_NITRO_LICENSE_PROVENANCE.md). Each file carries its own
provenance header; the licence texts are in `third_party/<project>/LICENSE`.

| our file | upstream file | package and version | licence | changes |
|---|---|---|---|---|
| `impl/grouped_gemm.py` (the `_Grouped` kernel) | `quack/gemm_sm100.py` (GemmSm100.kernel's warp roles, mma(), epilog_tmem_copy_and_partition, epilog_smem_store_and_partition), `quack/gemm_base.py` (the epilogue's TMA-store sequence) | quack-kernels==0.6.5 | Apache-2.0 (`third_party/quack/LICENSE`) | rewritten as a minimal grouped GEMM (three or four problems in one static persistent schedule, optional per-problem bias, float16 or TF32 operands) by Meta Platforms, Inc. (change 14); change 08: allocators spelled for nvidia-cutlass-dsl 4.7.1, a launcher dispatching the SO(2) GEMM triples per edge-ladder rung; change 09: tiles numbered column tile fastest, an optional per-row output scale in the epilogue; change 10: the bias read with 16-byte loads, sub-tiles past N skipped, the epilogue sub-tile width a parameter, the float16 launches' column tile by a per-group row threshold; change 15: rowscale 4, PDL for small launches; change 16: an optional snake-order schedule; change 17: epilogue operands loaded before the accumulator wait; change 21: the packed gate in conv2's launch (a sigmoid tile beside A, transform warps, conv1's epilogue storing sigmoids, row chunks); change 23: the same for float32 / TF32 operands (the deterministic gate's values rounded to TF32 in the transform, conv1's float32 epilogue storing sigmoids); change 24: a tile's biases staged in shared memory before the accumulator wait, eight problem slots |
| `impl/grouped_gemm2.py` (the `_Grouped2`, `_Grouped2G` kernels) | `quack/gemm_sm100.py` (GemmSm100's 2-CTA arrangement: the CtaGroup.TWO tiled MMA and TMA atoms over a cluster of two, the leader alone waiting on the operands, issuing the MMAs and committing the accumulator, both CTAs' epilogues releasing it, TmemAllocator(is_two_cta)), by way of `impl/grouped_gemm.py`'s `_Grouped` (the same QuACK sources) | quack-kernels==0.6.5 | Apache-2.0 (`third_party/quack/LICENSE`) | change 24: _Grouped's grouped static schedule walked by CTA pairs over 256-row tiles, each CTA loading its 128 rows of A and its half of B and storing its 128 rows of D; _Grouped's epilogue (staged biases, row factors, gate_sig); no gated transform, no row chunks. Change 26: `_Grouped2G`, the gated launch on CTA pairs -- each CTA's A and sigmoid tiles by 1-CTA TMA onto its own barrier, B halves by 2-CTA TMA onto the leader's, `_Grouped`'s transform warps gating each CTA's A stage and arriving on the leader's barrier, the leader's MMA waiting on both; `_Grouped`'s row chunks |
| `impl/radial_fused.py` (the `_RadialFwd`, `_RadialBwd2` kernels) | `quack/gemm_sm100.py` (GemmSm100.kernel's warp roles and mma(): the TMA-producer / MMA / epilogue warp split, the TMA -> UMMA stage pipeline and the accumulator pipeline; epilog_tmem_copy_and_partition: the TMEM -> register copy), by way of `impl/grouped_gemm.py`'s `_Grouped` (the same QuACK sources) | quack-kernels==0.6.5 | Apache-2.0 (`third_party/quack/LICENSE`) | change 25: written as the unified radial MLP's middle -- the layers' LN1 + SiLU on fc2's A tile in shared memory (transform warps, native/radial.cu's LayerNorm arithmetic in PTX, two threads a row), fc2 as one TF32 MMA chain a 128-row tile, LN2 + SiLU in the epilogue with TMA stores of h2 and the activations; the backward's LN2 gradient on its way to fc2's dgrad (two passes over a ring of stages); no grouped problems, bias staging, row factors or gates |

third_party/quack/LICENSE:

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

from __future__ import annotations
import __future__

import importlib.abc
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

_INDENT = "    "
_MARKER = "# %% quack module: "
_END_MARKER = "# %% quack end"
__path__ = []  # the sections are submodules of this module


def _read_sections() -> dict[str, str]:
    """
    Each section's code, dedented and padded with blank lines so tracebacks and
    the CuTe DSL's source lookups read this file's lines.
    """
    lines = Path(__file__).read_text().splitlines(keepends=True)
    sections, name, start = {}, None, 0
    for number, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(_MARKER) or stripped == _END_MARKER:
            if name is not None:
                body = "".join(
                    text[len(_INDENT) :] if text.startswith(_INDENT) else text
                    for text in lines[start:number]
                )
                sections[name] = "\n" * start + body
            name = (
                stripped[len(_MARKER) :].split()[0] if stripped != _END_MARKER else None
            )
            start = number + 1
    return sections


class _SectionImporter(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """
    Serves this module's sections as its submodules.
    """

    def __init__(self) -> None:
        self.sections = _read_sections()

    def find_spec(self, fullname, path=None, target=None):
        package, _, name = fullname.rpartition(".")
        if package != __name__ or name not in self.sections:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module) -> None:
        name = module.__name__.rpartition(".")[2]
        module.__file__ = __file__
        code = compile(
            self.sections[name],
            __file__,
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        )
        exec(code, module.__dict__)


if not any(getattr(f, "package", None) == __name__ for f in sys.meta_path):
    _importer = _SectionImporter()
    _importer.package = __name__
    sys.meta_path.insert(0, _importer)


if TYPE_CHECKING:  # the sections run through _SectionImporter
    # %% quack module: grouped_gemm
    # Provenance: adapted third-party code (THIRD_PARTY.md, UMA_NITRO_LICENSE_PROVENANCE.md).
    #   Upstream: QuACK, https://github.com/Dao-AILab/quack -- package quack-kernels==0.6.5.
    #   Adapted from: quack/gemm_sm100.py (GemmSm100.kernel's warp roles and mma(): the TMA-producer / MMA / epilogue
    #     warp split, the accumulator pipeline's acquire / commit around a k-loop of tcgen05 MMAs with ACCUMULATE reset
    #     per tile; epilog_tmem_copy_and_partition, epilog_smem_store_and_partition: the TMEM -> register -> smem tiled
    #     copies) and quack/gemm_base.py (the epilogue loop's TMA-store sequence: wait_group, barrier, r2s copy,
    #     fence_view_async_shared, barrier, TMA store, commit_group).
    #   SPDX-License-Identifier: Apache-2.0 (third_party/quack/LICENSE; licenses/LICENSE.quack)
    #   Upstream copyright notices, verbatim: "Copyright (c) 2025-2026, QuACK team." (gemm_sm100.py);
    #     "Copyright (c) 2026, Tri Dao." (gemm_base.py)
    #   Modified by Meta Platforms, Inc. (change 14): rewritten as a minimal grouped GEMM --
    #     three or four problems' tiles in one static persistent schedule (no tile scheduler, clusters, multicast, varlen,
    #     split-K or epilogue fusions), per-problem TMA atoms chosen at trace time, an optional per-problem bias added in
    #     the epilogue (addmm's), float16 or float32 (TF32) operands; written against nvidia-cutlass-dsl 4.8's library API
    #     (a dependency; no CUTLASS example code).
    #   Modified by Meta Platforms, Inc. (change 08): the allocators spelled cutlass.utils.{Smem,Tmem}Allocator for
    #     nvidia-cutlass-dsl 4.7.1 (the kernel otherwise unchanged); a launcher for the step's SO(2) GEMM triples that
    #     dispatches per edge-ladder rung by a table measured on this GB300 (so2_grouped.json), with executables kept
    #     for the process lifetime.
    #   Modified by Meta Platforms, Inc. (change 09): tiles numbered column tile fastest; an optional per-row output
    #     scale in the epilogue (the fast variant's row-scaled float16 gradients).
    #   Modified by Meta Platforms, Inc. (change 10): the bias read with spelled 16-byte loads; epilogue sub-tiles
    #     wholly past N skipped; the sub-tile width a launch parameter; the float16 launches' column tile by a per-group
    #     row threshold.
    #   Modified by Meta Platforms, Inc. (change 15): rowscale 4, each problem's row factors in its slot's bias
    #     tensor (the radial's fc3 dgrad: two layers' four problems in one launch); PDL launches up to PDL_MAX_ROWS.
    #   Modified by Meta Platforms, Inc. (change 16): the static schedule optionally in snake order (_snake), a
    #     compile-time choice of the executable.
    #   Modified by Meta Platforms, Inc. (change 17): the epilogue's row factor, and on PDL launches its biases as L1
    #     prefetches, issued before the accumulator wait.
    #   Modified by Meta Platforms, Inc. (change 21): the packed gate in conv2's launch -- the gate's sigmoid tile as a
    #     second TMA operand beside each A tile, four transform warps gating A in shared memory before the MMA (gated),
    #     conv1's epilogue storing the gates' sigmoids in place (gate_sig), the schedule walked in row chunks.
    #   Modified by Meta Platforms, Inc. (change 23): the same for float32 operands (TF32 MMAs) -- A loaded as plain
    #     float32 when gated, the transform computing the deterministic gate's values and rounding them to TF32
    #     (_xform_gate32, _xform_silu32), conv1's float32 epilogue storing the sigmoids on its staged sub-tile
    #     (_xform_sig32, _tri_sigmoid); the sigmoid block mapping parameterized by the k-block width.
    #   Modified by Meta Platforms, Inc. (change 24): a tile's biases staged in shared memory by the epilogue warps
    #     before the accumulator wait (sBias), in place of change 17's L1 prefetch and the sub-tiles' global loads; eight
    #     problem slots (four before).
    """
    This file adapts Apache-2.0 code from QuACK; the provenance header above keeps
    the upstream copyright notices verbatim. Modifications Copyright (c) Meta
    Platforms, Inc. and affiliates.

    This file is licensed under the Apache License, Version 2.0
    (licenses/LICENSE.quack), not the MIT license that covers the rest of fairchem.

    The SO(2) convolutions' GEMM triples (conv1 and conv2 of every block, forward and dgrad) as one grouped tcgen05
    launch: D_g = A_g @ B_g^T (+ bias_g) for the three GEMMs m = 0, 1, 2, which share the edge rows, in one persistent,
    warp-specialized kernel (CuTe DSL) instead of three cuBLAS calls.

    Bit for bit cuBLAS's: every output is a chain of kind::tf32 MMAs over the k-blocks in order from a zero accumulator
    (a k-ordered MMA chain has the library GEMM's bits), the bias added once in the epilogue, which is what cuBLAS's
    unsplit TF32 kernels compute on this GB300. All twelve of these GEMM families are in that class from 16 rows up
    (conv1's m = 2 GEMM splits K at 2 .. 15 rows; 15 and 16 are ladder rungs, so P >= 16 means E >= 16), and the grouped
    launch is bitwise equal to cuBLAS at every rung 16 .. 40,960, both tile widths, all twelve GEMMs.

    Where it pays: cuBLAS's fixed cost a call at small row counts; one launch fills the GPU with the three problems'
    tiles. so2_grouped.json lists the rungs where it beats the three calls; above ~15k-30k rows, depending on the
    triple, cuBLAS is faster and runs.
    """



    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    import torch
    from cutlass import Float16, Float32, Int32
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass._mlir_helpers import math as mlir_math
    from cutlass.utils import LayoutEnum

    PDL = False  # True: every grouped launch asks for programmatic dependent launch
    # Otherwise launches of up to this many rows ask for it: the attribute, and the TMA warp's griddepcontrol.wait before
    # its first load. None: never. Larger launches lose by it: their CTAs are placed while a streaming predecessor still
    # holds the SMs.
    PDL_MAX_ROWS = 12000
    # ... and up to this many in the fast variant, once the launches trigger their dependents at their epilogue's end
    # (TRIGGER_END, below). The deterministic variant's TF32 launches stream twice the bytes and its successors run
    # longer, so it keeps PDL_MAX_ROWS.
    PDL_MAX_ROWS_FAST = 65536


    def pdl_rows(rows: int) -> bool:
        """Whether a grouped launch of this many rows asks for programmatic dependent launch (both launch forms)."""
        if PDL_MAX_ROWS is None:
            return False
        return rows <= (PDL_MAX_ROWS if torch.are_deterministic_algorithms_enabled() else PDL_MAX_ROWS_FAST)
    # (both variants, bit-preserving) A PDL launch lets its dependents launch once each CTA has issued its last tile's
    # stores (griddepcontrol.launch_dependents in the epilogue warps after the tile loop): the next kernel's launch and
    # pre-wait prologue overlap this grid's store drain and teardown instead of following them, and it still waits
    # (griddepcontrol.wait) for this grid's completion and flush. An earlier trigger (after the TMA warp's wait, or once
    # the MMAs are issued) would put the successor's CTAs on this grid's SMs for its whole epilogue; here every CTA's work
    # is done. Only PDL launches trigger: a multi-tile CTA's successor arriving while the grid's other CTAs still stream
    # costs more than its launch latency.
    TRIGGER_END = True

    BM = 128
    EPI_N = 32
    TMA_WARP, MMA_WARP = 0, 1
    EPI_WARPS = (2, 3, 4, 5)
    THREADS = 32 * 6
    # The fast variant's packed gate inside conv2's GEMM (packed_gate.fused, from packed_gate.FUSED_FROM padded edges):
    # conv1's launch stores its gates' sigmoids (float16) in place of the gates (gate_sig), conv2's launch takes the gate's
    # inputs and four transform warps gate each A stage in shared memory before the MMA reads it (gated; m = 0's scalars
    # through SiLU), and packed_gate_bwd_half reads the stored sigmoids: the gated operands are never written to memory
    # and read back. Each row tile reads its sigmoid tiles several times (a gate block serves m = 0 once, m = 1 twice,
    # m = 2 twice, for each column tile), from L2 at best; the row chunks (PG_CHUNK) keep them there.
    # the gated launch's transform warps: they gate each A stage in shared memory before the MMA reads it
    XFORM_WARPS = (6, 7, 8, 9)
    GATES = 256  # the packed gate's two gate blocks (2C): the sigmoid tensor's columns
    LOG2E = 1.4426950408889634
    # the gated launch's row chunk (row tiles) from PG_CHUNK_FROM row tiles: its sigmoid rows read from DRAM once rather
    # than once a problem. Below PG_CHUNK_FROM row tiles the unchunked order is faster.
    PG_CHUNK = 64
    PG_CHUNK_FROM = 1024


    @cute.jit
    def _sigmoid(x: Float32) -> Float32:
        """1 / (1 + 2^(-x log2 e)) on ex2.approx and rcp.approx: a value rounded to float16 after (the
        gates g1's epilogue stores, the scalars the transform's SiLU multiplies), where the approximations' ~1e-7 relative
        is below float16's half unit (2.4e-4) but at a rounding boundary."""
        return mlir_math.rcp(cute.math.exp2(x * (-LOG2E), fastmath=True) + 1.0, approx=True, ftz=True)


    def _chunk(addr):
        """Eight float16 at a 16-byte aligned shared-memory address."""
        return cute.make_tensor(cute.make_ptr(Float16, addr, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8))


    @cute.jit
    def _xform_gate(pa: Int32, ps: Int32, xt: Int32, chunks: cutlass.Constexpr, nth: cutlass.Constexpr):
        """A stage's A tile times its sigmoid tile, in place: the float16 product rounded once (the exact
        float32 product of two float16 values, rounded to float16, as packed_gate_half's store of value * gate does)."""
        for j in cutlass.range_constexpr(chunks // nth):
            q = (xt + nth * j) * 16
            va = _chunk(pa + q)
            va.store(va.load() * _chunk(ps + q).load())


    @cute.jit
    def _xform_silu(pa: Int32, xt: Int32, chunks: cutlass.Constexpr, nth: cutlass.Constexpr):
        """A stage's A tile (m = 0's scalars) through SiLU, in place: x sigmoid(x) in float32, then float16."""
        for j in cutlass.range_constexpr(chunks // nth):
            va = _chunk(pa + (xt + nth * j) * 16)
            xv = cute.make_rmem_tensor((8,), Float32)
            xv.store(va.load().to(Float32))
            for e in cutlass.range_constexpr(8):
                xv[e] = xv[e] * _sigmoid(xv[e])
            va.store(xv.load().to(Float16))


    # The deterministic variant's gate in the same place: TF32 launches (float32 operands) whose transform
    # computes native/packed_gate.cu's packed_gate_det values exactly -- its sigmoid's PTX (tri_sigmoid: ex2.approx.f32,
    # div.full.f32), one mul.rn a gated value -- and rounds each to the TF32 operand the plain launch's TMA load makes
    # (TF32_RND), so the MMAs multiply what they would have multiplied had packed_gate_det run first: cuBLAS's bits.
    # conv1's launch stores the gates' float32 sigmoids in place of the gates (packed_gate_det's own values: the same
    # float32 inputs, the same instructions), and packed_gate_bwd_det<true> reads them.
    TF32_RND = "rn"


    @dsl_user_op
    def _tri_sigmoid(x: Float32, *, loc=None, ip=None) -> Float32:
        """packed_gate_det's tri_sigmoid, 1 / (1 + ex2.approx.f32((0 - x) * log2 e)) by div.full.f32, as the
        same function in cheaper instructions: d = 1 + e >= 1, so ex2's subnormal path can only change e below 2^-126,
        which 1 + e absorbs, and div.full.f32(1, d) is one MUFU.RCP of d -- of d / 4, times 1 / 4, past 2^126 (its scaled
        branch) -- which is 0.25 rcp(0.25 d) at every d, MUFU.RCP commuting with the power-of-two scaling while input and
        output stay normal. Bitwise over all 2^32 float32 inputs, NaNs included, and so is x * sigmoid(x). No predicates:
        the literal spelling (div.full's range checks beside ex2's subnormal one) slows conv1's launch."""
        return Float32(llvm.inline_asm(
            T.f32(), [Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 t, e, d, q;\n\tsub.rn.f32 t, 0f00000000, $1;\n\tmul.rn.f32 t, t, 0f3FB8AA3B;\n\t"
            "ex2.approx.ftz.f32 e, t;\n\tadd.rn.f32 d, e, 0f3F800000;\n\tmul.rn.f32 d, d, 0f3E800000;\n\t"
            "rcp.approx.ftz.f32 q, d;\n\tmul.rn.f32 $0, q, 0f3E800000;\n\t}",
            "=f,f", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


    @dsl_user_op
    def _gate_tf32(a: Float32, s: Float32, *, loc=None, ip=None) -> Float32:
        """a * s (mul.rn: packed_gate_det's pg_mul4) rounded to TF32 as the plain launch's TMA load rounds."""
        return Float32(llvm.inline_asm(
            T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(s).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 p;\n\t.reg .b32 u;\n\tmul.rn.f32 p, $1, $2;\n\tcvt." + TF32_RND + ".tf32.f32 u, p;\n\t"
            "mov.b32 $0, u;\n\t}",
            "=f,f,f", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


    @dsl_user_op
    def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        """a * b rounded once, never contracted into an fma (mul.rn.f32)."""
        return Float32(llvm.inline_asm(
            T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT))


    @dsl_user_op
    def _add_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        """a + b rounded once (add.rn.f32)."""
        return Float32(llvm.inline_asm(
            T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;", "=f,f,f", has_side_effects=False, is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT))


    def _chunk32(addr):
        """Four float32 at a 16-byte aligned shared-memory address."""
        return cute.make_tensor(cute.make_ptr(Float32, addr, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(4))


    @cute.jit
    def _xform_gate32(pa: Int32, ps: Int32, xt: Int32, chunks: cutlass.Constexpr, nth: cutlass.Constexpr):
        """A stage's float32 A tile times its float32 sigmoid tile, in place, each product rounded to TF32."""
        for j in cutlass.range_constexpr(chunks // nth):
            q = (xt + nth * j) * 16
            va = _chunk32(pa + q)
            a = va.load()
            s = _chunk32(ps + q).load()
            r = cute.make_rmem_tensor((4,), Float32)
            for e in cutlass.range_constexpr(4):
                r[e] = _gate_tf32(a[e], s[e])
            va.store(r.load())


    @cute.jit
    def _xform_silu32(pa: Int32, xt: Int32, chunks: cutlass.Constexpr, nth: cutlass.Constexpr):
        """A stage's float32 A tile (m = 0's scalars) through packed_gate_det's SiLU, s * tri_sigmoid(s),
        in place, rounded to TF32."""
        for j in cutlass.range_constexpr(chunks // nth):
            va = _chunk32(pa + (xt + nth * j) * 16)
            a = va.load()
            r = cute.make_rmem_tensor((4,), Float32)
            for e in cutlass.range_constexpr(4):
                r[e] = _gate_tf32(a[e], _tri_sigmoid(a[e]))
            va.store(r.load())


    @cute.jit
    def _xform_sig32(pa: Int32, xt: Int32, chunks: cutlass.Constexpr, nth: cutlass.Constexpr):
        """A staged float32 epilogue sub-tile's values replaced by their sigmoids (_tri_sigmoid), in place."""
        for j in cutlass.range_constexpr(chunks // nth):
            va = _chunk32(pa + (xt + nth * j) * 16)
            a = va.load()
            r = cute.make_rmem_tensor((4,), Float32)
            for e in cutlass.range_constexpr(4):
                r[e] = _tri_sigmoid(a[e])
            va.store(r.load())


    def _gate_block(g, k, nb):
        """The sigmoid tensor's column block (bk wide; nb = C / bk of them a gate) that gates problem g's k-th
        A block in the packed gate's layout (native/packed_gate.cu): m = 0's scalars (k < nb, SiLU: the block loaded is
        unused), value0 by gate0, value1 by gate1; m = 1's four row blocks by gate0, gate1, gate0, gate1; m = 2's two by
        gate1. (nb 2 for float16's 64-column k-blocks, 4 for float32's 32.)"""
        if g == 0:
            return cutlass.max(k - nb, 0)
        if g == 1:
            return k % (2 * nb)
        return nb + k % nb


    def _snake(k, bid, nblk):
        """The global tile of CTA bid's k-th in snake order: rounds of nblk tiles, every other round walked
        backwards, so a CTA whose first tile was one of the longest (problems run longest K first) takes one of the
        shortest of the next round -- each tile still computed whole by one CTA, k-blocks in order: the same bits."""
        return k * nblk + bid + (k % 2) * (nblk - 1 - 2 * bid)


    def _first(snake, off, bid, nblk):
        """(the global tile, its index kt in this CTA's order) of this CTA's first tile at or past off: snake order, or
        round robin (kt then a loop invariant)."""
        if snake:
            kt = off // nblk
            kt = kt + (off - _snake(kt, bid, nblk) + nblk - 1) // nblk
            return _snake(kt, bid, nblk), kt
        return off + (bid - off % nblk + nblk) % nblk, off


    def _next(snake, t, kt, nblk, bid):
        """The CTA's next tile after (t, kt)."""
        if snake:
            return _snake(kt + 1, bid, nblk), kt + 1
        return t + nblk, kt


    _snakes = {}


    def snake_pays(rows: int, ks, ns, bn: int, bk: int, grid: int = 152) -> int:
        """1 where the snake order gives the CTA with the most k-blocks fewer than round robin does, for TF32
        launches (bk 32) only: those gain from it, the float16 launches do not. It is a compile-time choice of the
        executable (_Grouped's snake): as a runtime argument it slowed the float16 launches even where it was 0."""
        key = (rows, tuple(ks), tuple(ns), bn, bk, grid)
        hit = _snakes.get(key)
        if hit is None:
            tiles = []
            for g in sorted(range(len(ks)), key=lambda g: -ks[g]):
                tiles += [ks[g] // bk] * (((rows + BM - 1) // BM) * ((ns[g] + bn - 1) // bn))
            nb = min(grid, len(tiles))
            rr, sn = [0] * nb, [0] * nb
            for t, kb in enumerate(tiles):
                rr[t % nb] += kb
                j, c = divmod(t, nb)
                sn[c if j % 2 == 0 else nb - 1 - c] += kb
            hit = _snakes[key] = int(bk == 32 and max(sn) < max(rr))
        return hit


    class _Grouped:
        """D_g[M, N_g] = A_g[M, K_g] @ B_g[N_g, K_g]^T (+ bias_g) for G = 1 .. 8 problems g: K-major operands, float16
        (FP16 MMA) or float32 (TF32 MMA, kind::tf32 on the float32 bits as cuBLAS's TF32 kernels feed it), D float16
        or float32. Eight problem slots; with G < 8 the rest repeat the last problem's tensors and
        have no tiles."""

        def __init__(self, ks, ns, bn=128, stages=6, acc_stages=2, epi_stages=2, grid=152, ab=Float16, dt=Float16,
                     biases=(False,) * 8, rowscale=False, epi_n=EPI_N, pdl=PDL, snake=False,
                     gated=False, chunk=0, gate_sig=False, pairs=False):
            # 128-byte k-blocks; bn 128: 6 stages of 32 KB; bn 256: 4 of 48 KB (+ the epilogue tile, under 227 KB)
            self.G = len(ks)
            assert 1 <= self.G <= 8 and len(ns) == self.G
            self.ab, self.dt, self.biases, self.rowscale = ab, dt, tuple(biases[:self.G]), rowscale
            self.pdl = pdl
            # pairs: problems 2p and 2p + 1 (the same rows, K, N and column tiles; rowscale 4's factors,
            # no biases) as one unit -- a CTA computes both tiles of a unit's row tile, each its own k-ordered MMA chain
            # into its own accumulator stage (four stages: two units in flight), and the epilogue stores
            # fl(fl(acc_2p c_2p[r]) + fl(acc_2p+1 c_2p+1[r])) into problem 2p's D alone: the radial's fc3 dgrad halves
            # (sources, targets) summed as radial_table_bwd sums its two stores, with half the stores and half the reads
            self.pairs = pairs
            if pairs:
                assert self.G % 2 == 0 and rowscale == 4 and not gated and not gate_sig and not any(self.biases)
                assert all(ks[2 * p] == ks[2 * p + 1] and ns[2 * p] == ns[2 * p + 1] for p in range(self.G // 2))
                acc_stages = 4
            self.snake = snake  # the snake schedule (_snake) instead of round robin
            # gate_sig: problem 0's first GATES output columns stored as their sigmoids (float16) in place of
            # the values (conv1's: the packed gate's gates); gated: the three problems' A operands are the packed gate's
            # inputs, gated on their way to the MMA from the sigmoid tensor (_gate_block) by the transform warps (conv2's)
            self.gated, self.gate_sig = gated, gate_sig
            # or float32 throughout: the deterministic variant's TF32 launches, float32 sigmoids
            assert not gate_sig or (ab is dt and ns[0] >= GATES and not rowscale)
            # every role walks the schedule in chunks of this many row tiles, each chunk problem by problem: the gated
            # launch's sigmoid rows stay in L2 across its three problems (one chunk otherwise: problem by problem)
            self.chunk = chunk if chunk else 1 << 30
            assert not gated or (tuple(ks) == (384, 512, 256) and not rowscale)
            self.threads = THREADS + (32 * len(XFORM_WARPS) if gated else 0)
            self.bk = 128 // (ab.width // 8)
            self.nb = (GATES // 2) // self.bk  # k-blocks a gate's columns span: 2 float16, 4 float32
            self.epi_n = epi_n
            assert all(k % self.bk == 0 for k in ks) and all(n % epi_n == 0 for n in ns)
            self.ks, self.ns, self.bn = tuple(ks), tuple(ns), bn
            self.nts = tuple((n + bn - 1) // bn for n in ns)  # a last partial tile: TMA zero-fills B's rows, clips D's
            self.stages, self.acc_stages, self.epi_stages, self.max_grid = stages, acc_stages, epi_stages, grid
            self.order = tuple(sorted(range(self.G), key=lambda g: -ks[g]))
            self.tma_type = cutlass.TFloat32 if ab is Float32 else None
            self.tmem_cols = 32
            while self.tmem_cols < bn * acc_stages:
                self.tmem_cols *= 2

        @cute.jit
        def __call__(self, a0: cute.Tensor, b0: cute.Tensor, d0: cute.Tensor, c0: cute.Tensor,
                     a1: cute.Tensor, b1: cute.Tensor, d1: cute.Tensor, c1: cute.Tensor,
                     a2: cute.Tensor, b2: cute.Tensor, d2: cute.Tensor, c2: cute.Tensor,
                     a3: cute.Tensor, b3: cute.Tensor, d3: cute.Tensor, c3: cute.Tensor,
                     a4: cute.Tensor, b4: cute.Tensor, d4: cute.Tensor, c4: cute.Tensor,
                     a5: cute.Tensor, b5: cute.Tensor, d5: cute.Tensor, c5: cute.Tensor,
                     a6: cute.Tensor, b6: cute.Tensor, d6: cute.Tensor, c6: cute.Tensor,
                     a7: cute.Tensor, b7: cute.Tensor, d7: cute.Tensor, c7: cute.Tensor, rs: cute.Tensor,
                     sg: cute.Tensor, stream):
            """Slot g: A, B, D and the bias c (read only where biases[g]); rs: every problem's output row r scaled by
            rs[r] (rowscale 1), or problem g's by rs[g M + r] (rowscale 2), or every output by rs[0] (rowscale 3); not
            read where rowscale is 0 or 4. Rowscale 4: problem g's row r by c_g[r], the slot's bias tensor
            carrying its factors (no problem has a bias then). sg: the sigmoids [M, GATES] float16 a gated
            launch reads (any row stride); unread otherwise."""
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.ab, self.ab, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, Float32,
                tcgen05.CtaGroup.ONE, (BM, self.bn))
            mma_tiler = (BM, self.bn, self.bk)
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, self.ab, self.stages)
            b_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, self.ab, self.stages)
            epi_tile = (BM, self.epi_n)
            epi_layout = sm100_utils.make_smem_layout_epi(self.dt, LayoutEnum.ROW_MAJOR, epi_tile, self.epi_stages)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            b_one = cute.slice_(b_layout, (None, None, None, 0))
            epi_one = cute.slice_(epi_layout, (None, None, 0))
            cluster_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
            op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            st = cpasync.CopyBulkTensorTileS2GOp()
            atoms = []
            # a gated TF32 launch loads A as plain float32 (the transform multiplies the unrounded values,
            # then rounds the product to TF32 as this load would have rounded packed_gate_det's output)
            a_type = None if self.gated else self.tma_type
            for a, b, d in ((a0, b0, d0), (a1, b1, d1), (a2, b2, d2), (a3, b3, d3), (a4, b4, d4), (a5, b5, d5), (a6, b6, d6), (a7, b7, d7)):
                ta, ga = cute.nvgpu.make_tiled_tma_atom_A(op, a, a_one, mma_tiler, tiled_mma, cluster_vmnk.shape,
                                                          internal_type=a_type)
                tb, gb = cute.nvgpu.make_tiled_tma_atom_B(op, b, b_one, mma_tiler, tiled_mma, cluster_vmnk.shape,
                                                          internal_type=self.tma_type)
                td, gd = cpasync.make_tiled_tma_atom(st, d, epi_one, epi_tile)
                atoms += [ta, ga, tb, gb, td, gd]
            tx = cute.size_in_bytes(self.ab, a_one) + cute.size_in_bytes(self.ab, b_one)
            # the sigmoid tensor's atom: loaded as a second A tile a stage (the same box and shared-memory
            # layout as A's, so the transform pairs their elements by offset alone)
            tsg, gsg = atoms[4], atoms[5]  # unused (and untouched) without gated
            if cutlass.const_expr(self.gated):
                tsg, gsg = cute.nvgpu.make_tiled_tma_atom_A(op, sg, a_one, mma_tiler, tiled_mma, cluster_vmnk.shape)
                tx = tx + cute.size_in_bytes(self.ab, a_one)
            m_tiles = cute.ceil_div(d0.shape[0], BM)
            total = m_tiles * (sum(self.nts[0::2]) if self.pairs else sum(self.nts))  # pairs: one tile a unit's pair
            grid = cutlass.min(total, self.max_grid)
            self.kernel(tiled_mma, *atoms, c0, c1, c2, c3, c4, c5, c6, c7, rs, tsg, gsg, a_layout, b_layout,
                        epi_layout, cluster_vmnk, tx).launch(grid=(grid, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.pdl)

        @cute.kernel
        def kernel(self, tiled_mma: cute.TiledMma,
                   ta0: cute.CopyAtom, ga0: cute.Tensor, tb0: cute.CopyAtom, gb0: cute.Tensor, td0: cute.CopyAtom,
                   gd0: cute.Tensor,
                   ta1: cute.CopyAtom, ga1: cute.Tensor, tb1: cute.CopyAtom, gb1: cute.Tensor, td1: cute.CopyAtom,
                   gd1: cute.Tensor,
                   ta2: cute.CopyAtom, ga2: cute.Tensor, tb2: cute.CopyAtom, gb2: cute.Tensor, td2: cute.CopyAtom,
                   gd2: cute.Tensor,
                   ta3: cute.CopyAtom, ga3: cute.Tensor, tb3: cute.CopyAtom, gb3: cute.Tensor, td3: cute.CopyAtom,
                   gd3: cute.Tensor,
                   ta4: cute.CopyAtom, ga4: cute.Tensor, tb4: cute.CopyAtom, gb4: cute.Tensor, td4: cute.CopyAtom,
                   gd4: cute.Tensor,
                   ta5: cute.CopyAtom, ga5: cute.Tensor, tb5: cute.CopyAtom, gb5: cute.Tensor, td5: cute.CopyAtom,
                   gd5: cute.Tensor,
                   ta6: cute.CopyAtom, ga6: cute.Tensor, tb6: cute.CopyAtom, gb6: cute.Tensor, td6: cute.CopyAtom,
                   gd6: cute.Tensor,
                   ta7: cute.CopyAtom, ga7: cute.Tensor, tb7: cute.CopyAtom, gb7: cute.Tensor, td7: cute.CopyAtom,
                   gd7: cute.Tensor,
                   c0: cute.Tensor, c1: cute.Tensor, c2: cute.Tensor, c3: cute.Tensor, c4: cute.Tensor, c5: cute.Tensor, c6: cute.Tensor, c7: cute.Tensor, rs: cute.Tensor,
                   tsg: cute.CopyAtom, gsg: cute.Tensor,
                   a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout, epi_layout: cute.ComposedLayout,
                   cluster_vmnk: cute.Layout, tx: cutlass.Constexpr):
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            nblk = cute.arch.grid_dim()[0]
            probs = ((ta0, ga0, tb0, gb0, td0, gd0, c0),
                     (ta1, ga1, tb1, gb1, td1, gd1, c1),
                     (ta2, ga2, tb2, gb2, td2, gd2, c2),
                     (ta3, ga3, tb3, gb3, td3, gd3, c3),
                     (ta4, ga4, tb4, gb4, td4, gd4, c4),
                     (ta5, ga5, tb5, gb5, td5, gd5, c5),
                     (ta6, ga6, tb6, gb6, td6, gd6, c6),
                     (ta7, ga7, tb7, gb7, td7, gd7, c7))
            if warp == TMA_WARP:
                for g in cutlass.range_constexpr(self.G):
                    for t in (probs[g][0], probs[g][2], probs[g][4]):
                        cpasync.prefetch_descriptor(t)
                if cutlass.const_expr(self.gated):
                    cpasync.prefetch_descriptor(tsg)

            smem = cutlass.utils.SmemAllocator()
            ab_bars = smem.allocate_array(cutlass.Int64, 2 * self.stages, byte_alignment=8)
            acc_bars = smem.allocate_array(cutlass.Int64, 2 * self.acc_stages, byte_alignment=8)
            tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=8)
            sA = smem.allocate_tensor(self.ab, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sB = smem.allocate_tensor(self.ab, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
            sD = smem.allocate_tensor(self.dt, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            # a column tile's biases, staged by the epilogue warps before they wait for its accumulator
            sBias = smem.allocate_array(Float32, self.bn, byte_alignment=16) if any(self.biases) else None
            if cutlass.const_expr(self.gated):
                # a stage's sigmoids, A's layout; a barrier a stage the transform warps arrive on once its A
                # tile is gated (the MMA waits there instead of on the TMA's)
                sS = smem.allocate_tensor(self.ab, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
                sS_one = cute.slice_(a_layout, (None, None, None, 0))
                x_bars = smem.allocate_array(cutlass.Int64, self.stages, byte_alignment=8)
                if tidx == 0:
                    for s in cutlass.range_constexpr(self.stages):
                        cute.arch.mbarrier_init(x_bars + s, 32 * len(XFORM_WARPS))

            ab = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), tx_count=tx, barrier_storage=ab_bars,
                cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            accp = pipeline.PipelineUmmaAsync.create(
                num_stages=self.acc_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(EPI_WARPS)),
                barrier_storage=acc_bars, cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            tmem = cutlass.utils.TmemAllocator(
                tmem_holder, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (1 + len(EPI_WARPS))),
                allocator_warp_id=EPI_WARPS[0])
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * len(EPI_WARPS))
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((BM, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            thr_mma = tiled_mma.get_slice(0)
            m_tiles = cute.ceil_div(gd0.shape[0], BM)

            # every role walks the same schedule: problem by problem (longest K first), this CTA's tiles of each (in
            # snake order or round robin: _snake), numbered column tile fastest: a row tile's column tiles run on
            # consecutive CTAs at once, so past L2 its A tile comes from DRAM once, not once a column tile. Each tile is
            # still computed whole by one CTA, k-blocks in order: the same bits.
            if warp == TMA_WARP:
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()  # the previous kernel's writes (A) are visible past here
                ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                off = Int32(0)
                if cutlass.const_expr(self.pairs):
                    # a unit's two problems' k-blocks back to back, the same row tile
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for p in cutlass.range_constexpr(self.G // 2):
                            cnt = rows * self.nts[2 * p]
                            t, kt = _first(self.snake, off, bid, nblk)
                            while t < off + cnt:
                                r = t - off
                                mt, nt = ch0 + r // self.nts[2 * p], r % self.nts[2 * p]
                                for h in cutlass.range_constexpr(2):
                                    ta, ga, tb, gb, td, gd, bias = probs[2 * p + h]
                                    gA = cute.local_tile(ga, (BM, self.bk), (mt, None))
                                    gB = cute.local_tile(gb, (self.bn, self.bk), (nt, None))
                                    tAsA, tAgA = cpasync.tma_partition(ta, 0, cute.make_layout(1),
                                                                       cute.group_modes(sA, 0, 3),
                                                                       cute.group_modes(thr_mma.partition_A(gA), 0, 3))
                                    tBsB, tBgB = cpasync.tma_partition(tb, 0, cute.make_layout(1),
                                                                       cute.group_modes(sB, 0, 3),
                                                                       cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                                    for k in cutlass.range(self.ks[2 * p + h] // self.bk, unroll=1):
                                        ab.producer_acquire(ps)
                                        bar = ab.producer_get_barrier(ps)
                                        cute.copy(ta, tAgA[(None, k)], tAsA[(None, ps.index)], tma_bar_ptr=bar)
                                        cute.copy(tb, tBgB[(None, k)], tBsB[(None, ps.index)], tma_bar_ptr=bar)
                                        ab.producer_commit(ps)
                                        ps.advance()
                                t, kt = _next(self.snake, t, kt, nblk, bid)
                            off = off + cnt
                else:
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):  # row chunks
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for i in cutlass.range_constexpr(self.G):
                            g = self.order[i]
                            ta, ga, tb, gb, td, gd, bias = probs[g]
                            cnt = rows * self.nts[g]
                            t, kt = _first(self.snake, off, bid, nblk)  # snake order or round robin
                            while t < off + cnt:
                                r = t - off
                                mt, nt = ch0 + r // self.nts[g], r % self.nts[g]  # column tile fastest (see the schedule note)
                                gA = cute.local_tile(ga, (BM, self.bk), (mt, None))
                                gB = cute.local_tile(gb, (self.bn, self.bk), (nt, None))
                                tAsA, tAgA = cpasync.tma_partition(ta, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                                                   cute.group_modes(thr_mma.partition_A(gA), 0, 3))
                                tBsB, tBgB = cpasync.tma_partition(tb, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                                   cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                                if cutlass.const_expr(self.gated):
                                    gS = cute.local_tile(gsg, (BM, self.bk), (mt, None))
                                    tSsS, tSgS = cpasync.tma_partition(tsg, 0, cute.make_layout(1), cute.group_modes(sS, 0, 3),
                                                                       cute.group_modes(thr_mma.partition_A(gS), 0, 3))
                                for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                                    if cutlass.const_expr(self.gated and g == 0):
                                        # m = 0's scalar blocks go through SiLU: no sigmoid tile for them
                                        if k < self.nb:
                                            ab.producer_acquire(ps, expected_tx=tx - cute.size_in_bytes(self.ab, sS_one))
                                        else:
                                            ab.producer_acquire(ps)
                                    else:
                                        ab.producer_acquire(ps)
                                    bar = ab.producer_get_barrier(ps)
                                    cute.copy(ta, tAgA[(None, k)], tAsA[(None, ps.index)], tma_bar_ptr=bar)
                                    cute.copy(tb, tBgB[(None, k)], tBsB[(None, ps.index)], tma_bar_ptr=bar)
                                    if cutlass.const_expr(self.gated and g == 0):
                                        if k >= self.nb:
                                            cute.copy(tsg, tSgS[(None, _gate_block(g, k, self.nb))], tSsS[(None, ps.index)],
                                                      tma_bar_ptr=bar)
                                    elif cutlass.const_expr(self.gated):
                                        cute.copy(tsg, tSgS[(None, _gate_block(g, k, self.nb))], tSsS[(None, ps.index)],
                                                  tma_bar_ptr=bar)
                                    ab.producer_commit(ps)
                                    ps.advance()
                                t, kt = _next(self.snake, t, kt, nblk, bid)
                            off = off + cnt
                ab.producer_tail(ps)

            if warp == MMA_WARP:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                aps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                off = Int32(0)
                if cutlass.const_expr(self.pairs):
                    # each problem of a unit its own accumulator stage, its own chain from zero
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for p in cutlass.range_constexpr(self.G // 2):
                            cnt = rows * self.nts[2 * p]
                            t, kt = _first(self.snake, off, bid, nblk)
                            while t < off + cnt:
                                for h in cutlass.range_constexpr(2):
                                    accp.producer_acquire(aps)
                                    acc = tCtAcc[(None, None, None, aps.index)]
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                    for k in cutlass.range(self.ks[2 * p + h] // self.bk, unroll=1):
                                        ab.consumer_wait(cs)
                                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                            crd = (None, None, kb, cs.index)
                                            cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        ab.consumer_release(cs)
                                        cs.advance()
                                    accp.producer_commit(aps)
                                    aps.advance()
                                t, kt = _next(self.snake, t, kt, nblk, bid)
                            off = off + cnt
                else:
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):  # row chunks
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for i in cutlass.range_constexpr(self.G):
                            g = self.order[i]
                            cnt = rows * self.nts[g]
                            t, kt = _first(self.snake, off, bid, nblk)  # snake order or round robin
                            while t < off + cnt:
                                accp.producer_acquire(aps)
                                acc = tCtAcc[(None, None, None, aps.index)]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                                    if cutlass.const_expr(self.gated):
                                        cute.arch.mbarrier_wait(x_bars + cs.index, cs.phase)  # gated, not just loaded
                                    else:
                                        ab.consumer_wait(cs)
                                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                        crd = (None, None, kb, cs.index)
                                        cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    ab.consumer_release(cs)
                                    cs.advance()
                                accp.producer_commit(aps)
                                aps.advance()
                                t, kt = _next(self.snake, t, kt, nblk, bid)
                            off = off + cnt
                accp.producer_tail(aps)

            if cutlass.const_expr(self.gated):
                if warp >= XFORM_WARPS[0]:
                    # the packed gate on its way to the MMA: each stage's A tile (the gate's inputs) times
                    # its sigmoid tile, or m = 0's scalars times their own sigmoids (SiLU), in place, as float16 --
                    # native/packed_gate.cu's outputs, whose gates were float32 there and are float16 here (one more
                    # rounding: the fast variant only). The two tiles share a box and a shared-memory layout, so element
                    # pairs are offset pairs: a thread takes 16-byte chunks xt, xt + 128, .. of the stage, the swizzle
                    # irrelevant. Then the async proxy is fenced in and the stage's gated barrier arrived on.
                    xt = tidx - 32 * XFORM_WARPS[0]
                    chunks = cute.size_in_bytes(self.ab, cute.slice_(a_layout, (None, None, None, 0))) // 16
                    xs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                    off = Int32(0)
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):  # row chunks
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for i in cutlass.range_constexpr(self.G):
                            g = self.order[i]
                            cnt = rows * self.nts[g]
                            t, kt = _first(self.snake, off, bid, nblk)
                            while t < off + cnt:
                                for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                                    ab.consumer_wait(xs)
                                    pa = sA[(None, None, None, xs.index)].iterator.toint()
                                    ps_ = sS[(None, None, None, xs.index)].iterator.toint()
                                    if cutlass.const_expr(self.ab is Float32):  # packed_gate_det's values
                                        if cutlass.const_expr(g == 0):
                                            if k < self.nb:
                                                _xform_silu32(pa, xt, chunks, 32 * len(XFORM_WARPS))
                                            else:
                                                _xform_gate32(pa, ps_, xt, chunks, 32 * len(XFORM_WARPS))
                                        else:
                                            _xform_gate32(pa, ps_, xt, chunks, 32 * len(XFORM_WARPS))
                                    elif cutlass.const_expr(g == 0):
                                        if k < self.nb:
                                            _xform_silu(pa, xt, chunks, 32 * len(XFORM_WARPS))
                                        else:
                                            _xform_gate(pa, ps_, xt, chunks, 32 * len(XFORM_WARPS))
                                    else:
                                        _xform_gate(pa, ps_, xt, chunks, 32 * len(XFORM_WARPS))
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.mbarrier_arrive(x_bars + xs.index)
                                    xs.advance()
                                t, kt = _next(self.snake, t, kt, nblk, bid)
                            off = off + cnt

            if warp >= EPI_WARPS[0] and warp <= EPI_WARPS[-1]:
                tmem.allocate(self.tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tmem.relinquish_alloc_permit()
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                etid = tidx % 128  # warp w may read tensor-memory lanes 32 (w % 4) ..: the rows it holds
                epi_tile = (BM, self.epi_n)
                t2r_atom = sm100_utils.get_tmem_load_op((BM, self.bn, self.bk), LayoutEnum.ROW_MAJOR, self.dt, Float32,
                                                        epi_tile, False)
                tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_tile)
                t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = t2r.get_slice(etid)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_c = thr_t2r.partition_D(cute.flat_divide(cute.make_identity_tensor((BM, self.bn)), epi_tile))
                tTR_rAcc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
                tTR_rAcc_b = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)  # pairs' second
                r2s = cute.make_tiled_copy_D(sm100_utils.get_smem_store_op(LayoutEnum.ROW_MAJOR, self.dt, Float32, t2r),
                                             t2r)
                thr_r2s = r2s.get_slice(etid)
                tRS_sD = thr_r2s.partition_D(sD)
                tRS_rAcc = r2s.retile(tTR_rAcc)
                tRS_rD = cute.make_rmem_tensor(tRS_rAcc.shape, self.dt)
                acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
                m_rows = gd0.shape[0]
                nsub = Int32(0)
                off = Int32(0)
                if cutlass.const_expr(self.pdl and self.rowscale):
                    cute.arch.griddepcontrol_wait()  # the row factors below are read before the accumulator
                if cutlass.const_expr(self.pairs):
                    # both accumulators of a unit, each times its row's factor (exact: a power of two),
                    # added once (mul.rn, add.rn: no contraction) -- the bits of the two stores radial_table_bwd added --
                    # then stored into problem 2p's D by the same sub-tile sequence
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for p in cutlass.range_constexpr(self.G // 2):
                            ta, ga, tb, gb, td, gd, bias = probs[2 * p]
                            bias_b = probs[2 * p + 1][6]
                            cnt = rows * self.nts[2 * p]
                            t, kt = _first(self.snake, off, bid, nblk)
                            while t < off + cnt:
                                r = t - off
                                mt, nt = ch0 + r // self.nts[2 * p], r % self.nts[2 * p]
                                gD_epi = cute.flat_divide(cute.local_tile(gd, (BM, self.bn), (mt, nt)), epi_tile)
                                tDsD, tDgD = cpasync.tma_partition(td, 0, cute.make_layout(1), cute.group_modes(sD, 0, 2),
                                                                   cute.group_modes(gD_epi, 0, 2))
                                tc0 = tTR_c[(None, None, None, 0, 0)]
                                row = cutlass.min(mt * BM + tc0[0][0], m_rows - 1)
                                scale = bias[row]
                                scale_b = bias_b[row]
                                accp.consumer_wait(acs)
                                acs_b = acs.clone()
                                acs_b.advance()
                                accp.consumer_wait(acs_b)
                                for j in cutlass.range_constexpr(self.bn // self.epi_n):
                                    live = True
                                    if cutlass.const_expr(self.ns[2 * p] % self.bn != 0):
                                        live = nt * self.bn + j * self.epi_n < self.ns[2 * p]
                                    if live:
                                        cute.copy(t2r, tTR_tAcc[(None, None, None, 0, j, acs.index)], tTR_rAcc)
                                        cute.copy(t2r, tTR_tAcc[(None, None, None, 0, j, acs_b.index)], tTR_rAcc_b)
                                        for e in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                                            tTR_rAcc[e] = _add_rn(_mul_rn(tTR_rAcc[e], scale), _mul_rn(tTR_rAcc_b[e], scale_b))
                                        tRS_rD.store(tRS_rAcc.load().to(self.dt))
                                        buf = nsub % self.epi_stages
                                        if warp == EPI_WARPS[0]:
                                            cute.arch.cp_async_bulk_wait_group(self.epi_stages - 1, read=True)
                                        epi_bar.arrive_and_wait()
                                        cute.copy(r2s, tRS_rD, tRS_sD[(None, None, None, buf)])
                                        cute.arch.fence_view_async_shared()
                                        epi_bar.arrive_and_wait()
                                        if warp == EPI_WARPS[0]:
                                            cute.copy(td, tDsD[(None, buf)], tDgD[(None, 0, j)])
                                            cute.arch.cp_async_bulk_commit_group()
                                        nsub = nsub + 1
                                cute.arch.fence_view_async_tmem_load()
                                accp.consumer_release(acs)
                                accp.consumer_release(acs_b)
                                acs.advance()
                                acs.advance()
                                t, kt = _next(self.snake, t, kt, nblk, bid)
                            off = off + cnt
                else:
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):  # row chunks
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for i in cutlass.range_constexpr(self.G):
                            g = self.order[i]
                            ta, ga, tb, gb, td, gd, bias = probs[g]
                            cnt = rows * self.nts[g]
                            t, kt = _first(self.snake, off, bid, nblk)  # snake order or round robin
                            while t < off + cnt:
                                r = t - off
                                mt, nt = ch0 + r // self.nts[g], r % self.nts[g]
                                gD_epi = cute.flat_divide(cute.local_tile(gd, (BM, self.bn), (mt, nt)), epi_tile)
                                tDsD, tDgD = cpasync.tma_partition(td, 0, cute.make_layout(1), cute.group_modes(sD, 0, 2),
                                                                   cute.group_modes(gD_epi, 0, 2))
                                # what the epilogue reads besides the accumulator is read before waiting for it, so its
                                # latency hides under the tile's mainloop instead of following it: the row's factor, and
                                # the tile's bn biases, loaded into shared memory (a 16-byte load a thread) for the
                                # sub-tiles to read there. The same values, the same arithmetic.
                                if cutlass.const_expr(self.rowscale):
                                    # a thread holds one accumulator row (its tensor-memory lane): that row's factor, once a
                                    # tile (rows past M, clipped on the store, read the last factor)
                                    tc0 = tTR_c[(None, None, None, 0, 0)]
                                    row = cutlass.min(mt * BM + tc0[0][0], m_rows - 1)
                                    if cutlass.const_expr(self.rowscale == 2):
                                        row = row + g * m_rows
                                    if cutlass.const_expr(self.rowscale == 3):
                                        row = 0
                                    if cutlass.const_expr(self.rowscale == 4):
                                        scale = bias[row]
                                    else:
                                        scale = rs[row]
                                if cutlass.const_expr(self.biases[g]):
                                    # the tile's biases into shared memory (no column past N read), then a
                                    # barrier: every reader of the previous tile's has passed its first sub-tile barrier since
                                    vt = ir.VectorType.get([4], Float32.mlir_type)
                                    if etid < self.bn // 4:
                                        bcol = nt * self.bn + 4 * etid
                                        if bcol < self.ns[g]:
                                            cute.arch.store(sBias + 4 * etid, cute.arch.load((bias.iterator + bcol).llvm_ptr, vt))
                                    epi_bar.arrive_and_wait()
                                accp.consumer_wait(acs)
                                for j in cutlass.range_constexpr(self.bn // self.epi_n):
                                    # N is a multiple of epi_n, so a sub-tile is wholly inside N or wholly past it:
                                    # one past it (a partial last column tile's) is skipped -- its store was clipped anyway
                                    live = True
                                    if cutlass.const_expr(self.ns[g] % self.bn != 0):
                                        live = nt * self.bn + j * self.epi_n < self.ns[g]
                                    if live:
                                        cute.copy(t2r, tTR_tAcc[(None, None, None, 0, j, acs.index)], tTR_rAcc)
                                        if cutlass.const_expr(self.rowscale):
                                            # (the row-scaled float16 operand's power of two undone: exact)
                                            for e in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                                                tTR_rAcc[e] = tTR_rAcc[e] * scale
                                        if cutlass.const_expr(self.biases[g]):
                                            # addmm's epilogue: acc + bias, one rounding (alpha = beta = 1). A thread holds one
                                            # row's epi_n consecutive columns from j epi_n (tTR_c), so their biases are epi_n / 4
                                            # spelled 16-byte loads from sBias (the DSL does not merge scalar loads
                                            # into vector ones)
                                            for v in cutlass.range_constexpr(self.epi_n // 4):
                                                bv = cute.arch.load(sBias + (j * self.epi_n + 4 * v), vt)
                                                bl = cutlass.Vector(bv, dtype=Float32).to_elements()
                                                for u in cutlass.range_constexpr(4):
                                                    tTR_rAcc[4 * v + u] = tTR_rAcc[4 * v + u] + bl[u]
                                        tRS_rD.store(tRS_rAcc.load().to(self.dt))
                                        if cutlass.const_expr(self.gate_sig and g == 0 and self.dt is Float16):
                                            # a gate sub-tile: its float16 values' sigmoids, float16, in their
                                            # place -- the gates packed_gate_half computed from the same float16 values,
                                            # rounded once more (conv2's transform and the packed gate's backward read them)
                                            if nt * self.bn + j * self.epi_n < GATES:
                                                for e in cutlass.range_constexpr(cute.size(tRS_rD)):
                                                    tRS_rD[e] = Float16(_sigmoid(Float32(tRS_rD[e])))
                                        buf = nsub % self.epi_stages
                                        if warp == EPI_WARPS[0]:
                                            # the TMA store that last read this smem buffer is done with it
                                            cute.arch.cp_async_bulk_wait_group(self.epi_stages - 1, read=True)
                                        epi_bar.arrive_and_wait()
                                        cute.copy(r2s, tRS_rD, tRS_sD[(None, None, None, buf)])
                                        if cutlass.const_expr(self.gate_sig and g == 0 and self.dt is Float32):
                                            # a gate sub-tile: its float32 values' sigmoids as packed_gate_det
                                            # computes them from the same values, in their place -- on the staged sub-tile, the
                                            # accumulator's registers dead by then (computed in registers beside the
                                            # accumulator, conv1's launch spills)
                                            if nt * self.bn + j * self.epi_n < GATES:
                                                epi_bar.arrive_and_wait()
                                                _xform_sig32(sD[(None, None, buf)].iterator.toint(), etid,
                                                             BM * self.epi_n * 4 // 16, 32 * len(EPI_WARPS))
                                        cute.arch.fence_view_async_shared()
                                        epi_bar.arrive_and_wait()
                                        if warp == EPI_WARPS[0]:
                                            cute.copy(td, tDsD[(None, buf)], tDgD[(None, 0, j)])
                                            cute.arch.cp_async_bulk_commit_group()
                                        nsub = nsub + 1
                                cute.arch.fence_view_async_tmem_load()
                                accp.consumer_release(acs)
                                acs.advance()
                                t, kt = _next(self.snake, t, kt, nblk, bid)
                            off = off + cnt
                if cutlass.const_expr(self.pdl and TRIGGER_END):
                    cute.arch.griddepcontrol_launch_dependents()  # every tile's stores issued (TRIGGER_END)
                if warp == EPI_WARPS[0]:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_bar.arrive_and_wait()
                tmem.free(tmem_ptr)


    _TO_CUTE = {torch.float16: Float16, torch.float32: Float32}
    _compiled = {}  # grouped()'s key -> executable; never cleared: a captured graph launches them
    _dummy = {}
    _TABLE = None


    def table() -> dict[str, dict[int, int]]:
        """so2_grouped.json: group -> {rung P: column tile}."""
        global _TABLE
        if _TABLE is None:
            import json
            from fairchem.core.models.uma.uma_nitro._inference_sm100_tf32 import _resource_dir

            raw = json.loads((_resource_dir() / "so2_grouped.json").read_text())["groups"]
            _TABLE = {g: {int(p): bn for p, bn in t.items()} for g, t in raw.items()}
        return _TABLE


    def transposed(w):
        """w's last two axes swapped, contiguous -- a weight's transpose for a launch computing a @ w (the
        grouped launch computes a @ b^T) -- kept on w (a model constant) from its first eager use; None inside a capture
        before that (the caller then runs its cuBLAS call)."""
        wt = w.__dict__.get("_rg_t")
        if wt is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            wt = w._rg_t = w.transpose(-2, -1).contiguous()
        return wt


    def choice(group: str, rows: int) -> int | None:
        """The column tile the grouped launch uses for this group at this row count, or None for cuBLAS."""
        return table()[group].get(rows)


    _HALF = None


    def choice_half(group: str, rows: int) -> int:
        """The column tile for a group's float16-operand launch (the fast variant's, every row count): 256 from
        so2_grouped.json's "half" threshold for the group, else 128. Decided at the deterministic ladder's rung that holds
        the row count (memory/table.py coarse_rung): the thresholds were measured at those rungs, and the fast variant's
        finer ones keep their coarse rung's tile."""
        global _HALF
        if _HALF is None:
            import json
            from fairchem.core.models.uma.uma_nitro._inference_sm100_tf32 import _resource_dir

            _HALF = json.loads((_resource_dir() / "so2_grouped.json").read_text())["half"]["from"]
        from fairchem.core.models.uma.uma_nitro._inference_sm100_tf32_impl.memory.table import coarse_rung

        return 256 if coarse_rung(rows) >= _HALF.get(group, 40961) else 128


    def _fake(dtype, shape, stride, align=16):
        return cute.runtime.make_fake_tensor(dtype, tuple(shape), stride=tuple(stride), assumed_align=align)


    def grouped(a, b, d, biases=None, bn=128, rowscale=None, per_problem=False, scalar=False, epi_n=EPI_N,
                rowscales=None, gated=None, gate_sig=False, group=None, pairs=False):
        """d[g] = a[g] @ b[g]^T (+ biases[g]) for G = 1 .. 8 problems sharing the row count, one launch on torch's current
        stream; contiguous float32 operands (TF32 MMAs), b[g] the weight [N_g, K_g]; biases[g] float32 [N_g] or None; d
        float32, or float16 (the FP32 result, bias included, rounded to nearest-even once on the store). rowscale: float32
        [M], every problem's output row r multiplied by rowscale[r] before the bias (the fast variant's row-scaled
        float16 gradients: a power of two, exact); per_problem: rowscale is [G, M] contiguous, problem g's row r by
        rowscale[g, r]; scalar: rowscale is [1], every output multiplied by it (a power of two before a float16
        store, from the weights' bound). epi_n: the epilogue's sub-tile width (32; 64 pays where the epilogue is the
        kernel, a short-K GEMM's wide float16 output: the radial's fc3). rowscales (instead of rowscale): one
        float32 [M] vector a problem, problem g's row r by rowscales[g][r] -- per_problem's factors where they are not
        one [G, M] tensor (the radial's fc3 dgrad: each layer's in its own buffer); no biases. A operands may have a
        row stride other than their width (conv2's m = 0 input is conv1's output's last 3C columns).
        gate_sig: problem 0's first GATES outputs stored as their sigmoids (float16) in their place (conv1's
        forward: the packed gate's gates); gated: float16 [M, GATES] sigmoids (conv1's output's gate columns,
        any row stride) -- the three problems' A operands are the packed gate's inputs, gated on their way to the MMA
        (conv2's forward; no packed gate launch). group: the SO(2) triple's group ("g1", "g1b", "g2b"),
        for grouped_gemm2.choice2 -- where it gives a column tile the triple runs as the 2-CTA launch (bitwise this one).
        pairs (with rowscales, no biases): d[2p] = (a[2p] @ b[2p]^T) rowscales[2p] + (a[2p + 1] @
        b[2p + 1]^T) rowscales[2p + 1], each product scaled and rounded, then added once -- d[2p + 1] is not written (pass
        any tensor of its shape): the radial's fc3 dgrad, a layer's source and target halves summed."""
        if gated is not None and bn == 256 and rowscale is None and rowscales is None and not gate_sig:
            from . import grouped_gemm2

            if grouped_gemm2.gated2(a[0].shape[0]):  # the gated launch on 2-CTA tiles, bitwise this one
                grouped_gemm2.grouped2_gated(a, b, d, (biases or (None,))[0], gated, bn=256)
                return
        if group is not None and gated is None and not pairs:
            from . import grouped_gemm2

            bn2 = grouped_gemm2.choice2(group, a[0].shape[0], a[0].dtype == torch.float16)
            if bn2 is not None:
                grouped_gemm2.grouped2(a, b, d, biases=biases, bn=bn2, rowscale=rowscale, per_problem=per_problem,
                                       scalar=scalar, epi_n=epi_n, rowscales=rowscales, gate_sig=gate_sig)
                return
        G = len(a)
        biases = tuple(biases) if biases is not None else (None,) * G
        ct = _TO_CUTE[a[0].dtype]
        dt = _TO_CUTE[d[0].dtype]
        ks = tuple(x.shape[1] for x in a)
        ns = tuple(y.shape[1] for y in d)
        has = tuple(c is not None for c in biases) + (False,) * (8 - G)
        dev = a[0].device
        dummy = _dummy.get(dev)
        if dummy is None:
            dummy = _dummy[dev] = torch.zeros(4, device=dev)
        if rowscales is not None:  # each slot's factors in its bias tensor (rowscale 4)
            assert rowscale is None and not any(has) and len(rowscales) == G
            assert all(r.is_contiguous() and r.dtype == torch.float32 and r.numel() == a[0].shape[0] for r in rowscales)
            biases = tuple(rowscales)
        slots = [(a[g], b[g], d[g], biases[g] if biases[g] is not None else dummy) for g in range(G)]
        while len(slots) < 8:  # the kernel's eight slots: the last problem's tensors again, with no tiles
            slots.append(slots[-1][:3] + (dummy,))
        scaled = 4 if rowscales is not None else (0 if rowscale is None else (3 if scalar else (2 if per_problem else 1)))
        if scaled == 2:
            assert rowscale.is_contiguous() and rowscale.numel() == G * a[0].shape[0]
        pdl = PDL or pdl_rows(a[0].shape[0])
        snake = bool(snake_pays(a[0].shape[0], ks, ns, bn, 128 // (ct.width // 8)))
        assert all(x.stride(1) == 1 for x in a)
        lda = tuple(x.stride(0) for x in a)
        sg = gated
        if sg is not None:  # (float32 sigmoids beside float32 operands)
            assert sg.dtype == a[0].dtype and tuple(sg.shape) == (a[0].shape[0], GATES) and sg.stride(1) == 1
        lds = sg.stride(0) if sg is not None else 0
        chunk = PG_CHUNK if gated is not None and (a[0].shape[0] + BM - 1) // BM >= PG_CHUNK_FROM else 0
        assert not pairs or (scaled == 4 and gated is None and not gate_sig and G % 2 == 0)
        key = (ks, ns, bn, ct, dt, has, scaled, epi_n, pdl, snake, lda, gated is not None, lds, chunk, gate_sig,
               len(XFORM_WARPS), pairs)
        fn = _compiled.get(key)
        if fn is None:
            m = cute.sym_int()
            fakes = []
            for g in range(8):
                k, n = (ks + ks[-1:] * (8 - G))[g], (ns + ns[-1:] * (8 - G))[g]
                fakes += [_fake(ct, (m, k), ((lda + lda[-1:] * (8 - G))[g], 1)), _fake(ct, (n, k), (k, 1)),
                          _fake(dt, (m, n), (n, 1)),
                          # (rowscale 4: a layer's factors start at any word, read one a row)
                          _fake(Float32, (cute.sym_int(),), (1,), 4 if scaled == 4 else 16)]
            fakes.append(_fake(Float32, (cute.sym_int(),), (1,)))
            fakes.append(_fake(ct, (m, GATES), (lds, 1)) if sg is not None else
                         _fake(Float32, (cute.sym_int(),), (1,)))
            # the gated launch's stages carry a sigmoid tile too: 4 of 48 KB (bn 128), 3 of 64 (bn 256)
            stages = (6 if bn == 128 else 4) if gated is None else (4 if bn == 128 else 3)
            fn = _compiled[key] = cute.compile(
                _Grouped(ks, ns, bn=bn, stages=stages, ab=ct, dt=dt, biases=has, rowscale=scaled, epi_n=epi_n, pdl=pdl,
                         snake=snake, gated=gated is not None, chunk=chunk, gate_sig=gate_sig, pairs=pairs), *fakes,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")
        fn(*[x for slot in slots for x in slot], rowscale if scaled in (1, 2, 3) else dummy,
           sg if sg is not None else dummy)
    # %% quack module: grouped_gemm2
    # Provenance: adapted third-party code (THIRD_PARTY.md, UMA_NITRO_LICENSE_PROVENANCE.md).
    #   Upstream: QuACK, https://github.com/Dao-AILab/quack -- package quack-kernels==0.6.5.
    #   Adapted from: impl/grouped_gemm.py's _Grouped (itself from quack/gemm_sm100.py's GemmSm100.kernel warp roles and
    #     mma(), epilog_tmem_copy_and_partition, epilog_smem_store_and_partition, and quack/gemm_base.py's epilogue
    #     TMA-store sequence), with quack/gemm_sm100.py's 2-CTA arrangement (use_2cta_instrs: the CtaGroup.TWO tiled MMA
    #     and TMA atoms over a cluster of two, the transaction bytes of both CTAs at the leader's barrier, only the leader
    #     waiting on the operands, issuing the MMAs and committing the accumulator, both CTAs' epilogues releasing it,
    #     TmemAllocator(is_two_cta)).
    #   SPDX-License-Identifier: Apache-2.0 (third_party/quack/LICENSE; licenses/LICENSE.quack)
    #   Upstream copyright notices, verbatim: "Copyright (c) 2025-2026, QuACK team." (gemm_sm100.py);
    #     "Copyright (c) 2026, Tri Dao." (gemm_base.py)
    #   Modified by Meta Platforms, Inc. (change 24): written as _Grouped's 2-CTA form -- the grouped static schedule
    #     walked by CTA pairs over 256-row tiles (problem by problem, longest K first, round robin, column tile fastest),
    #     each CTA loading its 128 rows of A and its half of B and storing its 128 rows of D; the epilogue's bias staging
    #     (sBias), row factors (rowscale 1 .. 4) and gate_sig as _Grouped's; no gated transform, no row chunks.
    #   Modified by Meta Platforms, Inc. (change 26): _Grouped2G, the gated launch (conv2's triple, _Grouped's gated
    #     transform) on CTA pairs -- each CTA's A and sigmoid tiles by 1-CTA TMA onto its own barrier, its B half by 2-CTA
    #     TMA onto the leader's full barrier, four transform warps gating its A stage and arriving (one lane a warp) on the
    #     leader's barrier, the leader's MMA waiting on both; _Grouped's row chunks; gated2 / GATED2_FROM, where grouped()
    #     takes it.
    """
    This file adapts Apache-2.0 code from QuACK; the provenance header above keeps
    the upstream copyright notices verbatim. Modifications Copyright (c) Meta
    Platforms, Inc. and affiliates.

    This file is licensed under the Apache License, Version 2.0
    (licenses/LICENSE.quack), not the MIT license that covers the rest of fairchem.

    The grouped launch with 2-CTA MMAs (tcgen05 cta_group::2): a pair of CTAs (a cluster of two) computes a 256 x bn tile,
    each CTA loading its 128 rows of A and bn / 2 rows of B, the leader issuing the MMAs into both CTAs' tensor memory,
    each CTA's epilogue storing its 128 rows. Every output is the same k-ordered chain of MMAs as _Grouped's -- bit for
    bit _Grouped's, so cuBLAS's wherever that is -- with more of a 256-row tile's operands in flight per byte of shared
    memory: per CTA a stage holds 128 A rows and bn / 2 B rows where _Grouped's holds 128 and bn.

    grouped_gemm.grouped runs it for the SO(2) triples (its callers pass `group`) where choice2 says.
    """



    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    import torch
    from cutlass import Float16, Float32, Int32
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass._mlir import ir
    from cutlass.utils import LayoutEnum

    from .grouped_gemm import BM, EPI_N, EPI_WARPS, GATES, MMA_WARP, THREADS, TMA_WARP, TRIGGER_END, pdl_rows, \
        XFORM_WARPS, \
        _TO_CUTE, _fake, _gate_block, _sigmoid, _xform_gate, _xform_gate32, _xform_sig32, _xform_silu, _xform_silu32

    BM2 = 2 * BM  # the pair's tile rows
    SLOTS = 8

    # Where the 2-CTA launch runs a group's triple, and its column tile: (from rows, bn) steps by variant (float16
    # operands: the fast variant; TF32: the deterministic one, inside the rungs so2_grouped.json gives the grouped launch),
    # else None (_Grouped): where it is faster than _Grouped at the step's column tile. Groups: g1 conv1 forward (bias,
    # gate_sig), g1b conv1 dgrad (row factors), g2b conv2 dgrad; fc3h / fc3 the radial's last linears (four TF32 problems
    # [P, 128] x [128, 1536], the bias; radial_unified passes "fc3h" for the fast variant's float16 output, 64-column
    # sub-tiles, "fc3" for the deterministic one's float32, where it is grouped at all). The radial's fc3 dgrads (eight
    # problems, K = 768, N = 128) gain nothing from it and are not listed.
    # Below 5,888 rows the pair tiles halve the CTAs of what are one-wave launches. Past the grouped rungs the
    # deterministic triples stay cuBLAS's, whose 2-SM 256 x 256 kernels are faster there.
    TWO_CTA = {
        True: {"g1": ((5888, 128), (11648, 256)), "g1b": ((5888, 256),), "g2b": ((5888, 128), (19584, 256)),
               "fc3h": ((5888, 128), (11648, 256))},  # fc3h: fc3 on float16 activations, 2-CTA at every size from 5,888
        False: {"g1": ((5888, 256), (8192, 128), (11648, 256)), "g1b": ((5888, 256),),
                "g2b": ((5888, 128), (8192, None), (19584, 256)), "fc3h": ((5888, 128), (11648, 256)),
                "fc3": ((4096, 128),)},
    }


    def choice2(group: str, rows: int, half: bool):
        """The 2-CTA launch's column tile for a group's triple at this row count (half: float16 operands), or None.
        The fast variant's (half) is decided at the deterministic ladder's rung that holds the row count
        (memory/table.py coarse_rung): the steps were measured at those rungs; a finer rung keeps its coarse rung's
        launch."""
        if half:
            from fairchem.core.models.uma.uma_nitro._inference_sm100_tf32_impl.memory.table import coarse_rung

            rows = coarse_rung(rows)
        bn = None
        for start, b in TWO_CTA[half].get(group, ()):
            if rows >= start:
                bn = b
        return bn


    class _Grouped2:
        def __init__(self, ks, ns, bn=256, stages=6, acc_stages=2, epi_stages=2, grid=152, ab=Float16, dt=Float16,
                     biases=(False,) * SLOTS, rowscale=0, epi_n=EPI_N, pdl=False, gate_sig=False):
            self.G = len(ks)
            assert 1 <= self.G <= SLOTS and len(ns) == self.G
            self.ab, self.dt, self.biases, self.rowscale = ab, dt, tuple(biases[:self.G]), rowscale
            self.pdl, self.gate_sig = pdl, gate_sig
            self.bk = 128 // (ab.width // 8)
            self.epi_n = epi_n
            assert all(k % self.bk == 0 for k in ks) and all(n % epi_n == 0 for n in ns)
            self.ks, self.ns, self.bn = tuple(ks), tuple(ns), bn
            self.nts = tuple((n + bn - 1) // bn for n in ns)
            self.stages, self.acc_stages, self.epi_stages, self.max_grid = stages, acc_stages, epi_stages, grid
            self.order = tuple(sorted(range(self.G), key=lambda g: -ks[g]))
            self.tma_type = cutlass.TFloat32 if ab is Float32 else None
            self.tmem_cols = 32
            while self.tmem_cols < bn * acc_stages:
                self.tmem_cols *= 2

        @cute.jit
        def __call__(self, a0: cute.Tensor, b0: cute.Tensor, d0: cute.Tensor, c0: cute.Tensor,
                     a1: cute.Tensor, b1: cute.Tensor, d1: cute.Tensor, c1: cute.Tensor,
                     a2: cute.Tensor, b2: cute.Tensor, d2: cute.Tensor, c2: cute.Tensor,
                     a3: cute.Tensor, b3: cute.Tensor, d3: cute.Tensor, c3: cute.Tensor,
                     a4: cute.Tensor, b4: cute.Tensor, d4: cute.Tensor, c4: cute.Tensor,
                     a5: cute.Tensor, b5: cute.Tensor, d5: cute.Tensor, c5: cute.Tensor,
                     a6: cute.Tensor, b6: cute.Tensor, d6: cute.Tensor, c6: cute.Tensor,
                     a7: cute.Tensor, b7: cute.Tensor, d7: cute.Tensor, c7: cute.Tensor, rs: cute.Tensor, stream):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.ab, self.ab, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, Float32,
                tcgen05.CtaGroup.TWO, (BM2, self.bn))
            mma_tiler = (BM2, self.bn, self.bk)
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, self.ab, self.stages)
            b_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, self.ab, self.stages)
            epi_tile = (BM, self.epi_n)
            epi_layout = sm100_utils.make_smem_layout_epi(self.dt, LayoutEnum.ROW_MAJOR, epi_tile, self.epi_stages)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            b_one = cute.slice_(b_layout, (None, None, None, 0))
            epi_one = cute.slice_(epi_layout, (None, None, 0))
            cluster_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
            op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            st = cpasync.CopyBulkTensorTileS2GOp()
            atoms = []
            for a, b, d in ((a0, b0, d0), (a1, b1, d1), (a2, b2, d2), (a3, b3, d3), (a4, b4, d4), (a5, b5, d5),
                            (a6, b6, d6), (a7, b7, d7)):
                ta, ga = cute.nvgpu.make_tiled_tma_atom_A(op, a, a_one, mma_tiler, tiled_mma, cluster_vmnk.shape,
                                                          internal_type=self.tma_type)
                tb, gb = cute.nvgpu.make_tiled_tma_atom_B(op, b, b_one, mma_tiler, tiled_mma, cluster_vmnk.shape,
                                                          internal_type=self.tma_type)
                td, gd = cpasync.make_tiled_tma_atom(st, d, epi_one, epi_tile)
                atoms += [ta, ga, tb, gb, td, gd]
            # both CTAs' bytes land on the leader's full barrier
            tx = 2 * (cute.size_in_bytes(self.ab, a_one) + cute.size_in_bytes(self.ab, b_one))
            m_tiles = cute.ceil_div(d0.shape[0], BM2)
            total = m_tiles * sum(self.nts)
            grid = 2 * cutlass.min(total, self.max_grid // 2)
            self.kernel(tiled_mma, *atoms, c0, c1, c2, c3, c4, c5, c6, c7, rs, a_layout, b_layout, epi_layout,
                        cluster_vmnk, tx).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), cluster=(2, 1, 1),
                                                 stream=stream, use_pdl=self.pdl)

        @cute.kernel
        def kernel(self, tiled_mma: cute.TiledMma,
                   ta0: cute.CopyAtom, ga0: cute.Tensor, tb0: cute.CopyAtom, gb0: cute.Tensor, td0: cute.CopyAtom,
                   gd0: cute.Tensor,
                   ta1: cute.CopyAtom, ga1: cute.Tensor, tb1: cute.CopyAtom, gb1: cute.Tensor, td1: cute.CopyAtom,
                   gd1: cute.Tensor,
                   ta2: cute.CopyAtom, ga2: cute.Tensor, tb2: cute.CopyAtom, gb2: cute.Tensor, td2: cute.CopyAtom,
                   gd2: cute.Tensor,
                   ta3: cute.CopyAtom, ga3: cute.Tensor, tb3: cute.CopyAtom, gb3: cute.Tensor, td3: cute.CopyAtom,
                   gd3: cute.Tensor,
                   ta4: cute.CopyAtom, ga4: cute.Tensor, tb4: cute.CopyAtom, gb4: cute.Tensor, td4: cute.CopyAtom,
                   gd4: cute.Tensor,
                   ta5: cute.CopyAtom, ga5: cute.Tensor, tb5: cute.CopyAtom, gb5: cute.Tensor, td5: cute.CopyAtom,
                   gd5: cute.Tensor,
                   ta6: cute.CopyAtom, ga6: cute.Tensor, tb6: cute.CopyAtom, gb6: cute.Tensor, td6: cute.CopyAtom,
                   gd6: cute.Tensor,
                   ta7: cute.CopyAtom, ga7: cute.Tensor, tb7: cute.CopyAtom, gb7: cute.Tensor, td7: cute.CopyAtom,
                   gd7: cute.Tensor,
                   c0: cute.Tensor, c1: cute.Tensor, c2: cute.Tensor, c3: cute.Tensor, c4: cute.Tensor, c5: cute.Tensor,
                   c6: cute.Tensor, c7: cute.Tensor, rs: cute.Tensor,
                   a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout, epi_layout: cute.ComposedLayout,
                   cluster_vmnk: cute.Layout, tx: cutlass.Constexpr):
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            nblk = cute.arch.grid_dim()[0]
            v = bid % 2  # the CTA's rank in its pair (the cluster)
            pair, npairs = bid // 2, nblk // 2
            is_leader = v == 0
            probs = ((ta0, ga0, tb0, gb0, td0, gd0, c0), (ta1, ga1, tb1, gb1, td1, gd1, c1),
                     (ta2, ga2, tb2, gb2, td2, gd2, c2), (ta3, ga3, tb3, gb3, td3, gd3, c3),
                     (ta4, ga4, tb4, gb4, td4, gd4, c4), (ta5, ga5, tb5, gb5, td5, gd5, c5),
                     (ta6, ga6, tb6, gb6, td6, gd6, c6), (ta7, ga7, tb7, gb7, td7, gd7, c7))
            if warp == TMA_WARP:
                for g in cutlass.range_constexpr(self.G):
                    for t in (probs[g][0], probs[g][2], probs[g][4]):
                        cpasync.prefetch_descriptor(t)

            smem = cutlass.utils.SmemAllocator()
            ab_bars = smem.allocate_array(cutlass.Int64, 2 * self.stages, byte_alignment=8)
            acc_bars = smem.allocate_array(cutlass.Int64, 2 * self.acc_stages, byte_alignment=8)
            sA = smem.allocate_tensor(self.ab, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sB = smem.allocate_tensor(self.ab, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
            sD = smem.allocate_tensor(self.dt, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            sBias = smem.allocate_array(Float32, self.bn, byte_alignment=16) if any(self.biases) else None

            ab = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), tx_count=tx, barrier_storage=ab_bars,
                cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            accp = pipeline.PipelineUmmaAsync.create(
                num_stages=self.acc_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 32 * len(EPI_WARPS)),
                barrier_storage=acc_bars, cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (1 + len(EPI_WARPS))),
                allocator_warp_id=EPI_WARPS[0], is_two_cta=True)
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * len(EPI_WARPS))
            pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_vmnk, is_relaxed=True)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((BM2, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            thr_mma = tiled_mma.get_slice(v)
            m_tiles = cute.ceil_div(gd0.shape[0], BM2)
            pipeline.pipeline_init_wait(cluster_shape_mn=cluster_vmnk)

            # every role walks the same schedule: problem by problem (longest K first), the pair's tiles of each round
            # robin, column tile fastest
            if warp == TMA_WARP:
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                off = Int32(0)
                for i in cutlass.range_constexpr(self.G):
                    g = self.order[i]
                    ta, ga, tb, gb, td, gd, bias = probs[g]
                    cnt = m_tiles * self.nts[g]
                    t = off + (pair - off % npairs + npairs) % npairs
                    while t < off + cnt:
                        r = t - off
                        mt, nt = r // self.nts[g], r % self.nts[g]
                        gA = cute.local_tile(ga, (BM2, self.bk), (mt, None))
                        gB = cute.local_tile(gb, (self.bn, self.bk), (nt, None))
                        tAsA, tAgA = cpasync.tma_partition(ta, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                                           cute.group_modes(thr_mma.partition_A(gA), 0, 3))
                        tBsB, tBgB = cpasync.tma_partition(tb, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                           cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                        for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                            ab.producer_acquire(ps)
                            bar = ab.producer_get_barrier(ps)
                            cute.copy(ta, tAgA[(None, k)], tAsA[(None, ps.index)], tma_bar_ptr=bar)
                            cute.copy(tb, tBgB[(None, k)], tBsB[(None, ps.index)], tma_bar_ptr=bar)
                            ab.producer_commit(ps)
                            ps.advance()
                        t = t + npairs
                    off = off + cnt
                ab.producer_tail(ps)

            if warp == MMA_WARP:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                if is_leader:
                    cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                    aps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                    off = Int32(0)
                    for i in cutlass.range_constexpr(self.G):
                        g = self.order[i]
                        cnt = m_tiles * self.nts[g]
                        t = off + (pair - off % npairs + npairs) % npairs
                        while t < off + cnt:
                            accp.producer_acquire(aps)
                            acc = tCtAcc[(None, None, None, aps.index)]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                                ab.consumer_wait(cs)
                                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                    crd = (None, None, kb, cs.index)
                                    cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                ab.consumer_release(cs)
                                cs.advance()
                            accp.producer_commit(aps)
                            aps.advance()
                            t = t + npairs
                        off = off + cnt
                    accp.producer_tail(aps)

            if warp >= EPI_WARPS[0] and warp <= EPI_WARPS[-1]:
                tmem.allocate(self.tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                etid = tidx % 128
                epi_tile = (BM, self.epi_n)
                t2r_atom = sm100_utils.get_tmem_load_op((BM, self.bn, self.bk), LayoutEnum.ROW_MAJOR, self.dt, Float32,
                                                        epi_tile, True)
                tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_tile)
                t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = t2r.get_slice(etid)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_c = thr_t2r.partition_D(cute.flat_divide(cute.make_identity_tensor((BM, self.bn)), epi_tile))
                tTR_rAcc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
                r2s = cute.make_tiled_copy_D(sm100_utils.get_smem_store_op(LayoutEnum.ROW_MAJOR, self.dt, Float32, t2r),
                                             t2r)
                thr_r2s = r2s.get_slice(etid)
                tRS_sD = thr_r2s.partition_D(sD)
                tRS_rAcc = r2s.retile(tTR_rAcc)
                tRS_rD = cute.make_rmem_tensor(tRS_rAcc.shape, self.dt)
                acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
                m_rows = gd0.shape[0]
                nsub = Int32(0)
                off = Int32(0)
                if cutlass.const_expr(self.pdl and self.rowscale):
                    cute.arch.griddepcontrol_wait()
                vt = ir.VectorType.get([4], Float32.mlir_type)
                for i in cutlass.range_constexpr(self.G):
                    g = self.order[i]
                    ta, ga, tb, gb, td, gd, bias = probs[g]
                    cnt = m_tiles * self.nts[g]
                    t = off + (pair - off % npairs + npairs) % npairs
                    while t < off + cnt:
                        r = t - off
                        mt, nt = r // self.nts[g], r % self.nts[g]
                        mrow = mt * 2 + v  # this CTA's 128-row block of D
                        gD_epi = cute.flat_divide(cute.local_tile(gd, (BM, self.bn), (mrow, nt)), epi_tile)
                        tDsD, tDgD = cpasync.tma_partition(td, 0, cute.make_layout(1), cute.group_modes(sD, 0, 2),
                                                           cute.group_modes(gD_epi, 0, 2))
                        if cutlass.const_expr(self.rowscale):
                            tc0 = tTR_c[(None, None, None, 0, 0)]
                            row = cutlass.min(mrow * BM + tc0[0][0], m_rows - 1)
                            if cutlass.const_expr(self.rowscale == 2):
                                row = row + g * m_rows
                            if cutlass.const_expr(self.rowscale == 3):
                                row = 0
                            if cutlass.const_expr(self.rowscale == 4):
                                scale = bias[row]
                            else:
                                scale = rs[row]
                        if cutlass.const_expr(self.biases[g]):
                            if etid < self.bn // 4:
                                bcol = nt * self.bn + 4 * etid
                                if bcol < self.ns[g]:
                                    cute.arch.store(sBias + 4 * etid, cute.arch.load((bias.iterator + bcol).llvm_ptr, vt))
                            epi_bar.arrive_and_wait()
                        accp.consumer_wait(acs)
                        for j in cutlass.range_constexpr(self.bn // self.epi_n):
                            live = True
                            if cutlass.const_expr(self.ns[g] % self.bn != 0):
                                live = nt * self.bn + j * self.epi_n < self.ns[g]
                            if live:
                                cute.copy(t2r, tTR_tAcc[(None, None, None, 0, j, acs.index)], tTR_rAcc)
                                if cutlass.const_expr(self.rowscale):
                                    for e in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                                        tTR_rAcc[e] = tTR_rAcc[e] * scale
                                if cutlass.const_expr(self.biases[g]):
                                    for vv in cutlass.range_constexpr(self.epi_n // 4):
                                        bv = cute.arch.load(sBias + (j * self.epi_n + 4 * vv), vt)
                                        bl = cutlass.Vector(bv, dtype=Float32).to_elements()
                                        for u in cutlass.range_constexpr(4):
                                            tTR_rAcc[4 * vv + u] = tTR_rAcc[4 * vv + u] + bl[u]
                                tRS_rD.store(tRS_rAcc.load().to(self.dt))
                                if cutlass.const_expr(self.gate_sig and g == 0 and self.dt is Float16):
                                    if nt * self.bn + j * self.epi_n < GATES:
                                        for e in cutlass.range_constexpr(cute.size(tRS_rD)):
                                            tRS_rD[e] = Float16(_sigmoid(Float32(tRS_rD[e])))
                                buf = nsub % self.epi_stages
                                if warp == EPI_WARPS[0]:
                                    cute.arch.cp_async_bulk_wait_group(self.epi_stages - 1, read=True)
                                epi_bar.arrive_and_wait()
                                cute.copy(r2s, tRS_rD, tRS_sD[(None, None, None, buf)])
                                if cutlass.const_expr(self.gate_sig and g == 0 and self.dt is Float32):
                                    if nt * self.bn + j * self.epi_n < GATES:
                                        epi_bar.arrive_and_wait()
                                        _xform_sig32(sD[(None, None, buf)].iterator.toint(), etid,
                                                     BM * self.epi_n * 4 // 16, 32 * len(EPI_WARPS))
                                cute.arch.fence_view_async_shared()
                                epi_bar.arrive_and_wait()
                                if warp == EPI_WARPS[0]:
                                    cute.copy(td, tDsD[(None, buf)], tDgD[(None, 0, j)])
                                    cute.arch.cp_async_bulk_commit_group()
                                nsub = nsub + 1
                        cute.arch.fence_view_async_tmem_load()
                        accp.consumer_release(acs)
                        acs.advance()
                        t = t + npairs
                    off = off + cnt
                if cutlass.const_expr(self.pdl and TRIGGER_END):
                    cute.arch.griddepcontrol_launch_dependents()  # grouped_gemm.TRIGGER_END
                if warp == EPI_WARPS[0]:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                tmem.relinquish_alloc_permit()
                epi_bar.arrive_and_wait()
                tmem.free(tmem_ptr)


    _compiled = {}
    _dummy = {}


    def grouped2(a, b, d, biases=None, bn=256, rowscale=None, per_problem=False, scalar=False, epi_n=EPI_N,
                 rowscales=None, gate_sig=False, stages=None):
        """grouped_gemm.grouped's contract for plain launches, on 2-CTA tiles (256 rows a CTA pair)."""
        G = len(a)
        biases = tuple(biases) if biases is not None else (None,) * G
        ct = _TO_CUTE[a[0].dtype]
        dt = _TO_CUTE[d[0].dtype]
        ks = tuple(x.shape[1] for x in a)
        ns = tuple(y.shape[1] for y in d)
        has = tuple(c is not None for c in biases) + (False,) * (SLOTS - G)
        dev = a[0].device
        dummy = _dummy.get(dev)
        if dummy is None:
            dummy = _dummy[dev] = torch.zeros(4, device=dev)
        if rowscales is not None:
            assert rowscale is None and not any(has) and len(rowscales) == G
            biases = tuple(rowscales)
        slots = [(a[g], b[g], d[g], biases[g] if biases[g] is not None else dummy) for g in range(G)]
        while len(slots) < SLOTS:
            slots.append(slots[-1][:3] + (dummy,))
        scaled = 4 if rowscales is not None else (0 if rowscale is None else (3 if scalar else (2 if per_problem else 1)))
        pdl = pdl_rows(a[0].shape[0])  # the fast variant to grouped_gemm.PDL_MAX_ROWS_FAST
        assert all(x.stride(1) == 1 for x in a)
        lda = tuple(x.stride(0) for x in a)
        if stages is None:  # 128 A rows and bn / 2 B rows a CTA a stage
            stage_bytes = (BM + bn // 2) * 128
            epi_bytes = 2 * BM * epi_n * (2 if dt is Float16 else 4)
            stages = min(8, (220 * 1024 - epi_bytes) // stage_bytes)
        key = (ks, ns, bn, ct, dt, has, scaled, epi_n, pdl, lda, gate_sig, stages)
        fn = _compiled.get(key)
        if fn is None:
            m = cute.sym_int()
            fakes = []
            for g in range(SLOTS):
                k, n = (ks + ks[-1:] * (SLOTS - G))[g], (ns + ns[-1:] * (SLOTS - G))[g]
                fakes += [_fake(ct, (m, k), ((lda + lda[-1:] * (SLOTS - G))[g], 1)), _fake(ct, (n, k), (k, 1)),
                          _fake(dt, (m, n), (n, 1)), _fake(Float32, (cute.sym_int(),), (1,), 4 if scaled == 4 else 16)]
            fakes.append(_fake(Float32, (cute.sym_int(),), (1,)))
            fn = _compiled[key] = cute.compile(
                _Grouped2(ks, ns, bn=bn, stages=stages, ab=ct, dt=dt, biases=has, rowscale=scaled, epi_n=epi_n, pdl=pdl,
                          gate_sig=gate_sig), *fakes,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")
        fn(*[x for slot in slots for x in slot], rowscale if scaled in (1, 2, 3) else dummy)


    # The gated launch (grouped_gemm._Grouped's gated form: conv2's triple, its A operands the packed gate's inputs, gated
    # in shared memory by four transform warps on their way to the MMA) on 2-CTA tiles. The gated 1-CTA launch is slower
    # than the same triple ungated: the transform's shared-memory traffic (A and the sigmoids read, A written: 48 KB a
    # stage) comes on top of the TMA's (64 KB) and the MMA's (48 KB), at ~128 B a clock an SM. On a CTA pair a stage holds
    # 128 A rows, their 128 sigmoid rows and bn / 2 B rows (48 KB at bn 256: four stages fit), and a CTA's traffic a stage
    # is 128 KB. The pair's A tiles cannot come by 2-CTA TMA (whose completion only the leader sees, while each CTA's
    # transform warps wait on their own A): each CTA loads its A and sigmoid tiles by 1-CTA TMA onto its own barrier
    # (a_bars), its B half by 2-CTA TMA onto the leader's full barrier (only the leader arms it), and each transform warp,
    # once its share of a stage is gated and fenced to the async proxy, arrives on the leader's x_bars (8 arrivals a stage:
    # four warps a CTA). The leader's MMA waits on both, then commits the stage's release to both CTAs' empty barriers.
    # Each output is the gated 1-CTA launch's k-ordered chain of MMAs on the same gated operands -- the same bits.
    class _Grouped2G:
        def __init__(self, bn=256, stages=4, acc_stages=2, epi_stages=2, grid=152, ab=Float16, dt=Float16, epi_n=EPI_N,
                     pdl=False, chunk=0, nx=len(XFORM_WARPS)):
            self.ks = self.ns = (384, 512, 256)
            self.G = 3
            self.biases = (True, False, False)
            self.ab, self.dt, self.pdl, self.epi_n = ab, dt, pdl, epi_n
            self.bk = 128 // (ab.width // 8)
            self.nb = (GATES // 2) // self.bk  # k-blocks a gate's columns span: m = 0's first nb go through SiLU
            self.bn = bn
            self.nts = tuple((n + bn - 1) // bn for n in self.ns)
            self.stages, self.acc_stages, self.epi_stages, self.max_grid = stages, acc_stages, epi_stages, grid
            self.order = tuple(sorted(range(self.G), key=lambda g: -self.ks[g]))
            self.tma_type = cutlass.TFloat32 if ab is Float32 else None
            self.chunk = chunk if chunk else 1 << 30  # pair-row tiles a chunk: the sigmoid rows stay in L2 across problems
            self.nx = nx  # transform warps: XFORM_WARPS[0] .. + nx - 1
            self.threads = THREADS + 32 * nx
            self.tmem_cols = 32
            while self.tmem_cols < bn * acc_stages:
                self.tmem_cols *= 2

        @cute.jit
        def __call__(self, a0: cute.Tensor, b0: cute.Tensor, d0: cute.Tensor, c0: cute.Tensor,
                     a1: cute.Tensor, b1: cute.Tensor, d1: cute.Tensor,
                     a2: cute.Tensor, b2: cute.Tensor, d2: cute.Tensor, sg: cute.Tensor, stream):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.ab, self.ab, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, Float32,
                tcgen05.CtaGroup.TWO, (BM2, self.bn))
            # a CTA's own A and sigmoid tiles by 1-CTA TMA: the 1-CTA MMA's A partition of a 128-row tile, whose shared-memory
            # layout is the pair's A layout a CTA
            tiled_mma1 = sm100_utils.make_trivial_tiled_mma(
                self.ab, self.ab, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, Float32,
                tcgen05.CtaGroup.ONE, (BM, self.bn))
            mma_tiler = (BM2, self.bn, self.bk)
            mma_tiler1 = (BM, self.bn, self.bk)
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, self.ab, self.stages)
            b_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, self.ab, self.stages)
            epi_tile = (BM, self.epi_n)
            epi_layout = sm100_utils.make_smem_layout_epi(self.dt, LayoutEnum.ROW_MAJOR, epi_tile, self.epi_stages)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            b_one = cute.slice_(b_layout, (None, None, None, 0))
            epi_one = cute.slice_(epi_layout, (None, None, 0))
            cluster_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
            cluster1 = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma1.thr_id.shape,))
            op2 = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            op1 = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            st = cpasync.CopyBulkTensorTileS2GOp()
            atoms = []
            for a, b, d in ((a0, b0, d0), (a1, b1, d1), (a2, b2, d2)):
                # A as plain float32 in a TF32 launch: the transform rounds the gated products (as grouped_gemm's)
                ta, ga = cute.nvgpu.make_tiled_tma_atom_A(op1, a, a_one, mma_tiler1, tiled_mma1, cluster1.shape)
                tb, gb = cute.nvgpu.make_tiled_tma_atom_B(op2, b, b_one, mma_tiler, tiled_mma, cluster_vmnk.shape,
                                                          internal_type=self.tma_type)
                td, gd = cpasync.make_tiled_tma_atom(st, d, epi_one, epi_tile)
                atoms += [ta, ga, tb, gb, td, gd]
            tsg, gsg = cute.nvgpu.make_tiled_tma_atom_A(op1, sg, a_one, mma_tiler1, tiled_mma1, cluster1.shape)
            tx_b = 2 * cute.size_in_bytes(self.ab, b_one)  # both CTAs' B halves, on the leader's full barrier
            tx_a = cute.size_in_bytes(self.ab, a_one)      # a CTA's A tile (and as much again for its sigmoid tile)
            m_tiles = cute.ceil_div(d0.shape[0], BM2)
            total = m_tiles * sum(self.nts)
            grid = 2 * cutlass.min(total, self.max_grid // 2)
            self.kernel(tiled_mma, tiled_mma1, *atoms, c0, tsg, gsg, a_layout, b_layout, epi_layout, cluster_vmnk,
                        tx_b, tx_a).launch(grid=(grid, 1, 1), block=(self.threads, 1, 1),
                                           cluster=(2, 1, 1),
                                           stream=stream, use_pdl=self.pdl)

        @cute.kernel
        def kernel(self, tiled_mma: cute.TiledMma, tiled_mma1: cute.TiledMma,
                   ta0: cute.CopyAtom, ga0: cute.Tensor, tb0: cute.CopyAtom, gb0: cute.Tensor, td0: cute.CopyAtom,
                   gd0: cute.Tensor,
                   ta1: cute.CopyAtom, ga1: cute.Tensor, tb1: cute.CopyAtom, gb1: cute.Tensor, td1: cute.CopyAtom,
                   gd1: cute.Tensor,
                   ta2: cute.CopyAtom, ga2: cute.Tensor, tb2: cute.CopyAtom, gb2: cute.Tensor, td2: cute.CopyAtom,
                   gd2: cute.Tensor,
                   c0: cute.Tensor, tsg: cute.CopyAtom, gsg: cute.Tensor,
                   a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout, epi_layout: cute.ComposedLayout,
                   cluster_vmnk: cute.Layout, tx_b: cutlass.Constexpr, tx_a: cutlass.Constexpr):
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            nblk = cute.arch.grid_dim()[0]
            v = bid % 2  # the CTA's rank in its pair (the cluster)
            pair, npairs = bid // 2, nblk // 2
            is_leader = v == 0
            probs = ((ta0, ga0, tb0, gb0, td0, gd0, c0), (ta1, ga1, tb1, gb1, td1, gd1, c0),
                     (ta2, ga2, tb2, gb2, td2, gd2, c0))
            if warp == TMA_WARP:
                for g in cutlass.range_constexpr(self.G):
                    for t in (probs[g][0], probs[g][2], probs[g][4]):
                        cpasync.prefetch_descriptor(t)
                cpasync.prefetch_descriptor(tsg)

            smem = cutlass.utils.SmemAllocator()
            ab_bars = smem.allocate_array(cutlass.Int64, 2 * self.stages, byte_alignment=8)
            acc_bars = smem.allocate_array(cutlass.Int64, 2 * self.acc_stages, byte_alignment=8)
            a_bars = smem.allocate_array(cutlass.Int64, self.stages, byte_alignment=8)  # this CTA's A (+ sigmoids) landed
            x_bars = smem.allocate_array(cutlass.Int64, self.stages, byte_alignment=8)  # (leader's) both CTAs' A gated
            sA = smem.allocate_tensor(self.ab, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sB = smem.allocate_tensor(self.ab, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
            sS = smem.allocate_tensor(self.ab, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sD = smem.allocate_tensor(self.dt, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            sBias = smem.allocate_array(Float32, self.bn, byte_alignment=16)
            if tidx == 0:
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(a_bars + s, 1)
                    cute.arch.mbarrier_init(x_bars + s, 2 * self.nx)

            ab = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), tx_count=tx_b, barrier_storage=ab_bars,
                cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            accp = pipeline.PipelineUmmaAsync.create(
                num_stages=self.acc_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * 32 * len(EPI_WARPS)),
                barrier_storage=acc_bars, cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (1 + len(EPI_WARPS))),
                allocator_warp_id=EPI_WARPS[0], is_two_cta=True)
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * len(EPI_WARPS))
            pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_vmnk, is_relaxed=True)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((BM2, self.bn))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            thr_mma = tiled_mma.get_slice(v)
            thr_mma1 = tiled_mma1.get_slice(0)
            m_tiles = cute.ceil_div(gd0.shape[0], BM2)
            pipeline.pipeline_init_wait(cluster_shape_mn=cluster_vmnk)

            # every role walks the same schedule: row chunks, in each the problems (longest K first), the pair's tiles of
            # each round robin, column tile fastest
            if warp == TMA_WARP:
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                off = Int32(0)
                for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):
                    rows = cutlass.min(self.chunk, m_tiles - ch0)
                    for i in cutlass.range_constexpr(self.G):
                        g = self.order[i]
                        ta, ga, tb, gb, td, gd, bias = probs[g]
                        cnt = rows * self.nts[g]
                        t = off + (pair - off % npairs + npairs) % npairs
                        while t < off + cnt:
                            r = t - off
                            mt, nt = ch0 + r // self.nts[g], r % self.nts[g]
                            gA = cute.local_tile(ga, (BM, self.bk), (mt * 2 + v, None))
                            gS = cute.local_tile(gsg, (BM, self.bk), (mt * 2 + v, None))
                            gB = cute.local_tile(gb, (self.bn, self.bk), (nt, None))
                            tAsA, tAgA = cpasync.tma_partition(ta, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                                               cute.group_modes(thr_mma1.partition_A(gA), 0, 3))
                            tSsS, tSgS = cpasync.tma_partition(tsg, 0, cute.make_layout(1), cute.group_modes(sS, 0, 3),
                                                               cute.group_modes(thr_mma1.partition_A(gS), 0, 3))
                            tBsB, tBgB = cpasync.tma_partition(tb, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                               cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                            for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                                ab.producer_acquire(ps)  # this CTA's stage free; the leader arms its full barrier (B)
                                abar = a_bars + ps.index
                                # one lane arms this CTA's A barrier (the TMA copies elect their own lane)
                                if cutlass.const_expr(g == 0):
                                    if k < self.nb:  # m = 0's scalars: SiLU, no sigmoid tile
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(abar, tx_a)
                                    else:
                                        with cute.arch.elect_one():
                                            cute.arch.mbarrier_arrive_and_expect_tx(abar, 2 * tx_a)
                                        cute.copy(tsg, tSgS[(None, _gate_block(g, k, self.nb))], tSsS[(None, ps.index)],
                                                  tma_bar_ptr=abar)
                                else:
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive_and_expect_tx(abar, 2 * tx_a)
                                    cute.copy(tsg, tSgS[(None, _gate_block(g, k, self.nb))], tSsS[(None, ps.index)],
                                              tma_bar_ptr=abar)
                                cute.copy(ta, tAgA[(None, k)], tAsA[(None, ps.index)], tma_bar_ptr=abar)
                                cute.copy(tb, tBgB[(None, k)], tBsB[(None, ps.index)],
                                          tma_bar_ptr=ab.producer_get_barrier(ps))
                                ab.producer_commit(ps)
                                ps.advance()
                            t = t + npairs
                        off = off + cnt
                ab.producer_tail(ps)

            if warp == MMA_WARP:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                if is_leader:
                    cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                    aps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                    off = Int32(0)
                    for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):
                        rows = cutlass.min(self.chunk, m_tiles - ch0)
                        for i in cutlass.range_constexpr(self.G):
                            g = self.order[i]
                            cnt = rows * self.nts[g]
                            t = off + (pair - off % npairs + npairs) % npairs
                            while t < off + cnt:
                                accp.producer_acquire(aps)
                                acc = tCtAcc[(None, None, None, aps.index)]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                                    ab.consumer_wait(cs)  # both B halves
                                    cute.arch.mbarrier_wait(x_bars + cs.index, cs.phase)  # both CTAs' A gated
                                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                        crd = (None, None, kb, cs.index)
                                        cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    ab.consumer_release(cs)  # to both CTAs' empty barriers
                                    cs.advance()
                                accp.producer_commit(aps)
                                aps.advance()
                                t = t + npairs
                            off = off + cnt
                    accp.producer_tail(aps)

            if warp >= XFORM_WARPS[0]:
                # grouped_gemm._Grouped's transform on this CTA's A tile, then each warp's arrival on the leader's x_bars
                xt = tidx - 32 * XFORM_WARPS[0]
                lane = tidx % 32
                chunks = cute.size_in_bytes(self.ab, cute.slice_(a_layout, (None, None, None, 0))) // 16
                nth = 32 * self.nx
                xs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                off = Int32(0)
                for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):
                    rows = cutlass.min(self.chunk, m_tiles - ch0)
                    for i in cutlass.range_constexpr(self.G):
                        g = self.order[i]
                        cnt = rows * self.nts[g]
                        t = off + (pair - off % npairs + npairs) % npairs
                        while t < off + cnt:
                            for k in cutlass.range(self.ks[g] // self.bk, unroll=1):
                                cute.arch.mbarrier_wait(a_bars + xs.index, xs.phase)
                                pa = sA[(None, None, None, xs.index)].iterator.toint()
                                ps_ = sS[(None, None, None, xs.index)].iterator.toint()
                                if cutlass.const_expr(self.ab is Float32):
                                    if cutlass.const_expr(g == 0):
                                        if k < self.nb:
                                            _xform_silu32(pa, xt, chunks, nth)
                                        else:
                                            _xform_gate32(pa, ps_, xt, chunks, nth)
                                    else:
                                        _xform_gate32(pa, ps_, xt, chunks, nth)
                                elif cutlass.const_expr(g == 0):
                                    if k < self.nb:
                                        _xform_silu(pa, xt, chunks, nth)
                                    else:
                                        _xform_gate(pa, ps_, xt, chunks, nth)
                                else:
                                    _xform_gate(pa, ps_, xt, chunks, nth)
                                cute.arch.fence_view_async_shared()
                                cute.arch.sync_warp()
                                # one lane a warp arrives on the leader's barrier, at the DSL's default (CTA) scope as
                                # CUTLASS's ClusterBarrier::arrive(cta_id) does: cluster scope (formally the cross-CTA
                                # handoff's) made this launch slower than the 1-CTA one -- bitwise either way
                                if lane == 0:
                                    cute.arch.mbarrier_arrive(x_bars + xs.index, 0)
                                xs.advance()
                            t = t + npairs
                        off = off + cnt

            if warp >= EPI_WARPS[0] and warp <= EPI_WARPS[-1]:
                tmem.allocate(self.tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                etid = tidx % 128
                epi_tile = (BM, self.epi_n)
                t2r_atom = sm100_utils.get_tmem_load_op((BM, self.bn, self.bk), LayoutEnum.ROW_MAJOR, self.dt, Float32,
                                                        epi_tile, True)
                tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_tile)
                t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = t2r.get_slice(etid)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_c = thr_t2r.partition_D(cute.flat_divide(cute.make_identity_tensor((BM, self.bn)), epi_tile))
                tTR_rAcc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
                r2s = cute.make_tiled_copy_D(sm100_utils.get_smem_store_op(LayoutEnum.ROW_MAJOR, self.dt, Float32, t2r),
                                             t2r)
                thr_r2s = r2s.get_slice(etid)
                tRS_sD = thr_r2s.partition_D(sD)
                tRS_rAcc = r2s.retile(tTR_rAcc)
                tRS_rD = cute.make_rmem_tensor(tRS_rAcc.shape, self.dt)
                acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
                nsub = Int32(0)
                off = Int32(0)
                vt = ir.VectorType.get([4], Float32.mlir_type)
                for ch0 in cutlass.range(0, m_tiles, self.chunk, unroll=1):
                    rows = cutlass.min(self.chunk, m_tiles - ch0)
                    for i in cutlass.range_constexpr(self.G):
                        g = self.order[i]
                        ta, ga, tb, gb, td, gd, bias = probs[g]
                        cnt = rows * self.nts[g]
                        t = off + (pair - off % npairs + npairs) % npairs
                        while t < off + cnt:
                            r = t - off
                            mt, nt = ch0 + r // self.nts[g], r % self.nts[g]
                            mrow = mt * 2 + v  # this CTA's 128-row block of D
                            gD_epi = cute.flat_divide(cute.local_tile(gd, (BM, self.bn), (mrow, nt)), epi_tile)
                            tDsD, tDgD = cpasync.tma_partition(td, 0, cute.make_layout(1), cute.group_modes(sD, 0, 2),
                                                               cute.group_modes(gD_epi, 0, 2))
                            if cutlass.const_expr(self.biases[g]):
                                if etid < self.bn // 4:
                                    bcol = nt * self.bn + 4 * etid
                                    if bcol < self.ns[g]:
                                        cute.arch.store(sBias + 4 * etid, cute.arch.load((bias.iterator + bcol).llvm_ptr, vt))
                                epi_bar.arrive_and_wait()
                            accp.consumer_wait(acs)
                            for j in cutlass.range_constexpr(self.bn // self.epi_n):
                                live = True
                                if cutlass.const_expr(self.ns[g] % self.bn != 0):
                                    live = nt * self.bn + j * self.epi_n < self.ns[g]
                                if live:
                                    cute.copy(t2r, tTR_tAcc[(None, None, None, 0, j, acs.index)], tTR_rAcc)
                                    if cutlass.const_expr(self.biases[g]):
                                        for vv in cutlass.range_constexpr(self.epi_n // 4):
                                            bv = cute.arch.load(sBias + (j * self.epi_n + 4 * vv), vt)
                                            bl = cutlass.Vector(bv, dtype=Float32).to_elements()
                                            for u in cutlass.range_constexpr(4):
                                                tTR_rAcc[4 * vv + u] = tTR_rAcc[4 * vv + u] + bl[u]
                                    tRS_rD.store(tRS_rAcc.load().to(self.dt))
                                    buf = nsub % self.epi_stages
                                    if warp == EPI_WARPS[0]:
                                        cute.arch.cp_async_bulk_wait_group(self.epi_stages - 1, read=True)
                                    epi_bar.arrive_and_wait()
                                    cute.copy(r2s, tRS_rD, tRS_sD[(None, None, None, buf)])
                                    cute.arch.fence_view_async_shared()
                                    epi_bar.arrive_and_wait()
                                    if warp == EPI_WARPS[0]:
                                        cute.copy(td, tDsD[(None, buf)], tDgD[(None, 0, j)])
                                        cute.arch.cp_async_bulk_commit_group()
                                    nsub = nsub + 1
                            cute.arch.fence_view_async_tmem_load()
                            accp.consumer_release(acs)
                            acs.advance()
                            t = t + npairs
                        off = off + cnt
                if cutlass.const_expr(self.pdl and TRIGGER_END):
                    cute.arch.griddepcontrol_launch_dependents()  # grouped_gemm.TRIGGER_END
                if warp == EPI_WARPS[0]:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                tmem.relinquish_alloc_permit()
                epi_bar.arrive_and_wait()
                tmem.free(tmem_ptr)


    _compiled_g = {}
    # Where the gated launch runs on 2-CTA tiles: from GATED2_FROM rows (where the fast variant's gate is fused,
    # packed_gate.FUSED_FROM; the deterministic one's from 8,192), unless the pair tiles take more rounds over the 76 CTA
    # pairs than the 128-row tiles over the 152 CTAs (11,648 and 50,560 of the edge ladder's rungs). Bitwise the 1-CTA
    # launch at every row count.
    GATED2_FROM = 4096


    def gated2(rows: int, grid: int = 152) -> bool:
        """Whether conv2's gated launch runs on 2-CTA tiles at this row count (bn 256: five column tiles a
        row tile)."""
        if rows < GATED2_FROM:
            return False
        tiles = 5
        return -(-((rows + BM2 - 1) // BM2) * tiles // (grid // 2)) <= -(-((rows + BM - 1) // BM) * tiles // grid)


    def grouped2_gated(a, b, d, bias, sg, bn=256, stages=None, chunk=None, nx=None):
        """grouped_gemm.grouped's gated launch -- conv2's triple (a: the packed gate's inputs, m = 0's with
        any row stride; b: the three weights; d: the outputs; bias: m = 0's; sg: the sigmoids [M, GATES], any row stride)
        -- on 2-CTA tiles. Bitwise the 1-CTA gated launch."""
        ct = _TO_CUTE[a[0].dtype]
        dt = _TO_CUTE[d[0].dtype]
        assert tuple(x.shape[1] for x in a) == (384, 512, 256) and tuple(y.shape[1] for y in d) == (384, 512, 256)
        assert sg.dtype == a[0].dtype and sg.shape[1] == GATES and sg.stride(1) == 1
        assert all(x.stride(1) == 1 for x in a)
        M = a[0].shape[0]
        pdl = pdl_rows(M)
        lda = tuple(x.stride(0) for x in a)
        lds = sg.stride(0)
        if stages is None:  # 128 A rows, their sigmoid rows and bn / 2 B rows a CTA a stage, under 227 KB with the
            # epilogue's staging, the biases and 2 KB of barriers and alignment (TF32 at bn 256: 4 stages, 225.5 KB)
            stage_bytes = (2 * BM + bn // 2) * 128
            epi_bytes = 2 * BM * EPI_N * (2 if dt is Float16 else 4)
            stages = min(6, (227 * 1024 - 2048 - 4 * bn - epi_bytes) // stage_bytes)
        if chunk is None:
            from .grouped_gemm import PG_CHUNK, PG_CHUNK_FROM

            chunk = PG_CHUNK // 2 if (M + BM - 1) // BM >= PG_CHUNK_FROM else 0
        nx = len(XFORM_WARPS) if nx is None else nx
        key = (bn, ct, dt, pdl, lda, lds, stages, chunk, nx)
        fn = _compiled_g.get(key)
        if fn is None:
            m = cute.sym_int()
            fakes = []
            for g, (k, n) in enumerate(((384, 384), (512, 512), (256, 256))):
                fakes += [_fake(ct, (m, k), (lda[g], 1)), _fake(ct, (n, k), (k, 1)), _fake(dt, (m, n), (n, 1))]
                if g == 0:
                    fakes.append(_fake(Float32, (cute.sym_int(),), (1,), 16))
            fakes.append(_fake(ct, (m, GATES), (lds, 1)))
            fn = _compiled_g[key] = cute.compile(
                _Grouped2G(bn=bn, stages=stages, ab=ct, dt=dt, pdl=pdl, chunk=chunk, nx=nx), *fakes,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")
        fn(a[0], b[0], d[0], bias, a[1], b[1], d[1], a[2], b[2], d[2], sg)
    # %% quack module: radial_fused
    # Provenance: adapted third-party code (THIRD_PARTY.md, UMA_NITRO_LICENSE_PROVENANCE.md).
    #   Upstream: QuACK, https://github.com/Dao-AILab/quack -- package quack-kernels==0.6.5.
    #   Adapted from: impl/grouped_gemm.py's _Grouped (itself from quack/gemm_sm100.py's GemmSm100.kernel warp roles and
    #     mma(), epilog_tmem_copy_and_partition): the TMA-producer / MMA / epilogue warp split, the TMA -> UMMA stage
    #     pipeline and the accumulator pipeline, the tensor-memory allocation and the TMEM -> register tiled copy.
    #   SPDX-License-Identifier: Apache-2.0 (third_party/quack/LICENSE; licenses/LICENSE.quack)
    #   Upstream copyright notices, verbatim: "Copyright (c) 2025-2026, QuACK team." (gemm_sm100.py)
    #   Modified by Meta Platforms, Inc. (change 25): written as the radial MLP's middle -- every layer's LayerNorm +
    #     SiLU on fc2's A tile in shared memory (transform warps, ATen's LayerNorm arithmetic a row a half-warp, as
    #     native/radial.cu's kernels), fc2 as one TF32 MMA chain a 128-row tile, the second LayerNorm + SiLU in the
    #     epilogue (the accumulator staged in shared memory, the same half-warp arithmetic), and the backward's mirror
    #     image (the second LayerNorm's input gradient as fc2's dgrad A operand, the first's in its epilogue).
    """
    This file adapts Apache-2.0 code from QuACK; the provenance header above keeps
    the upstream copyright notices verbatim. Modifications Copyright (c) Meta
    Platforms, Inc. and affiliates.

    This file is licensed under the Apache License, Version 2.0
    (licenses/LICENSE.quack), not the MIT license that covers the rest of fairchem.

    The unified radial MLP's middle, fused: per 128-row tile of one hidden layer l (five: the four blocks'
    conv1 radials and the edge-degree MLP),

      forward   act1 = silu(LN1(h_all[:, l])) -> h2 = act1 @ W2[l]^T -> act2 = silu(LN2(h2 + b2[l]))
      backward  dx2 = LN2_bwd(silu_bwd(g, y2)) -> g1 = dx2 @ W2[l] -> g_cat[:, l] = LN1_bwd(silu_bwd(g1, y1))

    each one launch in place of three (ln_silu_fwd_layers, bmm, ln_silu_fwd_layers; silu_ln_bwd_layers, bmm,
    silu_ln_bwd_layers): act1 and the backward's two intermediates never reach memory, nor are h2 / g1 read back.

    Bit for bit the three launches it replaces, by construction:
    - every LayerNorm is native/radial.cu's arithmetic, a row a half-warp, each lane holding values 4j .. 4j + 3 and 64 +
      4j .. 67 + 4j (layer_norm.cuh's ln_stats_half / block_reduce_sum_half and their shuffles), every operation spelled
      in PTX with the instruction NVRTC emits for it (mul.rn, add.rn, sub.rn, fma.rn, div.rn, rsqrt.approx; the fast
      SiLU's ex2.approx / rcp.approx; the deterministic SiLU's expf as libdevice's sequence) -- no contraction can
      merge what the native code keeps apart;
    - fc2 (and its dgrad) is one k-ordered chain of kind::tf32 MMAs over K = 128 from a zero accumulator, on operands
      rounded to TF32 nearest-even as cuBLAS's TF32 kernels round them (a k-ordered MMA chain has the library GEMM's
      bits): the bmm's bits wherever cuBLAS runs its unsplit kernel. radial_unified.fused_fwd decides where the forward
      runs (the deterministic variant: inside FUSED_FWD_DET); the backward is the fast variant's only.
    """



    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    import torch
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass.utils import LayoutEnum

    BM = 128  # rows a tile
    HID = 128  # the hidden width: K and N of fc2
    BK = 32  # a float32 k-block (128 bytes a row)
    KB = HID // BK  # k-blocks a tile
    TMA_WARP, MMA_WARP = 0, 1
    EPI_WARPS = (2, 3, 4, 5)
    XF_WARPS = (6, 7, 8, 9, 10, 11, 12, 13)
    THREADS = 32 * (2 + len(EPI_WARPS) + len(XF_WARPS))
    # the forward: two threads a row in the transform (lanes l and l + 16 of a warp: 16 rows a warp) and in the epilogue
    # (warps w and w + 4: one tensor-memory lane quadrant, 16 of each 32-column sub-tile's columns each)
    EPI_WARPS_FWD = (2, 3, 4, 5, 6, 7, 8, 9)
    XF_WARPS_FWD = (10, 11, 12, 13, 14, 15, 16, 17)
    THREADS_FWD = 32 * (2 + len(EPI_WARPS_FWD) + len(XF_WARPS_FWD))
    EPI_N = 16  # the forward epilogue's sub-tile: a half's 16 columns of a 32-column block
    HALF_CLAMP = 0x101F  # shfl.sync's c for a 16-lane segment (CUDA's __shfl_*_sync(.., width = 16))
    FULL = 0xFFFFFFFF


    # -- every float operation as the PTX instruction NVRTC emits for native/radial.cu (-fmad=false: explicit .rn) --------
    def _f(x, loc, ip):
        return Float32(x).ir_value(loc=loc, ip=ip)


    def _asm(text, cons, *args, loc=None, ip=None):
        return Float32(llvm.inline_asm(T.f32(), [_f(a, loc, ip) for a in args], text, cons, has_side_effects=False,
                                       is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


    @dsl_user_op
    def add(a, b, *, loc=None, ip=None):
        return _asm("add.rn.f32 $0, $1, $2;", "=f,f,f", a, b, loc=loc, ip=ip)


    @dsl_user_op
    def sub(a, b, *, loc=None, ip=None):
        return _asm("sub.rn.f32 $0, $1, $2;", "=f,f,f", a, b, loc=loc, ip=ip)


    @dsl_user_op
    def mul(a, b, *, loc=None, ip=None):
        return _asm("mul.rn.f32 $0, $1, $2;", "=f,f,f", a, b, loc=loc, ip=ip)


    @dsl_user_op
    def fma(a, b, c, *, loc=None, ip=None):
        return _asm("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", a, b, c, loc=loc, ip=ip)


    @dsl_user_op
    def div128(a, *, loc=None, ip=None):
        return _asm("div.rn.f32 $0, $1, 0f43000000;", "=f,f", a, loc=loc, ip=ip)


    @dsl_user_op
    def rsqrt(a, *, loc=None, ip=None):
        return _asm("rsqrt.approx.f32 $0, $1;", "=f,f", a, loc=loc, ip=ip)


    @dsl_user_op
    def tf32(a, *, loc=None, ip=None):
        """a rounded to TF32 nearest-even (the operand cuBLAS's TF32 kernels -- and the grouped launch's TMA -- make)."""
        return _asm("{\n\t.reg .b32 u;\n\tcvt.rn.tf32.f32 u, $1;\n\tmov.b32 $0, u;\n\t}", "=f,f", a, loc=loc, ip=ip)


    # native/radial.cu's sigmoid_approx (FAST): rcp.approx.f32(1 + ex2.approx.f32(y * -log2 e)), the non-FTZ forms, which
    # ptxas emulates around the FTZ units (range tests, scalings: ~12 SASS instructions a sigmoid) -- spelled here as the
    # same function in FTZ instructions: e's subnormal range is absorbed by 1 + e, and d = 1 + e >= 1 (or NaN / inf) takes
    # the emulation's scaled branch 0.25 rcp.ftz(0.25 d) at every d with the same result. Bitwise over all 2^32 float32
    # inputs, the SiLU product too.
    _SIG_APPROX = ("\t.reg .f32 t, e, d, q, s;\n\tmul.rn.f32 t, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, t;\n\t"
                   "add.rn.f32 d, 0f3F800000, e;\n\tmul.rn.f32 d, d, 0f3E800000;\n\trcp.approx.ftz.f32 q, d;\n\t"
                   "mul.rn.f32 s, q, 0f3E800000;\n\t")
    # common.cuh's 1 + expf(-y) as NVRTC expands it in ln_silu_fwd_layers<1, false> (libdevice's expf, the negation folded
    # into its constants)
    _ONE_PLUS_EXP_NEG = ("\t.reg .f32 t1, t2, t3, t4, t5, t6, t7, sc, e, r, d;\n\t.reg .b32 ib;\n\t"
                         "fma.rn.f32 t1, $1, 0fBBBB989D, 0f3F000000;\n\tcvt.sat.f32.f32 t2, t1;\n\t"
                         "fma.rm.f32 t3, t2, 0f437C0000, 0f4B400001;\n\tadd.rn.f32 t4, t3, 0fCB40007F;\n\t"
                         "neg.f32 t5, t4;\n\tfma.rn.f32 t6, $1, 0fBFB8AA3B, t5;\n\tfma.rn.f32 t7, $1, 0fB2A57060, t6;\n\t"
                         "mov.b32 ib, t3;\n\tshl.b32 ib, ib, 23;\n\tmov.b32 sc, ib;\n\tex2.approx.ftz.f32 e, t7;\n\t"
                         "mul.rn.f32 r, e, sc;\n\tadd.rn.f32 d, 0f3F800000, r;\n\t")


    @dsl_user_op
    def silu_fast(y, *, loc=None, ip=None):
        """silu_v<true>: y * sigmoid_approx(y)."""
        return _asm("{\n" + _SIG_APPROX + "mul.rn.f32 $0, $1, s;\n\t}", "=f,f", y, loc=loc, ip=ip)


    @dsl_user_op
    def silu_det(y, *, loc=None, ip=None):
        """common.cuh's silu: div(y, add(1, expf(-y)))."""
        return _asm("{\n" + _ONE_PLUS_EXP_NEG + "div.rn.f32 $0, $1, d;\n\t}", "=f,f", y, loc=loc, ip=ip)


    @dsl_user_op
    def silu_bwd_fast(g, y, *, loc=None, ip=None):
        """silu_backward_v<true>: s = sigmoid_approx(y); mul(mul(g, s), fmaf(y, sub(1, s), 1))."""
        return _asm("{\n" + _SIG_APPROX.replace("$1", "$2") + ".reg .f32 o, p, w;\n\tsub.rn.f32 o, 0f3F800000, s;\n\t"
                    "fma.rn.f32 p, $2, o, 0f3F800000;\n\tmul.rn.f32 w, $1, s;\n\tmul.rn.f32 $0, w, p;\n\t}",
                    "=f,f,f", g, y, loc=loc, ip=ip)


    @dsl_user_op
    def silu_bwd_det(g, y, *, loc=None, ip=None):
        """common.cuh's silu_backward: s = div(1, add(1, expf(-y))); mul(mul(g, s), fmaf(y, sub(1, s), 1))."""
        return _asm("{\n" + _ONE_PLUS_EXP_NEG.replace("$1", "$2") + ".reg .f32 s, o, p, q;\n\t"
                    "div.rn.f32 s, 0f3F800000, d;\n\tsub.rn.f32 o, 0f3F800000, s;\n\t"
                    "fma.rn.f32 p, $2, o, 0f3F800000;\n\tmul.rn.f32 q, $1, s;\n\tmul.rn.f32 $0, q, p;\n\t}",
                    "=f,f,f", g, y, loc=loc, ip=ip)


    @dsl_user_op
    def selp(flag, a, b, *, loc=None, ip=None):
        """flag (Int32, 0 or 1) ? a : b."""
        return Float32(llvm.inline_asm(
            T.f32(), [_f(a, loc, ip), _f(b, loc, ip), Int32(flag).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tselp.f32 $0, $1, $2, p;\n\t}", "=f,f,f,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


    def _wadd(mean, m2, v, inv):
        """layer_norm.cuh's welford_add_at (its count is a constant: only 1 / count is read)."""
        delta = sub(v, mean)
        mean = fma(delta, inv, mean)
        return mean, fma(delta, sub(v, mean), m2)


    def _wcomb(om, o2, pm, p2, pc, na, nb):
        """welford_combine_at(own = (om, o2), other = (pm, p2), other_count pc, na, nb)."""
        delta = sub(om, pm)
        mean = fma(na, pm, mul(nb, om))
        return mean, fma(mul(mul(delta, delta), pc), nb, add(p2, o2))


    def ln_out(x, mean, rstd, g, b):
        return fma(g, mul(rstd, sub(x, mean)), b)


    def ln_bwd_part(dy, x, mean, rstd, g):
        """ln_backward_part over a lane's four values: (s1, s2) from +0."""
        s1, s2 = Float32(0.0), Float32(0.0)
        for e in range(4):
            t = mul(dy[e], g[e])
            s1 = add(s1, t)
            s2 = fma(mul(t, sub(x[e], mean)), rstd, s2)
        return s1, s2


    def ln_bwd_out(dy, x, mean, rstd, g, s1, s2):
        term1 = mul(Float32(0.0078125), rstd)
        out = []
        for e in range(4):
            neg = mul(mul(sub(x[e], mean), rstd), s2)
            out.append(mul(sub(fma(mul(Float32(128.0), g[e]), dy[e], -neg), s1), term1))
        return out


    # -- memory -----------------------------------------------------------------------------------------------------------
    def _vt4():
        return ir.VectorType.get([4], Float32.mlir_type)


    def ldg4(addr):
        """Four float32 at a 16-byte aligned global address (Int64)."""
        v = cute.arch.load(cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16), _vt4())
        return list(cutlass.Vector(v, dtype=Float32).to_elements())


    def _schunk(addr):
        return cute.make_tensor(cute.make_ptr(Float32, addr, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(4))


    def lds4(addr):
        v = _schunk(addr).load()
        return [v[e] for e in range(4)]


    def sts4(addr, vals):
        r = cute.make_rmem_tensor((4,), Float32)
        for e in range(4):
            r[e] = vals[e]
        _schunk(addr).store(r.load())


    def _swz(r, c):
        """Byte offset of 16-byte chunk c of row r in a 128-byte-row SW128 tile (an A k-block stage: 128 B a row)."""
        return r * 128 + ((c ^ (r & 7)) << 4)


    def _wchunk(x):
        """A lane's Welford chain over its four values (welford_add_at at counts 1 .. 4)."""
        z = Float32(0.0)
        m_, s_ = z, z
        for v, inv in zip(range(4), (1.0, 0.5, 1.0 / 3.0, 0.25)):
            m_, s_ = _wadd(m_, s_, x[v], Float32(inv))
        return m_, s_


    def _wlane(xa, xb):
        """Lane j's state after its two chains and their combine (ln_stats_half's offset-16 step)."""
        am, a2 = _wchunk(xa)
        bm, b2 = _wchunk(xb)
        return _wcomb(am, a2, bm, b2, Float32(4.0), Float32(0.5), Float32(0.5))


    def _wtree(wm, w2, eps, c=8.0):
        """The shuffle tree's combines as lane 0 sees them (offset n / 2: lanes j and j + n / 2 for j < n / 2, .., offset 1)
        over the n states given (n = 16 from the lanes' own states, c = 8; n = 8 from level 1's, c = 16), the empty warps,
        var = m2 / 128, rstd = rsqrt(var + eps): ln_stats_half's operations in its order, so its bits."""
        z = Float32(0.0)
        wm, w2 = list(wm), list(w2)
        n = len(wm)
        while n > 1:
            n //= 2
            for jj in range(n):
                wm[jj], w2[jj] = _wcomb(wm[jj], w2[jj], wm[jj + n], w2[jj + n], Float32(c), Float32(0.5), Float32(0.5))
            c = c + c
        m_, s_ = wm[0], w2[0]
        for _ in range(2):
            m_, s_ = _wcomb(m_, s_, z, z, z, z, Float32(1.0))
        return m_, rsqrt(add(div128(s_), eps))


    def _wl1(xa0, xb0, xa1, xb1):
        """Level 1 of the tree for virtual lane jj < 8: lane jj's state (its chunks xa0, xb0) combined with lane jj + 8's
        (xa1, xb1), as the offset-8 shuffle step does."""
        am, a2 = _wlane(xa0, xb0)
        bm, b2 = _wlane(xa1, xb1)
        return _wcomb(am, a2, bm, b2, Float32(8.0), Float32(0.5), Float32(0.5))


    @dsl_user_op
    def _gtimer(*, loc=None, ip=None):
        """%globaltimer_lo (ns)."""
        return Int32(llvm.inline_asm(T.i32(), [], "mov.u32 $0, %globaltimer_lo;", "=r", has_side_effects=True,
                                     is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


    @cute.jit
    def _stamp(on: cutlass.Constexpr, dbg: cute.Tensor, bid: Int32, slot: cutlass.Constexpr, cond):
        """(debug builds) the global timer's low word (ns) at this point into dbg[bid * 32 + slot]."""
        if cutlass.const_expr(on):
            if cond:
                cute.arch.store(cute.make_ptr(Int32, dbg.iterator.toint() + Int64(bid * 32 + slot) * 4,
                                              cute.AddressSpace.gmem, assumed_align=4), _gtimer())


    def _a_kc(base, r, kb, c):
        """Shared address of row r's 16-byte chunk c of k-block kb (values 32 kb + 4c ..) in a tile's four A stages."""
        return base + kb * (BM * BK * 4) + _swz(r, c)


    def _acc_sub16(t2r, tTR_tAcc, tTR_rAcc, h, s, stage, sbias):
        """Accumulator columns 32 s + 16 h .. + 15 of this thread's row plus their biases: four chunks of four values."""
        cute.copy(t2r, tTR_tAcc[(None, None, None, 0, 2 * s + h, stage)], tTR_rAcc)
        vals = []
        for v in range(EPI_N // 4):
            bv = lds4(sbias + (BK * s + EPI_N * h + 4 * v) * 4)
            vals.append([add(tTR_rAcc[4 * v + e], bv[e]) for e in range(4)])
        return vals


    def _first(off, bid, nblk):
        """This CTA's first tile at or past off in the round-robin order (tile t to CTA t % nblk)."""
        return off + (bid - off % nblk + nblk) % nblk


    # the five parameter vectors a layer, staged in shared memory once a CTA: [b2, g1, be1, g2, be2][layer][128]
    NPAR = 5


    class _RadialFwd:
        """act1 = silu(LN1(h_all[:, 128 l ..])) -> acc = act1 @ W2[l]^T (TF32) -> h2[l] = acc, act[l] = silu(LN2(acc + b2[l]))
        and the statistics, for the L layers' 128-row tiles (tile t: layer t / m_tiles, row tile t % m_tiles), round robin
        over one persistent CTA an SM. Two threads a row: in the transform (A stage rows; half h takes chunks 4h .. 4h + 3
        of each k-block) and in the epilogue (tensor-memory lanes; half h takes columns 16h .. 16h + 15 of each 32-column
        block). Either way half h holds the half-warp layout's lanes 4h .. 4h + 3 and 8 + 4h .. 11 + 4h whole, so each
        LayerNorm's statistics are ln_stats_half's: the lanes' chains and the tree's first level in each half, the other
        half's four level-1 states exchanged (a shuffle; shared memory across the epilogue's warps), the rest of the tree
        computed by both halves alike. Loops stay loops: fully unrolled, the kernel is instruction-fetch bound."""

        def __init__(self, L, fast, pdl=False, grid=152, epi_stages=2, stamps=False):
            assert 1 <= L <= 5
            self.L, self.fast, self.pdl, self.max_grid = L, fast, pdl, grid
            self.stamps = stamps
            self.stages = KB  # a tile's four k-blocks: a stage's index is its k-block's
            self.acc_stages = 2
            self.epi_stages = epi_stages
            self.tmem_cols = 256

        @cute.jit
        def __call__(self, h_all: cute.Tensor, w2: cute.Tensor,
                     h0: cute.Tensor, h1: cute.Tensor, h2: cute.Tensor, h3: cute.Tensor, h4: cute.Tensor,
                     a0: cute.Tensor, a1: cute.Tensor, a2: cute.Tensor, a3: cute.Tensor, a4: cute.Tensor,
                     par: cute.Tensor, mean1: cute.Tensor, rstd1: cute.Tensor, mean2: cute.Tensor, rstd2: cute.Tensor,
                     dbg: cute.Tensor, eps: Float32, stream):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                Float32, Float32, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, Float32,
                tcgen05.CtaGroup.ONE, (BM, HID))
            mma_tiler = (BM, HID, BK)
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, Float32, self.stages)
            b_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, Float32, self.stages)
            epi_tile = (BM, EPI_N)
            epi_layout = sm100_utils.make_smem_layout_epi(Float32, LayoutEnum.ROW_MAJOR, epi_tile, self.epi_stages)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            b_one = cute.slice_(b_layout, (None, None, None, 0))
            epi_one = cute.slice_(epi_layout, (None, None, 0))
            cluster_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
            op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            st = cpasync.CopyBulkTensorTileS2GOp()
            # A loaded as plain float32 (the transform rounds act1 to TF32); B rounded to TF32 by the load, as the grouped
            # launch loads its operands
            ta, ga = cute.nvgpu.make_tiled_tma_atom_A(op, h_all, a_one, mma_tiler, tiled_mma, cluster_vmnk.shape)
            tb, gb = cute.nvgpu.make_tiled_tma_atom_B(op, w2, b_one, mma_tiler, tiled_mma, cluster_vmnk.shape,
                                                      internal_type=cutlass.TFloat32)
            outs = []
            for d in (h0, h1, h2, h3, h4, a0, a1, a2, a3, a4):
                td, gd = cpasync.make_tiled_tma_atom(st, d, epi_one, epi_tile)
                outs += [td, gd]
            tx = cute.size_in_bytes(Float32, a_one) + cute.size_in_bytes(Float32, b_one)
            m_tiles = cute.ceil_div(h_all.shape[0], BM)
            total = m_tiles * self.L
            grid = cutlass.min(total, self.max_grid)
            self.kernel(tiled_mma, ta, ga, tb, gb, *outs, par, mean1, rstd1, mean2, rstd2, dbg, eps,
                        a_layout, b_layout, epi_layout, cluster_vmnk, tx).launch(
                grid=(grid, 1, 1), block=(THREADS_FWD, 1, 1), stream=stream, use_pdl=self.pdl)

        @cute.kernel
        def kernel(self, tiled_mma: cute.TiledMma, ta: cute.CopyAtom, ga: cute.Tensor, tb: cute.CopyAtom, gb: cute.Tensor,
                   th0: cute.CopyAtom, gh0: cute.Tensor, th1: cute.CopyAtom, gh1: cute.Tensor,
                   th2: cute.CopyAtom, gh2: cute.Tensor, th3: cute.CopyAtom, gh3: cute.Tensor,
                   th4: cute.CopyAtom, gh4: cute.Tensor,
                   tc0: cute.CopyAtom, gc0: cute.Tensor, tc1: cute.CopyAtom, gc1: cute.Tensor,
                   tc2: cute.CopyAtom, gc2: cute.Tensor, tc3: cute.CopyAtom, gc3: cute.Tensor,
                   tc4: cute.CopyAtom, gc4: cute.Tensor,
                   par: cute.Tensor, mean1: cute.Tensor, rstd1: cute.Tensor, mean2: cute.Tensor, rstd2: cute.Tensor,
                   dbg: cute.Tensor, eps: Float32, a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout,
                   epi_layout: cute.ComposedLayout, cluster_vmnk: cute.Layout, tx: cutlass.Constexpr):
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            nblk = cute.arch.grid_dim()[0]
            L = self.L
            hout = ((th0, gh0), (th1, gh1), (th2, gh2), (th3, gh3), (th4, gh4))
            aout = ((tc0, gc0), (tc1, gc1), (tc2, gc2), (tc3, gc3), (tc4, gc4))
            if warp == TMA_WARP:
                cpasync.prefetch_descriptor(ta)
                cpasync.prefetch_descriptor(tb)
                for l in cutlass.range_constexpr(L):
                    cpasync.prefetch_descriptor(hout[l][0])
                    cpasync.prefetch_descriptor(aout[l][0])

            smem = cutlass.utils.SmemAllocator()
            ab_bars = smem.allocate_array(cutlass.Int64, 2 * self.stages, byte_alignment=8)
            acc_bars = smem.allocate_array(cutlass.Int64, 2 * self.acc_stages, byte_alignment=8)
            x_bars = smem.allocate_array(cutlass.Int64, self.stages, byte_alignment=8)
            tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=8)
            sPar = smem.allocate_array(Float32, NPAR * L * HID, byte_alignment=16)
            sX = smem.allocate_array(Float32, 2 * BM * 16, byte_alignment=16)  # the epilogue's level-1 exchange, by parity
            sA = smem.allocate_tensor(Float32, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sB = smem.allocate_tensor(Float32, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
            sH0 = smem.allocate_tensor(Float32, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            sC0 = smem.allocate_tensor(Float32, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            sH1 = smem.allocate_tensor(Float32, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            sC1 = smem.allocate_tensor(Float32, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            if tidx == 0:
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(x_bars + s, 32 * len(XF_WARPS_FWD))
            _stamp(self.stamps, dbg, bid, 18, tidx == 0)
            # the layers' parameters into shared memory (a step constant: read before any PDL wait is fine)
            pbase = sPar.toint()
            parp = par.iterator.toint()
            for i in cutlass.range(tidx, NPAR * L * HID // 4, THREADS_FWD, unroll=1):
                sts4(pbase + 16 * i, ldg4(parp + 16 * i))

            ab = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), tx_count=tx, barrier_storage=ab_bars,
                cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            accp = pipeline.PipelineUmmaAsync.create(
                num_stages=self.acc_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(EPI_WARPS_FWD)),
                barrier_storage=acc_bars, cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            tmem = cutlass.utils.TmemAllocator(
                tmem_holder,
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (1 + len(EPI_WARPS_FWD))),
                allocator_warp_id=EPI_WARPS_FWD[0])
            epi_all = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * len(EPI_WARPS_FWD))
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            _stamp(self.stamps, dbg, bid, 0, tidx == 0)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((BM, HID))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            thr_mma = tiled_mma.get_slice(0)
            rows = ga.shape[0]
            m_tiles = cute.ceil_div(rows, BM)
            total = m_tiles * L

            if warp == TMA_WARP:
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                t = bid
                while t < total:
                    l, mt = t // m_tiles, t % m_tiles
                    gB = cute.local_tile(gb, (HID, BK), (l, None))
                    tBsB, tBgB = cpasync.tma_partition(tb, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                       cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                    gA = cute.local_tile(ga, (BM, BK), (mt, None))
                    tAsA, tAgA = cpasync.tma_partition(ta, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                                       cute.group_modes(thr_mma.partition_A(gA), 0, 3))
                    for k in cutlass.range_constexpr(KB):
                        ab.producer_acquire(ps)
                        bar = ab.producer_get_barrier(ps)
                        cute.copy(ta, tAgA[(None, KB * l + k)], tAsA[(None, ps.index)], tma_bar_ptr=bar)
                        cute.copy(tb, tBgB[(None, k)], tBsB[(None, ps.index)], tma_bar_ptr=bar)
                        ab.producer_commit(ps)
                        ps.advance()
                    _stamp(self.stamps, dbg, bid, 1, (t == bid) & (cute.arch.lane_idx() == 0))
                    _stamp(self.stamps, dbg, bid, 9, (t == bid + nblk) & (cute.arch.lane_idx() == 0))
                    t = t + nblk
                ab.producer_tail(ps)

            if warp == MMA_WARP:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                aps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                t = bid
                while t < total:
                    accp.producer_acquire(aps)
                    acc = tCtAcc[(None, None, None, aps.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range_constexpr(KB):
                        cute.arch.mbarrier_wait(x_bars + cs.index, cs.phase)  # the transform's act1, not the load
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            crd = (None, None, kb, cs.index)
                            cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab.consumer_release(cs)
                        cs.advance()
                    accp.producer_commit(aps)
                    aps.advance()
                    _stamp(self.stamps, dbg, bid, 5, (t == bid) & (cute.arch.lane_idx() == 0))
                    _stamp(self.stamps, dbg, bid, 13, (t == bid + nblk) & (cute.arch.lane_idx() == 0))
                    t = t + nblk
                accp.producer_tail(aps)

            if warp >= XF_WARPS_FWD[0] and warp <= XF_WARPS_FWD[-1]:
                # act1 = silu(LN1(h_all's row)) in place, two threads a row (A stage row r: k-block kb's 16-byte chunk c holds
                # values 32 kb + 4 c ..; half h takes chunks 4h .. 4h + 3), TF32-rounded for the MMA
                xt = tidx - 32 * XF_WARPS_FWD[0]
                lane = xt & 31
                r = 16 * (xt >> 5) + (lane & 15)
                h = lane >> 4
                base = sA.iterator.toint()
                xs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                m1p, r1p = mean1.iterator.toint(), rstd1.iterator.toint()
                t = bid
                while t < total:
                    l, mt = t // m_tiles, t % m_tiles
                    for k in cutlass.range_constexpr(KB):
                        ab.consumer_wait(xs)
                        xs.advance()
                    _stamp(self.stamps, dbg, bid, 2, (t == bid) & (xt == 0))
                    _stamp(self.stamps, dbg, bid, 10, (t == bid + nblk) & (xt == 0))
                    l1m, l12 = [], []
                    for i in cutlass.range_constexpr(4):  # lane 4h + i: chunk 4h + i of k-blocks 0 / 2; lane 8 + 4h + i: 1 / 3
                        c = 4 * h + i
                        m_, s_ = _wl1(lds4(_a_kc(base, r, 0, c)), lds4(_a_kc(base, r, 2, c)),
                                      lds4(_a_kc(base, r, 1, c)), lds4(_a_kc(base, r, 3, c)))
                        l1m.append(m_)
                        l12.append(s_)
                    lo_m = [cute.arch.shuffle_sync(v, offset=lane & 15, mask=FULL) for v in l1m]
                    lo_2 = [cute.arch.shuffle_sync(v, offset=lane & 15, mask=FULL) for v in l12]
                    hi_m = [cute.arch.shuffle_sync(v, offset=(lane & 15) + 16, mask=FULL) for v in l1m]
                    hi_2 = [cute.arch.shuffle_sync(v, offset=(lane & 15) + 16, mask=FULL) for v in l12]
                    mean, rstd = _wtree(lo_m + hi_m, lo_2 + hi_2, eps, c=16.0)
                    _stamp(self.stamps, dbg, bid, 3, (t == bid) & (xt == 0))
                    _stamp(self.stamps, dbg, bid, 11, (t == bid + nblk) & (xt == 0))
                    pg = pbase + (1 * L + l) * (HID * 4)
                    pb = pbase + (2 * L + l) * (HID * 4)
                    for q in cutlass.range(16, unroll=2):  # chunk (k-block q / 4, 4h + q % 4)
                        kb, c = q >> 2, 4 * h + (q & 3)
                        a = _a_kc(base, r, kb, c)
                        x = lds4(a)
                        gg = lds4(pg + 16 * (8 * kb + c))
                        bb = lds4(pb + 16 * (8 * kb + c))
                        y = [ln_out(x[e], mean, rstd, gg[e], bb[e]) for e in range(4)]
                        if cutlass.const_expr(self.fast):
                            sts4(a, [tf32(silu_fast(v)) for v in y])
                        else:
                            sts4(a, [tf32(silu_det(v)) for v in y])
                    row = mt * BM + r
                    if h == 0:
                        if row < rows:
                            o = Int64(l * rows + row) * 4
                            cute.arch.store(cute.make_ptr(Float32, m1p + o, cute.AddressSpace.gmem, assumed_align=4), mean)
                            cute.arch.store(cute.make_ptr(Float32, r1p + o, cute.AddressSpace.gmem, assumed_align=4), rstd)
                    _stamp(self.stamps, dbg, bid, 4, (t == bid) & (xt == 0))
                    _stamp(self.stamps, dbg, bid, 12, (t == bid + nblk) & (xt == 0))
                    cute.arch.fence_view_async_shared()
                    for k in cutlass.range_constexpr(KB):
                        cute.arch.mbarrier_arrive(x_bars + k)
                    t = t + nblk

            if warp >= EPI_WARPS_FWD[0] and warp <= EPI_WARPS_FWD[-1]:
                tmem.allocate(self.tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tmem.relinquish_alloc_permit()
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                etid = tidx % 128  # this thread's accumulator row (its warp's tensor-memory lane quadrant)
                h = (warp - EPI_WARPS_FWD[0]) // 4  # its half: columns 16h .. 16h + 15 of each 32-column block
                epi_tile = (BM, EPI_N)
                t2r_atom = sm100_utils.get_tmem_load_op((BM, HID, BK), LayoutEnum.ROW_MAJOR, Float32, Float32, epi_tile,
                                                        False)
                tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_tile)
                t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = t2r.get_slice(etid)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_c = thr_t2r.partition_D(cute.flat_divide(cute.make_identity_tensor((BM, HID)), epi_tile))
                tTR_rAcc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
                r2s = cute.make_tiled_copy_D(sm100_utils.get_smem_store_op(LayoutEnum.ROW_MAJOR, Float32, Float32, t2r),
                                             t2r)
                thr_r2s = r2s.get_slice(etid)
                tRS_sH0 = thr_r2s.partition_D(sH0)
                tRS_sC0 = thr_r2s.partition_D(sC0)
                tRS_sH1 = thr_r2s.partition_D(sH1)
                tRS_sC1 = thr_r2s.partition_D(sC1)
                tRS_rAcc = r2s.retile(tTR_rAcc)
                tTR_rAct = cute.make_rmem_tensor(tTR_rAcc.shape, Float32)
                tRS_rAct = r2s.retile(tTR_rAct)
                half_bar = pipeline.NamedBarrier(barrier_id=3 + h, num_threads=128)
                lead = warp == EPI_WARPS_FWD[0] + 4 * h  # the half's TMA-store warp
                acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
                m2p, r2p = mean2.iterator.toint(), rstd2.iterator.toint()
                xbase = sX.toint()
                nsub = Int32(0)
                par_ = Int32(0)
                t = bid
                while t < total:
                    l, mt = t // m_tiles, t % m_tiles
                    sb = pbase + (0 * L + l) * (HID * 4)
                    sg = pbase + (3 * L + l) * (HID * 4)
                    sbe = pbase + (4 * L + l) * (HID * 4)
                    accp.consumer_wait(acs)
                    _stamp(self.stamps, dbg, bid, 6, (t == bid) & (tidx == 32 * EPI_WARPS_FWD[0]))
                    _stamp(self.stamps, dbg, bid, 14, (t == bid + nblk) & (tidx == 32 * EPI_WARPS_FWD[0]))
                    # LN2's statistics: this half's sub-tiles s = 0 .. 3 (columns 32 s + 16 h ..) hold lane 4h + i's first
                    # chunk (s = 0) and second (s = 2), lane 8 + 4h + i's (s = 1, 3); the tree's first level here, the
                    # other half's four level-1 states through shared memory, the rest of the tree in both halves
                    xa0 = _acc_sub16(t2r, tTR_tAcc, tTR_rAcc, h, 0, acs.index, sb)
                    xb0 = _acc_sub16(t2r, tTR_tAcc, tTR_rAcc, h, 2, acs.index, sb)
                    xa1 = _acc_sub16(t2r, tTR_tAcc, tTR_rAcc, h, 1, acs.index, sb)
                    xb1 = _acc_sub16(t2r, tTR_tAcc, tTR_rAcc, h, 3, acs.index, sb)
                    xrow = xbase + (par_ * BM + etid) * 64
                    for i in cutlass.range_constexpr(4):
                        m_, s_ = _wl1(xa0[i], xb0[i], xa1[i], xb1[i])
                        cute.arch.store(cute.make_ptr(Float32, xrow + 32 * h + 8 * i, cute.AddressSpace.smem,
                                                      assumed_align=4), m_)
                        cute.arch.store(cute.make_ptr(Float32, xrow + 32 * h + 8 * i + 4, cute.AddressSpace.smem,
                                                      assumed_align=4), s_)
                    epi_all.arrive_and_wait()
                    wm_, w2_ = [], []
                    for hh in cutlass.range_constexpr(2):
                        for i in cutlass.range_constexpr(4):
                            wm_.append(cute.arch.load(cute.make_ptr(Float32, xrow + 32 * hh + 8 * i, cute.AddressSpace.smem,
                                                                    assumed_align=4), Float32))
                            w2_.append(cute.arch.load(cute.make_ptr(Float32, xrow + 32 * hh + 8 * i + 4,
                                                                    cute.AddressSpace.smem, assumed_align=4), Float32))
                    mean, rstd = _wtree(wm_, w2_, eps, c=16.0)
                    par_ = 1 - par_
                    _stamp(self.stamps, dbg, bid, 7, (t == bid) & (tidx == 32 * EPI_WARPS_FWD[0]))
                    _stamp(self.stamps, dbg, bid, 15, (t == bid + nblk) & (tidx == 32 * EPI_WARPS_FWD[0]))
                    # each of the half's sub-tiles again: h2 = acc (bias left to its readers), act = silu(LN2(acc + b2))
                    for s in cutlass.range(HID // BK, unroll=1):
                        cute.copy(t2r, tTR_tAcc[(None, None, None, 0, 2 * s + h, acs.index)], tTR_rAcc)
                        for v in cutlass.range_constexpr(EPI_N // 4):
                            cofs = (BK * s + EPI_N * h + 4 * v) * 4
                            bv, gg, bb = lds4(sb + cofs), lds4(sg + cofs), lds4(sbe + cofs)
                            for e in cutlass.range_constexpr(4):
                                y = ln_out(add(tTR_rAcc[4 * v + e], bv[e]), mean, rstd, gg[e], bb[e])
                                if cutlass.const_expr(self.fast):
                                    tTR_rAct[4 * v + e] = silu_fast(y)
                                else:
                                    tTR_rAct[4 * v + e] = silu_det(y)
                        if s == HID // BK - 1:
                            cute.arch.fence_view_async_tmem_load()
                            accp.consumer_release(acs)
                        buf = nsub % self.epi_stages
                        if lead:
                            cute.arch.cp_async_bulk_wait_group(self.epi_stages - 1, read=True)
                        half_bar.arrive_and_wait()
                        if h == 0:
                            cute.copy(r2s, tRS_rAcc, tRS_sH0[(None, None, None, buf)])
                            cute.copy(r2s, tRS_rAct, tRS_sC0[(None, None, None, buf)])
                        else:
                            cute.copy(r2s, tRS_rAcc, tRS_sH1[(None, None, None, buf)])
                            cute.copy(r2s, tRS_rAct, tRS_sC1[(None, None, None, buf)])
                        cute.arch.fence_view_async_shared()
                        half_bar.arrive_and_wait()
                        if lead:
                            for ll in cutlass.range_constexpr(L):
                                if l == ll:
                                    th, gh = hout[ll]
                                    tcp, gcp = aout[ll]
                                    gH_epi = cute.flat_divide(cute.local_tile(gh, (BM, HID), (mt, 0)), epi_tile)
                                    gC_epi = cute.flat_divide(cute.local_tile(gcp, (BM, HID), (mt, 0)), epi_tile)
                                    if h == 0:
                                        tHsH, tHgH = cpasync.tma_partition(th, 0, cute.make_layout(1),
                                                                           cute.group_modes(sH0, 0, 2),
                                                                           cute.group_modes(gH_epi, 0, 2))
                                        tCsC, tCgC = cpasync.tma_partition(tcp, 0, cute.make_layout(1),
                                                                           cute.group_modes(sC0, 0, 2),
                                                                           cute.group_modes(gC_epi, 0, 2))
                                        cute.copy(th, tHsH[(None, buf)], tHgH[(None, 0, 2 * s)])
                                        cute.copy(tcp, tCsC[(None, buf)], tCgC[(None, 0, 2 * s)])
                                    else:
                                        tHsH, tHgH = cpasync.tma_partition(th, 0, cute.make_layout(1),
                                                                           cute.group_modes(sH1, 0, 2),
                                                                           cute.group_modes(gH_epi, 0, 2))
                                        tCsC, tCgC = cpasync.tma_partition(tcp, 0, cute.make_layout(1),
                                                                           cute.group_modes(sC1, 0, 2),
                                                                           cute.group_modes(gC_epi, 0, 2))
                                        cute.copy(th, tHsH[(None, buf)], tHgH[(None, 0, 2 * s + 1)])
                                        cute.copy(tcp, tCsC[(None, buf)], tCgC[(None, 0, 2 * s + 1)])
                            cute.arch.cp_async_bulk_commit_group()
                        nsub = nsub + 1
                    acs.advance()
                    _stamp(self.stamps, dbg, bid, 8, (t == bid) & (tidx == 32 * EPI_WARPS_FWD[0]))
                    _stamp(self.stamps, dbg, bid, 16, (t == bid + nblk) & (tidx == 32 * EPI_WARPS_FWD[0]))
                    row = mt * BM + etid
                    if h == 0:
                        if row < rows:
                            so = Int64(l * rows + row) * 4
                            cute.arch.store(cute.make_ptr(Float32, m2p + so, cute.AddressSpace.gmem, assumed_align=4), mean)
                            cute.arch.store(cute.make_ptr(Float32, r2p + so, cute.AddressSpace.gmem, assumed_align=4), rstd)
                    t = t + nblk
                if lead:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_all.arrive_and_wait()
                _stamp(self.stamps, dbg, bid, 17, tidx == 32 * EPI_WARPS_FWD[0])
                tmem.free(tmem_ptr)


    # -- the backward's LN2 gradient + fc2's dgrad ------------------------------------------------------------------------
    XF_WARPS_BWD = (6, 7, 8, 9, 10, 11, 12, 13)  # two threads a row, as the forward's transform
    THREADS_BWD = 32 * (2 + len(EPI_WARPS) + len(XF_WARPS_BWD))
    NPAR_BWD = 3  # [b2, g2, be2][layer][128] in shared memory


    def _bwd_part(ga, gb, gflag, h2c, hb, g, b, mean, rstd, fast):
        """One 16-byte chunk of silu_ln_bwd_layers' row: (dy, x) as its lane computes them -- g = ga (+ gb where gflag),
        x = h2 (+ hb), y = ln_out(x), dy = silu_backward(g, y)."""
        gg = ga if gb is None else [selp(gflag, add(ga[e], gb[e]), ga[e]) for e in range(4)]
        x = h2c if hb is None else [add(h2c[e], hb[e]) for e in range(4)]
        y = [ln_out(x[e], mean, rstd, g[e], b[e]) for e in range(4)]
        dy = [silu_bwd_fast(gg[e], y[e]) if fast else silu_bwd_det(gg[e], y[e]) for e in range(4)]
        return dy, x


    class _RadialBwd2:
        """dx2 = LN2_bwd(silu_bwd(g, y2)) on its way to fc2's dgrad, g1 = dx2 @ W2[l] (TF32) -> mm[l], for the L layers'
        128-row tiles (as _RadialFwd's schedule): the first half of native/radial.cu's two silu_ln_bwd_layers launches and
        the bmm between them, bit for bit. The transform reads each tile's k-blocks twice through a ring of stages: a first
        pass over (g_a, g_b, h2) accumulating each lane's ln_backward_part sums (two threads a row, half h holding the
        half-warp layout's lanes 4h .. 4h + 3 and 8 + 4h .., the tree's first level local, the other half's four level-1
        sums by a shuffle) and keeping each lane's dy in registers, a second over (h2, W2^T's) writing dx2 (TF32) into the
        stage's A slot, which the MMA then reads. g1 leaves through the grouped launch's epilogue (TMA stores) into g_a's
        own rows (each tile reads its rows before its MMA, and stores after it)."""

        def __init__(self, L, fast, gb_layers, has_hb, pdl=False, grid=152, stages=3, epi_stages=1):
            assert 1 <= L <= 5
            self.L, self.fast, self.gb_layers, self.has_hb, self.pdl, self.max_grid = L, fast, gb_layers, has_hb, pdl, grid
            self.stages, self.acc_stages, self.epi_stages = stages, 2, epi_stages
            self.tmem_cols = 256

        @cute.jit
        def __call__(self, ga0: cute.Tensor, ga1: cute.Tensor, ga2: cute.Tensor, ga3: cute.Tensor, ga4: cute.Tensor,
                     gb0: cute.Tensor, gb1: cute.Tensor, gb2: cute.Tensor, gb3: cute.Tensor, gb4: cute.Tensor,
                     hx0: cute.Tensor, hx1: cute.Tensor, hx2: cute.Tensor, hx3: cute.Tensor, hx4: cute.Tensor,
                     w2t: cute.Tensor, par: cute.Tensor, mean2: cute.Tensor, rstd2: cute.Tensor, eps: Float32, stream):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                Float32, Float32, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, Float32,
                tcgen05.CtaGroup.ONE, (BM, HID))
            mma_tiler = (BM, HID, BK)
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, Float32, self.stages)
            b_layout = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler, Float32, self.stages)
            epi_tile = (BM, BK)
            epi_layout = sm100_utils.make_smem_layout_epi(Float32, LayoutEnum.ROW_MAJOR, epi_tile, self.epi_stages)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            b_one = cute.slice_(b_layout, (None, None, None, 0))
            epi_one = cute.slice_(epi_layout, (None, None, 0))
            cluster_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
            op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            st = cpasync.CopyBulkTensorTileS2GOp()
            ins = []
            for t_ in (ga0, ga1, ga2, ga3, ga4, gb0, gb1, gb2, gb3, gb4, hx0, hx1, hx2, hx3, hx4):
                ta_, gA_ = cute.nvgpu.make_tiled_tma_atom_A(op, t_, a_one, mma_tiler, tiled_mma, cluster_vmnk.shape)
                ins += [ta_, gA_]
            tb, gbw = cute.nvgpu.make_tiled_tma_atom_B(op, w2t, b_one, mma_tiler, tiled_mma, cluster_vmnk.shape,
                                                       internal_type=cutlass.TFloat32)
            outs = []
            for d in (ga0, ga1, ga2, ga3, ga4):
                td, gd = cpasync.make_tiled_tma_atom(st, d, epi_one, epi_tile)
                outs += [td, gd]
            a_bytes = cute.size_in_bytes(Float32, a_one)
            b_bytes = cute.size_in_bytes(Float32, b_one)
            m_tiles = cute.ceil_div(ga0.shape[0], BM)
            total = m_tiles * self.L
            grid = cutlass.min(total, self.max_grid)
            self.kernel(tiled_mma, *ins, tb, gbw, *outs, par, mean2, rstd2, eps, a_layout, b_layout, epi_layout,
                        cluster_vmnk, a_bytes, b_bytes).launch(
                grid=(grid, 1, 1), block=(THREADS_BWD, 1, 1), stream=stream, use_pdl=self.pdl)

        @cute.kernel
        def kernel(self, tiled_mma: cute.TiledMma,
                   ta0: cute.CopyAtom, gA0: cute.Tensor, ta1: cute.CopyAtom, gA1: cute.Tensor,
                   ta2: cute.CopyAtom, gA2: cute.Tensor, ta3: cute.CopyAtom, gA3: cute.Tensor,
                   ta4: cute.CopyAtom, gA4: cute.Tensor,
                   tg0: cute.CopyAtom, gG0: cute.Tensor, tg1: cute.CopyAtom, gG1: cute.Tensor,
                   tg2: cute.CopyAtom, gG2: cute.Tensor, tg3: cute.CopyAtom, gG3: cute.Tensor,
                   tg4: cute.CopyAtom, gG4: cute.Tensor,
                   tx0: cute.CopyAtom, gX0: cute.Tensor, tx1: cute.CopyAtom, gX1: cute.Tensor,
                   tx2: cute.CopyAtom, gX2: cute.Tensor, tx3: cute.CopyAtom, gX3: cute.Tensor,
                   tx4: cute.CopyAtom, gX4: cute.Tensor,
                   tb: cute.CopyAtom, gbw: cute.Tensor,
                   to0: cute.CopyAtom, gO0: cute.Tensor, to1: cute.CopyAtom, gO1: cute.Tensor,
                   to2: cute.CopyAtom, gO2: cute.Tensor, to3: cute.CopyAtom, gO3: cute.Tensor,
                   to4: cute.CopyAtom, gO4: cute.Tensor,
                   par: cute.Tensor, mean2: cute.Tensor, rstd2: cute.Tensor, eps: Float32,
                   a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout, epi_layout: cute.ComposedLayout,
                   cluster_vmnk: cute.Layout, a_bytes: cutlass.Constexpr, b_bytes: cutlass.Constexpr):
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            tidx = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            nblk = cute.arch.grid_dim()[0]
            L = self.L
            A_in = ((ta0, gA0), (ta1, gA1), (ta2, gA2), (ta3, gA3), (ta4, gA4))
            G_in = ((tg0, gG0), (tg1, gG1), (tg2, gG2), (tg3, gG3), (tg4, gG4))
            X_in = ((tx0, gX0), (tx1, gX1), (tx2, gX2), (tx3, gX3), (tx4, gX4))
            O_out = ((to0, gO0), (to1, gO1), (to2, gO2), (to3, gO3), (to4, gO4))
            if warp == TMA_WARP:
                for l in cutlass.range_constexpr(L):
                    cpasync.prefetch_descriptor(A_in[l][0])
                    cpasync.prefetch_descriptor(X_in[l][0])
                    cpasync.prefetch_descriptor(O_out[l][0])
                    if cutlass.const_expr(l < self.gb_layers):
                        cpasync.prefetch_descriptor(G_in[l][0])
                cpasync.prefetch_descriptor(tb)

            smem = cutlass.utils.SmemAllocator()
            ab_bars = smem.allocate_array(cutlass.Int64, 2 * self.stages, byte_alignment=8)
            acc_bars = smem.allocate_array(cutlass.Int64, 2 * self.acc_stages, byte_alignment=8)
            x_bars = smem.allocate_array(cutlass.Int64, self.stages, byte_alignment=8)
            tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=8)
            sPar = smem.allocate_array(Float32, NPAR_BWD * L * HID, byte_alignment=16)
            sA = smem.allocate_tensor(Float32, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sG = smem.allocate_tensor(Float32, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sX = smem.allocate_tensor(Float32, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
            sB = smem.allocate_tensor(Float32, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
            sD = smem.allocate_tensor(Float32, epi_layout.outer, byte_alignment=1024, swizzle=epi_layout.inner)
            if tidx == 0:
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(x_bars + s, 32 * len(XF_WARPS_BWD))
            pbase = sPar.toint()
            parp = par.iterator.toint()
            for i in cutlass.range(tidx, NPAR_BWD * L * HID // 4, THREADS_BWD, unroll=1):
                sts4(pbase + 16 * i, ldg4(parp + 16 * i))

            ab = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread), tx_count=a_bytes,
                barrier_storage=ab_bars, cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            accp = pipeline.PipelineUmmaAsync.create(
                num_stages=self.acc_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(EPI_WARPS)),
                barrier_storage=acc_bars, cta_layout_vmnk=cluster_vmnk, defer_sync=True)
            tmem = cutlass.utils.TmemAllocator(
                tmem_holder, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (1 + len(EPI_WARPS))),
                allocator_warp_id=EPI_WARPS[0])
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * len(EPI_WARPS))
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((BM, HID))
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            thr_mma = tiled_mma.get_slice(0)
            rows = gA0.shape[0]
            m_tiles = cute.ceil_div(rows, BM)
            total = m_tiles * L

            if warp == TMA_WARP:
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                t = bid
                while t < total:
                    l, mt = t // m_tiles, t % m_tiles
                    gB = cute.local_tile(gbw, (HID, BK), (l, None))
                    tBsB, tBgB = cpasync.tma_partition(tb, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                                       cute.group_modes(thr_mma.partition_B(gB), 0, 3))
                    gflag = 1 + ((self.gb_layers - 1 - l) >> 31) if self.gb_layers > 0 else 0  # l < gb_layers
                    for p in cutlass.range_constexpr(2):  # the first pass's four k-blocks (g_a, g_b, h2), then h2 and W2^T's
                        for k in cutlass.range_constexpr(KB):
                            if cutlass.const_expr(p == 0):
                                ab.producer_acquire(ps, expected_tx=a_bytes * (2 + gflag))
                            else:
                                ab.producer_acquire(ps, expected_tx=a_bytes + b_bytes)
                            bar = ab.producer_get_barrier(ps)
                            for ll in cutlass.range_constexpr(L):
                                if l == ll:
                                    srcs = ((X_in[ll], sX),)
                                    if cutlass.const_expr(p == 0):
                                        srcs = srcs + ((A_in[ll], sA),) + (((G_in[ll], sG),) if ll < self.gb_layers else ())
                                    for src, dst in srcs:
                                        atom, gt = src
                                        g_ = cute.local_tile(gt, (BM, BK), (mt, None))
                                        tS, tG = cpasync.tma_partition(atom, 0, cute.make_layout(1),
                                                                       cute.group_modes(dst, 0, 3),
                                                                       cute.group_modes(thr_mma.partition_A(g_), 0, 3))
                                        cute.copy(atom, tG[(None, k)], tS[(None, ps.index)], tma_bar_ptr=bar)
                            if cutlass.const_expr(p == 1):
                                cute.copy(tb, tBgB[(None, k)], tBsB[(None, ps.index)], tma_bar_ptr=bar)
                            ab.producer_commit(ps)
                            ps.advance()
                    t = t + nblk
                ab.producer_tail(ps)

            if warp == MMA_WARP:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                aps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.acc_stages)
                t = bid
                while t < total:
                    for k in cutlass.range_constexpr(KB):  # the first pass's stages: released once the transform read them
                        cute.arch.mbarrier_wait(x_bars + cs.index, cs.phase)
                        ab.consumer_release(cs)
                        cs.advance()
                    accp.producer_acquire(aps)
                    acc = tCtAcc[(None, None, None, aps.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range_constexpr(KB):
                        cute.arch.mbarrier_wait(x_bars + cs.index, cs.phase)  # dx2 written over g_a's k-block
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            crd = (None, None, kb, cs.index)
                            cute.gemm(tiled_mma, acc, tCrA[crd], tCrB[crd], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab.consumer_release(cs)
                        cs.advance()
                    accp.producer_commit(aps)
                    aps.advance()
                    t = t + nblk
                accp.producer_tail(aps)

            if warp >= XF_WARPS_BWD[0] and warp <= XF_WARPS_BWD[-1]:
                xt = tidx - 32 * XF_WARPS_BWD[0]
                lane = xt & 31
                r = 16 * (xt >> 5) + (lane & 15)
                h = lane >> 4
                xs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                baseA, baseG, baseX = sA.iterator.toint(), sG.iterator.toint(), sX.iterator.toint()
                stage_bytes = BM * BK * 4
                m2p, r2p = mean2.iterator.toint(), rstd2.iterator.toint()
                t = bid
                while t < total:
                    l, mt = t // m_tiles, t % m_tiles
                    row = cutlass.min(mt * BM + r, rows - 1)
                    so = Int64(l * rows + row) * 4
                    mean = cute.arch.load(cute.make_ptr(Float32, m2p + so, cute.AddressSpace.gmem, assumed_align=4), Float32)
                    rstd = cute.arch.load(cute.make_ptr(Float32, r2p + so, cute.AddressSpace.gmem, assumed_align=4), Float32)
                    ph = pbase + (0 * L + l) * (HID * 4)
                    pg = pbase + (1 * L + l) * (HID * 4)
                    pb = pbase + (2 * L + l) * (HID * 4)
                    gflag = 1 + ((self.gb_layers - 1 - l) >> 31) if self.gb_layers > 0 else 0  # l < gb_layers
                    # pass 1: each lane's partial sums, chunk a (k-blocks 0 / 1) and chunk b (2 / 3), over its four values
                    s1a, s2a, s1b, s2b = [None] * 8, [None] * 8, [None] * 8, [None] * 8
                    dys = [None] * 16  # the row's dy, kept for the second pass (its g_a / g_b are not loaded again)
                    for k in cutlass.range_constexpr(KB):
                        ab.consumer_wait(xs)
                        sofs = xs.index * stage_bytes
                        for i in cutlass.range_constexpr(4):
                            c = 4 * h + i
                            q = 8 * k + c
                            off = sofs + _swz(r, c)
                            dy, x = self._part(lds4(baseA + off), baseG + off, gflag, lds4(baseX + off), ph, pg, pb, q,
                                               mean, rstd)
                            dys[4 * k + i] = dy
                            u1, u2 = ln_bwd_part(dy, x, mean, rstd, lds4(pg + 16 * q))
                            slot = 4 * (k & 1) + i
                            if cutlass.const_expr(k < 2):
                                s1a[slot], s2a[slot] = u1, u2
                            else:
                                s1b[slot], s2b[slot] = u1, u2
                        cute.arch.fence_view_async_shared()
                        cute.arch.mbarrier_arrive(x_bars + xs.index)
                        xs.advance()
                    # block_reduce_sum_half: v = s_a + s_b, the tree's first level (lanes j, j + 8) here, then the other
                    # half's four through a shuffle, the rest in both halves alike
                    l1 = [add(add(s1a[i], s1b[i]), add(s1a[4 + i], s1b[4 + i])) for i in range(4)]
                    l2 = [add(add(s2a[i], s2b[i]), add(s2a[4 + i], s2b[4 + i])) for i in range(4)]
                    s1 = _bsum_tree([cute.arch.shuffle_sync(v, offset=lane & 15, mask=FULL) for v in l1] +
                                    [cute.arch.shuffle_sync(v, offset=(lane & 15) + 16, mask=FULL) for v in l1])
                    s2 = _bsum_tree([cute.arch.shuffle_sync(v, offset=lane & 15, mask=FULL) for v in l2] +
                                    [cute.arch.shuffle_sync(v, offset=(lane & 15) + 16, mask=FULL) for v in l2])
                    # pass 2: x again (h2 reloaded), dy kept, dx2 = ln_backward_out into g_a's k-block slot, TF32
                    for k in cutlass.range_constexpr(KB):
                        ab.consumer_wait(xs)
                        sofs = xs.index * stage_bytes
                        for i in cutlass.range_constexpr(4):
                            c = 4 * h + i
                            q = 8 * k + c
                            off = sofs + _swz(r, c)
                            h2c = lds4(baseX + off)
                            x = [add(h2c[e], hb_) for e, hb_ in enumerate(lds4(ph + 16 * q))] if self.has_hb else h2c
                            dx = ln_bwd_out(dys[4 * k + i], x, mean, rstd, lds4(pg + 16 * q), s1, s2)
                            sts4(baseA + off, [tf32(v) for v in dx])
                        cute.arch.fence_view_async_shared()
                        cute.arch.mbarrier_arrive(x_bars + xs.index)
                        xs.advance()
                    t = t + nblk

            if warp >= EPI_WARPS[0] and warp <= EPI_WARPS[-1]:
                tmem.allocate(self.tmem_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(Float32)
                tmem.relinquish_alloc_permit()
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                etid = tidx % 128
                epi_tile = (BM, BK)
                t2r_atom = sm100_utils.get_tmem_load_op((BM, HID, BK), LayoutEnum.ROW_MAJOR, Float32, Float32, epi_tile,
                                                        False)
                tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_tile)
                t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc_epi[(None, None, 0, 0, 0)])
                thr_t2r = t2r.get_slice(etid)
                tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                tTR_c = thr_t2r.partition_D(cute.flat_divide(cute.make_identity_tensor((BM, HID)), epi_tile))
                tTR_rAcc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
                r2s = cute.make_tiled_copy_D(sm100_utils.get_smem_store_op(LayoutEnum.ROW_MAJOR, Float32, Float32, t2r),
                                             t2r)
                thr_r2s = r2s.get_slice(etid)
                tRS_sD = thr_r2s.partition_D(sD)
                tRS_rAcc = r2s.retile(tTR_rAcc)
                acs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.acc_stages)
                nsub = Int32(0)
                t = bid
                while t < total:
                    l, mt = t // m_tiles, t % m_tiles
                    accp.consumer_wait(acs)
                    for s in cutlass.range(HID // BK, unroll=1):
                        cute.copy(t2r, tTR_tAcc[(None, None, None, 0, s, acs.index)], tTR_rAcc)
                        if s == HID // BK - 1:
                            cute.arch.fence_view_async_tmem_load()
                            accp.consumer_release(acs)
                        buf = nsub % self.epi_stages
                        if warp == EPI_WARPS[0]:
                            cute.arch.cp_async_bulk_wait_group(self.epi_stages - 1, read=True)
                        epi_bar.arrive_and_wait()
                        cute.copy(r2s, tRS_rAcc, tRS_sD[(None, None, None, buf)])
                        cute.arch.fence_view_async_shared()
                        epi_bar.arrive_and_wait()
                        if warp == EPI_WARPS[0]:
                            for ll in cutlass.range_constexpr(L):
                                if l == ll:
                                    td, gd = O_out[ll]
                                    gD_epi = cute.flat_divide(cute.local_tile(gd, (BM, HID), (mt, 0)), epi_tile)
                                    tDsD, tDgD = cpasync.tma_partition(td, 0, cute.make_layout(1),
                                                                       cute.group_modes(sD, 0, 2),
                                                                       cute.group_modes(gD_epi, 0, 2))
                                    cute.copy(td, tDsD[(None, buf)], tDgD[(None, 0, s)])
                            cute.arch.cp_async_bulk_commit_group()
                        nsub = nsub + 1
                    acs.advance()
                    t = t + nblk
                if warp == EPI_WARPS[0]:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_bar.arrive_and_wait()
                tmem.free(tmem_ptr)

        def _part(self, ga, gaddr, gflag, h2c, ph, pg, pb, q, mean, rstd):
            hb = lds4(ph + 16 * q) if self.has_hb else None
            gb = lds4(gaddr) if self.gb_layers > 0 else None  # (a layer past gb_layers reads a stale stage: not selected)
            return _bwd_part(ga, gb, gflag, h2c, hb, lds4(pg + 16 * q), lds4(pb + 16 * q), mean, rstd, self.fast)


    def _bsum_tree(v):
        """block_reduce_sum_half's tree from level 1's eight sums (lanes 0 .. 7), as lane 0 sees it, plus +0."""
        v = list(v)
        n = 8
        while n > 1:
            n //= 2
            for jj in range(n):
                v[jj] = add(v[jj], v[jj + n])
        return add(v[0], Float32(0.0))


    def _fake(dtype, shape, stride, align=16):
        return cute.runtime.make_fake_tensor(dtype, tuple(shape), stride=tuple(stride), assumed_align=align)


    _compiled = {}  # never cleared: captured graphs launch these executables


    _dbg_dummy = {}


    def fwd(h_all, w2, par, eps, h2, act, mean1, rstd1, mean2, rstd2, *, fast, pdl=False, dbg=None):
        """The fused forward on torch's current stream. h_all [P, L * 128] (contiguous), w2 [L, 128, 128] (out, in), par
        [5, L, 128] = (b2, ln1 weight, ln1 bias, ln2 weight, ln2 bias) (params()); h2, act [L, P, 128] (h2 without its
        bias: radial_unified.bias_late's layout), mean / rstd [L, P] (or [L, P, 1])."""
        P, LH = h_all.shape
        L = LH // HID
        assert LH == L * HID and h_all.is_contiguous() and tuple(w2.shape) == (L, HID, HID) and w2.is_contiguous()
        assert tuple(par.shape) == (NPAR, L, HID) and par.is_contiguous()
        for t in (h2, act):
            assert tuple(t.shape) == (L, P, HID) and t.is_contiguous()
        for t in (mean1, rstd1, mean2, rstd2):  # [L, P] or the step's [L, P, 1]
            assert t.shape[0] == L and t.numel() == L * P and t.is_contiguous()
        key = ("fwd", L, bool(fast), bool(pdl), dbg is not None)
        fn = _compiled.get(key)
        if fn is None:
            m = cute.sym_int()
            vec = lambda: _fake(Float32, (cute.sym_int(),), (1,))  # noqa: E731
            mats = [_fake(Float32, (m, HID), (HID, 1)) for _ in range(10)]
            fn = _compiled[key] = cute.compile(
                _RadialFwd(L, fast, pdl, stamps=dbg is not None), _fake(Float32, (m, L * HID), (L * HID, 1)),
                _fake(Float32, (L * HID, HID), (HID, 1)), *mats, vec(), vec(), vec(), vec(), vec(),
                _fake(Int32, (cute.sym_int(),), (1,), 4), Float32(1e-5),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")
        if dbg is None:
            dbg = _dbg_dummy.get(h_all.device)
            if dbg is None:
                dbg = _dbg_dummy[h_all.device] = torch.zeros(4, dtype=torch.int32, device=h_all.device)
        hs = [h2[min(l, L - 1)] for l in range(5)]
        acts = [act[min(l, L - 1)] for l in range(5)]
        fn(h_all, w2.view(L * HID, HID), *hs, *acts, par.view(-1), mean1.view(-1), rstd1.view(-1), mean2.view(-1),
           rstd2.view(-1), dbg, float(eps))


    def params(b2, g1, be1, g2, be2):
        """fwd's parameter block [5, L, 128] (prepare it once: the step's weights are constants)."""
        return torch.stack([b2, g1, be1, g2, be2]).contiguous()


    def params_bwd(b2, g2, be2):
        """bwd2's parameter block [3, L, 128] = (b2, ln2 weight, ln2 bias): made once (step constants)."""
        return torch.stack([b2, g2, be2]).contiguous()


    def bwd2(mm, tmp, h2, w2t, par, mean2, rstd2, eps, *, fast, gb_layers, has_hb, pdl=False):
        """The fused LN2 backward + fc2 dgrad on torch's current stream: per layer l, dx2 = silu_ln_bwd(mm[l] (+ tmp[l] for
        l < gb_layers), h2[l] (+ b2[l] where has_hb), mean2, rstd2) and mm[l] = dx2 @ W2[l] (w2t[l] = W2[l]^T, [in, out]),
        in place of silu_ln_bwd_layers(..., dx = tmp) and the bmm into mm. mm / tmp / h2 [L, P, 128]; par [3, L, 128]
        (params_bwd); mean2 / rstd2 [L, P] or [L, P, 1]."""
        L, P, H = mm.shape
        assert H == HID and mm.is_contiguous() and h2.is_contiguous() and tuple(h2.shape) == (L, P, HID)
        assert tmp is None or (tmp.is_contiguous() and tuple(tmp.shape) == (L, P, HID))
        assert (tmp is None) == (gb_layers == 0) and 0 <= gb_layers <= L
        assert tuple(w2t.shape) == (L, HID, HID) and w2t.is_contiguous()
        assert tuple(par.shape) == (NPAR_BWD, L, HID) and par.is_contiguous()
        for t in (mean2, rstd2):
            assert t.shape[0] == L and t.numel() == L * P and t.is_contiguous()
        key = ("bwd2", L, bool(fast), int(gb_layers), bool(has_hb), bool(pdl))
        fn = _compiled.get(key)
        if fn is None:
            m = cute.sym_int()
            vec = lambda: _fake(Float32, (cute.sym_int(),), (1,))  # noqa: E731
            mats = [_fake(Float32, (m, HID), (HID, 1)) for _ in range(15)]
            fn = _compiled[key] = cute.compile(
                _RadialBwd2(L, fast, gb_layers, has_hb, pdl), *mats, _fake(Float32, (L * HID, HID), (HID, 1)), vec(),
                vec(), vec(), Float32(1e-5), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi")
        gas = [mm[min(l, L - 1)] for l in range(5)]
        gbs = [(tmp if tmp is not None else mm)[min(l, L - 1)] for l in range(5)]
        hxs = [h2[min(l, L - 1)] for l in range(5)]
        fn(*gas, *gbs, *hxs, w2t.view(L * HID, HID), par.view(-1), mean2.view(-1), rstd2.view(-1), float(eps))
    # %% quack end
