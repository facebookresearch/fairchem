"""
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

NVIDIA's fused radial-FC3/Wigner kernels for SM90 (H100, H200), vendored from
nvalchemi-models for UMA Nitro's experimental ``NITRO_RW=1`` program in
``_inference_sm90_fp32.py`` (``md_high_precision``). Only that program imports
this module, at its first call; importing it loads no CuTe DSL.

Source: NVIDIA nvalchemi-models, https://github.com/NVIDIA/nvalchemi-models
(pull request #3, "feat(uma): add optimized execution and shared FastF32
runtime"), commit 43a62f22af721b47ef8f5861fd908655e19c76d1.
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. Licensed under the Apache
License, Version 2.0, not the MIT license that covers the rest of fairchem. The
license text is at the end of this docstring, so it ships with this module; the
repository also keeps it in licenses/LICENSE.nvalchemi-models. See
UMA_NITRO_LICENSE_PROVENANCE.md.

Each upstream file below is one section, between ``# %% nvalchemi-models
module:`` markers, run as its own module (``<this module>.<section>``) by the
loader at the top; sections import each other as siblings. A section is the
upstream file with the top-level definitions NITRO_RW=1 does not reach removed
and its imports pruned to the names it keeps; package imports
(``nvalchemi_models....``) are rewritten as imports of sibling sections. The
code is otherwise unchanged. 7359 lines from 15 upstream files
(``nvalchemi_models/`` paths), with what each section drops:

- _kernels/fastf32/_compilation.py (_compilation): 24 of 87 lines; drops
  KernelCompileCacheInfo, _CachedKernel, _KernelCo, _Key, _KeyContra,
  cached_kernel
- _kernels/fastf32/validation.py (validation): 148 of 410 lines; drops
  CallCounters, ParameterBinding, TENSOR_ALIGNMENT, _SUPPORTED_BLOCK_K, __all__,
  _tensor_signature, check_guard_versions, check_parameter_binding,
  cuda_autocast_enabled, is_compiler_visible_tracing,
  parameter_binding_metadata, validate_block_k, validate_cuda_autocast_disabled,
  validate_flattened_address_range, validate_tensor_alignment
- _kernels/fastf32/linear/_validation.py (_validation): 7 of 44 lines; drops
  __all__
- _kernels/fastf32/linear/plan.py (plan): 209 of 1250 lines; drops BACKEND,
  BoundPreparedGroupedLinear, CTACapPerSM, GROUPED_SM80_BACKEND,
  GROUPED_SM90_BACKEND, GroupedLinearOperands, GroupedLinearRuntimeInfo,
  PreparedGroupedLinear, SchedulerPolicy, TILE_ROWS, _GroupedLinearAutograd,
  __all__, _expand_block_diagonal_matrices, _finish_grouped_linear_preparation,
  _load_grouped_backend, _make_work_table, _pack_weights, _prepare_weight_pack,
  _resolve_backward_block_k, _runtime_backend, _validate_backend_tuning,
  _validate_cta_cap_per_sm, _validate_paths, _validate_scheduler_policy,
  prepare_block_diagonal_linear, prepare_dense_linear, prepare_grouped_linear
- models/uma/_kernels/_fp16x3.py (_fp16x3): 97 of 102 lines; drops
  PRODUCT_UNSCALE
- models/uma/_kernels/radial_wigner.py (radial_wigner): 64 of 442 lines; drops
  PreparedRadialWigner.__call__, PreparedRadialWigner.from_grouped_plan,
  RadialWignerInput, _MODE_WIDTHS, _RadialWigner, __all__,
  _canonical_edge_layout, _check_modes, _check_tensor, _check_weight_pack,
  _native_module, _radial_wigner_backward_out, _radial_wigner_forward_out,
  _validate_inputs
- models/uma/_kernels/common/row_scaling.py (row_scaling): 46 of 46 lines
- models/uma/_kernels/common/radial_wigner_math.py (radial_wigner_math): 52 of
  97 lines; drops ordered_dot_pair, radial_wigner_epilogue
- models/uma/_kernels/sm90/radial_wigner/_cache_policy.py (_cache_policy): 18 of
  18 lines
- models/uma/_kernels/sm90/radial_wigner/partial_sums.py (partial_sums): 110 of
  110 lines
- models/uma/_kernels/sm90/radial_wigner/split.py (split): 275 of 278 lines;
  drops __all__
- models/uma/_kernels/sm90/radial_wigner/forward_small.py (forward_small): 1560
  of 1570 lines; drops BAR_MMA, PROD_ORDER, __all__
- models/uma/_kernels/sm90/radial_wigner/forward.py (forward): 2276 of 2288
  lines; drops BAR_MMA, NSTEP_B, PROD_ORDER, __all__
- models/uma/_kernels/sm90/radial_wigner/backward.py (backward): 2025 of 2058
  lines; drops WIG_ROW, __all__, _log2, _x_copy
- models/uma/_kernels/sm90/radial_wigner/runtime.py (runtime): 448 of 527 lines;
  drops run_backward_out, run_forward_out

One edit goes beyond imports. In models/uma/_kernels/radial_wigner.py,

    if get_backend(weight.device).name != "sm90":

became

    if torch.cuda.get_device_capability(weight.device) != (9, 0):

The SM90 check reads the device capability instead of nvalchemi-models' backend
registry (_registry.get_backend), which would bring its whole backend and
UMA-spec catalogue; the same devices pass, and an sm_80 device gets the same
ValueError.

The sections whose upstream files start with ``from __future__ import
annotations`` (_FUTURE) are compiled with that flag, the others without it; the
line itself is blank here, because a ``__future__`` import cannot sit inside the
``if TYPE_CHECKING:`` block that holds the sections.

The kernels need the CuTe DSL (``nvidia-cutlass-dsl`` >= 4.9), CUDA Python
and the Apache TVM FFI runtime, which fairchem-core declares.

License of this module, as in licenses/LICENSE.nvalchemi-models:

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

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
_MARKER = "# %% nvalchemi-models module: "
_END_MARKER = "# %% nvalchemi-models end"
_FUTURE = frozenset(
    {
        "_compilation",
        "validation",
        "plan",
        "_fp16x3",
        "radial_wigner",
        "radial_wigner_math",
        "runtime",
    }
)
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
        flags = __future__.annotations.compiler_flag if name in _FUTURE else 0
        code = compile(
            self.sections[name], __file__, "exec", flags=flags, dont_inherit=True
        )
        exec(code, module.__dict__)


if not any(getattr(f, "package", None) == __name__ for f in sys.meta_path):
    _importer = _SectionImporter()
    _importer.package = __name__
    sys.meta_path.insert(0, _importer)


if TYPE_CHECKING:  # the sections run through _SectionImporter
    # %% nvalchemi-models module: _compilation  (nvalchemi_models/_kernels/fastf32/_compilation.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Common compile-cache coordination with explicit per-cache maintenance."""



    import logging
    from typing import TYPE_CHECKING, ParamSpec, TypeVar

    if TYPE_CHECKING:
        from collections.abc import Callable

    _LOGGER = logging.getLogger("nvalchemi_models._kernels.fastf32")
    _P = ParamSpec("_P")
    _Kernel = TypeVar("_Kernel")


    def compile_kernel(compiler: Callable[_P, _Kernel], *args: _P.args, **kwargs: _P.kwargs) -> _Kernel:
        """Log one cold compile attempt, forwarding all of the compiler's arguments."""
        operation = args[0] if args else None
        name = getattr(operation, "__qualname__", type(operation).__qualname__)
        _LOGGER.info("Compiling FastF32 %s (%s)", name, kwargs.get("options", "default target"))
        return compiler(*args, **kwargs)
    # %% nvalchemi-models module: validation  (nvalchemi_models/_kernels/fastf32/validation.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Common host validation and frozen-state guards for FastF32 kernels."""



    from dataclasses import dataclass

    import torch

    INT32_MAX = 2**31 - 1
    _DEFAULT_PATH_WIDTH = 128


    def require_plain_int(name: str, value: object, *, positive: bool = False) -> int:
        """Validate an ordinary Python integer used by a kernel plan."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if positive and value <= 0:
            raise ValueError(f"{name} must be positive")
        if not positive and value < 0:
            raise ValueError(f"{name} must be non-negative")
        if value > INT32_MAX:
            raise ValueError(f"{name} exceeds the int32 kernel range")
        return value


    def validate_packed_group_range(
        *,
        route_count: int,
        groups_per_route: int,
        path_width: int = _DEFAULT_PATH_WIDTH,
    ) -> None:
        """Keep the largest packed-weight group offset representable by int32."""
        if route_count <= 0 or groups_per_route <= 0:
            raise ValueError("route_count and groups_per_route must be positive")
        if path_width <= 0:
            raise ValueError("path_width must be positive")
        maximum_packed_groups = INT32_MAX // (path_width * path_width)
        if route_count > maximum_packed_groups // groups_per_route:
            raise ValueError("route_count * groups_per_route exceeds the safe int32 packed-group range")


    def _tensor_version(name: str, tensor: torch.Tensor) -> int:
        try:
            return int(tensor._version)
        except RuntimeError as error:
            raise ValueError(
                f"{name} must track a PyTorch version counter; create it outside torch.inference_mode()"
            ) from error


    def _root_tensor(tensor: torch.Tensor) -> torch.Tensor:
        """Return the oldest PyTorch view base while preserving object identity."""
        root = tensor
        seen = {id(root)}
        while isinstance(root._base, torch.Tensor):
            root = root._base
            if id(root) in seen:
                raise RuntimeError("unexpected cycle in the PyTorch tensor view chain")
            seen.add(id(root))
        return root


    def _view_signature(tensor: torch.Tensor) -> tuple[object, ...]:
        return (
            tensor.device,
            tensor.dtype,
            tuple(tensor.shape),
            tuple(tensor.stride()),
            int(tensor.storage_offset()),
            int(tensor.data_ptr()),
            bool(tensor.requires_grad),
        )


    @dataclass(frozen=True, slots=True)
    class TensorGuard:
        """Keep a tensor and its root alive and reject stale prepared state."""

        name: str
        source: torch.Tensor
        root: torch.Tensor
        source_version: int
        root_version: int
        view_signature: tuple[object, ...]
        version_sentinel: torch.Tensor

        @classmethod
        def capture(cls, name: str, source: torch.Tensor) -> TensorGuard:
            root = _root_tensor(source)
            source_version = _tensor_version(name, source)
            # A zero-element tensor provides an independent version counter.  The
            # custom-op dispatcher may shift every input version uniformly, so the
            # compiled path compares counters rather than absolute integers.
            with torch.inference_mode(False):
                version_sentinel = torch.empty(
                    0,
                    dtype=torch.uint8,
                    device=source.device,
                )
            if source_version:
                set_version = getattr(torch._C._autograd, "_unsafe_set_version_counter", None)
                if set_version is not None:
                    try:
                        # Only initialize our fresh, unshared sentinel. Never reset
                        # a source counter or hide a mutation from autograd.
                        set_version([version_sentinel], [source_version])
                    except (AttributeError, RuntimeError, TypeError):
                        pass
                if int(version_sentinel._version) != source_version:
                    # Retain compatibility if this optional Torch API is absent,
                    # raises, or does not implement the expected counter semantics.
                    with torch.inference_mode(False):
                        version_sentinel = torch.empty_like(version_sentinel)
                    for _ in range(source_version):
                        torch.autograd.graph.increment_version(version_sentinel)
            return cls(
                name=name,
                source=source,
                root=root,
                source_version=source_version,
                root_version=_tensor_version(name, root),
                view_signature=_view_signature(source),
                version_sentinel=version_sentinel,
            )

        def check(self) -> None:
            if _root_tensor(self.source) is not self.root:
                raise RuntimeError(f"{self.name} view identity changed after preparation")
            if _view_signature(self.source) != self.view_signature:
                raise RuntimeError(f"{self.name} view metadata changed after preparation")
            if _tensor_version(self.name, self.source) != self.source_version:
                raise RuntimeError(f"{self.name} was modified after preparation")
            if _tensor_version(self.name, self.root) != self.root_version:
                raise RuntimeError(f"the root tensor of {self.name} was modified after preparation")


    def custom_op_guard_state(
        *guard_groups: tuple[TensorGuard, ...],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Flatten prepared tensors and their independent version sentinels."""
        guards = tuple(guard for group in guard_groups for guard in group)
        return (
            [guard.source for guard in guards],
            [guard.version_sentinel for guard in guards],
        )
    # %% nvalchemi-models module: _validation  (nvalchemi_models/_kernels/fastf32/linear/_validation.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Compatibility aliases for the shared FastF32 validation API."""

    from .validation import INT32_MAX as _INT32_MAX
    from .validation import validate_packed_group_range as _validate_packed_group_range
    # %% nvalchemi-models module: plan  (nvalchemi_models/_kernels/fastf32/linear/plan.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """
    Static planning for architecture-native grouped BF16x6 forward and input dX.

    Preparation folds path coefficients into frozen square path matrices, creates
    their three-term BF16 residual representations, and builds the forward and
    reversed reduction tables.  Those operations happen once; each direction then
    needs a single CuTe DSL kernel launch.
    """



    import math
    from dataclasses import dataclass, field
    from numbers import Real
    from typing import TYPE_CHECKING

    import torch

    from ._validation import _INT32_MAX, _validate_packed_group_range
    from .validation import TensorGuard as _TensorGuard
    from .validation import require_plain_int as _require_plain_int

    if TYPE_CHECKING:
        from collections.abc import Sequence
    PATH_WIDTH = 128
    _SUPPORTED_PATH_WIDTHS = frozenset({96, PATH_WIDTH})


    def _validate_path_width(value: object, *, name: str = "path_width") -> int:
        """Return one qualified compile-time grouped-path width."""
        path_width = _require_plain_int(name, value, positive=True)
        if path_width not in _SUPPORTED_PATH_WIDTHS:
            supported = ", ".join(str(width) for width in sorted(_SUPPORTED_PATH_WIDTHS))
            raise ValueError(f"{name} must be one of: {supported}")
        return path_width


    @dataclass(frozen=True, slots=True)
    class GroupedLinearPath:
        """Describe one shared-weight square repeated linear path.

        Offsets are FP32 element offsets in one row of the flat source and
        destination. ``repeat_count`` expands a path into adjacent components, each
        ``path_width`` channels wide, that reuse the same matrix. Preparation folds the
        scalar ``coefficient`` into that frozen matrix.
        """

        input_offset: int
        output_offset: int
        repeat_count: int = 1
        coefficient: float = 1.0
        path_width: int = PATH_WIDTH

        def __post_init__(self) -> None:
            """Validate and canonicalize one path description."""
            _require_plain_int("input_offset", self.input_offset)
            _require_plain_int("output_offset", self.output_offset)
            _require_plain_int("repeat_count", self.repeat_count, positive=True)
            path_width = _validate_path_width(self.path_width)
            if self.input_offset % path_width:
                raise ValueError(f"input_offset must be a multiple of {path_width}")
            if self.output_offset % path_width:
                raise ValueError(f"output_offset must be a multiple of {path_width}")
            if isinstance(self.coefficient, bool) or not isinstance(self.coefficient, Real):
                raise TypeError("coefficient must be a real number")
            coefficient = float(self.coefficient)
            if not math.isfinite(coefficient):
                raise ValueError("coefficient must be finite")
            object.__setattr__(self, "coefficient", coefficient)

            component_width = self.repeat_count * path_width
            if self.input_offset > _INT32_MAX - component_width:
                raise ValueError("path input components exceed the int32 kernel range")
            if self.output_offset > _INT32_MAX - component_width:
                raise ValueError("path output components exceed the int32 kernel range")


    def _validate_weights(
        weights: Sequence[torch.Tensor],
        *,
        path_width: int,
    ) -> tuple[tuple[torch.Tensor, ...], int, tuple[_TensorGuard, ...]]:
        path_width = _validate_path_width(path_width)
        if isinstance(weights, torch.Tensor):
            raise TypeError("weights must be a sequence of square path matrices or route banks")
        tensors = tuple(weights)
        if not tensors:
            raise ValueError("weights must contain at least one tensor")
        if len(tensors) > _INT32_MAX:
            raise ValueError("the number of weights exceeds the int32 kernel range")

        first_device: torch.device | None = None
        route_count: int | None = None
        banks: list[torch.Tensor] = []
        guards: list[_TensorGuard] = []
        for index, weight in enumerate(tensors):
            name = f"weights[{index}]"
            if not isinstance(weight, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if weight.device.type != "cuda":
                raise ValueError(f"{name} must be a CUDA tensor")
            if weight.dtype != torch.float32:
                raise TypeError(f"{name} must have dtype torch.float32")
            if weight.ndim == 2 and tuple(weight.shape) == (path_width, path_width):
                bank = weight.unsqueeze(0)
            elif weight.ndim == 3 and tuple(weight.shape[1:]) == (
                path_width,
                path_width,
            ):
                bank = weight
            else:
                raise ValueError(
                    f"{name} must have shape [{path_width},{path_width}] or "
                    f"[routes,{path_width},{path_width}]"
                )
            if any(stride <= 0 for stride in weight.stride()):
                raise ValueError(f"{name} must have positive strides")
            if weight.requires_grad:
                raise ValueError(f"{name} must be frozen (requires_grad=False)")
            if first_device is None:
                first_device = weight.device
            elif weight.device != first_device:
                raise ValueError("all weights must be on the same CUDA device")
            if route_count is None:
                route_count = int(bank.shape[0])
                if route_count <= 0:
                    raise ValueError("at least one route is required")
            elif int(bank.shape[0]) != route_count:
                raise ValueError("all weight banks must contain the same routes")
            banks.append(bank)
            guards.append(_TensorGuard.capture(name, weight))

        assert route_count is not None  # noqa: S101 - nonempty validated tensor sequence
        _validate_packed_group_range(
            route_count=route_count,
            groups_per_route=len(tensors),
            path_width=path_width,
        )
        return tuple(banks), route_count, tuple(guards)


    def _validate_bias_metadata(
        bias: torch.Tensor | None,
        *,
        output_width: int,
        device: torch.device,
    ) -> None:
        """Validate an optional frozen dense-linear bias without packing it."""
        if bias is None:
            return
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a torch.Tensor or None")
        if bias.dtype != torch.float32:
            raise TypeError("bias must have dtype torch.float32")
        if bias.ndim != 1 or tuple(bias.shape) != (output_width,):
            raise ValueError(f"bias must have shape [{output_width}]")
        if bias.device != device:
            raise ValueError("bias and weight must share a device")
        if bias.requires_grad:
            raise ValueError("bias must be frozen (requires_grad=False)")


    def _prepare_bias(
        bias: torch.Tensor | None,
        *,
        output_width: int,
        device: torch.device,
        retain_source_guard: bool = True,
    ) -> tuple[torch.Tensor | None, tuple[_TensorGuard, ...]]:
        """Copy an optional bias into an aligned immutable epilogue buffer."""
        _validate_bias_metadata(bias, output_width=output_width, device=device)
        if bias is None:
            return None, ()
        if bias.device.type != "cuda":
            raise ValueError("bias must be a CUDA tensor")

        source_guard = _TensorGuard.capture("source bias", bias)
        # Clone even a contiguous offset view so the kernel always receives an
        # independently aligned vector while stale-state checks retain the source.
        with torch.inference_mode(False):
            packed_bias = bias.clone(memory_format=torch.contiguous_format)
        packed_guard = _TensorGuard.capture("packed bias", packed_bias)
        source_guard.check()
        guards = (source_guard, packed_guard) if retain_source_guard else (packed_guard,)
        return packed_bias, guards


    @dataclass(frozen=True, slots=True)
    class _PreparedWeightPack:
        """Immutable BF16x6 forward/dX weights with stale-state guards."""

        forward_big: torch.Tensor = field(repr=False)
        forward_small: torch.Tensor = field(repr=False)
        backward_big: torch.Tensor = field(repr=False)
        backward_small: torch.Tensor = field(repr=False)
        route_count: int
        source_guards: tuple[_TensorGuard, ...] = field(repr=False)
        derived_guards: tuple[_TensorGuard, ...] = field(repr=False)

        @property
        def device(self) -> torch.device:
            return self.forward_big.device

        def check(self) -> None:
            for guard in (*self.source_guards, *self.derived_guards):
                guard.check()
    # %% nvalchemi-models module: _fp16x3  (nvalchemi_models/models/uma/_kernels/_fp16x3.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
    # SPDX-License-Identifier: Apache-2.0

    """Prepare frozen weight planes for UMA's three-product SM90 kernels.

    Weights use a fixed power-of-two scale of 256 before splitting into leading
    FP16 values and FP16 residuals. The native predictor supplies separate producer
    scales for live operands; consumers account for both scales in FP32. This does
    not provide full-range FP32 equivalence, and weight overflow is rejected during
    preparation instead of being saturated.
    """



    from collections.abc import Sequence

    import torch

    from .plan import GroupedLinearPath, _PreparedWeightPack, _validate_weights
    from .validation import TensorGuard

    OPERAND_SCALE = 256.0


    def _split_scaled_fp16(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split frozen FP32 weights, rejecting overflow instead of saturating.

        The value check synchronizes during preparation only. Live activation and
        gradient splitting is performed by the kernel, without a host value read.
        """
        if not isinstance(values, torch.Tensor) or values.dtype != torch.float32:
            raise TypeError("scaled FP16 weights must be a torch.float32 tensor")
        if values.requires_grad:
            raise ValueError("scaled FP16 weights must be frozen (requires_grad=False)")
        with torch.inference_mode(False):
            scaled = values * OPERAND_SCALE
            leading = scaled.to(torch.float16)
            if not bool(torch.isfinite(leading).all().item()):
                raise ValueError("scaled FP16 weights must be finite and fit the FP16 range")
            residual = (scaled - leading.float()).to(torch.float16)
            return leading.contiguous(), residual.contiguous()


    def prepare_fp16x3_weights(
        weights: Sequence[torch.Tensor],
        paths: tuple[GroupedLinearPath, ...],
        *,
        path_width: int = 128,
        guard_sources: Sequence[torch.Tensor] | None = None,
        retain_source_guards: bool = True,
    ) -> _PreparedWeightPack:
        """Pack route-major canonical matrices once for matched forward and dX."""
        if not isinstance(retain_source_guards, bool):
            raise TypeError("retain_source_guards must be a bool")
        tensors, route_count, block_guards = _validate_weights(weights, path_width=path_width)
        if len(tensors) != len(paths):
            raise ValueError("weights and paths must have the same non-zero length")
        if any(not isinstance(path, GroupedLinearPath) for path in paths):
            raise TypeError("every path must be a GroupedLinearPath")
        if any(path.path_width != path_width for path in paths):
            raise ValueError("all paths must use the supplied path_width")
        source_guards = (
            block_guards
            if guard_sources is None
            else tuple(
                TensorGuard.capture(f"source weights[{index}]", tensor)
                for index, tensor in enumerate(guard_sources)
            )
        )
        with torch.inference_mode(False):
            canonical = torch.stack(
                [weight * path.coefficient for weight, path in zip(tensors, paths, strict=True)],
                dim=1,
            ).reshape(route_count * len(paths), path_width, path_width)
            backward_big, backward_small = _split_scaled_fp16(canonical)
            forward_big = backward_big.transpose(-2, -1).contiguous()
            forward_small = backward_small.transpose(-2, -1).contiguous()
        for guard in (*block_guards, *source_guards):
            guard.check()
        derived_guards = tuple(
            TensorGuard.capture(name, tensor)
            for name, tensor in (
                ("packed forward leading", forward_big),
                ("packed forward residual", forward_small),
                ("packed backward leading", backward_big),
                ("packed backward residual", backward_small),
            )
        )
        return _PreparedWeightPack(
            forward_big=forward_big,
            forward_small=forward_small,
            backward_big=backward_big,
            backward_small=backward_small,
            route_count=route_count,
            source_guards=source_guards if retain_source_guards else (),
            derived_guards=derived_guards,
        )
    # %% nvalchemi-models module: radial_wigner  (nvalchemi_models/models/uma/_kernels/radial_wigner.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Matched radial-FC3 / Wigner fusion with compiler-owned output buffers.

    Both architectures retain the narrow radial source for backward recomputation;
    neither materializes the full edge-by-1536 radial or radial-gradient arena.
    """



    from dataclasses import dataclass

    import torch
    from torch import Tensor

    from .plan import GroupedLinearPath, _prepare_bias
    from .validation import custom_op_guard_state


    @dataclass(frozen=True, slots=True)
    class PreparedRadialWigner:
        """Reuse frozen UMA-S radial-FC3 packs and their mutation guards."""

        forward_big: Tensor
        forward_small: Tensor
        bias: Tensor
        backward_big: Tensor
        backward_small: Tensor
        guards: list[Tensor]
        sentinels: list[Tensor]

        @classmethod
        def from_fp32_weight(cls, weight: Tensor, bias: Tensor) -> PreparedRadialWigner:
            """Prepare bounded-range FP16x3 radial FC3 weights once for SM90.

            The native UMA-S SM90 predictor supplies producer row scales for live
            source values and radial adjoints. Direct calls without that metadata
            retain the fixed-256 FP16 split domain. Weight packing stays fixed-scale.
            """
            from ._fp16x3 import prepare_fp16x3_weights

            if not isinstance(weight, Tensor) or tuple(weight.shape) != (1536, 128):
                raise ValueError("UMA-S radial FC3 weights must have shape (1536, 128)")
            if bias is None:
                raise ValueError("UMA-S radial FC3 requires a bias tensor")
            if torch.cuda.get_device_capability(weight.device) != (9, 0):
                raise ValueError("FP16x3 radial FC3 requires SM90")
            paths = tuple(GroupedLinearPath(0, group * 128) for group in range(12))
            blocks = tuple(weight.reshape(12, 128, 128).transpose(-1, -2).unbind(0))
            weights = prepare_fp16x3_weights(blocks, paths, guard_sources=(weight,))
            packed_bias, bias_guards = _prepare_bias(bias, output_width=1536, device=weight.device)
            guards, sentinels = custom_op_guard_state(
                weights.source_guards, weights.derived_guards, bias_guards
            )
            return cls(
                weights.forward_big,
                weights.forward_small,
                packed_bias,
                weights.backward_big,
                weights.backward_small,
                guards,
                sentinels,
            )
    # %% nvalchemi-models module: row_scaling  (nvalchemi_models/models/uma/_kernels/common/row_scaling.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Power-of-two scales produced alongside FP32 operand rows."""

    import cutlass
    import cutlass.cute as cute


    @cute.jit
    def row_scale_from_amax(amax: cutlass.Float32) -> cutlass.Float32:
        """Place a finite row maximum in [8192, 16384), with bounded exponents.

        The remaining factor-of-two headroom permits the complex 3M sum. The
        physical FP32 values stay unchanged; only the FP16 consumer applies this
        scale. Zero rows retain the original scale. Nonfinite inputs are propagated
        by the consumer instead of being clipped or converted to finite values.
        """
        bits = amax.bitcast(cutlass.Uint32)
        exponent_bits = bits & cutlass.Uint32(0x7F800000)
        # Unsigned throughout: exponent field 267 can set the sign bit before clamping.
        scale_bits = cutlass.Uint32(0x85800000) - exponent_bits
        if scale_bits < cutlass.Uint32(0x0D800000):
            scale_bits = cutlass.Uint32(0x0D800000)
        if scale_bits > cutlass.Uint32(0x71800000):
            scale_bits = cutlass.Uint32(0x71800000)
        scale = scale_bits.bitcast(cutlass.Float32)
        if amax == cutlass.Float32(0.0):
            scale = cutlass.Float32(256.0)
        if exponent_bits == cutlass.Uint32(0x7F800000):
            scale = cutlass.Float32(1.0)
        return scale


    @cute.jit
    def row_unscale_factor(scale: cutlass.Float32) -> cutlass.Float32:
        """Return exactly 1/(256*scale) for our producer's bounded row scales.

        The caller supplies scale=2**e with e in [-100,100], including the
        producer's zero/nonfinite fallbacks. Its FP32 exponent bits are e+127;
        the result's exponent is 119-e. Both values are positive normals, so
        subtracting the bit pattern constructs the exact result without division.
        This helper is not a reciprocal for arbitrary FP32 inputs.
        """
        bits = scale.bitcast(cutlass.Uint32)
        return (cutlass.Uint32(0x7B000000) - bits).bitcast(cutlass.Float32)
    # %% nvalchemi-models module: radial_wigner_math  (nvalchemi_models/models/uma/_kernels/common/radial_wigner_math.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Register-local math shared by the fused SM80 and SM90 radial/Wigner schedules.

    The schedules own loads, fragment layouts, synchronization, and reductions.
    These helpers expand at compile time without an intermediate global tensor.
    """



    import cutlass
    import cutlass.cute as cute

    # (first node-feature row, row count, (output mode, output row, Wigner offset)).
    PAIRS = (
        (0, 1, ((0, 0, 0),)),
        (1, 3, ((0, 1, 4),)),
        (4, 5, ((0, 2, 20),)),
        (1, 3, ((1, 0, 7), (1, 2, 1))),
        (4, 5, ((1, 1, 25), (1, 3, 15))),
        (4, 5, ((2, 0, 30), (2, 1, 10))),
    )


    @cute.jit
    def _zero_like(value):
        if cutlass.const_expr(isinstance(value, cute.TensorSSA)):
            zero = cute.full(value.shape, 0.0, cutlass.Float32)
        else:
            zero = cutlass.Float32(0.0)
        return zero


    @cute.jit
    def ordered_dot(lhs, rhs, rows: cutlass.Constexpr, zero_init: cutlass.Constexpr = False):
        """Preserve each schedule's operand order and left-to-right FP32 sum."""
        if cutlass.const_expr(zero_init):
            result = _zero_like(lhs[0])
            for j in cutlass.range_constexpr(rows):
                result = result + lhs[j] * rhs[j]
        else:
            result = lhs[0] * rhs[0]
            for j in cutlass.range_constexpr(1, rows):
                result = result + lhs[j] * rhs[j]
        return result


    @cute.jit
    def local_adjoint(grad, radial, rotated):
        """Return one radial-gradient term and the rotation's incoming gradient."""
        return grad * rotated, grad * radial
    # %% nvalchemi-models module: _cache_policy  (nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/_cache_policy.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Fractional L2 policies through the public CuTe 4.9 API."""

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu.cache_policy import CachePolicy


    def make_l2_policy(kind: str):
        """Retain fraction 1.0, primary priority, and default secondary priority."""
        priority = {
            "evict_first": cute.CacheEvictionPriority.EVICT_FIRST,
            "evict_last": cute.CacheEvictionPriority.EVICT_LAST,
            "evict_normal": cute.CacheEvictionPriority.EVICT_NORMAL,
        }[kind]
        return cutlass.Int64(CachePolicy(fraction=1.0, primary_priority=priority).ir_value())
    # %% nvalchemi-models module: partial_sums  (nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/partial_sums.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """FP32 partial sums shared by the matched radial-FC3 kernels."""

    import cutlass
    import cutlass.cute as cute


    @cute.jit
    def add_partial(total: cute.Tensor, partial: cute.Tensor):
        """Call only after all WGMMA writers of partial have retired."""
        for index in cutlass.range_constexpr(cute.size(total)):
            total[index] = cute.math.add(
                total[index],
                partial[index],
                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                ftz=False,
            )


    # Fixed-scale calls use 256 for both operands. Row-scaled calls use the
    # producer scale for the live operand and supply their own correction factor.
    PRODUCT_UNSCALE = 2.0**-16


    def split_scaled_fp16(values, scale=256.0):
        scaled = values * cutlass.Float32(scale)
        leading = scaled.to(cutlass.Float16)
        return leading, (scaled - leading.to(cutlass.Float32)).to(cutlass.Float16)


    @cute.jit
    def store_row_max_bits(maxima, row, value, lane, lanes: cutlass.Constexpr):
        """Merge this visitor's disjoint channel subset into its warp-owned row.

        The existing full-VG handoff barrier separates updates from different
        visitors. Within one VG, steps own disjoint rows; only one lane writes
        each reduced value. Positive FP32 bit ordering retains nonfinite inputs.
        """
        if cutlass.const_expr(lanes == 8):
            for bit in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(value, offset=1 << bit)
                value = cutlass.max(value, other)
        else:
            # Both reductions execute in every lane with the default full mask.
            # Magnitude bits are nonnegative, so zero excludes the other row.
            lower = value if lane < 16 else cutlass.Int32(0)
            upper = cutlass.Int32(0) if lane < 16 else value
            lower = cute.arch.warp_redux_sync(lower, kind="max")
            upper = cute.arch.warp_redux_sync(upper, kind="max")
            value = lower if lane < 16 else upper
        if lane % lanes == 0:
            maxima[row] = cutlass.max(maxima[row], value)


    @cute.jit
    def merge_owned_row_max_bits(maxima, row, value, lane, lanes: cutlass.Constexpr):
        """Merge one visitor into the register owned by each of this warp's rows.

        Lanes 0..15 retain rows 0..15 across all visitors. Every lane participates
        in the full-mask collectives; the final predicate only guards a register
        update. The unchanged shared-memory helper remains available to N64.
        """
        row_base = (row & cutlass.Int32(15)) - lane // lanes
        delta = lane - row_base
        if cutlass.const_expr(lanes == 8):
            for bit in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(value, offset=1 << bit)
                value = cutlass.max(value, other)
            value = cute.arch.shuffle_sync(value, (delta & cutlass.Int32(3)) * 8)
        else:
            lower = value if lane < 16 else cutlass.Int32(0)
            upper = cutlass.Int32(0) if lane < 16 else value
            lower = cute.arch.warp_redux_sync(lower, kind="max")
            upper = cute.arch.warp_redux_sync(upper, kind="max")
            value = lower if (delta & cutlass.Int32(1)) == 0 else upper
        if delta.bitcast(cutlass.Uint32) < cutlass.Uint32(32 // lanes):
            maxima[0] = cutlass.max(maxima[0], value)


    @cute.jit
    def rescale_rows(acc: cute.Tensor, factor0, factor1):
        """Correct the two rows of a public m64n128 FP32 accumulator."""
        for column in cutlass.range_constexpr(16):
            for row in cutlass.range_constexpr(2):
                factor = factor0 if row == 0 else factor1
                part = acc[((None, row, column), 0, 0)]
                part.store(part.load() * factor)


    @cute.jit
    def add_scaled_partial(total: cute.Tensor, partial: cute.Tensor, factor0, factor1):
        """Correct a retired native K32 partial before the existing FP32 fold.

        Each 128-channel radial group has its own row scale. The accumulator
        remains in original units across groups; no additional wait is needed.
        """
        for column in cutlass.range_constexpr(16):
            for row in cutlass.range_constexpr(2):
                factor = factor0 if row == 0 else factor1
                for adjacent in cutlass.range_constexpr(2):
                    index = ((adjacent, row, column), 0, 0)
                    total[index] = cute.math.fma(
                        partial[index],
                        factor,
                        total[index],
                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                        ftz=False,
                    )
    # %% nvalchemi-models module: split  (nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/split.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Per-call source-range bucketing of the edge list for L2 locality of gathers.

    Bucket b holds the edges whose source node lies in [b*nodes/P, (b+1)*nodes/P).
    ``count`` writes one histogram per1024-edge chunk. Small histograms are scanned
    independently in each scatter CTA, requiring only two launches; larger ones use
    an explicit in-place prefix kernel. ``scatter`` lists every bucket contiguously
    in global edge order.  The fused forward walks its tiles over
    this permutation, so each phase of the run gathers source features from only
    1/P of x_full.  Only the visiting order changes: every edge is computed exactly
    once with unchanged arithmetic.
    """

    import cutlass
    import cutlass.cute as cute
    from cutlass.memory import SmemAllocator

    SPLIT_THREADS = 256
    SPLIT_ITEMS = 4  # edges per thread
    SPLIT_CHUNK = SPLIT_THREADS * SPLIT_ITEMS
    SPLIT_WARPS = SPLIT_THREADS // 32
    NSLOT = SPLIT_ITEMS * SPLIT_WARPS  # (item, warp) slots, in edge order
    MAX_BUCKETS = 8


    class EdgeBuckets:
        def __init__(self, buckets: int, fused_prefix: bool = False):
            assert 1 <= buckets <= MAX_BUCKETS  # noqa: S101 - Internal compile-time bucket geometry.
            self.buckets = buckets
            self.fused_prefix = fused_prefix

        @cute.jit
        def _bucket(self, src, nodes):
            """Exact floor(src*P/nodes) using at most three quotient bits.

            Valid endpoints satisfy0<=src<nodes<2**31, with1<=P<=8. Thus the
            numerator is below8*nodes and2**34; all threshold arithmetic is exact
            signedInt64. Descending threshold subtraction reconstructs the same
            integer quotient without a variable64-bit division or any FP estimate.
            """
            numerator = cutlass.Int64(src) * self.buckets
            denominator = cutlass.Int64(nodes)
            bucket = cutlass.Int32(0)
            if cutlass.const_expr(self.buckets > 4):
                threshold4 = denominator * 4
                if numerator >= threshold4:
                    numerator = numerator - threshold4
                    bucket = bucket + 4
            if cutlass.const_expr(self.buckets > 2):
                threshold2 = denominator * 2
                if numerator >= threshold2:
                    numerator = numerator - threshold2
                    bucket = bucket + 2
            if cutlass.const_expr(self.buckets > 1):
                if numerator >= denominator:
                    bucket = bucket + 1
            return bucket

        @cute.jit
        def _warp_inclusive(self, value, lane):
            for shift in cutlass.range_constexpr(5):
                delta = 1 << shift
                previous = cute.arch.shuffle_sync_up(value, offset=delta)
                if lane >= delta:
                    value = value + previous
            return value

        @cute.jit
        def _scan_tile(self, value, s_warp, tidx):
            lane = tidx % 32
            warp = tidx // 32
            inclusive = self._warp_inclusive(value, lane)
            if lane == 31:
                s_warp[warp] = inclusive
            cute.arch.barrier()
            if warp == 0:
                total = cutlass.Int32(0)
                if lane < SPLIT_WARPS:
                    total = s_warp[lane]
                total = self._warp_inclusive(total, lane)
                if lane < SPLIT_WARPS:
                    s_warp[lane] = total
            cute.arch.barrier()
            prior_warps = cutlass.Int32(0)
            if warp > 0:
                prior_warps = s_warp[warp - 1]
            return inclusive - value + prior_warps, s_warp[SPLIT_WARPS - 1]

        @cute.jit
        def count(self, mEI: cute.Tensor, mCnt: cute.Tensor, nodes: cutlass.Int32, stream):
            edges = mEI.shape[1]
            mSrcIdx = cute.make_tensor(mEI.iterator, cute.make_layout(edges))
            grid = cute.ceil_div(edges, SPLIT_CHUNK)
            self.count_kernel(mSrcIdx, mCnt, nodes, edges).launch(
                grid=(grid, 1, 1), block=(SPLIT_THREADS, 1, 1), stream=stream
            )

        @cute.jit
        def prefix(self, mCnt: cute.Tensor, stream):
            self.prefix_kernel(mCnt, mCnt.shape[1]).launch(
                grid=(1, 1, 1), block=(SPLIT_THREADS, 1, 1), stream=stream, use_pdl=True
            )

        @cute.jit
        def scatter(
            self, mEI: cute.Tensor, mPerm: cute.Tensor, mCnt: cute.Tensor, nodes: cutlass.Int32, stream
        ):
            edges = mEI.shape[1]
            mSrcIdx = cute.make_tensor(mEI.iterator, cute.make_layout(edges))
            grid = cute.ceil_div(edges, SPLIT_CHUNK)
            self.scatter_kernel(mSrcIdx, mPerm, mCnt, nodes, edges).launch(
                grid=(grid, 1, 1), block=(SPLIT_THREADS, 1, 1), stream=stream, use_pdl=True
            )

        @cute.kernel
        def count_kernel(
            self, mSrcIdx: cute.Tensor, mCnt: cute.Tensor, nodes: cutlass.Int32, edges: cutlass.Int32
        ):
            # Dependents may launch early; each waits for this grid before reading.
            cute.arch.griddepcontrol_launch_dependents()
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            lane = tidx % 32
            warp = tidx // 32
            smem = SmemAllocator()
            s_cnt = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((SPLIT_WARPS, MAX_BUCKETS), stride=(MAX_BUCKETS, 1)), 16
            )
            base = bidx * SPLIT_CHUNK
            totals = [cutlass.Int32(0) for _ in range(self.buckets)]
            for i in cutlass.range_constexpr(SPLIT_ITEMS):
                e = base + i * SPLIT_THREADS + tidx
                b = cutlass.Int32(-1)
                if e < edges:
                    b = self._bucket(mSrcIdx[e], nodes)
                for k in cutlass.range_constexpr(self.buckets):
                    totals[k] = totals[k] + cute.arch.popc(cute.arch.vote_ballot_sync(b == k))
            if lane == 0:
                for k in cutlass.range_constexpr(self.buckets):
                    s_cnt[(warp, k)] = totals[k]
            cute.arch.barrier()
            if tidx < self.buckets:
                n = cutlass.Int32(0)
                for w in cutlass.range_constexpr(SPLIT_WARPS):
                    n = n + s_cnt[(w, tidx)]
                # Every workspace entry is overwritten, including empty buckets.
                mCnt[(tidx, bidx)] = n

        @cute.kernel
        def prefix_kernel(self, mCnt: cute.Tensor, chunks: cutlass.Int32):
            cute.arch.griddepcontrol_launch_dependents()
            # The histogram is written by the count grid.
            cute.arch.griddepcontrol_wait()
            tidx, _, _ = cute.arch.thread_idx()
            smem = SmemAllocator()
            s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(SPLIT_WARPS), 16)
            bucket_base = cutlass.Int32(0)
            for bucket in cutlass.range_constexpr(self.buckets):
                run = cutlass.Int32(0)
                for base in cutlass.range(0, chunks, SPLIT_THREADS, unroll=1):
                    chunk = base + tidx
                    value = cutlass.Int32(0)
                    if chunk < chunks:
                        value = mCnt[(bucket, chunk)]
                    offset, total = self._scan_tile(value, s_warp, tidx)
                    if chunk < chunks:
                        mCnt[(bucket, chunk)] = bucket_base + run + offset
                    run = run + total
                    # All tile counts have been read before the in-place writes;
                    # all shared prefix readers finish before the next scan tile.
                    cute.arch.barrier()
                bucket_base = bucket_base + run

        @cute.kernel
        def scatter_kernel(
            self,
            mSrcIdx: cute.Tensor,
            mPerm: cute.Tensor,
            mCnt: cute.Tensor,
            nodes: cutlass.Int32,
            edges: cutlass.Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            lane = tidx % 32
            warp = tidx // 32
            smem = SmemAllocator()
            # Per-(slot, bucket) counts turned into exclusive offsets; row NSLOT holds
            # each bucket's reserved start for this chunk.
            s_off = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((NSLOT + 1, MAX_BUCKETS), stride=(MAX_BUCKETS, 1)), 16
            )
            cute.arch.griddepcontrol_launch_dependents()
            below = (cutlass.Int32(1) << lane) - 1
            base = bidx * SPLIT_CHUNK
            buckets = []
            for i in cutlass.range_constexpr(SPLIT_ITEMS):
                e = base + i * SPLIT_THREADS + tidx
                b = cutlass.Int32(-1)
                if e < edges:
                    b = self._bucket(mSrcIdx[e], nodes)
                buckets.append(b)
            # Counts (and their prefix) come from the preceding grid(s).
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.fused_prefix):
                # Each warp owns one histogram row. All scatter CTAs read the same
                # small read-only histogram; per-call count fully overwrites it.
                s_totals = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_BUCKETS), 16)
                s_before = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_BUCKETS), 16)
                if warp < self.buckets:
                    total = cutlass.Int32(0)
                    before = cutlass.Int32(0)
                    # fused_prefix guarantees at most 1024 chunks: 32 independent
                    # predicated loads per lane instead of a serial load loop.
                    for k in cutlass.range_constexpr(32):
                        ci = lane + 32 * k
                        if ci < mCnt.shape[1]:
                            value = mCnt[(warp, ci)]
                            total = total + value
                            if ci < bidx:
                                before = before + value
                    # Integer butterfly reductions leave the full sum in every lane.
                    for shift in cutlass.range_constexpr(5):
                        delta = 1 << shift
                        total = total + cute.arch.shuffle_sync_bfly(total, offset=delta)
                        before = before + cute.arch.shuffle_sync_bfly(before, offset=delta)
                    if lane == 0:
                        s_totals[warp] = total
                        s_before[warp] = before
                cute.arch.barrier()

            masks = []
            for i in cutlass.range_constexpr(SPLIT_ITEMS):
                b = buckets[i]
                row = []
                for k in cutlass.range_constexpr(self.buckets):
                    m = cute.arch.vote_ballot_sync(b == k)
                    row.append(m)
                    if lane == 0:
                        s_off[(i * SPLIT_WARPS + warp, k)] = cute.arch.popc(m)
                masks.append(row)
            cute.arch.barrier()

            if tidx < self.buckets:
                # The global bucket/chunk base comes from this CTA's histogram
                # scan or the explicit prefix kernel; both avoid global atomics.
                run = cutlass.Int32(0)
                for slot in cutlass.range_constexpr(NSLOT):
                    c = s_off[(slot, tidx)]
                    s_off[(slot, tidx)] = run
                    run = run + c
                if cutlass.const_expr(self.fused_prefix):
                    # Earlier buckets precede this bucket; earlier chunks preserve
                    # original edge order within the bucket, including empty chunks.
                    bucket_base = s_before[tidx]
                    for k in cutlass.range_constexpr(self.buckets):
                        if k < tidx:
                            bucket_base = bucket_base + s_totals[k]
                    s_off[(NSLOT, tidx)] = bucket_base
                else:
                    s_off[(NSLOT, tidx)] = mCnt[(tidx, bidx)]
            cute.arch.barrier()

            for i in cutlass.range_constexpr(SPLIT_ITEMS):
                e = base + i * SPLIT_THREADS + tidx
                for k in cutlass.range_constexpr(self.buckets):
                    if buckets[i] == k:
                        pos = (
                            s_off[(NSLOT, k)]
                            + s_off[(i * SPLIT_WARPS + warp, k)]
                            + cute.arch.popc(masks[i][k] & below)
                        )
                        mPerm[pos] = e
    # %% nvalchemi-models module: forward_small  (nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/forward_small.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Fused radial/Wigner with persistent register-high/shared-low A.

    Aligned quads, pairs and scalars cover only each visitor's live coefficient
    set. Blocks load on first use and retain only the existing per-step CSE
    lifetime; no full-tile register cache or coefficient shuffle is introduced.
    """

    # Fused UMA-S scaled FP16x3 radial-FC3 + source/target Wigner visitor, CuTe DSL / SM90a.
    #
    # One CTA owns a 128-edge tile.  The 1536 radial columns are computed as twelve
    # 128-column "virtual groups" (VGs).  A VG gathers, for one channel slice, every
    # radial group that shares one node-feature row band on one side:
    #
    #   VG 0..3  : source groups 0,4,8,10  x channels [32cs, 32cs+32)  (x rows 0,4..8)
    #   VG 4..7  : target groups 1,5,9,11  x channels [32cs, 32cs+32)
    #   VG 8..9  : source groups 2,6       x channels [64h, 64h+64)    (x rows 1..3)
    #   VG 10..11: target groups 3,7       x channels [64h, 64h+64)
    #
    # Each output column keeps exactly its own K order: for each consecutive K16 the
    # three products a1*b0, a0*b1, a0*b0 run on m64n128k16 shared/shared and register/shared products into fresh K32 FP32
    # partial, which is added to the FP32 total (RNE, no FTZ).  Only the column
    # grouping changes, so every node-feature row of an edge is gathered once per
    # side instead of once per radial group.  The B planes arrive as four 32-row
    # Native grouped TMA copies cover each physical K64 stage.
    #
    # Warp roles (four warpgroups, setmaxnreg-rebalanced):
    #   WG0/WG1  MMA: register-high/shared-low A, N128 partials and totals,
    #            memory; warp 0 also streams B with TMA (continuously across tiles).
    #   WG2/WG3  Wigner epilogue: gathers, bias, ordered rotation, radial scaling,
    #            output stores.  Warp e owns tile rows 16e..16e+15.
    # Each MMA warp hands its own 16 staged rows to the matching epilogue warp
    # through a per-pair FULL/EMPTY mbarrier, so VG v+1's MMA runs underneath VG
    # v's epilogue and no warp waits for the whole CTA at a handoff.  No [E,1536]
    # radial tensor is materialised.

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass.experimental import primitives as prims
    from cutlass.memory import SmemAllocator
    from cutlass.tensor_utils import LayoutEnum

    from .radial_wigner_math import ordered_dot
    from .row_scaling import row_scale_from_amax, row_unscale_factor

    from ._cache_policy import make_l2_policy as _l2_policy
    from .partial_sums import (
        PRODUCT_UNSCALE,
        add_partial,
        rescale_rows,
        split_scaled_fp16,
        store_row_max_bits,
    )

    TILE_M = 128  # edges per CTA
    TILE_N = 128  # radial columns per virtual group
    TILE_K = 16  # mandated K16 issue granularity
    STAGE_K = 64  # each physical B stage serves two independent K32 partials
    BOX_N = 32  # B rows per TMA box
    NBOX = TILE_N // BOX_N  # TMA boxes per plane per stage
    NMMA_THREADS = 256  # two MMA warpgroups
    NEPI_THREADS = 256  # two epilogue warpgroups
    NTHREADS = NMMA_THREADS + NEPI_THREADS
    MMA_REGS = 168  # 160 persistent numerical registers plus descriptor/address headroom
    EPI_REGS = 88  # one24-FP32 feature bank;168+88 keeps the original CTA pool
    NVG = 12
    NVG_A = 8  # VGs 0..7 are type A (32-channel slices, four groups)
    NKC = 128 // TILE_K  # 8 k-blocks per VG
    NCHUNK = 128 // 32  # four mandated K32 numerical partials per VG
    BSTAGE_PER_VG = 128 // STAGE_K
    STEPS_PER_TILE = NVG * BSTAGE_PER_VG  # 24 physical K64 stages per tile
    NBUF = 2  # B planes (b0, b1) held per pipeline stage
    NSTAGE = 3  # register-leading A funds a third native K64 B stage
    PREFILL = NSTAGE  # prime all three K64 buffers before the first virtual group
    SRAD_PITCH = 128  # compact relative-offset XOR-swizzled radial rows
    WIG = 35  # Wigner columns per edge
    WIG_PITCH = 36  # padded shared row: 16-byte aligned rows give LDS.128 coefficient loads
    BAR_EPI = 3  # named barrier: the 256 epilogue threads
    NPAIR = NMMA_THREADS // 32  # MMA warp e and epilogue warp e share tile rows 16e..16e+15
    BAR_FULL0 = 4
    BAR_EMPTY0 = 8
    HANDOFF_THREADS = 128

    # Radial groups per VG slot (source side; target side adds one).
    GROUPS_A = (0, 4, 8, 10)
    GROUPS_B = (2, 6)
    # (output mode, output row, Wigner offset, first x register, rows, slot)
    OUTPUTS_A = (
        (0, 0, 0, 0, 1, 0),
        (0, 2, 20, 1, 5, 1),
        (1, 1, 25, 1, 5, 2),
        (1, 3, 15, 1, 5, 2),
        (2, 0, 30, 1, 5, 3),
        (2, 1, 10, 1, 5, 3),
    )
    OUTPUTS_B = (
        (0, 1, 4, 0, 3, 0),
        (1, 0, 7, 0, 3, 1),
        (1, 2, 1, 0, 3, 1),
    )

    # Keep global coefficient loads in their original contiguous order. Shared
    # columns0..24 hold original10..34;25 holds0;26 is padding;27..35 hold1..9.
    # Slot0 needs only the final pair,limiting early live coefficients to one.
    WIGNER_PACKED_COLUMNS = (25,) + tuple(range(27, 36)) + tuple(range(25))
    COEF_BLOCKS_A = tuple(
        (4 * (p // 4), 2 if 24 <= p < 26 else 4, p % 4) for p in WIGNER_PACKED_COLUMNS
    )
    COEF_BLOCKS_B = tuple(
        (27, 1, 0) if p == 27 else (4 * (p // 4), 4, p % 4) for p in WIGNER_PACKED_COLUMNS[:10]
    )


    class RadialWignerFused:
        def __init__(
            self, use_perm: bool = False, emit_row_scale: bool = False, scale_source: bool = False
        ):
            self.acc_dtype = cutlass.Float32
            self.ab_dtype = cutlass.Float16
            # Tiles walk the edge permutation written by split.EdgeSplit (tile row r
            # is edge perm[tile_base + r]); otherwise row r is edge tile_base + r.
            self.use_perm = use_perm
            self.emit_row_scale = emit_row_scale
            self.scale_source = scale_source

        # -------------------------------------------------------- plain helpers
        # (no decorator: straight-line code only, traced inline by the caller)
        @cute.jit
        def _produce(self, mp, ps, atom_big, gBig, atom_sml, gSml, tBsB):
            # B does not depend on the edge tile: step s of any tile is
            # VG=(s%24)//2 and K64=s%2; the stream wraps across tiles.
            cnt = ps.count % STEPS_PER_TILE
            v = cnt // BSTAGE_PER_VG
            # Map visit order target-A, source-A, target-B, source-B to physical VG.
            v = v ^ (4 - 2 * ((v >> 3) & 1))
            kk = cnt % BSTAGE_PER_VG
            # Branch-free VG decode: type A (v < 8) side = v/4, slice = v%4;
            # type B (v >= 8) side = (v-8)/2, half = (v-8)%2.
            is_b = (v >> 3) & 1  # noqa: F841 - Retain the validated device schedule.
            side_a = (v >> 2) & 1
            cs = v & 3
            w = v - 8
            side_b = (w >> 1) & 1
            hb = w & 1
            st = ps.index
            mp.producer_acquire(ps)
            bar = mp.producer_get_barrier(ps)
            if v < NVG_A:
                # The GO axis is group // 4, so one rank-five box copies the
                # equally spaced first three groups directly into shared rows0..95.
                cute.copy(
                    atom_big[1],
                    gBig[1][(None, (0, kk, cs, side_a, 0))],
                    tBsB[1][(None, NBUF * st)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[1],
                    gSml[1][(None, (0, kk, cs, side_a, 0))],
                    tBsB[1][(None, NBUF * st + 1)],
                    tma_bar_ptr=bar,
                )
                rt = 4 * (GROUPS_A[3] + side_a) + cs
                cute.copy(
                    atom_big[0],
                    gBig[0][(None, (rt, kk))],
                    tBsB[0][(None, NBUF * st * NBOX + 3)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[0],
                    gSml[0][(None, (rt, kk))],
                    tBsB[0][(None, (NBUF * st + 1) * NBOX + 3)],
                    tma_bar_ptr=bar,
                )
            else:
                # Q2 x GO2 is both64-channel quarters of groups2/6 or3/7,
                # already in the exact N128 virtual-group order consumed by MMA.
                cute.copy(
                    atom_big[2],
                    gBig[2][(None, (0, kk, hb, 2 + side_b, 0))],
                    tBsB[2][(None, NBUF * st + 0)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[2],
                    gSml[2][(None, (0, kk, hb, 2 + side_b, 0))],
                    tBsB[2][(None, NBUF * st + 1)],
                    tma_bar_ptr=bar,
                )
            mp.producer_commit(ps)

        @cute.jit
        def _issue_k32(
            self, tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, chunk: cutlass.Constexpr, stage
        ):
            """One full N128 partial, with required SS-low/RS-high product order."""
            acc_field = cute.nvgpu.warpgroup.Field.ACCUMULATE
            cute.nvgpu.warpgroup.fence()
            tiled_rs.set(acc_field, True)
            for half in cutlass.range_constexpr(2):
                kb = 2 * chunk + half
                kh = 2 * (chunk % 2) + half
                st = stage
                tiled_ss.set(acc_field, half != 0)
                cute.gemm(
                    tiled_ss,
                    partial,
                    tCrLow[(None, None, kb, 0)],
                    tCrB[(None, None, kh, NBUF * st)],
                    partial,
                )
                cute.gemm(
                    tiled_rs,
                    partial,
                    rHi[(None, None, kb)],
                    tCrB[(None, None, kh, NBUF * st + 1)],
                    partial,
                )
                cute.gemm(
                    tiled_rs,
                    partial,
                    rHi[(None, None, kb)],
                    tCrB[(None, None, kh, NBUF * st)],
                    partial,
                )
            cute.nvgpu.warpgroup.commit_group()
            return tiled_ss, tiled_rs

        @cute.jit
        def _mma_row_barrier(self, wg_idx):
            if wg_idx == 0:
                prims.barrier_cta_sync(1, thread_count=128)
            else:
                prims.barrier_cta_sync(2, thread_count=128)

        @cute.jit
        def _source_row_scale(self, metadata, perm, tile, edges, row):
            scale = self.acc_dtype(256.0)
            if cutlass.const_expr(self.scale_source):
                edge = tile * TILE_M + row
                if edge < edges:
                    if cutlass.const_expr(self.use_perm):
                        edge = perm[edge]
                    scale = metadata[cutlass.Int64(edge)]
            return scale

        @cute.jit
        def _load_high_low(
            self, rHi, sLow, t_idx, n_tiles, edges, row, cp, mSrcP, mPerm, source_scale0, source_scale1
        ):
            """Keep leading A in public RS fragment order and stage only residual A.

            Each thread owns two rows and64 FP16 values of each plane. Source
            pairs are loaded in the documented m64nNk16 register-A coordinates.
            """
            fsrc = cute.make_rmem_tensor((2, 2, 2 * NKC), self.acc_dtype)
            fsrc.fill(0.0)
            valid_tile = t_idx < n_tiles
            for h in cutlass.range_constexpr(2):
                e = t_idx * TILE_M + row + 8 * h
                if valid_tile and e < edges:
                    pe = e
                    if cutlass.const_expr(self.use_perm):
                        pe = mPerm[e]
                    for j in cutlass.range_constexpr(2 * NKC):
                        cute.autovec_copy(
                            mSrcP[(cutlass.Int64(pe), cp + 4 * j, None)],
                            fsrc[(None, h, j)],
                        )
            sLow2 = cute.zipped_divide(sLow, (1, 2, 1))
            for h in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(2 * NKC):
                    scale = source_scale0 if h == 0 else source_scale1
                    p0, p1 = split_scaled_fp16(fsrc[(None, h, j)].load(), scale)
                    rHi[((None, h, j % 2), 0, j // 2)].store(p0)
                    residual = cute.make_rmem_tensor((2,), self.ab_dtype)
                    residual.store(p1)
                    cute.autovec_copy(
                        residual,
                        sLow2[((0, None, 0), (row + 8 * h, cp + 4 * j, 0))],
                    )

        @cute.jit
        def _copy_wigner(self, mW: cute.Tensor, sWig: cute.Tensor, dst, src):
            atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(), self.acc_dtype, num_bits_per_copy=32
            )
            source = cute.make_tensor(mW.iterator + src, cute.make_layout(1))
            target = cute.make_tensor(sWig.iterator + dst, cute.make_layout(1))
            cute.copy(atom, source, target)

        @cute.jit
        def _gather_a(self, node, c4, mX, ldx_atom, fx, x_policy):
            cute.copy(ldx_atom, mX[(node, 0, c4, None)], fx[0], cache_policy=x_policy)
            for j in cutlass.range_constexpr(5):
                cute.copy(ldx_atom, mX[(node, 4 + j, c4, None)], fx[1 + j], cache_policy=x_policy)

        @cute.jit
        def _gather_b(self, node, c4, u: cutlass.Constexpr, mX, ldx_atom, fx, x_policy):
            for j in cutlass.range_constexpr(3):
                cute.copy(
                    ldx_atom,
                    mX[(node, 1 + j, c4, None)],
                    fx[3 * u + j],
                    cache_policy=x_policy,
                )

        @cute.jit
        def _epi_load(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            step: cutlass.Int32,
            can_reuse: cutlass.Constexpr,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            sNode: cute.Tensor,
            sEdge: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            fx,
            x_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
            previous_node: cutlass.Int32,
        ):
            """Issue the node-feature gathers of one epilogue step.

            Source rows have no L1 reuse and use the no-allocate atom; target
            rows keep L1 evict-last for neighbouring warps of the same node.
            """
            # Both A and B8 use this same row. Carry its metadata beside the
            # feature bank so reuse compares and output addresses need no reread.
            row = wrow + 4 * step + lane // 8
            node_id = cutlass.Int32(sNode[side * TILE_M + row])
            node = cutlass.Int64(node_id)
            edge_id = cutlass.Int32(0)
            if cutlass.const_expr(self.use_perm):
                edge_id = cutlass.Int32(sEdge[row])
            if cutlass.const_expr(not is_b):
                c4 = 8 * sl + lane % 8
                # Source steps always gather; the warp-uniform side branch keeps
                # the per-lane target reuse copies out of their instruction stream.
                if cutlass.const_expr(can_reuse):
                    if side == 0:
                        self._gather_a(node, c4, mX, lds_atom, fx, x_policy)
                    else:
                        if node_id != previous_node:
                            self._gather_a(node, c4, mX, ldx_atom, fx, x_policy)
                else:
                    if side == 0:
                        self._gather_a(node, c4, mX, lds_atom, fx, x_policy)
                    else:
                        self._gather_a(node, c4, mX, ldx_atom, fx, x_policy)
            else:
                c4 = 16 * sl + lane % 8
                if cutlass.const_expr(can_reuse):
                    if side == 0:
                        for quad in cutlass.range_constexpr(2):
                            self._gather_b(node, c4 + 8 * quad, quad, mX, lds_atom, fx, x_policy)
                    else:
                        if node_id != previous_node:
                            for quad in cutlass.range_constexpr(2):
                                self._gather_b(node, c4 + 8 * quad, quad, mX, ldx_atom, fx, x_policy)
                else:
                    if side == 0:
                        for quad in cutlass.range_constexpr(2):
                            self._gather_b(node, c4 + 8 * quad, quad, mX, lds_atom, fx, x_policy)
                    else:
                        for quad in cutlass.range_constexpr(2):
                            self._gather_b(node, c4 + 8 * quad, quad, mX, ldx_atom, fx, x_policy)

            return node_id, edge_id

        @cute.jit
        def _epi_store(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            step: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fx,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            sMax: cute.Tensor,
            edge_id: cutlass.Int32,
            reverse: cutlass.Constexpr = False,
        ):
            """Bias, ordered Wigner rotation and radial scaling for one epilogue step.

            Full tiles (check=False) store unconditionally, so a row's output
            addresses come from one base per tensor; only the tile holding the edge
            tail predicates its rows.
            """
            if cutlass.const_expr(not is_b):
                rows_per_lane = 1
                vector_width = 4
                groups = GROUPS_A
                outputs = OUTPUTS_A
                coefficient_blocks = COEF_BLOCKS_A
                q = lane % 8
                c4 = 8 * sl + q
                slot_c4 = 8
            else:
                rows_per_lane = 1
                vector_width = 8
                groups = GROUPS_B
                outputs = OUTPUTS_B
                coefficient_blocks = COEF_BLOCKS_B
                q = lane % 8
                c4 = 16 * sl + q
                slot_c4 = 16
            for u in cutlass.range_constexpr(rows_per_lane):
                if cutlass.const_expr(not is_b):
                    row = wrow + 4 * step + lane // 8
                    xbase = 0
                else:
                    row = wrow + 4 * step + lane // 8
                    xbase = 0
                valid = tile_base + row < edges
                # One base pointer per output tensor for this (edge, side, channel
                # quad); each output row is then a compile-time offset from it.
                if cutlass.const_expr(self.use_perm):
                    e64 = cutlass.Int64(edge_id)
                else:
                    e64 = tile_base_64 + row
                m_rows = (
                    cute.make_tensor(
                        mM0[(e64, side, c4, None)].iterator,
                        cute.make_layout((3, vector_width), stride=(256, 1)),
                    ),
                    cute.make_tensor(
                        mM1[(e64, side, c4, None)].iterator,
                        cute.make_layout((4, vector_width), stride=(256, 1)),
                    ),
                    cute.make_tensor(
                        mM2[(e64, side, c4, None)].iterator,
                        cute.make_layout((2, vector_width), stride=(256, 1)),
                    ),
                )
                # This row's coefficient vectors, each loaded before its first use.
                max_bits = cutlass.Int32(0)
                wvec = {}
                for visit in cutlass.range_constexpr(len(groups)):
                    if cutlass.const_expr(reverse):
                        slot = len(groups) - 1 - visit
                    else:
                        slot = visit
                    fr = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                    fb = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                    if cutlass.const_expr(not is_b):
                        cute.autovec_copy(sRad4[(row, slot_c4 * slot + q, None)], fr)
                        cute.autovec_copy(sBias4[(groups[slot] + side, c4, None)], fb)
                    else:
                        # The two logical quads are32 channels apart. Each
                        # 128-bit instruction remains coalesced across8 lanes.
                        for quad in cutlass.range_constexpr(2):
                            radial_target = cute.make_tensor(
                                fr.iterator + 4 * quad, cute.make_layout(4)
                            )
                            bias_target = cute.make_tensor(fb.iterator + 4 * quad, cute.make_layout(4))
                            cute.autovec_copy(
                                sRad4[(row, slot_c4 * slot + q + 8 * quad, None)],
                                radial_target,
                            )
                            cute.autovec_copy(
                                sBias4[(groups[slot] + side, c4 + 8 * quad, None)],
                                bias_target,
                            )
                    radial_bias = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                    for channel in cutlass.range_constexpr(vector_width):
                        radial_bias[channel] = fr[channel] + fb[channel]
                    for term in cutlass.range_constexpr(len(outputs)):
                        mode, out_row, first, x0, nrows, out_slot = outputs[term]
                        if cutlass.const_expr(out_slot == slot):
                            coefficients_list = []
                            for j in cutlass.range_constexpr(nrows):
                                coefficient_col = first + j
                                block_start, block_width, block_offset = coefficient_blocks[
                                    coefficient_col
                                ]
                                if cutlass.const_expr(block_start not in wvec):
                                    frag = cute.make_rmem_tensor((block_width,), self.acc_dtype)
                                    source = cute.make_tensor(
                                        sWig2.iterator + row * WIG_PITCH + block_start,
                                        cute.make_layout(block_width),
                                    )
                                    cute.autovec_copy(source, frag)
                                    wvec[block_start] = frag
                                coefficients_list.append(wvec[block_start][block_offset])
                            coefficients = tuple(coefficients_list)
                            output = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                            for channel in cutlass.range_constexpr(vector_width):
                                if cutlass.const_expr(not is_b):
                                    values = tuple(fx[xbase + x0 + j][channel] for j in range(nrows))
                                else:
                                    values = tuple(
                                        fx[3 * (channel // 4) + x0 + j][channel % 4]
                                        for j in range(nrows)
                                    )
                                output[channel] = ordered_dot(coefficients, values, nrows)
                            for channel in cutlass.range_constexpr(vector_width):
                                output[channel] = radial_bias[channel] * output[channel]
                                if cutlass.const_expr(self.emit_row_scale):
                                    magnitude = output[channel].bitcast(cutlass.Int32) & cutlass.Int32(
                                        0x7FFFFFFF
                                    )
                                    max_bits = cutlass.max(max_bits, magnitude)
                            if cutlass.const_expr(check):
                                if valid:
                                    if cutlass.const_expr(not is_b):
                                        cute.copy(
                                            sto_atom,
                                            output,
                                            m_rows[mode][(out_row, None)],
                                            cache_policy=out_policy,
                                        )
                                    else:
                                        for quad in cutlass.range_constexpr(2):
                                            source_quad = cute.make_tensor(
                                                output.iterator + 4 * quad,
                                                cute.make_layout(4),
                                            )
                                            target_quad = cute.make_tensor(
                                                m_rows[mode].iterator + out_row * 256 + 32 * quad,
                                                cute.make_layout(4),
                                            )
                                            cute.copy(
                                                sto_atom,
                                                source_quad,
                                                target_quad,
                                                cache_policy=out_policy,
                                            )
                            else:
                                if cutlass.const_expr(not is_b):
                                    cute.copy(
                                        sto_atom,
                                        output,
                                        m_rows[mode][(out_row, None)],
                                        cache_policy=out_policy,
                                    )
                                else:
                                    for quad in cutlass.range_constexpr(2):
                                        source_quad = cute.make_tensor(
                                            output.iterator + 4 * quad,
                                            cute.make_layout(4),
                                        )
                                        target_quad = cute.make_tensor(
                                            m_rows[mode].iterator + out_row * 256 + 32 * quad,
                                            cute.make_layout(4),
                                        )
                                        cute.copy(
                                            sto_atom,
                                            source_quad,
                                            target_quad,
                                            cache_policy=out_policy,
                                        )
                if cutlass.const_expr(self.emit_row_scale):
                    store_row_max_bits(sMax, row, max_bits, lane, 8)

        @cute.jit
        def _epi_vg(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sNode: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fx,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            full_bar: cutlass.Int32,
            empty_bar: cutlass.Int32,
            phase: cutlass.Int32,
            x_policy: cutlass.Int64,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            sMax: cute.Tensor,
            t_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
        ):
            """Onebankretains theproven sequential gather/store schedule."""
            if side != 0:
                x_policy = t_policy
            node_id, edge_id = self._epi_load(
                is_b,
                side,
                sl,
                cutlass.Int32(0),
                False,
                lane,
                wrow,
                sNode,
                sEdge,
                mX,
                ldx_atom,
                fx,
                x_policy,
                lds_atom,
                cutlass.Int32(0),
            )
            prims.barrier_cta_sync(full_bar, thread_count=HANDOFF_THREADS)
            self._epi_store(
                is_b,
                side,
                sl,
                cutlass.Int32(0),
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fx,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                sMax,
                edge_id,
            )
            for step in cutlass.range(1, NCHUNK, 1, unroll=1):
                node_id, edge_id = self._epi_load(
                    is_b,
                    side,
                    sl,
                    step,
                    True,
                    lane,
                    wrow,
                    sNode,
                    sEdge,
                    mX,
                    ldx_atom,
                    fx,
                    x_policy,
                    lds_atom,
                    node_id,
                )
                self._epi_store(
                    is_b,
                    side,
                    sl,
                    step,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sRad4,
                    sBias4,
                    sWig2,
                    fx,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    out_policy,
                    check,
                    sEdge,
                    sMax,
                    edge_id,
                )
            prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)

        @cute.jit
        def _epi_tile(
            self,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sNode: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fx,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            full_bar: cutlass.Int32,
            empty_bar: cutlass.Int32,
            vg_phase: cutlass.Int32,
            x_policy: cutlass.Int64,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            sMax: cute.Tensor,
            t_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
        ) -> cutlass.Int32:
            """The twelve staged VGs of one tile, in MMA order; returns the next parity."""
            for va in cutlass.range(0, NVG_A, 1, unroll=1):
                self._epi_vg(
                    False,
                    (va >> 2) ^ 1,
                    va & 3,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sNode,
                    mX,
                    ldx_atom,
                    sRad4,
                    sBias4,
                    sWig2,
                    fx,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    full_bar,
                    empty_bar,
                    vg_phase,
                    x_policy,
                    out_policy,
                    check,
                    sEdge,
                    sMax,
                    t_policy,
                    lds_atom,
                )
                vg_phase = vg_phase ^ 1
            for vb in cutlass.range(0, NVG - NVG_A, 1, unroll=1):
                self._epi_vg(
                    True,
                    (vb >> 1) ^ 1,
                    vb & 1,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sNode,
                    mX,
                    ldx_atom,
                    sRad4,
                    sBias4,
                    sWig2,
                    fx,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    full_bar,
                    empty_bar,
                    vg_phase,
                    x_policy,
                    out_policy,
                    check,
                    sEdge,
                    sMax,
                    t_policy,
                    lds_atom,
                )
                vg_phase = vg_phase ^ 1
            return vg_phase

        # ------------------------------------------------------------------ host
        @cute.jit
        def __call__(
            self,
            mSrc: cute.Tensor,
            mBig: cute.Tensor,
            mSml: cute.Tensor,
            mBias: cute.Tensor,
            mX: cute.Tensor,
            mEI: cute.Tensor,
            mW: cute.Tensor,
            mPerm: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            n_sm: cutlass.Int32,
            stream: cuda.CUstream,
            mRowScale=None,
            mSourceScale=None,
        ):
            layout_rm = LayoutEnum.ROW_MAJOR

            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                self.ab_dtype,
                self.ab_dtype,
                layout_rm.sm90_mma_major_mode(),
                layout_rm.sm90_mma_major_mode(),
                self.acc_dtype,
                (2, 1, 1),
                tiler_mn=(64, TILE_N),
            )

            # All C staging and SS/RS compute use the same full N128 geometry.
            tiled_ss = sm90_utils.make_trivial_tiled_mma(
                self.ab_dtype,
                self.ab_dtype,
                layout_rm.sm90_mma_major_mode(),
                layout_rm.sm90_mma_major_mode(),
                self.acc_dtype,
                (2, 1, 1),
                tiler_mn=(64, TILE_N),
            )
            tiled_rs = sm90_utils.make_trivial_tiled_mma(
                self.ab_dtype,
                self.ab_dtype,
                layout_rm.sm90_mma_major_mode(),
                layout_rm.sm90_mma_major_mode(),
                self.acc_dtype,
                (2, 1, 1),
                tiler_mn=(64, TILE_N),
                a_source=cute.nvgpu.warpgroup.OperandSource.RMEM,
            )

            # Only the residual A plane is shared; leading A stays in registers.
            a_smem_layout = sm90_utils.make_smem_layout_a(
                layout_rm, (TILE_M, TILE_N, 128), self.ab_dtype, 1
            )
            # B: two plane buffers per stage, one VG at a time (MMA view) ...
            b_smem_layout = sm90_utils.make_smem_layout_b(
                layout_rm, (TILE_M, TILE_N, STAGE_K), self.ab_dtype, NBUF * NSTAGE
            )
            # ... and the same bytes as 32-row TMA boxes (K-major SW32 atoms stack along N).
            b_box_layout = sm90_utils.make_smem_layout_b(
                layout_rm, (TILE_M, BOX_N, STAGE_K), self.ab_dtype, NBOX * NBUF * NSTAGE
            )
            b_box_one = cute.slice_(b_box_layout, (None, None, 0))

            tma_atom_big, tBig = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mBig,
                b_box_one,
                (BOX_N, STAGE_K),
            )
            tma_atom_sml, tSml = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mSml,
                b_box_one,
                (BOX_N, STAGE_K),
            )

            # Expose channel quarters and physical-group axes without repacking.
            # GO selects groups four apart: GR + 4*GO. A virtual groups copy
            # GO=0,1,2 (96 rows), then retain one ordinary box for group10/11.
            # B virtual groups copy two adjacent quarters of GO=0,1 (128 rows).
            native_layout = cute.make_layout((32, 128, 4, 4, 3), stride=(128, 1, 4096, 16384, 65536))
            mBigNative = cute.make_tensor(mBig.iterator, native_layout)
            mSmlNative = cute.make_tensor(mSml.iterator, native_layout)
            b_a_outer = cute.make_layout(
                ((8, 4), STAGE_K, 1, 1, 3, NBUF * NSTAGE),
                stride=((STAGE_K, 8 * STAGE_K), 1, 0, 0, BOX_N * STAGE_K, TILE_N * STAGE_K),
            )
            b_b_outer = cute.make_layout(
                ((8, 4), STAGE_K, 2, 1, 2, NBUF * NSTAGE),
                stride=(
                    (STAGE_K, 8 * STAGE_K),
                    1,
                    BOX_N * STAGE_K,
                    0,
                    2 * BOX_N * STAGE_K,
                    TILE_N * STAGE_K,
                ),
            )
            b_a_layout = cute.make_composed_layout(b_box_one.inner, 0, b_a_outer)
            b_b_layout = cute.make_composed_layout(b_box_one.inner, 0, b_b_outer)
            b_a_one = cute.slice_(b_a_layout, (None, None, None, None, None, 0))
            b_b_one = cute.slice_(b_b_layout, (None, None, None, None, None, 0))
            tma_big_a, tBigA = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mBigNative,
                b_a_one,
                (32, STAGE_K, 1, 1, 3),
            )
            tma_sml_a, tSmlA = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mSmlNative,
                b_a_one,
                (32, STAGE_K, 1, 1, 3),
            )
            tma_big_b, tBigB = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mBigNative,
                b_b_one,
                (32, STAGE_K, 2, 1, 2),
            )
            tma_sml_b, tSmlB = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mSmlNative,
                b_b_one,
                (32, STAGE_K, 2, 1, 2),
            )

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout)], 1024
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout)], 1024
                ]
                sRad: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * SRAD_PITCH], 128]
                sWig: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * WIG_PITCH], 16]
                sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 1536], 16]
                sNode: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * TILE_M], 16]
                sEdge: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, TILE_M], 16]
                mbar: cute.struct.MemRange[cutlass.Int64, NSTAGE * 2]
                hbar: cute.struct.MemRange[cutlass.Int64, 2 * NPAIR]

            self.shared_storage = SharedStorage

            edges = mSrc.shape[0]
            nodes = mX.shape[0]

            mSrcV = cute.make_tensor(
                mSrc.iterator, cute.make_layout((edges, 64, 2), stride=(128, 2, 1))
            )
            mXV = cute.make_tensor(
                mX.iterator, cute.make_layout((nodes, 9, 32, 4), stride=(1152, 128, 4, 1))
            )
            mBiasV = cute.make_tensor(mBias.iterator, cute.make_layout(1536))
            mM0V = cute.make_tensor(
                mM0.iterator, cute.make_layout((edges, 6, 32, 4), stride=(768, 128, 4, 1))
            )
            mM1V = cute.make_tensor(
                mM1.iterator, cute.make_layout((edges, 8, 32, 4), stride=(1024, 128, 4, 1))
            )
            mM2V = cute.make_tensor(
                mM2.iterator, cute.make_layout((edges, 4, 32, 4), stride=(512, 128, 4, 1))
            )
            mWV = cute.make_tensor(mW.iterator, cute.make_layout(cutlass.Int64(edges) * WIG))
            mEIV = cute.make_tensor(
                mEI.iterator, cute.make_layout((2, edges), stride=(cutlass.Int64(edges), 1))
            )
            mPermV = cute.make_tensor(mPerm.iterator, cute.make_layout(mPerm.shape[0]))

            # One CTA per SM (persistent).  CTAs whose tile range is empty exit at once.
            grid = (n_sm, 1, 1)
            self.kernel(
                tma_atom_big,
                tBig,
                tma_atom_sml,
                tSml,
                tma_big_a,
                tBigA,
                tma_sml_a,
                tSmlA,
                tma_big_b,
                tBigB,
                tma_sml_b,
                tSmlB,
                mSrcV,
                mXV,
                mBiasV,
                mEIV,
                mWV,
                mPermV,
                mM0V,
                mM1V,
                mM2V,
                mRowScale,
                mSourceScale,
                tiled_mma,
                tiled_ss,
                tiled_rs,
                a_smem_layout,
                b_smem_layout,
                b_box_layout,
                b_a_layout,
                b_b_layout,
                edges,
                n_sm,
            ).launch(grid=grid, block=[NTHREADS, 1, 1], stream=stream)

        # ---------------------------------------------------------------- device
        @cute.kernel
        def kernel(
            self,
            tma_atom_big: cute.CopyAtom,
            tBig: cute.Tensor,
            tma_atom_sml: cute.CopyAtom,
            tSml: cute.Tensor,
            tma_big_a: cute.CopyAtom,
            tBigA: cute.Tensor,
            tma_sml_a: cute.CopyAtom,
            tSmlA: cute.Tensor,
            tma_big_b: cute.CopyAtom,
            tBigB: cute.Tensor,
            tma_sml_b: cute.CopyAtom,
            tSmlB: cute.Tensor,
            mSrc: cute.Tensor,
            mX: cute.Tensor,
            mBias: cute.Tensor,
            mEI: cute.Tensor,
            mW: cute.Tensor,
            mPerm: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            mRowScale,
            mSourceScale,
            tiled_mma: cute.TiledMma,
            tiled_ss: cute.TiledMma,
            tiled_rs: cute.TiledMma,
            a_smem_layout: cute.ComposedLayout,
            b_smem_layout: cute.ComposedLayout,
            b_box_layout: cute.ComposedLayout,
            b_a_layout: cute.ComposedLayout,
            b_b_layout: cute.ComposedLayout,
            edges: cutlass.Int32,
            n_cta: cutlass.Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_big)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sml)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_big_a)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_sml_a)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_big_b)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_sml_b)

            tidx, _, _ = cute.arch.thread_idx()

            smem = SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            tma_bytes = (
                NBUF
                * NBOX
                * cute.size_in_bytes(self.ab_dtype, cute.slice_(b_box_layout, (None, None, 0)))
            )
            # Per-pair staging handoff: FULL[e] (MMA warp e arrives, 32 threads) and
            # EMPTY[e] (epilogue warp e arrives, 32 threads).
            hbar = storage.hbar.data_ptr()
            if tidx == 0:
                for e in cutlass.range_constexpr(2 * NPAIR):
                    cute.arch.mbarrier_init(hbar + e, 32)
            # Creation initialises the barriers, fences mbarrier init and
            # synchronises the whole CTA.
            # Only the eight MMA warps consume (and release) B stages.
            mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar.data_ptr(),
                num_stages=NSTAGE,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, NMMA_THREADS // 32),
                tx_count=tma_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                enable_multicast_signaling=True,
            )

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            sBbox = storage.sB.get_tensor(b_box_layout.outer, swizzle=b_box_layout.inner)
            sBA = storage.sB.get_tensor(b_a_layout.outer, swizzle=b_a_layout.inner)
            sBB = storage.sB.get_tensor(b_b_layout.outer, swizzle=b_b_layout.inner)
            radial_swizzle = cute.make_swizzle(2, 3, 4)
            sRad2 = storage.sRad.get_tensor(
                cute.make_composed_layout(
                    radial_swizzle,
                    0,
                    cute.make_layout((TILE_M, TILE_N), stride=(SRAD_PITCH, 1)),
                )
            )
            sRad4 = storage.sRad.get_tensor(
                cute.make_composed_layout(
                    radial_swizzle,
                    0,
                    cute.make_layout((TILE_M, 32, 4), stride=(SRAD_PITCH, 4, 1)),
                )
            )
            sBias1 = storage.sBias.get_tensor(cute.make_layout(1536))
            sBias4 = storage.sBias.get_tensor(cute.make_layout((12, 32, 4), stride=(128, 4, 1)))
            sWig1 = storage.sWig.get_tensor(cute.make_layout(TILE_M * WIG_PITCH))
            # Coefficient vectors: row r, group of four q -> sWig[r * 36 + 4q .. 4q+3].
            sWig2 = storage.sWig.get_tensor(
                cute.make_layout((TILE_M, WIG_PITCH // 2, 2), stride=(WIG_PITCH, 2, 1))
            )
            sNode = storage.sNode.get_tensor(cute.make_layout(2 * TILE_M))
            sEdge = storage.sEdge.get_tensor(cute.make_layout(TILE_M))
            if cutlass.const_expr(self.emit_row_scale):
                sMax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(TILE_M), byte_alignment=16)
            else:
                # Unused alias keeps the disabled specialization allocation-free.
                sMax = sEdge

            if warp_idx < NMMA_THREADS // 32:
                # =============================================== MMA warpgroups
                cute.arch.setmaxregister_increase(MMA_REGS)
                # Balanced contiguous split: CTA b owns tiles [b*n/N, (b+1)*n/N).
                # Contiguity keeps a CTA's successive tiles adjacent in the
                # target-sorted edge list, so x_full rows stay L2-warm across tiles.
                # Computed after setmaxnreg so nothing is spilled across it.
                bidx, _, _ = cute.arch.block_idx()
                n_tiles = cute.ceil_div(edges, TILE_M)
                t_lo = (bidx * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                t_hi = ((bidx + 1) * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                wg_idx = cute.arch.make_warp_uniform(tidx // 128)
                thr_mma = tiled_mma.get_slice(wg_idx * 128)
                thr_ss = tiled_ss.get_slice(wg_idx * 128)
                tCrLow = tiled_ss.make_fragment_A(thr_ss.partition_A(sA))
                tCrB = tiled_ss.make_fragment_B(thr_ss.partition_B(sB))
                acc_shape = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N))).shape
                partial_shape = thr_ss.partition_C(cute.make_identity_tensor((TILE_M, TILE_N))).shape
                acc = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
                partial = cute.make_rmem_tensor(partial_shape, self.acc_dtype)
                assert cute.size(acc) == 64 and cute.size(partial) == 64  # noqa: S101 - Compile-time fragment geometry.
                # 64 FP16 leading-A values/thread occupy32 packed32-bit registers.
                rHi = cute.make_rmem_tensor(((2, 2, 2), 1, NKC), self.ab_dtype)

                copy_atom_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.acc_dtype)
                tiled_copy_r2s = cute.make_tiled_copy_C(copy_atom_r2s, tiled_mma)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_r = thr_copy_r2s.retile(acc)
                tRS_sRad = thr_copy_r2s.partition_D(sRad2)

                gBig = cute.zipped_divide(tBig, (BOX_N, STAGE_K))
                gSml = cute.zipped_divide(tSml, (BOX_N, STAGE_K))
                cta_layout = cute.make_layout(1)
                tBsB, tBgBig = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_big, 0, cta_layout, cute.group_modes(sBbox, 0, 2), gBig
                )
                _, tBgSml = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_sml, 0, cta_layout, cute.group_modes(sBbox, 0, 2), gSml
                )

                gBigA = cute.zipped_divide(tBigA, (32, STAGE_K, 1, 1, 3))
                gSmlA = cute.zipped_divide(tSmlA, (32, STAGE_K, 1, 1, 3))
                tBsBA, tBgBigA = cute.nvgpu.cpasync.tma_partition(
                    tma_big_a, 0, cta_layout, cute.group_modes(sBA, 0, 5), gBigA
                )
                _, tBgSmlA = cute.nvgpu.cpasync.tma_partition(
                    tma_sml_a, 0, cta_layout, cute.group_modes(sBA, 0, 5), gSmlA
                )
                gBigB = cute.zipped_divide(tBigB, (32, STAGE_K, 2, 1, 2))
                gSmlB = cute.zipped_divide(tSmlB, (32, STAGE_K, 2, 1, 2))
                tBsBB, tBgBigB = cute.nvgpu.cpasync.tma_partition(
                    tma_big_b, 0, cta_layout, cute.group_modes(sBB, 0, 5), gBigB
                )
                _, tBgSmlB = cute.nvgpu.cpasync.tma_partition(
                    tma_sml_b, 0, cta_layout, cute.group_modes(sBB, 0, 5), gSmlB
                )
                producer_big = (tma_atom_big, tma_big_a, tma_big_b)
                producer_sml = (tma_atom_sml, tma_sml_a, tma_sml_b)
                producer_gbig = (tBgBig, tBgBigA, tBgBigB)
                producer_gsml = (tBgSml, tBgSmlA, tBgSmlB)
                producer_smem = (tBsB, tBsBA, tBsBB)

                # Pipeline states run continuously across tiles.
                prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NSTAGE)
                # Explicit consumer index/phase continue across every VG and tile.
                # Each physical K64 slot is leased by two consecutive K32 readers.
                b_index = cutlass.Int32(0)
                b_phase = cutlass.Int32(0)
                b_count = cutlass.Int32(0)
                total_steps = ((n_tiles - bidx + n_cta - 1) // n_cta) * STEPS_PER_TILE
                if warp_idx == 0:
                    for _ in cutlass.range(0, PREFILL, 1, unroll=1):
                        if prod_state.count < total_steps:
                            self._produce(
                                mainloop_pipeline,
                                prod_state,
                                producer_big,
                                producer_gbig,
                                producer_sml,
                                producer_gsml,
                                producer_smem,
                            )
                            prod_state.advance()

                stage_row = 16 * warp_idx + (tidx % 32) // 4
                stage_cp = tidx % 4
                full_bar = BAR_FULL0 + (warp_idx >> 1)
                empty_bar = BAR_EMPTY0 + (warp_idx >> 1)
                # The staging rows start empty: the first EMPTY wait (parity 1) passes.
                vg_phase = cutlass.Int32(1)

                for t_idx in cutlass.range(bidx, n_tiles, n_cta, unroll=1):
                    tile_base = t_idx * TILE_M
                    # Retire the prior tile's low-A readers before replacing it.
                    self._mma_row_barrier(wg_idx)
                    source_scale0 = self._source_row_scale(mSourceScale, mPerm, t_idx, edges, stage_row)
                    source_scale1 = self._source_row_scale(
                        mSourceScale, mPerm, t_idx, edges, stage_row + 8
                    )
                    source_factor0 = row_unscale_factor(source_scale0)
                    source_factor1 = row_unscale_factor(source_scale1)
                    self._load_high_low(
                        rHi,
                        sA,
                        t_idx,
                        n_tiles,
                        edges,
                        stage_row,
                        stage_cp,
                        mSrc,
                        mPerm,
                        source_scale0,
                        source_scale1,
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self._mma_row_barrier(wg_idx)

                    # Seed only VG0 here. Its first K64 slot stays leased until
                    # chunk1 retires; later VGs inherit a preissued chunk0 below.
                    first_state = pipeline.PipelineState(
                        NSTAGE,
                        cutlass.Int32(b_count),
                        b_index,
                        b_phase,
                    )
                    mainloop_pipeline.consumer_wait(first_state)
                    tiled_ss, tiled_rs = self._issue_k32(
                        tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, 0, b_index
                    )
                    acc.fill(0.0)
                    cute.nvgpu.warpgroup.wait_group(0)
                    add_partial(acc, partial)

                    for _v in cutlass.range(0, NVG - 1, 1, unroll=1):
                        for chunk in cutlass.range_constexpr(1, NCHUNK):
                            kb_state = pipeline.PipelineState(
                                NSTAGE,
                                cutlass.Int32(b_count),
                                b_index,
                                b_phase,
                            )
                            if cutlass.const_expr(chunk % 2 == 0):
                                mainloop_pipeline.consumer_wait(kb_state)
                            tiled_ss, tiled_rs = self._issue_k32(
                                tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, chunk, b_index
                            )
                            cute.nvgpu.warpgroup.wait_group(0)
                            if cutlass.const_expr(chunk % 2 == 1):
                                # Both K32 readers of this physical K64 slot have
                                # retired. Advance the three-stage ring exactly once.
                                mainloop_pipeline.consumer_release(kb_state)
                                if warp_idx == 0 and prod_state.count < total_steps:
                                    self._produce(
                                        mainloop_pipeline,
                                        prod_state,
                                        producer_big,
                                        producer_gbig,
                                        producer_sml,
                                        producer_gsml,
                                        producer_smem,
                                    )
                                    prod_state.advance()
                                b_count = b_count + 1
                                b_index = b_index + 1
                                if b_index == NSTAGE:
                                    b_index = cutlass.Int32(0)
                                    b_phase = b_phase ^ 1
                            add_partial(acc, partial)

                        # b_index now names the next VG's first physical K64.
                        # Keep completed acc and fresh partial disjoint: only the
                        # partial is written asynchronously during radial staging.
                        next_state = pipeline.PipelineState(
                            NSTAGE,
                            cutlass.Int32(b_count),
                            b_index,
                            b_phase,
                        )
                        mainloop_pipeline.consumer_wait(next_state)
                        tiled_ss, tiled_rs = self._issue_k32(
                            tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, 0, b_index
                        )
                        if cutlass.const_expr(self.scale_source):
                            rescale_rows(acc, source_factor0, source_factor1)
                        else:
                            acc.store(acc.load() * self.acc_dtype(PRODUCT_UNSCALE))
                        prims.barrier_cta_sync(empty_bar, thread_count=HANDOFF_THREADS)
                        cute.copy(copy_atom_r2s, tRS_r, tRS_sRad)
                        prims.barrier_cta_arrive(full_bar, HANDOFF_THREADS)
                        vg_phase = vg_phase ^ 1
                        acc.fill(0.0)
                        cute.nvgpu.warpgroup.wait_group(0)
                        add_partial(acc, partial)

                    # VG11 owns the inherited chunk0. Finish chunks1..3 without
                    # preissuing across a tile boundary, where rHi and low-A change.
                    for chunk in cutlass.range_constexpr(1, NCHUNK):
                        kb_state = pipeline.PipelineState(
                            NSTAGE,
                            cutlass.Int32(b_count),
                            b_index,
                            b_phase,
                        )
                        if cutlass.const_expr(chunk % 2 == 0):
                            mainloop_pipeline.consumer_wait(kb_state)
                        tiled_ss, tiled_rs = self._issue_k32(
                            tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, chunk, b_index
                        )
                        cute.nvgpu.warpgroup.wait_group(0)
                        if cutlass.const_expr(chunk % 2 == 1):
                            mainloop_pipeline.consumer_release(kb_state)
                            if warp_idx == 0 and prod_state.count < total_steps:
                                self._produce(
                                    mainloop_pipeline,
                                    prod_state,
                                    producer_big,
                                    producer_gbig,
                                    producer_sml,
                                    producer_gsml,
                                    producer_smem,
                                )
                                prod_state.advance()
                            b_count = b_count + 1
                            b_index = b_index + 1
                            if b_index == NSTAGE:
                                b_index = cutlass.Int32(0)
                                b_phase = b_phase ^ 1
                        add_partial(acc, partial)
                    if cutlass.const_expr(self.scale_source):
                        rescale_rows(acc, source_factor0, source_factor1)
                    else:
                        acc.store(acc.load() * self.acc_dtype(PRODUCT_UNSCALE))
                    prims.barrier_cta_sync(empty_bar, thread_count=HANDOFF_THREADS)
                    cute.copy(copy_atom_r2s, tRS_r, tRS_sRad)
                    prims.barrier_cta_arrive(full_bar, HANDOFF_THREADS)
                    vg_phase = vg_phase ^ 1
                # DrainlastEPILOGUEEMPTYarrival(oritsinitialemptyarrival).
                prims.barrier_cta_sync(empty_bar, thread_count=HANDOFF_THREADS)
            else:
                # ============================================ epilogue warpgroups
                cute.arch.setmaxregister_decrease(EPI_REGS)
                # Balanced contiguous split: CTA b owns tiles [b*n/N, (b+1)*n/N).
                # Contiguity keeps a CTA's successive tiles adjacent in the
                # target-sorted edge list, so x_full rows stay L2-warm across tiles.
                # Computed after setmaxnreg so nothing is spilled across it.
                bidx, _, _ = cute.arch.block_idx()
                n_tiles = cute.ceil_div(edges, TILE_M)
                t_lo = (bidx * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                t_hi = ((bidx + 1) * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                etid = tidx & (NEPI_THREADS - 1)
                lane = tidx & 31
                # Warp e owns tile rows 16e..16e+15.
                wrow = (tidx & 224) >> 1

                # The 4.3 GB output stream is write-once and never re-read, while the
                # x_full arena is re-gathered by every tile.  Stores skip L1; x gathers
                # are kept (evict-last) so target-node rows are reused across edges.
                sto_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyR2GOp(),
                    self.acc_dtype,
                    num_bits_per_copy=128,
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                    store_cache_mode=cute.nvgpu.StoreCacheMode.WRITE_BACK,
                )
                # Each 128 B gather also pulls its 256 B-aligned neighbour line into
                # L2, which the next channel-slice VG of the same rows reads.
                ldx_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyG2ROp(),
                    self.acc_dtype,
                    num_bits_per_copy=128,
                    l2_prefetch_size=cute.nvgpu.L2PrefetchSize.SIZE_256B,
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_LAST,
                )

                for i in cutlass.range_constexpr(6):
                    sBias1[etid + 256 * i] = mBias[etid + 256 * i]
                # Bias is written across all eight visitor warps, so publish it
                # once before any warp may read another warp's bias columns.
                prims.barrier_cta_sync(BAR_EPI, thread_count=NEPI_THREADS)

                lds_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyG2ROp(),
                    self.acc_dtype,
                    num_bits_per_copy=128,
                    l2_prefetch_size=cute.nvgpu.L2PrefetchSize.SIZE_256B,
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                )
                fx = [cute.make_rmem_tensor((4,), self.acc_dtype) for _ in range(6)]

                epi_warp = (tidx >> 5) & (NPAIR - 1)
                full_bar = BAR_FULL0 + (epi_warp >> 1)
                empty_bar = BAR_EMPTY0 + (epi_warp >> 1)
                # The radial rows start empty: one initial EMPTY arrive.
                prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)
                vg_phase = cutlass.Int32(0)
                # Keep the re-gathered x_full arena resident in L2 ahead of the
                # write-once output stream.
                x_policy = _l2_policy("evict_last")
                out_policy = _l2_policy("evict_first")
                t_policy = _l2_policy("evict_normal")

                for t_idx in cutlass.range(bidx, n_tiles, n_cta, unroll=1):
                    tile_base = t_idx * TILE_M
                    # Widen only global row offsets; lane/tile arithmetic stays Int32.
                    tile_base_64 = cutlass.Int64(tile_base)
                    # This warp alone reads/writes its16Wigner and endpoint rows.
                    # Finish its previous tile before overwriting that private band.
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.emit_row_scale):
                        if lane < 16:
                            sMax[wrow + lane] = cutlass.Int32(0)
                    for panel in cutlass.range_constexpr(2):
                        # Four lanes share a live edge; each lane handles nine
                        # coefficient positions including the explicit pad word.
                        wr = wrow + 8 * panel + lane // 4
                        ne = tile_base + wr
                        valid = ne < edges
                        pe = cutlass.Int32(0)
                        if valid:
                            pe = ne
                            if cutlass.const_expr(self.use_perm):
                                pe = mPerm[ne]
                        wsrc_base = cutlass.Int64(pe) * WIG
                        for j in cutlass.range_constexpr(9):
                            wc = lane % 4 + 4 * j
                            packed_col = wc - 10
                            if cutlass.const_expr(j == 0):
                                packed_col = wc + 26
                                if lane % 4 == 0:
                                    packed_col = cutlass.Int32(25)
                            elif cutlass.const_expr(j == 1):
                                packed_col = wc + 26
                            elif cutlass.const_expr(j == 2):
                                if lane % 4 < 2:
                                    packed_col = wc + 26
                            dst = wr * WIG_PITCH + packed_col
                            if wc < WIG:
                                if valid:
                                    self._copy_wigner(mW, sWig1, dst, wsrc_base + wc)
                                else:
                                    sWig1[dst] = self.acc_dtype(0.0)
                            else:
                                sWig1[wr * WIG_PITCH + 26] = self.acc_dtype(0.0)
                    cute.arch.cp_async_commit_group()

                    # Every warp stages exactly its16source and16target node IDs.
                    # Source-side lanes also publish its16live output edge IDs.
                    nrow = wrow + lane % 16
                    nside = lane // 16
                    ne = tile_base + nrow
                    nv = cutlass.Int32(0)
                    pe = cutlass.Int32(0)
                    if ne < edges:
                        pe = ne
                        if cutlass.const_expr(self.use_perm):
                            pe = mPerm[ne]
                        nv = cutlass.Int32(mEI[(nside, cutlass.Int64(pe))])
                    sNode[nside * TILE_M + nrow] = nv
                    if cutlass.const_expr(self.use_perm):
                        if nside == 0:
                            sEdge[nrow] = pe
                    # cp.async completion is per issuing thread; the rendezvous
                    # publishes all32lanes' owned coefficients and metadata to
                    # every reader in this same warp.
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_warp()

                    if tile_base <= edges - TILE_M:
                        vg_phase = self._epi_tile(
                            lane,
                            wrow,
                            tile_base,
                            tile_base_64,
                            edges,
                            sNode,
                            mX,
                            ldx_atom,
                            sRad4,
                            sBias4,
                            sWig2,
                            fx,
                            sto_atom,
                            mM0,
                            mM1,
                            mM2,
                            full_bar,
                            empty_bar,
                            vg_phase,
                            x_policy,
                            out_policy,
                            False,
                            sEdge,
                            sMax,
                            t_policy,
                            lds_atom,
                        )
                    else:
                        vg_phase = self._epi_tile(
                            lane,
                            wrow,
                            tile_base,
                            tile_base_64,
                            edges,
                            sNode,
                            mX,
                            ldx_atom,
                            sRad4,
                            sBias4,
                            sWig2,
                            fx,
                            sto_atom,
                            mM0,
                            mM1,
                            mM2,
                            full_bar,
                            empty_bar,
                            vg_phase,
                            x_policy,
                            out_policy,
                            True,
                            sEdge,
                            sMax,
                            t_policy,
                            lds_atom,
                        )
                    if cutlass.const_expr(self.emit_row_scale):
                        # All VGs for these sixteen rows are owned by this warp.
                        # No full-output reread or cross-CTA reduction is needed.
                        cute.arch.sync_warp()
                        if lane < 16:
                            row = wrow + lane
                            if tile_base + row < edges:
                                edge = cutlass.Int64(tile_base) + row
                                if cutlass.const_expr(self.use_perm):
                                    edge = cutlass.Int64(sEdge[row])
                                magnitude = sMax[row].bitcast(cutlass.Float32)
                                mRowScale[edge] = row_scale_from_amax(magnitude)
    # %% nvalchemi-models module: forward  (nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/forward.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """Register-high/shared-low A, three K64 B stages, target-A8 visitor.

    Aligned quads, pairs and scalars cover only each visitor's live coefficient
    set. Blocks load on first use and retain only the existing per-step CSE
    lifetime; no full-tile register cache or coefficient shuffle is introduced.
    """

    # Fused UMA-S scaled FP16x3 radial-FC3 + source/target Wigner visitor, CuTe DSL / SM90a.
    #
    # One CTA owns a 128-edge tile.  The 1536 radial columns are computed as twelve
    # 128-column "virtual groups" (VGs).  A VG gathers, for one channel slice, every
    # radial group that shares one node-feature row band on one side:
    #
    #   VG 0..3  : source groups 0,4,8,10  x channels [32cs, 32cs+32)  (x rows 0,4..8)
    #   VG 4..7  : target groups 1,5,9,11  x channels [32cs, 32cs+32)
    #   VG 8..9  : source groups 2,6       x channels [64h, 64h+64)    (x rows 1..3)
    #   VG 10..11: target groups 3,7       x channels [64h, 64h+64)
    #
    # Each output column keeps exactly its own K order: for each consecutive K16 the
    # three products a1*b0, a0*b1, a0*b0 run on m64n128k16 shared/shared and register/shared products into fresh K32 FP32
    # partial, which is added to the FP32 total (RNE, no FTZ).  Only the column
    # grouping changes, so every node-feature row of an edge is gathered once per
    # side instead of once per radial group.  The B planes arrive as four 32-row
    # Native grouped TMA copies cover each physical K64 stage.
    #
    # Warp roles (four warpgroups, setmaxnreg-rebalanced):
    #   WG0/WG1  MMA: register-high/shared-low A, N128 partials and totals,
    #            memory; warp 0 also streams B with TMA (continuously across tiles).
    #   WG2/WG3  Wigner epilogue: gathers, bias, ordered rotation, radial scaling,
    #            output stores.  Warp e owns tile rows 16e..16e+15.
    # Each MMA warp hands its own 16 staged rows to the matching epilogue warp
    # through a per-pair FULL/EMPTY mbarrier, so VG v+1's MMA runs underneath VG
    # v's epilogue and no warp waits for the whole CTA at a handoff.  No [E,1536]
    # radial tensor is materialised.

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass.experimental import primitives as prims
    from cutlass.memory import SmemAllocator
    from cutlass.tensor_utils import LayoutEnum

    from .radial_wigner_math import ordered_dot
    from .row_scaling import row_scale_from_amax, row_unscale_factor

    from ._cache_policy import make_l2_policy as _l2_policy
    from .partial_sums import (
        PRODUCT_UNSCALE,
        add_partial,
        merge_owned_row_max_bits,
        rescale_rows,
        split_scaled_fp16,
    )

    TILE_M = 128  # edges per CTA
    TILE_N = 128  # radial columns per virtual group
    TILE_K = 16  # mandated K16 issue granularity
    STAGE_K = 64  # each physical B stage serves two independent K32 partials
    BOX_N = 32  # B rows per TMA box
    NBOX = TILE_N // BOX_N  # TMA boxes per plane per stage
    NMMA_THREADS = 256  # two MMA warpgroups
    NEPI_THREADS = 256  # two epilogue warpgroups
    NTHREADS = NMMA_THREADS + NEPI_THREADS
    MMA_REGS = 168  # 160 persistent numerical registers plus descriptor/address headroom
    EPI_REGS = 88  # target bank48; source/B bank24; measured pressure required
    NVG = 12
    NVG_A = 8  # VGs 0..7 are type A (32-channel slices, four groups)
    NKC = 128 // TILE_K  # 8 k-blocks per VG
    NCHUNK = 128 // 32  # four mandated K32 numerical partials per VG
    BSTAGE_PER_VG = 128 // STAGE_K
    STEPS_PER_TILE = NVG * BSTAGE_PER_VG  # 24 physical K64 stages per tile
    NBUF = 2  # B planes (b0, b1) held per pipeline stage
    NSTAGE = 3  # register-leading A funds a third native K64 B stage
    PREFILL = NSTAGE  # prime all three K64 buffers before the first virtual group
    SRAD_PITCH = 136  # row pitch == 8 mod 32 words: conflict-free R2S STS.64
    WIG = 35  # Wigner columns per edge
    WIG_PITCH = 36  # padded shared row: 16-byte aligned rows give LDS.128 coefficient loads
    BAR_EPI = 3  # named barrier: the 256 epilogue threads
    NPAIR = NMMA_THREADS // 32  # MMA warp e and epilogue warp e share tile rows 16e..16e+15
    BAR_FULL0 = 4
    BAR_EMPTY0 = 8
    HANDOFF_THREADS = 128

    # Radial groups per VG slot (source side; target side adds one).
    GROUPS_A = (0, 4, 8, 10)
    GROUPS_B = (2, 6)
    # (output mode, output row, Wigner offset, first x register, rows, slot)
    OUTPUTS_A = (
        (0, 0, 0, 0, 1, 0),
        (0, 2, 20, 1, 5, 1),
        (1, 1, 25, 1, 5, 2),
        (1, 3, 15, 1, 5, 2),
        (2, 0, 30, 1, 5, 3),
        (2, 1, 10, 1, 5, 3),
    )
    OUTPUTS_B = (
        (0, 1, 4, 0, 3, 0),
        (1, 0, 7, 0, 3, 1),
        (1, 2, 1, 0, 3, 1),
    )

    # Target type-A: two groups x64 channels; source keeps four groups x32.
    KINDS_A = (
        ((4, 8), (4, 5, 6, 7, 8), ((0, 2, 20, 0, 5, 0), (1, 1, 25, 0, 5, 1), (1, 3, 15, 0, 5, 1))),
        ((0, 10), (0, 4, 5, 6, 7, 8), ((0, 0, 0, 0, 1, 0), (2, 0, 30, 1, 5, 1), (2, 1, 10, 1, 5, 1))),
    )

    # Keep global coefficient loads in their original contiguous order. Shared
    # columns0..24 hold original10..34;25 holds0;26 is padding;27..35 hold1..9.
    # Slot0 needs only the final pair,limiting early live coefficients to one.
    WIGNER_PACKED_COLUMNS = (25,) + tuple(range(27, 36)) + tuple(range(25))
    COEF_BLOCKS_A = tuple(
        (4 * (p // 4), 2 if 24 <= p < 26 else 4, p % 4) for p in WIGNER_PACKED_COLUMNS
    )
    COEF_BLOCKS_B = tuple(
        (27, 1, 0) if p == 27 else (4 * (p // 4), 4, p % 4) for p in WIGNER_PACKED_COLUMNS[:10]
    )


    class RadialWignerFused:
        def __init__(
            self, use_perm: bool = False, emit_row_scale: bool = False, scale_source: bool = False
        ):
            self.acc_dtype = cutlass.Float32
            self.ab_dtype = cutlass.Float16
            # Tiles walk the edge permutation written by split.EdgeSplit (tile row r
            # is edge perm[tile_base + r]); otherwise row r is edge tile_base + r.
            self.use_perm = use_perm
            self.emit_row_scale = emit_row_scale
            self.scale_source = scale_source

        # -------------------------------------------------------- plain helpers
        # (no decorator: straight-line code only, traced inline by the caller)
        @cute.jit
        def _produce(self, mp, ps, atom_big, gBig, atom_sml, gSml, tBsB):
            # B does not depend on the edge tile: step s of any tile is
            # VG=(s%24)//2 and K64=s%2; the stream wraps across tiles.
            cnt = ps.count % STEPS_PER_TILE
            v = cnt // BSTAGE_PER_VG
            # Map visit order target-A, source-A, target-B, source-B to physical VG.
            v = v ^ (4 - 2 * ((v >> 3) & 1))
            kk = cnt % BSTAGE_PER_VG
            # Branch-free VG decode: type A (v < 8) side = v/4, slice = v%4;
            # type B (v >= 8) side = (v-8)/2, half = (v-8)%2.
            is_b = (v >> 3) & 1  # noqa: F841 - Retain the validated device schedule.
            side_a = (v >> 2) & 1
            cs = v & 3
            w = v - 8
            side_b = (w >> 1) & 1
            hb = w & 1
            st = ps.index
            mp.producer_acquire(ps)
            bar = mp.producer_get_barrier(ps)
            if v < NVG_A // 2:
                # Source side: the GO axis is group // 4, so one rank-five box copies
                # the equally spaced first three groups directly into shared rows0..95.
                cute.copy(
                    atom_big[1],
                    gBig[1][(None, (0, kk, cs, side_a, 0))],
                    tBsB[1][(None, NBUF * st)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[1],
                    gSml[1][(None, (0, kk, cs, side_a, 0))],
                    tBsB[1][(None, NBUF * st + 1)],
                    tma_bar_ptr=bar,
                )
                rt = 4 * (GROUPS_A[3] + side_a) + cs
                cute.copy(
                    atom_big[0],
                    gBig[0][(None, (rt, kk))],
                    tBsB[0][(None, NBUF * st * NBOX + 3)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[0],
                    gSml[0][(None, (rt, kk))],
                    tBsB[0][(None, (NBUF * st + 1) * NBOX + 3)],
                    tma_bar_ptr=bar,
                )
            elif v < NVG_A:
                # Target side: cs = 2*half + kind.  Kind 0 holds groups 4/8, kind 1 groups 0/10;
                # each contributes both 32-row quarters of its 64-channel half in
                # N order (slot, quarter), matching the visitor's radial columns.
                kind = cs & 1
                ha = cs >> 1
                g0 = 4 - 4 * kind + side_a
                g1 = 8 + 2 * kind + side_a
                for q in cutlass.range_constexpr(2):
                    rt0 = 4 * g0 + 2 * ha + q
                    rt1 = 4 * g1 + 2 * ha + q
                    cute.copy(
                        atom_big[0],
                        gBig[0][(None, (rt0, kk))],
                        tBsB[0][(None, NBUF * st * NBOX + q)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        atom_big[0],
                        gBig[0][(None, (rt1, kk))],
                        tBsB[0][(None, NBUF * st * NBOX + 2 + q)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        atom_sml[0],
                        gSml[0][(None, (rt0, kk))],
                        tBsB[0][(None, (NBUF * st + 1) * NBOX + q)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        atom_sml[0],
                        gSml[0][(None, (rt1, kk))],
                        tBsB[0][(None, (NBUF * st + 1) * NBOX + 2 + q)],
                        tma_bar_ptr=bar,
                    )
            else:
                # Q2 x GO2 is both64-channel quarters of groups2/6 or3/7,
                # already in the exact N128 virtual-group order consumed by MMA.
                cute.copy(
                    atom_big[2],
                    gBig[2][(None, (0, kk, hb, 2 + side_b, 0))],
                    tBsB[2][(None, NBUF * st + 0)],
                    tma_bar_ptr=bar,
                )
                cute.copy(
                    atom_sml[2],
                    gSml[2][(None, (0, kk, hb, 2 + side_b, 0))],
                    tBsB[2][(None, NBUF * st + 1)],
                    tma_bar_ptr=bar,
                )
            mp.producer_commit(ps)

        @cute.jit
        def _issue_k32(
            self, tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, chunk: cutlass.Constexpr, stage
        ):
            """One full N128 partial, with required SS-low/RS-high product order."""
            acc_field = cute.nvgpu.warpgroup.Field.ACCUMULATE
            cute.nvgpu.warpgroup.fence()
            tiled_rs.set(acc_field, True)
            for half in cutlass.range_constexpr(2):
                kb = 2 * chunk + half
                kh = 2 * (chunk % 2) + half
                st = stage
                tiled_ss.set(acc_field, half != 0)
                cute.gemm(
                    tiled_ss,
                    partial,
                    tCrLow[(None, None, kb, 0)],
                    tCrB[(None, None, kh, NBUF * st)],
                    partial,
                )
                cute.gemm(
                    tiled_rs,
                    partial,
                    rHi[(None, None, kb)],
                    tCrB[(None, None, kh, NBUF * st + 1)],
                    partial,
                )
                cute.gemm(
                    tiled_rs,
                    partial,
                    rHi[(None, None, kb)],
                    tCrB[(None, None, kh, NBUF * st)],
                    partial,
                )
            cute.nvgpu.warpgroup.commit_group()
            return tiled_ss, tiled_rs

        @cute.jit
        def _mma_row_barrier(self, wg_idx):
            if wg_idx == 0:
                prims.barrier_cta_sync(1, thread_count=128)
            else:
                prims.barrier_cta_sync(2, thread_count=128)

        @cute.jit
        def _source_row_scale(self, metadata, perm, tile, edges, row):
            scale = self.acc_dtype(256.0)
            if cutlass.const_expr(self.scale_source):
                edge = tile * TILE_M + row
                if edge < edges:
                    if cutlass.const_expr(self.use_perm):
                        edge = perm[edge]
                    scale = metadata[cutlass.Int64(edge)]
            return scale

        @cute.jit
        def _load_high_low(
            self,
            rHi,
            sLow,
            t_idx,
            n_tiles,
            edges,
            row,
            cp,
            mSrcP,
            mPerm,
            src_policy,
            source_scale0,
            source_scale1,
        ):
            """Keep leading A in public RS fragment order and stage only residual A.

            Each thread owns two rows and64 FP16 values of each plane. Source
            pairs are loaded in the documented m64nNk16 register-A coordinates.
            """
            fsrc = cute.make_rmem_tensor((2, 2, 2 * NKC), self.acc_dtype)
            fsrc.fill(0.0)
            src_atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), self.acc_dtype, num_bits_per_copy=64)
            valid_tile = t_idx < n_tiles
            for h in cutlass.range_constexpr(2):
                e = t_idx * TILE_M + row + 8 * h
                if valid_tile and e < edges:
                    pe = e
                    if cutlass.const_expr(self.use_perm):
                        pe = mPerm[e]
                    for j in cutlass.range_constexpr(2 * NKC):
                        cute.copy(
                            src_atom,
                            mSrcP[(cutlass.Int64(pe), cp + 4 * j, None)],
                            fsrc[(None, h, j)],
                            cache_policy=src_policy,
                        )
            sLow2 = cute.zipped_divide(sLow, (1, 2, 1))
            for h in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(2 * NKC):
                    scale = source_scale0 if h == 0 else source_scale1
                    p0, p1 = split_scaled_fp16(fsrc[(None, h, j)].load(), scale)
                    rHi[((None, h, j % 2), 0, j // 2)].store(p0)
                    residual = cute.make_rmem_tensor((2,), self.ab_dtype)
                    residual.store(p1)
                    cute.autovec_copy(
                        residual,
                        sLow2[((0, None, 0), (row + 8 * h, cp + 4 * j, 0))],
                    )

        @cute.jit
        def _copy_wigner(self, mW: cute.Tensor, sWig: cute.Tensor, dst, src):
            atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(), self.acc_dtype, num_bits_per_copy=32
            )
            source = cute.make_tensor(mW.iterator + src, cute.make_layout(1))
            target = cute.make_tensor(sWig.iterator + dst, cute.make_layout(1))
            cute.copy(atom, source, target)

        @cute.jit
        def _gather_a(self, node, c4, mX, ldx_atom, fx, x_policy):
            cute.copy(ldx_atom, mX[(node, 0, c4, None)], fx[0], cache_policy=x_policy)
            for j in cutlass.range_constexpr(5):
                cute.copy(ldx_atom, mX[(node, 4 + j, c4, None)], fx[1 + j], cache_policy=x_policy)

        @cute.jit
        def _gather_b(self, node, c4, u: cutlass.Constexpr, mX, ldx_atom, fx, x_policy):
            for j in cutlass.range_constexpr(3):
                cute.copy(
                    ldx_atom,
                    mX[(node, 1 + j, c4, None)],
                    fx[3 * u + j],
                    cache_policy=x_policy,
                )

        @cute.jit
        def _epi_load_t8(
            self,
            kind: cutlass.Constexpr,
            ha: cutlass.Int32,
            step: cutlass.Int32,
            first: cutlass.Constexpr,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            sNode: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            fxa,
            fxb,
            x_policy: cutlass.Int64,
        ):
            """Target-side 64-channel step: sixteen lanes each emit one quad.

            The single feature bank is refilled only when this lane's target node
            differs from its previous step's (same channels, two rows earlier).
            """
            rows = KINDS_A[kind][1]
            row = wrow + 2 * step + lane // 16
            c4 = 16 * ha + lane % 16
            node = cutlass.Int64(sNode[TILE_M + row])
            if cutlass.const_expr(first):
                for j in cutlass.range_constexpr(len(rows)):
                    cute.copy(ldx_atom, mX[(node, rows[j], c4, None)], fxa[j], cache_policy=x_policy)
            else:
                previous_node = cutlass.Int64(sNode[TILE_M + row - 2])
                if node != previous_node:
                    for j in cutlass.range_constexpr(len(rows)):
                        cute.copy(
                            ldx_atom, mX[(node, rows[j], c4, None)], fxa[j], cache_policy=x_policy
                        )

        @cute.jit
        def _epi_store_t8(
            self,
            kind: cutlass.Constexpr,
            ha: cutlass.Int32,
            step: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fxa,
            fxb,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            rMax: cute.Tensor,
        ):
            """A sixteen-lane subgroup stores a complete 256-byte half-row."""
            groups = KINDS_A[kind][0]
            outputs = KINDS_A[kind][2]
            q = lane % 16
            c4 = 16 * ha + q
            row = wrow + 2 * step + lane // 16
            valid = tile_base + row < edges
            if cutlass.const_expr(self.use_perm):
                e64 = cutlass.Int64(sEdge[row])
            else:
                e64 = tile_base_64 + row
            m_rows = (
                cute.make_tensor(
                    mM0[(e64, 1, c4, None)].iterator, cute.make_layout((3, 4), stride=(256, 1))
                ),
                cute.make_tensor(
                    mM1[(e64, 1, c4, None)].iterator, cute.make_layout((4, 4), stride=(256, 1))
                ),
                cute.make_tensor(
                    mM2[(e64, 1, c4, None)].iterator, cute.make_layout((2, 4), stride=(256, 1))
                ),
            )
            max_bits = cutlass.Int32(0)
            wvec = {}
            for slot in cutlass.range_constexpr(2):
                fr = cute.make_rmem_tensor((4,), self.acc_dtype)
                fb = cute.make_rmem_tensor((4,), self.acc_dtype)
                cute.autovec_copy(sRad4[(row, 16 * slot + q, None)], fr)
                cute.autovec_copy(sBias4[(groups[slot] + 1, c4, None)], fb)
                radial_bias = cute.make_rmem_tensor((4,), self.acc_dtype)
                for channel in cutlass.range_constexpr(4):
                    radial_bias[channel] = fr[channel] + fb[channel]
                for term in cutlass.range_constexpr(len(outputs)):
                    mode, out_row, first, x0, nrows, out_slot = outputs[term]
                    if cutlass.const_expr(out_slot == slot):
                        coefficients_list = []
                        for j in cutlass.range_constexpr(nrows):
                            coefficient_col = first + j
                            block_start, block_width, block_offset = COEF_BLOCKS_A[coefficient_col]
                            if cutlass.const_expr(block_start not in wvec):
                                frag = cute.make_rmem_tensor((block_width,), self.acc_dtype)
                                source = cute.make_tensor(
                                    sWig2.iterator + row * WIG_PITCH + block_start,
                                    cute.make_layout(block_width),
                                )
                                cute.autovec_copy(source, frag)
                                wvec[block_start] = frag
                            coefficients_list.append(wvec[block_start][block_offset])
                        coefficients = tuple(coefficients_list)
                        output = cute.make_rmem_tensor((4,), self.acc_dtype)
                        for channel in cutlass.range_constexpr(4):
                            values = tuple(fxa[x0 + j][channel] for j in range(nrows))
                            output[channel] = ordered_dot(coefficients, values, nrows)
                        for channel in cutlass.range_constexpr(4):
                            output[channel] = radial_bias[channel] * output[channel]
                            if cutlass.const_expr(self.emit_row_scale):
                                magnitude = output[channel].bitcast(cutlass.Int32) & cutlass.Int32(
                                    0x7FFFFFFF
                                )
                                max_bits = cutlass.max(max_bits, magnitude)
                        if cutlass.const_expr(check):
                            if valid:
                                cute.copy(
                                    sto_atom,
                                    output,
                                    m_rows[mode][(out_row, None)],
                                    cache_policy=out_policy,
                                )
                        else:
                            cute.copy(
                                sto_atom, output, m_rows[mode][(out_row, None)], cache_policy=out_policy
                            )
            if cutlass.const_expr(self.emit_row_scale):
                merge_owned_row_max_bits(rMax, row, max_bits, lane, 16)

        @cute.jit
        def _epi_load(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            step: cutlass.Int32,
            can_reuse: cutlass.Constexpr,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            sNode: cute.Tensor,
            sEdge: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            fx,
            x_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
            previous_node: cutlass.Int32,
        ):
            """Issue the node-feature gathers of one epilogue step.

            Source rows have no L1 reuse and use the no-allocate atom; target
            rows keep L1 evict-last for neighbouring warps of the same node.
            """
            # Both A and B8 use this same row. Carry its metadata beside the
            # feature bank so reuse compares and output addresses need no reread.
            row = wrow + 4 * step + lane // 8
            node_id = cutlass.Int32(sNode[side * TILE_M + row])
            node = cutlass.Int64(node_id)
            edge_id = cutlass.Int32(0)
            if cutlass.const_expr(self.use_perm):
                edge_id = cutlass.Int32(sEdge[row])
            if cutlass.const_expr(not is_b):
                c4 = 8 * sl + lane % 8
                # Source steps always gather; the warp-uniform side branch keeps
                # the per-lane target reuse copies out of their instruction stream.
                if cutlass.const_expr(can_reuse):
                    if side == 0:
                        self._gather_a(node, c4, mX, lds_atom, fx, x_policy)
                    else:
                        if node_id != previous_node:
                            self._gather_a(node, c4, mX, ldx_atom, fx, x_policy)
                else:
                    if side == 0:
                        self._gather_a(node, c4, mX, lds_atom, fx, x_policy)
                    else:
                        self._gather_a(node, c4, mX, ldx_atom, fx, x_policy)
            else:
                c4 = 16 * sl + lane % 8
                if cutlass.const_expr(can_reuse):
                    if side == 0:
                        for quad in cutlass.range_constexpr(2):
                            self._gather_b(node, c4 + 8 * quad, quad, mX, lds_atom, fx, x_policy)
                    else:
                        if node_id != previous_node:
                            for quad in cutlass.range_constexpr(2):
                                self._gather_b(node, c4 + 8 * quad, quad, mX, ldx_atom, fx, x_policy)
                else:
                    if side == 0:
                        for quad in cutlass.range_constexpr(2):
                            self._gather_b(node, c4 + 8 * quad, quad, mX, lds_atom, fx, x_policy)
                    else:
                        for quad in cutlass.range_constexpr(2):
                            self._gather_b(node, c4 + 8 * quad, quad, mX, ldx_atom, fx, x_policy)

            return node_id, edge_id

        @cute.jit
        def _epi_store(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            step: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fx,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            rMax: cute.Tensor,
            edge_id: cutlass.Int32,
            reverse: cutlass.Constexpr = False,
        ):
            """Bias, ordered Wigner rotation and radial scaling for one epilogue step.

            Full tiles (check=False) store unconditionally, so a row's output
            addresses come from one base per tensor; only the tile holding the edge
            tail predicates its rows.
            """
            if cutlass.const_expr(not is_b):
                rows_per_lane = 1
                vector_width = 4
                groups = GROUPS_A
                outputs = OUTPUTS_A
                coefficient_blocks = COEF_BLOCKS_A
                q = lane % 8
                c4 = 8 * sl + q
                slot_c4 = 8
            else:
                rows_per_lane = 1
                vector_width = 8
                groups = GROUPS_B
                outputs = OUTPUTS_B
                coefficient_blocks = COEF_BLOCKS_B
                q = lane % 8
                c4 = 16 * sl + q
                slot_c4 = 16
            for u in cutlass.range_constexpr(rows_per_lane):
                if cutlass.const_expr(not is_b):
                    row = wrow + 4 * step + lane // 8
                    xbase = 0
                else:
                    row = wrow + 4 * step + lane // 8
                    xbase = 0
                valid = tile_base + row < edges
                # One base pointer per output tensor for this (edge, side, channel
                # quad); each output row is then a compile-time offset from it.
                if cutlass.const_expr(self.use_perm):
                    e64 = cutlass.Int64(edge_id)
                else:
                    e64 = tile_base_64 + row
                m_rows = (
                    cute.make_tensor(
                        mM0[(e64, side, c4, None)].iterator,
                        cute.make_layout((3, vector_width), stride=(256, 1)),
                    ),
                    cute.make_tensor(
                        mM1[(e64, side, c4, None)].iterator,
                        cute.make_layout((4, vector_width), stride=(256, 1)),
                    ),
                    cute.make_tensor(
                        mM2[(e64, side, c4, None)].iterator,
                        cute.make_layout((2, vector_width), stride=(256, 1)),
                    ),
                )
                # This row's coefficient vectors, each loaded before its first use.
                max_bits = cutlass.Int32(0)
                wvec = {}
                for visit in cutlass.range_constexpr(len(groups)):
                    if cutlass.const_expr(reverse):
                        slot = len(groups) - 1 - visit
                    else:
                        slot = visit
                    fr = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                    fb = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                    if cutlass.const_expr(not is_b):
                        cute.autovec_copy(sRad4[(row, slot_c4 * slot + q, None)], fr)
                        cute.autovec_copy(sBias4[(groups[slot] + side, c4, None)], fb)
                    else:
                        # The two logical quads are32 channels apart. Each
                        # 128-bit instruction remains coalesced across8 lanes.
                        for quad in cutlass.range_constexpr(2):
                            radial_target = cute.make_tensor(
                                fr.iterator + 4 * quad, cute.make_layout(4)
                            )
                            bias_target = cute.make_tensor(fb.iterator + 4 * quad, cute.make_layout(4))
                            cute.autovec_copy(
                                sRad4[(row, slot_c4 * slot + q + 8 * quad, None)],
                                radial_target,
                            )
                            cute.autovec_copy(
                                sBias4[(groups[slot] + side, c4 + 8 * quad, None)],
                                bias_target,
                            )
                    radial_bias = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                    for channel in cutlass.range_constexpr(vector_width):
                        radial_bias[channel] = fr[channel] + fb[channel]
                    for term in cutlass.range_constexpr(len(outputs)):
                        mode, out_row, first, x0, nrows, out_slot = outputs[term]
                        if cutlass.const_expr(out_slot == slot):
                            coefficients_list = []
                            for j in cutlass.range_constexpr(nrows):
                                coefficient_col = first + j
                                block_start, block_width, block_offset = coefficient_blocks[
                                    coefficient_col
                                ]
                                if cutlass.const_expr(block_start not in wvec):
                                    frag = cute.make_rmem_tensor((block_width,), self.acc_dtype)
                                    source = cute.make_tensor(
                                        sWig2.iterator + row * WIG_PITCH + block_start,
                                        cute.make_layout(block_width),
                                    )
                                    cute.autovec_copy(source, frag)
                                    wvec[block_start] = frag
                                coefficients_list.append(wvec[block_start][block_offset])
                            coefficients = tuple(coefficients_list)
                            output = cute.make_rmem_tensor((vector_width,), self.acc_dtype)
                            for channel in cutlass.range_constexpr(vector_width):
                                if cutlass.const_expr(not is_b):
                                    values = tuple(fx[xbase + x0 + j][channel] for j in range(nrows))
                                else:
                                    values = tuple(
                                        fx[3 * (channel // 4) + x0 + j][channel % 4]
                                        for j in range(nrows)
                                    )
                                output[channel] = ordered_dot(coefficients, values, nrows)
                            for channel in cutlass.range_constexpr(vector_width):
                                output[channel] = radial_bias[channel] * output[channel]
                                if cutlass.const_expr(self.emit_row_scale):
                                    magnitude = output[channel].bitcast(cutlass.Int32) & cutlass.Int32(
                                        0x7FFFFFFF
                                    )
                                    max_bits = cutlass.max(max_bits, magnitude)
                            if cutlass.const_expr(check):
                                if valid:
                                    if cutlass.const_expr(not is_b):
                                        cute.copy(
                                            sto_atom,
                                            output,
                                            m_rows[mode][(out_row, None)],
                                            cache_policy=out_policy,
                                        )
                                    else:
                                        for quad in cutlass.range_constexpr(2):
                                            source_quad = cute.make_tensor(
                                                output.iterator + 4 * quad,
                                                cute.make_layout(4),
                                            )
                                            target_quad = cute.make_tensor(
                                                m_rows[mode].iterator + out_row * 256 + 32 * quad,
                                                cute.make_layout(4),
                                            )
                                            cute.copy(
                                                sto_atom,
                                                source_quad,
                                                target_quad,
                                                cache_policy=out_policy,
                                            )
                            else:
                                if cutlass.const_expr(not is_b):
                                    cute.copy(
                                        sto_atom,
                                        output,
                                        m_rows[mode][(out_row, None)],
                                        cache_policy=out_policy,
                                    )
                                else:
                                    for quad in cutlass.range_constexpr(2):
                                        source_quad = cute.make_tensor(
                                            output.iterator + 4 * quad,
                                            cute.make_layout(4),
                                        )
                                        target_quad = cute.make_tensor(
                                            m_rows[mode].iterator + out_row * 256 + 32 * quad,
                                            cute.make_layout(4),
                                        )
                                        cute.copy(
                                            sto_atom,
                                            source_quad,
                                            target_quad,
                                            cache_policy=out_policy,
                                        )
                if cutlass.const_expr(self.emit_row_scale):
                    merge_owned_row_max_bits(rMax, row, max_bits, lane, 8)

        @cute.jit
        def _epi_vg_plain(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sNode: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fx,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            full_bar: cutlass.Int32,
            empty_bar: cutlass.Int32,
            phase: cutlass.Int32,
            x_policy: cutlass.Int64,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            rMax: cute.Tensor,
            t_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
        ):
            """Onebankretains theproven sequential gather/store schedule."""
            if side != 0:
                x_policy = t_policy
            node_id, edge_id = self._epi_load(
                is_b,
                side,
                sl,
                cutlass.Int32(0),
                False,
                lane,
                wrow,
                sNode,
                sEdge,
                mX,
                ldx_atom,
                fx,
                x_policy,
                lds_atom,
                cutlass.Int32(0),
            )
            prims.barrier_cta_sync(full_bar, thread_count=HANDOFF_THREADS)
            self._epi_store(
                is_b,
                side,
                sl,
                cutlass.Int32(0),
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fx,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                rMax,
                edge_id,
            )
            for step in cutlass.range(1, NCHUNK, 1, unroll=1):
                node_id, edge_id = self._epi_load(
                    is_b,
                    side,
                    sl,
                    step,
                    True,
                    lane,
                    wrow,
                    sNode,
                    sEdge,
                    mX,
                    ldx_atom,
                    fx,
                    x_policy,
                    lds_atom,
                    node_id,
                )
                self._epi_store(
                    is_b,
                    side,
                    sl,
                    step,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sRad4,
                    sBias4,
                    sWig2,
                    fx,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    edge_id,
                )
            prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)

        @cute.jit
        def _epi_load_b16(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            step: cutlass.Int32,
            can_reuse: cutlass.Constexpr,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            sNode: cute.Tensor,
            sEdge: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            fx,
            x_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
            previous_node: cutlass.Int32,
        ):
            """Three float4 feature rows, sixteen lanes per B edge."""
            row = wrow + 2 * step + lane // 16
            node_id = cutlass.Int32(sNode[side * TILE_M + row])
            node = cutlass.Int64(node_id)
            edge_id = cutlass.Int32(0)
            if cutlass.const_expr(self.use_perm):
                edge_id = cutlass.Int32(sEdge[row])
            c4 = 16 * sl + lane % 16
            if side == 0:
                self._gather_b(node, c4, 0, mX, lds_atom, fx, x_policy)
            else:
                if cutlass.const_expr(can_reuse):
                    if node_id != previous_node:
                        self._gather_b(node, c4, 0, mX, ldx_atom, fx, x_policy)
                else:
                    self._gather_b(node, c4, 0, mX, ldx_atom, fx, x_policy)

            return node_id, edge_id

        @cute.jit
        def _epi_store_b16(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            step: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fx,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            rMax: cute.Tensor,
            edge_id: cutlass.Int32,
            reverse: cutlass.Constexpr = False,
        ):
            """A sixteen-lane subgroup stores a complete 256-byte half-row."""
            groups = GROUPS_B
            outputs = OUTPUTS_B
            q = lane % 16
            c4 = 16 * sl + q
            row = wrow + 2 * step + lane // 16
            valid = tile_base + row < edges
            if cutlass.const_expr(self.use_perm):
                e64 = cutlass.Int64(edge_id)
            else:
                e64 = tile_base_64 + row
            m_rows = (
                cute.make_tensor(
                    mM0[(e64, side, c4, None)].iterator, cute.make_layout((3, 4), stride=(256, 1))
                ),
                cute.make_tensor(
                    mM1[(e64, side, c4, None)].iterator, cute.make_layout((4, 4), stride=(256, 1))
                ),
                cute.make_tensor(
                    mM2[(e64, side, c4, None)].iterator, cute.make_layout((2, 4), stride=(256, 1))
                ),
            )
            max_bits = cutlass.Int32(0)
            wvec = {}
            for slot in cutlass.range_constexpr(2):
                fr = cute.make_rmem_tensor((4,), self.acc_dtype)
                fb = cute.make_rmem_tensor((4,), self.acc_dtype)
                cute.autovec_copy(sRad4[(row, 16 * slot + q, None)], fr)
                cute.autovec_copy(sBias4[(groups[slot] + side, c4, None)], fb)
                radial_bias = cute.make_rmem_tensor((4,), self.acc_dtype)
                for channel in cutlass.range_constexpr(4):
                    radial_bias[channel] = fr[channel] + fb[channel]
                for term in cutlass.range_constexpr(len(outputs)):
                    mode, out_row, first, x0, nrows, out_slot = outputs[term]
                    if cutlass.const_expr(out_slot == slot):
                        coefficients_list = []
                        for j in cutlass.range_constexpr(nrows):
                            coefficient_col = first + j
                            block_start, block_width, block_offset = COEF_BLOCKS_B[coefficient_col]
                            if cutlass.const_expr(block_start not in wvec):
                                frag = cute.make_rmem_tensor((block_width,), self.acc_dtype)
                                source = cute.make_tensor(
                                    sWig2.iterator + row * WIG_PITCH + block_start,
                                    cute.make_layout(block_width),
                                )
                                cute.autovec_copy(source, frag)
                                wvec[block_start] = frag
                            coefficients_list.append(wvec[block_start][block_offset])
                        coefficients = tuple(coefficients_list)
                        output = cute.make_rmem_tensor((4,), self.acc_dtype)
                        for channel in cutlass.range_constexpr(4):
                            values = tuple(fx[x0 + j][channel] for j in range(nrows))
                            output[channel] = ordered_dot(coefficients, values, nrows)
                        for channel in cutlass.range_constexpr(4):
                            output[channel] = radial_bias[channel] * output[channel]
                            if cutlass.const_expr(self.emit_row_scale):
                                magnitude = output[channel].bitcast(cutlass.Int32) & cutlass.Int32(
                                    0x7FFFFFFF
                                )
                                max_bits = cutlass.max(max_bits, magnitude)
                        if cutlass.const_expr(check):
                            if valid:
                                cute.copy(
                                    sto_atom,
                                    output,
                                    m_rows[mode][(out_row, None)],
                                    cache_policy=out_policy,
                                )
                        else:
                            cute.copy(
                                sto_atom, output, m_rows[mode][(out_row, None)], cache_policy=out_policy
                            )
            if cutlass.const_expr(self.emit_row_scale):
                merge_owned_row_max_bits(rMax, row, max_bits, lane, 16)

        @cute.jit
        def _epi_vg_b16(
            self,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sNode: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fx,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            full_bar: cutlass.Int32,
            empty_bar: cutlass.Int32,
            phase: cutlass.Int32,
            x_policy: cutlass.Int64,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            rMax: cute.Tensor,
            t_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
        ):
            """Two12-value banks overlap the next gather with current stores.

            Each bank compares against its own cached node, two edge steps back.
            Both first loads initialize their bank, even if their nodes coincide.
            The final step drains before any later virtual group reuses fx.
            """
            if side != 0:
                x_policy = t_policy
            fx0 = (fx[0], fx[1], fx[2])
            fx1 = (fx[3], fx[4], fx[5])
            node0, edge0 = self._epi_load_b16(
                is_b,
                side,
                sl,
                cutlass.Int32(0),
                False,
                lane,
                wrow,
                sNode,
                sEdge,
                mX,
                ldx_atom,
                fx0,
                x_policy,
                lds_atom,
                cutlass.Int32(0),
            )
            prims.barrier_cta_sync(full_bar, thread_count=HANDOFF_THREADS)
            node1, edge1 = self._epi_load_b16(
                is_b,
                side,
                sl,
                cutlass.Int32(1),
                False,
                lane,
                wrow,
                sNode,
                sEdge,
                mX,
                ldx_atom,
                fx1,
                x_policy,
                lds_atom,
                cutlass.Int32(0),
            )
            self._epi_store_b16(
                is_b,
                side,
                sl,
                cutlass.Int32(0),
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fx0,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                rMax,
                edge0,
            )
            for step in cutlass.range(2, 8, 2, unroll=1):
                node0, edge0 = self._epi_load_b16(
                    is_b,
                    side,
                    sl,
                    step,
                    True,
                    lane,
                    wrow,
                    sNode,
                    sEdge,
                    mX,
                    ldx_atom,
                    fx0,
                    x_policy,
                    lds_atom,
                    node0,
                )
                self._epi_store_b16(
                    is_b,
                    side,
                    sl,
                    step - 1,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sRad4,
                    sBias4,
                    sWig2,
                    fx1,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    edge1,
                )
                node1, edge1 = self._epi_load_b16(
                    is_b,
                    side,
                    sl,
                    step + 1,
                    True,
                    lane,
                    wrow,
                    sNode,
                    sEdge,
                    mX,
                    ldx_atom,
                    fx1,
                    x_policy,
                    lds_atom,
                    node1,
                )
                self._epi_store_b16(
                    is_b,
                    side,
                    sl,
                    step,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sRad4,
                    sBias4,
                    sWig2,
                    fx0,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    edge0,
                )
            self._epi_store_b16(
                is_b,
                side,
                sl,
                cutlass.Int32(7),
                lane,
                wrow,
                tile_base,
                tile_base_64,
                edges,
                sRad4,
                sBias4,
                sWig2,
                fx1,
                sto_atom,
                mM0,
                mM1,
                mM2,
                out_policy,
                check,
                sEdge,
                rMax,
                edge1,
            )
            prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)

        @cute.jit
        def _epi_vg(
            self,
            kind: cutlass.Constexpr,
            is_b: cutlass.Constexpr,
            side: cutlass.Int32,
            sl: cutlass.Int32,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sNode: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fxa,
            fxb,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            full_bar: cutlass.Int32,
            empty_bar: cutlass.Int32,
            phase: cutlass.Int32,
            x_policy: cutlass.Int64,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            rMax: cute.Tensor,
            t_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
        ):
            """Every path uses one24-value feature bank."""
            # Only source rows (the current bucket's node range) are kept in the
            # L2 evict-last class; streamed target rows use the normal class so
            # they do not displace the bucket's source rows.
            if side != 0:
                x_policy = t_policy
            if cutlass.const_expr(kind < 0):
                if cutlass.const_expr(is_b):
                    self._epi_vg_b16(
                        is_b,
                        side,
                        sl,
                        lane,
                        wrow,
                        tile_base,
                        tile_base_64,
                        edges,
                        sNode,
                        mX,
                        ldx_atom,
                        sRad4,
                        sBias4,
                        sWig2,
                        fxa,
                        sto_atom,
                        mM0,
                        mM1,
                        mM2,
                        full_bar,
                        empty_bar,
                        phase,
                        x_policy,
                        out_policy,
                        check,
                        sEdge,
                        rMax,
                        t_policy,
                        lds_atom,
                    )
                else:
                    self._epi_vg_plain(
                        is_b,
                        side,
                        sl,
                        lane,
                        wrow,
                        tile_base,
                        tile_base_64,
                        edges,
                        sNode,
                        mX,
                        ldx_atom,
                        sRad4,
                        sBias4,
                        sWig2,
                        fxa,
                        sto_atom,
                        mM0,
                        mM1,
                        mM2,
                        full_bar,
                        empty_bar,
                        phase,
                        x_policy,
                        out_policy,
                        check,
                        sEdge,
                        rMax,
                        t_policy,
                        lds_atom,
                    )
            else:
                # Target-side 64-channel kinds: sixteen lanes per edge emit one
                # quad each; eight steps cover this warp's same16-row band.
                self._epi_load_t8(
                    kind,
                    sl,
                    cutlass.Int32(0),
                    True,
                    lane,
                    wrow,
                    sNode,
                    mX,
                    ldx_atom,
                    fxa,
                    fxb,
                    x_policy,
                )
                prims.barrier_cta_sync(full_bar, thread_count=HANDOFF_THREADS)
                self._epi_store_t8(
                    kind,
                    sl,
                    cutlass.Int32(0),
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sRad4,
                    sBias4,
                    sWig2,
                    fxa,
                    fxb,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                )
                for step in cutlass.range(1, 8, 1, unroll=1):
                    self._epi_load_t8(
                        kind,
                        sl,
                        step,
                        False,
                        lane,
                        wrow,
                        sNode,
                        mX,
                        ldx_atom,
                        fxa,
                        fxb,
                        x_policy,
                    )
                    self._epi_store_t8(
                        kind,
                        sl,
                        step,
                        lane,
                        wrow,
                        tile_base,
                        tile_base_64,
                        edges,
                        sRad4,
                        sBias4,
                        sWig2,
                        fxa,
                        fxb,
                        sto_atom,
                        mM0,
                        mM1,
                        mM2,
                        out_policy,
                        check,
                        sEdge,
                        rMax,
                    )
                prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)

        @cute.jit
        def _epi_tile(
            self,
            lane: cutlass.Int32,
            wrow: cutlass.Int32,
            tile_base: cutlass.Int32,
            tile_base_64: cutlass.Int64,
            edges: cutlass.Int32,
            sNode: cute.Tensor,
            mX: cute.Tensor,
            ldx_atom: cute.CopyAtom,
            sRad4: cute.Tensor,
            sBias4: cute.Tensor,
            sWig2: cute.Tensor,
            fxa,
            fxb,
            sto_atom: cute.CopyAtom,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            full_bar: cutlass.Int32,
            empty_bar: cutlass.Int32,
            vg_phase: cutlass.Int32,
            x_policy: cutlass.Int64,
            out_policy: cutlass.Int64,
            check: cutlass.Constexpr,
            sEdge: cute.Tensor,
            rMax: cute.Tensor,
            t_policy: cutlass.Int64,
            lds_atom: cute.CopyAtom,
        ) -> cutlass.Int32:
            """The twelve staged VGs of one tile, in MMA order; returns the next parity."""
            # Type-A visit order per side (target first): kind0/half0, kind1/half0,
            # kind0/half1, kind1/half1, matching the producer's cs = 2*half + kind.
            # Target rows repeat across neighbouring edges, so their 64-channel
            # kinds re-read rows 4..8 almost for free and store 256-byte chunks.
            for vp in cutlass.range(0, 2, 1, unroll=1):
                for kind in cutlass.range_constexpr(2):
                    self._epi_vg(
                        kind,
                        False,
                        cutlass.Int32(1),
                        vp,
                        lane,
                        wrow,
                        tile_base,
                        tile_base_64,
                        edges,
                        sNode,
                        mX,
                        ldx_atom,
                        sRad4,
                        sBias4,
                        sWig2,
                        fxa,
                        fxb,
                        sto_atom,
                        mM0,
                        mM1,
                        mM2,
                        full_bar,
                        empty_bar,
                        vg_phase,
                        x_policy,
                        out_policy,
                        check,
                        sEdge,
                        rMax,
                        t_policy,
                        lds_atom,
                    )
                    vg_phase = vg_phase ^ 1
            # Source rows are gathered once in four 32-channel slices.
            for va in cutlass.range(0, NVG_A // 2, 1, unroll=1):
                self._epi_vg(
                    -1,
                    False,
                    cutlass.Int32(0),
                    va,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sNode,
                    mX,
                    ldx_atom,
                    sRad4,
                    sBias4,
                    sWig2,
                    fxa,
                    fxb,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    full_bar,
                    empty_bar,
                    vg_phase,
                    x_policy,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    t_policy,
                    lds_atom,
                )
                vg_phase = vg_phase ^ 1
            for vb in cutlass.range(0, NVG - NVG_A, 1, unroll=1):
                self._epi_vg(
                    -1,
                    True,
                    (vb >> 1) ^ 1,
                    vb & 1,
                    lane,
                    wrow,
                    tile_base,
                    tile_base_64,
                    edges,
                    sNode,
                    mX,
                    ldx_atom,
                    sRad4,
                    sBias4,
                    sWig2,
                    fxa,
                    fxb,
                    sto_atom,
                    mM0,
                    mM1,
                    mM2,
                    full_bar,
                    empty_bar,
                    vg_phase,
                    x_policy,
                    out_policy,
                    check,
                    sEdge,
                    rMax,
                    t_policy,
                    lds_atom,
                )
                vg_phase = vg_phase ^ 1
            return vg_phase

        # ------------------------------------------------------------------ host
        @cute.jit
        def __call__(
            self,
            mSrc: cute.Tensor,
            mBig: cute.Tensor,
            mSml: cute.Tensor,
            mBias: cute.Tensor,
            mX: cute.Tensor,
            mEI: cute.Tensor,
            mW: cute.Tensor,
            mPerm: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            n_sm: cutlass.Int32,
            stream: cuda.CUstream,
            mRowScale=None,
            mSourceScale=None,
        ):
            layout_rm = LayoutEnum.ROW_MAJOR

            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                self.ab_dtype,
                self.ab_dtype,
                layout_rm.sm90_mma_major_mode(),
                layout_rm.sm90_mma_major_mode(),
                self.acc_dtype,
                (2, 1, 1),
                tiler_mn=(64, TILE_N),
            )

            # All C staging and SS/RS compute use the same full N128 geometry.
            tiled_ss = sm90_utils.make_trivial_tiled_mma(
                self.ab_dtype,
                self.ab_dtype,
                layout_rm.sm90_mma_major_mode(),
                layout_rm.sm90_mma_major_mode(),
                self.acc_dtype,
                (2, 1, 1),
                tiler_mn=(64, TILE_N),
            )
            tiled_rs = sm90_utils.make_trivial_tiled_mma(
                self.ab_dtype,
                self.ab_dtype,
                layout_rm.sm90_mma_major_mode(),
                layout_rm.sm90_mma_major_mode(),
                self.acc_dtype,
                (2, 1, 1),
                tiler_mn=(64, TILE_N),
                a_source=cute.nvgpu.warpgroup.OperandSource.RMEM,
            )

            # Only the residual A plane is shared; leading A stays in registers.
            a_smem_layout = sm90_utils.make_smem_layout_a(
                layout_rm, (TILE_M, TILE_N, 128), self.ab_dtype, 1
            )
            # B: two plane buffers per stage, one VG at a time (MMA view) ...
            b_smem_layout = sm90_utils.make_smem_layout_b(
                layout_rm, (TILE_M, TILE_N, STAGE_K), self.ab_dtype, NBUF * NSTAGE
            )
            # ... and the same bytes as 32-row TMA boxes (K-major SW32 atoms stack along N).
            b_box_layout = sm90_utils.make_smem_layout_b(
                layout_rm, (TILE_M, BOX_N, STAGE_K), self.ab_dtype, NBOX * NBUF * NSTAGE
            )
            b_box_one = cute.slice_(b_box_layout, (None, None, 0))

            tma_atom_big, tBig = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mBig,
                b_box_one,
                (BOX_N, STAGE_K),
            )
            tma_atom_sml, tSml = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mSml,
                b_box_one,
                (BOX_N, STAGE_K),
            )

            # Expose channel quarters and physical-group axes without repacking.
            # GO selects groups four apart: GR + 4*GO. A virtual groups copy
            # GO=0,1,2 (96 rows), then retain one ordinary box for group10/11.
            # B virtual groups copy two adjacent quarters of GO=0,1 (128 rows).
            native_layout = cute.make_layout((32, 128, 4, 4, 3), stride=(128, 1, 4096, 16384, 65536))
            mBigNative = cute.make_tensor(mBig.iterator, native_layout)
            mSmlNative = cute.make_tensor(mSml.iterator, native_layout)
            b_a_outer = cute.make_layout(
                ((8, 4), STAGE_K, 1, 1, 3, NBUF * NSTAGE),
                stride=((STAGE_K, 8 * STAGE_K), 1, 0, 0, BOX_N * STAGE_K, TILE_N * STAGE_K),
            )
            b_b_outer = cute.make_layout(
                ((8, 4), STAGE_K, 2, 1, 2, NBUF * NSTAGE),
                stride=(
                    (STAGE_K, 8 * STAGE_K),
                    1,
                    BOX_N * STAGE_K,
                    0,
                    2 * BOX_N * STAGE_K,
                    TILE_N * STAGE_K,
                ),
            )
            b_a_layout = cute.make_composed_layout(b_box_one.inner, 0, b_a_outer)
            b_b_layout = cute.make_composed_layout(b_box_one.inner, 0, b_b_outer)
            b_a_one = cute.slice_(b_a_layout, (None, None, None, None, None, 0))
            b_b_one = cute.slice_(b_b_layout, (None, None, None, None, None, 0))
            tma_big_a, tBigA = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mBigNative,
                b_a_one,
                (32, STAGE_K, 1, 1, 3),
            )
            tma_sml_a, tSmlA = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mSmlNative,
                b_a_one,
                (32, STAGE_K, 1, 1, 3),
            )
            tma_big_b, tBigB = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mBigNative,
                b_b_one,
                (32, STAGE_K, 2, 1, 2),
            )
            tma_sml_b, tSmlB = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                mSmlNative,
                b_b_one,
                (32, STAGE_K, 2, 1, 2),
            )

            @cute.struct
            class SharedStorage:
                sA: cute.struct.Align[
                    cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout)], 1024
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout)], 1024
                ]
                sRad: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * SRAD_PITCH], 128]
                sWig: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * WIG_PITCH], 16]
                sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 1536], 16]
                sNode: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * TILE_M], 16]
                sEdge: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, TILE_M], 16]
                mbar: cute.struct.MemRange[cutlass.Int64, NSTAGE * 2]
                hbar: cute.struct.MemRange[cutlass.Int64, 2 * NPAIR]

            self.shared_storage = SharedStorage

            edges = mSrc.shape[0]
            nodes = mX.shape[0]

            mSrcV = cute.make_tensor(
                mSrc.iterator, cute.make_layout((edges, 64, 2), stride=(128, 2, 1))
            )
            mXV = cute.make_tensor(
                mX.iterator, cute.make_layout((nodes, 9, 32, 4), stride=(1152, 128, 4, 1))
            )
            mBiasV = cute.make_tensor(mBias.iterator, cute.make_layout(1536))
            mM0V = cute.make_tensor(
                mM0.iterator, cute.make_layout((edges, 6, 32, 4), stride=(768, 128, 4, 1))
            )
            mM1V = cute.make_tensor(
                mM1.iterator, cute.make_layout((edges, 8, 32, 4), stride=(1024, 128, 4, 1))
            )
            mM2V = cute.make_tensor(
                mM2.iterator, cute.make_layout((edges, 4, 32, 4), stride=(512, 128, 4, 1))
            )
            mWV = cute.make_tensor(mW.iterator, cute.make_layout(cutlass.Int64(edges) * WIG))
            mEIV = cute.make_tensor(
                mEI.iterator, cute.make_layout((2, edges), stride=(cutlass.Int64(edges), 1))
            )
            mPermV = cute.make_tensor(mPerm.iterator, cute.make_layout(mPerm.shape[0]))

            # One CTA per SM (persistent).  CTAs whose tile range is empty exit at once.
            grid = (n_sm, 1, 1)
            self.kernel(
                tma_atom_big,
                tBig,
                tma_atom_sml,
                tSml,
                tma_big_a,
                tBigA,
                tma_sml_a,
                tSmlA,
                tma_big_b,
                tBigB,
                tma_sml_b,
                tSmlB,
                mSrcV,
                mXV,
                mBiasV,
                mEIV,
                mWV,
                mPermV,
                mM0V,
                mM1V,
                mM2V,
                mRowScale,
                mSourceScale,
                tiled_mma,
                tiled_ss,
                tiled_rs,
                a_smem_layout,
                b_smem_layout,
                b_box_layout,
                b_a_layout,
                b_b_layout,
                edges,
                n_sm,
            ).launch(grid=grid, block=[NTHREADS, 1, 1], stream=stream, use_pdl=self.use_perm)

        # ---------------------------------------------------------------- device
        @cute.kernel
        def kernel(
            self,
            tma_atom_big: cute.CopyAtom,
            tBig: cute.Tensor,
            tma_atom_sml: cute.CopyAtom,
            tSml: cute.Tensor,
            tma_big_a: cute.CopyAtom,
            tBigA: cute.Tensor,
            tma_sml_a: cute.CopyAtom,
            tSmlA: cute.Tensor,
            tma_big_b: cute.CopyAtom,
            tBigB: cute.Tensor,
            tma_sml_b: cute.CopyAtom,
            tSmlB: cute.Tensor,
            mSrc: cute.Tensor,
            mX: cute.Tensor,
            mBias: cute.Tensor,
            mEI: cute.Tensor,
            mW: cute.Tensor,
            mPerm: cute.Tensor,
            mM0: cute.Tensor,
            mM1: cute.Tensor,
            mM2: cute.Tensor,
            mRowScale,
            mSourceScale,
            tiled_mma: cute.TiledMma,
            tiled_ss: cute.TiledMma,
            tiled_rs: cute.TiledMma,
            a_smem_layout: cute.ComposedLayout,
            b_smem_layout: cute.ComposedLayout,
            b_box_layout: cute.ComposedLayout,
            b_a_layout: cute.ComposedLayout,
            b_b_layout: cute.ComposedLayout,
            edges: cutlass.Int32,
            n_cta: cutlass.Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_big)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sml)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_big_a)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_sml_a)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_big_b)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_sml_b)

            tidx, _, _ = cute.arch.thread_idx()

            smem = SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            tma_bytes = (
                NBUF
                * NBOX
                * cute.size_in_bytes(self.ab_dtype, cute.slice_(b_box_layout, (None, None, 0)))
            )
            # Per-pair staging handoff: FULL[e] (MMA warp e arrives, 32 threads) and
            # EMPTY[e] (epilogue warp e arrives, 32 threads).
            hbar = storage.hbar.data_ptr()
            if tidx == 0:
                for e in cutlass.range_constexpr(2 * NPAIR):
                    cute.arch.mbarrier_init(hbar + e, 32)
            # Creation initialises the barriers, fences mbarrier init and
            # synchronises the whole CTA.
            # Only the eight MMA warps consume (and release) B stages.
            mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar.data_ptr(),
                num_stages=NSTAGE,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, NMMA_THREADS // 32),
                tx_count=tma_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                enable_multicast_signaling=True,
            )

            sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
            sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
            sBbox = storage.sB.get_tensor(b_box_layout.outer, swizzle=b_box_layout.inner)
            sBA = storage.sB.get_tensor(b_a_layout.outer, swizzle=b_a_layout.inner)
            sBB = storage.sB.get_tensor(b_b_layout.outer, swizzle=b_b_layout.inner)
            sRad2 = storage.sRad.get_tensor(cute.make_layout((TILE_M, TILE_N), stride=(SRAD_PITCH, 1)))
            sRad4 = storage.sRad.get_tensor(
                cute.make_layout((TILE_M, 32, 4), stride=(SRAD_PITCH, 4, 1))
            )
            sBias1 = storage.sBias.get_tensor(cute.make_layout(1536))
            sBias4 = storage.sBias.get_tensor(cute.make_layout((12, 32, 4), stride=(128, 4, 1)))
            sWig1 = storage.sWig.get_tensor(cute.make_layout(TILE_M * WIG_PITCH))
            # Coefficient vectors: row r, group of four q -> sWig[r * 36 + 4q .. 4q+3].
            sWig2 = storage.sWig.get_tensor(
                cute.make_layout((TILE_M, WIG_PITCH // 2, 2), stride=(WIG_PITCH, 2, 1))
            )
            sNode = storage.sNode.get_tensor(cute.make_layout(2 * TILE_M))
            sEdge = storage.sEdge.get_tensor(cute.make_layout(TILE_M))
            if cutlass.const_expr(self.emit_row_scale):
                rMax = cute.make_rmem_tensor((1,), cutlass.Int32)
            else:
                # Unused alias keeps the disabled specialization allocation-free.
                rMax = sEdge

            if warp_idx < NMMA_THREADS // 32:
                # =============================================== MMA warpgroups
                cute.arch.setmaxregister_increase(MMA_REGS)
                # Balanced contiguous split: CTA b owns tiles [b*n/N, (b+1)*n/N).
                # Contiguity keeps a CTA's successive tiles adjacent in the
                # target-sorted edge list, so x_full rows stay L2-warm across tiles.
                # Computed after setmaxnreg so nothing is spilled across it.
                bidx, _, _ = cute.arch.block_idx()
                n_tiles = cute.ceil_div(edges, TILE_M)
                t_lo = (bidx * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                t_hi = ((bidx + 1) * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                wg_idx = cute.arch.make_warp_uniform(tidx // 128)
                thr_mma = tiled_mma.get_slice(wg_idx * 128)
                thr_ss = tiled_ss.get_slice(wg_idx * 128)
                tCrLow = tiled_ss.make_fragment_A(thr_ss.partition_A(sA))
                tCrB = tiled_ss.make_fragment_B(thr_ss.partition_B(sB))
                acc_shape = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N))).shape
                partial_shape = thr_ss.partition_C(cute.make_identity_tensor((TILE_M, TILE_N))).shape
                acc = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
                partial = cute.make_rmem_tensor(partial_shape, self.acc_dtype)
                assert cute.size(acc) == 64 and cute.size(partial) == 64  # noqa: S101 - Compile-time fragment geometry.
                # 64 FP16 leading-A values/thread occupy32 packed32-bit registers.
                rHi = cute.make_rmem_tensor(((2, 2, 2), 1, NKC), self.ab_dtype)

                copy_atom_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.acc_dtype)
                tiled_copy_r2s = cute.make_tiled_copy_C(copy_atom_r2s, tiled_mma)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_r = thr_copy_r2s.retile(acc)
                tRS_sRad = thr_copy_r2s.partition_D(sRad2)

                gBig = cute.zipped_divide(tBig, (BOX_N, STAGE_K))
                gSml = cute.zipped_divide(tSml, (BOX_N, STAGE_K))
                cta_layout = cute.make_layout(1)
                tBsB, tBgBig = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_big, 0, cta_layout, cute.group_modes(sBbox, 0, 2), gBig
                )
                _, tBgSml = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_sml, 0, cta_layout, cute.group_modes(sBbox, 0, 2), gSml
                )

                gBigA = cute.zipped_divide(tBigA, (32, STAGE_K, 1, 1, 3))
                gSmlA = cute.zipped_divide(tSmlA, (32, STAGE_K, 1, 1, 3))
                tBsBA, tBgBigA = cute.nvgpu.cpasync.tma_partition(
                    tma_big_a, 0, cta_layout, cute.group_modes(sBA, 0, 5), gBigA
                )
                _, tBgSmlA = cute.nvgpu.cpasync.tma_partition(
                    tma_sml_a, 0, cta_layout, cute.group_modes(sBA, 0, 5), gSmlA
                )
                gBigB = cute.zipped_divide(tBigB, (32, STAGE_K, 2, 1, 2))
                gSmlB = cute.zipped_divide(tSmlB, (32, STAGE_K, 2, 1, 2))
                tBsBB, tBgBigB = cute.nvgpu.cpasync.tma_partition(
                    tma_big_b, 0, cta_layout, cute.group_modes(sBB, 0, 5), gBigB
                )
                _, tBgSmlB = cute.nvgpu.cpasync.tma_partition(
                    tma_sml_b, 0, cta_layout, cute.group_modes(sBB, 0, 5), gSmlB
                )
                producer_big = (tma_atom_big, tma_big_a, tma_big_b)
                producer_sml = (tma_atom_sml, tma_sml_a, tma_sml_b)
                producer_gbig = (tBgBig, tBgBigA, tBgBigB)
                producer_gsml = (tBgSml, tBgSmlA, tBgSmlB)
                producer_smem = (tBsB, tBsBA, tBsBB)

                # Pipeline states run continuously across tiles.
                prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NSTAGE)
                # Explicit consumer index/phase continue across every VG and tile.
                # Each physical K64 slot is leased by two consecutive K32 readers.
                b_index = cutlass.Int32(0)
                b_phase = cutlass.Int32(0)
                b_count = cutlass.Int32(0)
                total_steps = ((n_tiles - bidx + n_cta - 1) // n_cta) * STEPS_PER_TILE
                if warp_idx == 0:
                    for _ in cutlass.range(0, PREFILL, 1, unroll=1):
                        if prod_state.count < total_steps:
                            self._produce(
                                mainloop_pipeline,
                                prod_state,
                                producer_big,
                                producer_gbig,
                                producer_sml,
                                producer_gsml,
                                producer_smem,
                            )
                            prod_state.advance()

                if cutlass.const_expr(self.use_perm):
                    # The permutation is written by the preceding scatter grid.
                    cute.arch.griddepcontrol_wait()
                stage_row = 16 * warp_idx + (tidx % 32) // 4
                stage_cp = tidx % 4
                src_policy = _l2_policy("evict_first")
                full_bar = BAR_FULL0 + (warp_idx >> 1)
                empty_bar = BAR_EMPTY0 + (warp_idx >> 1)
                # The staging rows start empty: the first EMPTY wait (parity 1) passes.
                vg_phase = cutlass.Int32(1)

                for t_idx in cutlass.range(bidx, n_tiles, n_cta, unroll=1):
                    tile_base = t_idx * TILE_M
                    # Retire the prior tile's low-A readers before replacing it.
                    self._mma_row_barrier(wg_idx)
                    source_scale0 = self._source_row_scale(mSourceScale, mPerm, t_idx, edges, stage_row)
                    source_scale1 = self._source_row_scale(
                        mSourceScale, mPerm, t_idx, edges, stage_row + 8
                    )
                    source_factor0 = row_unscale_factor(source_scale0)
                    source_factor1 = row_unscale_factor(source_scale1)
                    self._load_high_low(
                        rHi,
                        sA,
                        t_idx,
                        n_tiles,
                        edges,
                        stage_row,
                        stage_cp,
                        mSrc,
                        mPerm,
                        src_policy,
                        source_scale0,
                        source_scale1,
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self._mma_row_barrier(wg_idx)

                    for _v in cutlass.range(0, NVG, 1, unroll=1):
                        acc.fill(0.0)
                        for chunk in cutlass.range_constexpr(NCHUNK):
                            kb_state = pipeline.PipelineState(
                                NSTAGE,
                                cutlass.Int32(b_count),
                                b_index,
                                b_phase,
                            )
                            if cutlass.const_expr(chunk % 2 == 0):
                                mainloop_pipeline.consumer_wait(kb_state)
                            tiled_ss, tiled_rs = self._issue_k32(
                                tiled_ss, tiled_rs, partial, tCrLow, rHi, tCrB, chunk, b_index
                            )
                            cute.nvgpu.warpgroup.wait_group(0)
                            add_partial(acc, partial)
                            # Release only after the full N128 final K32 reader.
                            if cutlass.const_expr(chunk % 2 == 1):
                                mainloop_pipeline.consumer_release(kb_state)
                                if warp_idx == 0 and prod_state.count < total_steps:
                                    self._produce(
                                        mainloop_pipeline,
                                        prod_state,
                                        producer_big,
                                        producer_gbig,
                                        producer_sml,
                                        producer_gsml,
                                        producer_smem,
                                    )
                                    prod_state.advance()
                                # Advance only after both K32 readers have retired.
                                # Three slots rotate independently of two-slot VGs.
                                b_count = b_count + 1
                                b_index = b_index + 1
                                if b_index == NSTAGE:
                                    b_index = cutlass.Int32(0)
                                    b_phase = b_phase ^ 1
                        if cutlass.const_expr(self.scale_source):
                            rescale_rows(acc, source_factor0, source_factor1)
                        else:
                            acc.store(acc.load() * self.acc_dtype(PRODUCT_UNSCALE))
                        prims.barrier_cta_sync(empty_bar, thread_count=HANDOFF_THREADS)
                        cute.copy(copy_atom_r2s, tRS_r, tRS_sRad)
                        prims.barrier_cta_arrive(full_bar, HANDOFF_THREADS)
                        vg_phase = vg_phase ^ 1
                # DrainlastEPILOGUEEMPTYarrival(oritsinitialemptyarrival).
                prims.barrier_cta_sync(empty_bar, thread_count=HANDOFF_THREADS)
            else:
                # ============================================ epilogue warpgroups
                cute.arch.setmaxregister_decrease(EPI_REGS)
                # Balanced contiguous split: CTA b owns tiles [b*n/N, (b+1)*n/N).
                # Contiguity keeps a CTA's successive tiles adjacent in the
                # target-sorted edge list, so x_full rows stay L2-warm across tiles.
                # Computed after setmaxnreg so nothing is spilled across it.
                bidx, _, _ = cute.arch.block_idx()
                n_tiles = cute.ceil_div(edges, TILE_M)
                t_lo = (bidx * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                t_hi = ((bidx + 1) * n_tiles) // n_cta  # noqa: F841 - Retain the validated device schedule.
                etid = tidx & (NEPI_THREADS - 1)
                lane = tidx & 31
                # Warp e owns tile rows 16e..16e+15.
                wrow = (tidx & 224) >> 1

                # The 4.3 GB output stream is write-once and never re-read, while the
                # x_full arena is re-gathered by every tile.  Stores skip L1; x gathers
                # are kept (evict-last) so target-node rows are reused across edges.
                sto_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyR2GOp(),
                    self.acc_dtype,
                    num_bits_per_copy=128,
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                    store_cache_mode=cute.nvgpu.StoreCacheMode.WRITE_BACK,
                )
                # Each 128 B gather also pulls its 256 B-aligned neighbour line into
                # L2, which the next channel-slice VG of the same rows reads.
                ldx_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyG2ROp(),
                    self.acc_dtype,
                    num_bits_per_copy=128,
                    l2_prefetch_size=cute.nvgpu.L2PrefetchSize.SIZE_256B,
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_LAST,
                )

                for i in cutlass.range_constexpr(6):
                    sBias1[etid + 256 * i] = mBias[etid + 256 * i]
                # Bias is written across all eight visitor warps, so publish it
                # once before any warp may read another warp's bias columns.
                prims.barrier_cta_sync(BAR_EPI, thread_count=NEPI_THREADS)

                lds_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyG2ROp(),
                    self.acc_dtype,
                    num_bits_per_copy=128,
                    l2_prefetch_size=cute.nvgpu.L2PrefetchSize.SIZE_256B,
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
                )
                # These are one48-value target bank. Source/B use only fxa, and
                # each target VG's first load overwrites both halves before use.
                fxa = [cute.make_rmem_tensor((4,), self.acc_dtype) for _ in range(6)]
                fxb = [cute.make_rmem_tensor((4,), self.acc_dtype) for _ in range(6)]

                epi_warp = (tidx >> 5) & (NPAIR - 1)
                full_bar = BAR_FULL0 + (epi_warp >> 1)
                empty_bar = BAR_EMPTY0 + (epi_warp >> 1)
                # The radial rows start empty: one initial EMPTY arrive.
                prims.barrier_cta_arrive(empty_bar, HANDOFF_THREADS)
                vg_phase = cutlass.Int32(0)
                # Keep the re-gathered x_full arena resident in L2 ahead of the
                # write-once output stream.
                x_policy = _l2_policy("evict_last")
                ldw_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyG2ROp(), self.acc_dtype, num_bits_per_copy=32
                )
                out_policy = _l2_policy("evict_first")
                t_policy = _l2_policy("evict_normal")

                if cutlass.const_expr(self.use_perm):
                    # The permutation is written by the preceding scatter grid.
                    cute.arch.griddepcontrol_wait()
                for t_idx in cutlass.range(bidx, n_tiles, n_cta, unroll=1):
                    tile_base = t_idx * TILE_M
                    # Widen only global row offsets; lane/tile arithmetic stays Int32.
                    tile_base_64 = cutlass.Int64(tile_base)
                    # This warp alone reads/writes its16Wigner and endpoint rows.
                    # Finish its previous tile before overwriting that private band.
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.emit_row_scale):
                        rMax[0] = cutlass.Int32(0)
                    for panel in cutlass.range_constexpr(2):
                        # Four lanes share a live edge; each lane handles nine
                        # coefficient positions including the explicit pad word.
                        wr = wrow + 8 * panel + lane // 4
                        ne = tile_base + wr
                        valid = ne < edges
                        pe = cutlass.Int32(0)
                        if valid:
                            pe = ne
                            if cutlass.const_expr(self.use_perm):
                                pe = mPerm[ne]
                        wsrc_base = cutlass.Int64(pe) * WIG
                        for j in cutlass.range_constexpr(9):
                            wc = lane % 4 + 4 * j
                            packed_col = wc - 10
                            if cutlass.const_expr(j == 0):
                                packed_col = wc + 26
                                if lane % 4 == 0:
                                    packed_col = cutlass.Int32(25)
                            elif cutlass.const_expr(j == 1):
                                packed_col = wc + 26
                            elif cutlass.const_expr(j == 2):
                                if lane % 4 < 2:
                                    packed_col = wc + 26
                            dst = wr * WIG_PITCH + packed_col
                            if wc < WIG:
                                wval = self.acc_dtype(0.0)
                                if valid:
                                    # Coefficients are read once: L2 evict-first.
                                    wreg = cute.make_rmem_tensor((1,), self.acc_dtype)
                                    cute.copy(
                                        ldw_atom,
                                        cute.make_tensor(
                                            mW.iterator + (wsrc_base + wc), cute.make_layout(1)
                                        ),
                                        wreg,
                                        cache_policy=out_policy,
                                    )
                                    wval = wreg[0]
                                sWig1[dst] = wval
                            else:
                                sWig1[wr * WIG_PITCH + 26] = self.acc_dtype(0.0)
                    cute.arch.cp_async_commit_group()

                    # Every warp stages exactly its16source and16target node IDs.
                    # Source-side lanes also publish its16live output edge IDs.
                    nrow = wrow + lane % 16
                    nside = lane // 16
                    ne = tile_base + nrow
                    nv = cutlass.Int32(0)
                    pe = cutlass.Int32(0)
                    if ne < edges:
                        pe = ne
                        if cutlass.const_expr(self.use_perm):
                            pe = mPerm[ne]
                        nv = cutlass.Int32(mEI[(nside, cutlass.Int64(pe))])
                    sNode[nside * TILE_M + nrow] = nv
                    if cutlass.const_expr(self.use_perm):
                        if nside == 0:
                            sEdge[nrow] = pe
                    # cp.async completion is per issuing thread; the rendezvous
                    # publishes all32lanes' owned coefficients and metadata to
                    # every reader in this same warp.
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_warp()

                    if tile_base <= edges - TILE_M:
                        vg_phase = self._epi_tile(
                            lane,
                            wrow,
                            tile_base,
                            tile_base_64,
                            edges,
                            sNode,
                            mX,
                            ldx_atom,
                            sRad4,
                            sBias4,
                            sWig2,
                            fxa,
                            fxb,
                            sto_atom,
                            mM0,
                            mM1,
                            mM2,
                            full_bar,
                            empty_bar,
                            vg_phase,
                            x_policy,
                            out_policy,
                            False,
                            sEdge,
                            rMax,
                            t_policy,
                            lds_atom,
                        )
                    else:
                        vg_phase = self._epi_tile(
                            lane,
                            wrow,
                            tile_base,
                            tile_base_64,
                            edges,
                            sNode,
                            mX,
                            ldx_atom,
                            sRad4,
                            sBias4,
                            sWig2,
                            fxa,
                            fxb,
                            sto_atom,
                            mM0,
                            mM1,
                            mM2,
                            full_bar,
                            empty_bar,
                            vg_phase,
                            x_policy,
                            out_policy,
                            True,
                            sEdge,
                            rMax,
                            t_policy,
                            lds_atom,
                        )
                    if cutlass.const_expr(self.emit_row_scale):
                        # All VGs for these sixteen rows are owned by this warp.
                        # No full-output reread or cross-CTA reduction is needed.
                        cute.arch.sync_warp()
                        if lane < 16:
                            row = wrow + lane
                            if tile_base + row < edges:
                                edge = cutlass.Int64(tile_base) + row
                                if cutlass.const_expr(self.use_perm):
                                    edge = cutlass.Int64(sEdge[row])
                                magnitude = rMax[0].bitcast(cutlass.Float32)
                                mRowScale[edge] = row_scale_from_amax(magnitude)
    # %% nvalchemi-models module: backward  (nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/backward.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0
    # Kernel Factory source SHA256: 41f0f7a12e548416581033be9728400ea2a566eb390c7855ba55714639b2895b

    """Final fused UMA-S radial-FC3 and Wigner backward schedule for SM90a."""

    # Fused UMA-S radial-FC3 forward recompute + Wigner backward + radial-FC3 dX
    # CuTe DSL, Hopper sm_90a. Warp-specialized, one CTA per 64-edge tile, 512 threads:
    #   warpgroup 0    : TMA producer (weight K32 blocks, two scaled FP16 pieces / 24KB stage, optional cluster multicast)
    #   warpgroup 1    : MMA warpgroup. forward radial WGMMA (SS mode, two scaled FP16 source pieces staged
    #                    in SMEM) -> radial (+bias) staged in SMEM; radial-dX WGMMA (RS mode,
    #                    grad_radial split in registers) accumulating groups 0..11 in order.
    #   warpgroup 2, 3 : Wigner adjoint warpgroups, warp-per-row mapping: warp w owns tile rows 8w..8w+7, lane l
    #                    owns channels 4l..4l+3. Rows are processed sequentially with the configured gm stream
    #                    and the x gathers prefetched one row ahead in
    #                    registers (reused across equal consecutive nodes), grad_x contributions accumulated over
    #                    runs of equal node ids and deposited with one relaxed red.v4 per run, grad_wigner reduced
    #                    with a lane-halving shuffle tree. The fused bias is added by the Wigner warps from hoisted
    #                    per-group registers and grad_radial readiness is signalled before the last row's grad_wigner reduction.
    # No [E,1536] radial / grad_radial tensor is ever materialised: per group one 64x128 fp32 tile lives in a
    # bounded SMEM ring of NR buffers (radial in, grad_radial overwritten in place).
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass.cute.nvgpu import OperandMajorMode, warpgroup
    from cutlass.experimental import primitives as prims
    from cutlass.memory import SmemAllocator
    from cutlass.tensor_utils import LayoutEnum

    from .radial_wigner_math import PAIRS, local_adjoint, ordered_dot
    from .row_scaling import row_scale_from_amax, row_unscale_factor

    from ._cache_policy import make_l2_policy
    from .partial_sums import (
        PRODUCT_UNSCALE,
        add_partial,
        add_scaled_partial,
        rescale_rows,
        split_scaled_fp16,
    )

    CH = 128
    GROUPS = 12
    FULL_ROWS = 9
    WW = 35
    TILE_M = 64  # edges per CTA
    NUM_THREADS = 512  # producer WG + MMA WG + 2 Wigner WGs
    KB = 64  # K64 TMA stage; arithmetic remains fresh K32 partials
    KPS = KB // 16  # K16 blocks per stage
    STAGES = 2  # two K64 stages, two FP16 planes each
    NR = 3  # radial staging buffers
    LAG = NR - 1  # dX(g) is issued LAG groups after fwd(g): MMA order fwd(g), dX(g - LAG)
    R_PITCH = CH + 8  # padded fp32 row pitch (136)
    CLUSTER_M = 2  # CTAs share the complete weight stream through split-box TMA multicast
    PRODUCER_REGS = 24
    MMA_REGS = 216
    WIG_REGS = 136
    NWIG = 256  # Wigner threads
    RED_EVICT_LAST = True  # grad_x red.v4 atomics carry an L2::evict_last policy (keep the dirty grad_x lines resident)
    XMAX = 5  # largest tiny-Wigner dimension
    GM_L2_PF_WARP = False  # producer warp 1: prefetch.global.L2 of the next tile's group-0 gm rows, once per tile transition
    # Retain the source-plane allocation size; the SS descriptor uses K_INTER below.
    A_PITCH = CH  # K_INTER source planes need exactly TILE_M x CH halves
    GM_CG = (
        True  # gm stream via ld.global.cg (L1 bypass) + L2::evict_first policy instead of ld.global.cs
    )

    # ---- source-node-range passes
    NODE_BYTES = 2 * FULL_ROWS * CH * 4  # x_full + grad_x bytes per node (9216)
    PASS_BYTES = 10 * 1024 * 1024  # target node working set per pass
    MAX_PASSES = 16
    PART_CHUNK = 4096  # edges per partition block
    PART_THREADS = 512
    PART_ROUNDS = PART_CHUNK // PART_THREADS

    # pair spec: d = tiny wigner dim, x0 = first x row, ws = wigner offset,
    # terms = [(gm_id, pair_block, k)]  :  grad_radial += g * y[k],  gy[k] = g * r
    # Derive the Hopper staging view from the architecture-shared Wigner mapping.
    PAIR_SPECS = {
        pair: dict(
            d=rows,
            x0=first,
            ws={1: 0, 3: 1, 5: 10}[rows],
            terms=[
                (tensor, output_row, (wigner_start - {1: 0, 3: 1, 5: 10}[rows]) // rows)
                for tensor, output_row, wigner_start in outputs
            ],
        )
        for pair, (first, rows, outputs) in enumerate(PAIRS)
    }

    # padded per-row coefficient slots in SMEM: (pair, term) -> float offset; width 4 (d<=3) or 8 (d=5)
    WIG_SLOTS = {}
    _off = 0
    for _p in range(6):
        _spec = PAIR_SPECS[_p]
        WIG_SLOTS[_p] = []
        for _t in range(len(_spec["terms"])):
            WIG_SLOTS[_p].append(_off)
            _off += 8 if _spec["d"] == 5 else 4


    # ------------------------------------------------------------------ trace-time helpers
    def _red_plan(nv):
        """Lane-halving warp reduction plan for nv values: list of (xor offset, count, half)."""
        stages = []
        n = nv
        for o in (16, 8, 4, 2, 1):
            h = (n + 1) // 2
            stages.append((o, n, h))
            n = h
        return stages


    def _red_owner(nv):
        """Lane that ends up holding the total of value idx (idx -> lane)."""
        owners = {}
        for lane in range(32):
            lo, nreal = 0, nv
            for o, n, h in _red_plan(nv):
                if n > 1:
                    if lane & o:
                        lo += h
                        nreal = max(0, nreal - h)
                    else:
                        nreal = min(nreal, h)
            if nreal > 0 and lo not in owners:
                owners[lo] = lane
        assert sorted(owners.keys()) == list(range(nv))  # noqa: S101 - Static reduction ownership must cover every value.
        return owners


    # ------------------------------------------------------------------ device helpers (no closure captures)
    def _split_kblock(src_t, rowl0, rowl1, q, kb, par, fA0, fA1, f32, row_scales):
        """Normalize physical dR with this group's row scales, then split into halves."""
        for i in range(2):
            rowl = rowl0 if i == 0 else rowl1
            for jj in range(2):
                f2 = cute.make_rmem_tensor((2,), f32)
                cute.autovec_copy(src_t[(rowl, (None, q, 2 * kb + jj))], f2)
                if cutlass.const_expr(row_scales is not None):
                    # Apply the group scale with round-to-nearest and no flush-to-zero.
                    # Use the existing two-value temporary; S is derived once per group.
                    for value in range(2):
                        f2[value] = cute.math.mul(
                            f2[value],
                            row_scales[i],
                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                            ftz=False,
                        )
                v32 = f2.load()
                if cutlass.const_expr(row_scales is not None):
                    q0 = v32.to(cutlass.Float16)
                    q1 = (v32 - q0.to(f32)).to(cutlass.Float16)
                else:
                    q0, q1 = split_scaled_fp16(v32)
                fA0[((None, i, jj), 0, par)].store(q0)
                fA1[((None, i, jj), 0, par)].store(q1)


    @cute.jit
    def _wigner_radial_row(sR_row, sR_flat, buf, rl, lane, pair: cutlass.Constexpr):
        """Same four values; avoid a long-lived per-group vector base for p2/p5.

        TILE_M is 64 and each warp's rl is in [0, 63], including padded rows.
        The disjoint ring-slot bits make this OR exactly buf * TILE_M + rl.
        """
        if cutlass.const_expr(pair == 2 or pair == 5):
            return sR_flat[((buf << 6) | rl, (None, lane))]
        else:
            return sR_row[(buf, rl, (None, lane))]


    @cute.jit
    def _load_grad_row_scale_pair(maxima, buf, warp_in_wg, lane, kk):
        """One selector per lane, then full-warp broadcasts of the unchanged rows.

        Every consumer lane participates after the existing gradient-ready wait.
        Both half-warps select the same sixteen rows; kk and kk+8 are in [0,15].
        """
        owned_row = 16 * warp_in_wg + (lane & 15)
        owned_scale = row_scale_from_amax(maxima[(buf, owned_row)])
        scale0 = cute.arch.shuffle_sync(owned_scale, kk)
        scale1 = cute.arch.shuffle_sync(owned_scale, kk + 8)
        return scale0, scale1


    @cute.jit
    def _publish_grad_amax_pair(grf, pair, maxima_pairs, buf, row_pair, lane, hh: cutlass.Constexpr):
        """Retain hh=0's exact maximum and publish both adjacent rows at hh=1.

        All lanes still perform the original full-warp maximum for every row,
        including padded rows. Only lane zero copies the two FP32 bit patterns.
        The pair view aliases the original ring; its contiguous pair is 8-byte
        aligned. Both words precede the unchanged final-row ready arrival.
        """
        largest = cutlass.Int32(0)
        for index in cutlass.range_constexpr(4):
            bits = grf[index].bitcast(cutlass.Int32) & 0x7FFFFFFF
            largest = cutlass.max(largest, bits)
        largest = cute.arch.warp_redux_sync(largest, kind="max")
        pair[hh] = largest.bitcast(cutlass.Float32)
        if cutlass.const_expr(hh == 1):
            if lane == 0:
                cute.autovec_copy(pair, maxima_pairs[(buf, (None, row_pair))])


    def _three_products(tiled_mma, tiled_mma_z, acc, par, st, kk, fA0, fA1, tRrB0, tRrB1, zero_init):
        """Issue the two cross terms, then the leading product."""
        if zero_init:
            cute.gemm(tiled_mma_z, acc, fA1[(None, None, par)], tRrB0[(None, None, kk, st)], acc)
        else:
            cute.gemm(tiled_mma, acc, fA1[(None, None, par)], tRrB0[(None, None, kk, st)], acc)
        cute.gemm(tiled_mma, acc, fA0[(None, None, par)], tRrB1[(None, None, kk, st)], acc)
        cute.gemm(tiled_mma, acc, fA0[(None, None, par)], tRrB0[(None, None, kk, st)], acc)


    def _three_products_ss(mma, mma_z, acc, kb, st, kk, tA0, tA1, tB0, tB1, zero_init):
        """Issue the same products from the shared-memory source descriptors."""
        a0 = tA0[(None, None, kb)]
        a1 = tA1[(None, None, kb)]
        if zero_init:
            cute.gemm(mma_z, acc, a1, tB0[(None, None, kk, st)], acc)
        else:
            cute.gemm(mma, acc, a1, tB0[(None, None, kk, st)], acc)
        cute.gemm(mma, acc, a0, tB1[(None, None, kk, st)], acc)
        cute.gemm(mma, acc, a0, tB0[(None, None, kk, st)], acc)


    # Global row coordinates widen before CuTe applies strides; tile-local IDs stay Int32.
    def _prefetch_gm_group(pg0, pg1, pg2, els, g):
        """prefetch.global.L2 of the gm term blocks (4 x 128B lines per row and term) of group g for the rows in els
        (pure cache hint: no destination register, no scoreboard entry, not routed through the TMA queue)."""
        spec = PAIR_SPECS[g // 2]
        side = g % 2
        terms = spec["terms"]
        gv = _gm_view(pg0, pg1, pg2, terms[0][0])
        for tt in range(len(terms)):
            for el in els:
                for c in range(4):
                    ptr = gv[(cutlass.Int64(el), terms[tt][1], side, (None, 0, c))].iterator
                    prims.prefetch_l2(ptr)


    def _store_radial(sR_acc, sBias_acc, acc_r, buf, g, rowl0, rowl1, q):
        """radial accumulator (bias-free) of the finished forward GEMM -> staging buffer (thread-private accumulator
        mapping). The fused bias is added by the Wigner warps from hoisted per-group bias registers (the same fp32 add),
        so the radial tile is published to the Wigner warps without the bias LDS/FADD pass on the MMA critical path."""
        for j in range(16):
            for i in range(2):
                rowl = rowl0 if i == 0 else rowl1
                sR_acc[(buf, rowl, (None, q, j))].store(acc_r[((None, i, j), 0, 0)].load())


    def _gm_view(gm0_r, gm1_r, gm2_r, gm_id):
        return gm0_r if gm_id == 0 else (gm1_r if gm_id == 1 else gm2_r)


    def _gm_load(gv, terms, el, side, lane, gfr, pol_gm=None):
        """Streaming load of the gm term blocks of row el (this lane's 4 channels). gm is a single-use 4.3 GB
        stream: ld.global.cg bypasses L1 allocation (no L1 line churn against the reused x rows) and the
        L2::evict_first policy keeps it from displacing the L2-resident x_full / grad_x working set."""
        for tt in range(len(terms)):
            if GM_CG:
                v4 = prims.load_ext(
                    gv[(cutlass.Int64(el), terms[tt][1], side, (None, lane))].iterator,
                    count=4,
                    cache_modifier=prims.LoadCacheModifier.CG,
                    l2_cache_hint=pol_gm,
                )
            else:
                v4 = prims.load_ext(
                    gv[(cutlass.Int64(el), terms[tt][1], side, (None, lane))].iterator,
                    count=4,
                    cache_modifier=prims.LoadCacheModifier.CS,
                )
            for b in range(4):
                gfr[tt][b] = v4[b]


    def _x_load(x_r, node, x0, d, lane, xfr):
        for jx in range(d):
            v4 = prims.load_ext(x_r[(cutlass.Int64(node), x0 + jx, (None, lane))].iterator, count=4)
            for b in range(4):
                xfr[jx][b] = v4[b]


    @cute.jit
    def _wig_row_dynamic(
        rf: cute.Tensor,
        gfr,
        xfr,
        wsel: cute.Tensor,
        gwp: cute.Tensor,
        grf: cute.Tensor,
        dxacc,
        terms: cutlass.Constexpr,
        order: cutlass.Constexpr,
        d: cutlass.Constexpr,
        accumulate: cutlass.Boolean,
    ):
        """Left-to-right tiny Wigner arithmetic for this lane's 4 channels of one edge row (radial includes bias).
        The full row math is shared by new and continued runs. Only the final
        dxacc update branches dynamically, so uninitialized dxacc is never read."""
        nterms = len(terms)
        for b in cutlass.range_constexpr(4):
            r = rf[b]
            ys = []
            for tt in cutlass.range_constexpr(nterms):
                coefficients = tuple(wsel[(tt, (jx % 4, jx // 4))] for jx in range(d))
                values = tuple(xfr[jx][b] for jx in range(d))
                ys.append(ordered_dot(coefficients, values, d))
            radial_terms, gys = [], []
            for tt in cutlass.range_constexpr(nterms):
                grad_radial, grad_rotated = local_adjoint(gfr[tt][b], r, ys[tt])
                radial_terms.append(grad_radial)
                gys.append(grad_rotated)
            gr = radial_terms[0]
            for tt in cutlass.range_constexpr(1, nterms):
                gr = gr + radial_terms[tt]
            grf[b] = gr
            for jx in cutlass.range_constexpr(d):
                coefficients = tuple(wsel[(order[oi], (jx % 4, jx // 4))] for oi in range(nterms))
                values = tuple(gys[order[oi]] for oi in range(nterms))
                v = ordered_dot(coefficients, values, nterms)
                if accumulate:
                    dxacc[jx][b] = dxacc[jx][b] + v
                else:
                    dxacc[jx][b] = v
            for tt in cutlass.range_constexpr(nterms):
                for jx in cutlass.range_constexpr(d):
                    if cutlass.const_expr(b == 0):
                        gwp[(tt, jx)] = gys[tt] * xfr[jx][b]
                    else:
                        gwp[(tt, jx)] = gwp[(tt, jx)] + gys[tt] * xfr[jx][b]


    def _pad_get(vals, i, f32):
        """vals[i] or an exact zero pad beyond the end (trace-time helper)."""
        if i < len(vals):
            return vals[i]
        return f32(0.0)


    def _deposit(gx_r, node, x0, d, lane, dxacc, pol_red=None):
        for jx in range(d):
            ptr = gx_r[(cutlass.Int64(node), x0 + jx, (None, lane))].iterator
            if RED_EVICT_LAST:
                prims.red(
                    "add",
                    "f32",
                    ptr,
                    dxacc[jx].load(),
                    mem_order="relaxed",
                    mem_scope="gpu",
                    cache_hint=pol_red,
                )
            else:
                cute.arch.atomic_add(ptr, dxacc[jx].load(), scope="gpu")


    # ====================================================================== edge partition (passes)
    class EdgePartition:
        """Stable partition of the edge list into P source-node-range buckets (4 B / edge index)."""

        def __init__(self, P: int):
            self.P = P

        @cute.kernel
        def count_kernel(
            self, ei: cute.Tensor, counts: cute.Tensor, E: cutlass.Int32, N: cutlass.Int32
        ):
            P = self.P
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(tidx // 32)
            lane = tidx % 32
            smem = SmemAllocator()
            s_wc = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((16, P), stride=(P, 1)), byte_alignment=16
            )
            wc = []
            for bb in cutlass.range_constexpr(P):
                wc.append(cutlass.Int32(0))  # noqa: PERF401 - Preserve qualified constexpr unrolling and scalar construction.
            N64 = cutlass.Int64(N)
            for j in cutlass.range_constexpr(PART_ROUNDS):
                r = bidx * PART_CHUNK + j * PART_THREADS + tidx
                b = cutlass.Int32(P)
                if r < E:
                    src = ei[(0, cutlass.Int64(r))]
                    b = cutlass.Int32((cutlass.Int64(src) * P) // N64)
                for bb in cutlass.range_constexpr(P):
                    m = cute.arch.vote_ballot_sync(b == bb)
                    wc[bb] = wc[bb] + cute.arch.popc(m)
            if lane == 0:
                for bb in cutlass.range_constexpr(P):
                    s_wc[(warp, bb)] = wc[bb]
            cute.arch.barrier()
            if tidx < P:
                tot = cutlass.Int32(0)
                for w in cutlass.range_constexpr(16):
                    tot = tot + s_wc[(w, tidx)]
                counts[(cutlass.Int64(bidx), tidx)] = tot

        @cute.kernel
        def scatter_kernel(
            self,
            ei: cute.Tensor,
            counts: cute.Tensor,
            perm: cute.Tensor,
            passoff: cute.Tensor,
            E: cutlass.Int32,
            N: cutlass.Int32,
            num_blocks: cutlass.Int32,
        ):
            P = self.P
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(tidx // 32)
            lane = tidx % 32
            smem = SmemAllocator()
            s_wc = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((16, P), stride=(P, 1)), byte_alignment=16
            )
            s_wp = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((16, P), stride=(P, 1)), byte_alignment=16
            )
            s_tot = smem.allocate_tensor(cutlass.Int32, cute.make_layout((P,)), byte_alignment=16)
            s_pre = smem.allocate_tensor(cutlass.Int32, cute.make_layout((P,)), byte_alignment=16)
            s_base = smem.allocate_tensor(cutlass.Int32, cute.make_layout((P,)), byte_alignment=16)
            # 1. bucket bases: pass offset + prefix over preceding blocks
            if tidx < P:
                pre = cutlass.Int32(0)
                tot = cutlass.Int32(0)
                for c in cutlass.range(num_blocks):
                    v = counts[(cutlass.Int64(c), tidx)]
                    if c < bidx:
                        pre = pre + v
                    tot = tot + v
                s_tot[tidx] = tot
                s_pre[tidx] = pre
            cute.arch.barrier()
            if tidx == 0:
                acc = cutlass.Int32(0)
                for bb in cutlass.range_constexpr(P):
                    s_base[bb] = acc + s_pre[bb]
                    if bidx == 0:
                        passoff[bb] = acc
                    acc = acc + s_tot[bb]
                if bidx == 0:
                    passoff[P] = acc
            cute.arch.barrier()
            running = []
            for bb in cutlass.range_constexpr(P):
                running.append(s_base[bb])  # noqa: PERF401 - Preserve qualified constexpr unrolling and shared loads.
            mask_lt = (cutlass.Int32(1) << lane) - 1
            N64 = cutlass.Int64(N)
            # 2. stable ranks: rounds in edge order (round-major, thread-minor)
            for j in cutlass.range_constexpr(PART_ROUNDS):
                r = bidx * PART_CHUNK + j * PART_THREADS + tidx
                b = cutlass.Int32(P)
                if r < E:
                    src = ei[(0, cutlass.Int64(r))]
                    b = cutlass.Int32((cutlass.Int64(src) * P) // N64)
                rank_w = cutlass.Int32(0)
                for bb in cutlass.range_constexpr(P):
                    m = cute.arch.vote_ballot_sync(b == bb)
                    if lane == 0:
                        s_wc[(warp, bb)] = cute.arch.popc(m)
                    if b == bb:
                        rank_w = cute.arch.popc(m & mask_lt)
                cute.arch.barrier()
                if tidx < P:
                    acc = cutlass.Int32(0)
                    for w in cutlass.range_constexpr(16):
                        v = s_wc[(w, tidx)]
                        s_wp[(w, tidx)] = acc
                        acc = acc + v
                    s_tot[tidx] = acc
                cute.arch.barrier()
                for bb in cutlass.range_constexpr(P):
                    if b == bb:
                        perm[cutlass.Int64(running[bb] + s_wp[(warp, bb)] + rank_w)] = r
                for bb in cutlass.range_constexpr(P):
                    running[bb] = running[bb] + s_tot[bb]
                cute.arch.barrier()

        @cute.jit
        def count(
            self,
            ei: cute.Tensor,
            counts: cute.Tensor,
            E: cutlass.Int32,
            N: cutlass.Int32,
            num_blocks: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            self.count_kernel(ei, counts, E, N).launch(
                grid=(num_blocks, 1, 1), block=(PART_THREADS, 1, 1), stream=stream
            )

        @cute.jit
        def scatter(
            self,
            ei: cute.Tensor,
            counts: cute.Tensor,
            perm: cute.Tensor,
            passoff: cute.Tensor,
            E: cutlass.Int32,
            N: cutlass.Int32,
            num_blocks: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            self.scatter_kernel(ei, counts, perm, passoff, E, N, num_blocks).launch(
                grid=(num_blocks, 1, 1), block=(PART_THREADS, 1, 1), stream=stream
            )


    def _stage_edge_ids(sE2, slot, sel_base, sel_cnt, perm, row, use_perm):
        """edge id of tile row `row` (clamped for invalid rows) -> sE2[slot, row]."""
        rc_t = cutlass.max(cutlass.min(row, sel_cnt - 1), 0)
        e_t = sel_base + rc_t
        if cutlass.const_expr(use_perm):
            e_t = perm[cutlass.Int64(e_t)]
        sE2[(slot, row)] = e_t


    MAXK = 128  # max tile slots per CTA (SMEM tile table)


    class FusedRadialWigner:
        """Persistent variant: one CTA per SM loops over tiles (static round robin); the group stream
        (forward radial, Wigner adjoint, radial dX) is continuous across tile boundaries."""

        def __init__(self, use_perm: bool, scale_source: bool = False, scale_grad_radial: bool = False):
            self.fp16 = cutlass.Float16
            self.f32 = cutlass.Float32
            self.use_perm = use_perm
            self.scale_source = scale_source
            self.scale_grad_radial = scale_grad_radial

        # ------------------------------------------------------------------ host
        @cute.jit
        def __call__(
            self,
            gm0: cute.Tensor,
            gm1: cute.Tensor,
            gm2: cute.Tensor,
            source: cute.Tensor,
            fw_big: cute.Tensor,
            fw_small: cute.Tensor,
            bias: cute.Tensor,
            bw_big: cute.Tensor,
            bw_small: cute.Tensor,
            wigner: cute.Tensor,
            x_full: cute.Tensor,
            edge_index: cute.Tensor,
            grad_x: cute.Tensor,
            grad_source: cute.Tensor,
            grad_wigner: cute.Tensor,
            perm: cute.Tensor,
            passoff: cute.Tensor,
            E: cutlass.Int32,
            N: cutlass.Int32,
            P: cutlass.Int32,
            num_tiles: cutlass.Int32,
            grid_n: cutlass.Int32,
            stream: cuda.CUstream,
            mSourceScale=None,
        ):
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                self.fp16,
                self.fp16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.f32,
                (1, 1, 1),
                (TILE_M, CH),
                warpgroup.OperandSource.RMEM,
            )
            tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
            tiled_mma_z = sm90_utils.make_trivial_tiled_mma(
                self.fp16,
                self.fp16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.f32,
                (1, 1, 1),
                (TILE_M, CH),
                warpgroup.OperandSource.RMEM,
            )
            tiled_mma_z.set(warpgroup.Field.ACCUMULATE, False)
            # Preserve the shared-memory footprint while using descriptor-backed SS source tiles.
            a_cosize = TILE_M * A_PITCH

            b_layout_staged = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (TILE_M, CH, KB), self.fp16, STAGES
            )
            b_layout_1 = cute.slice_(b_layout_staged, (None, None, 0))

            op = (
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
                if CLUSTER_M > 1
                else cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
            )
            tma_fb, tfb = cute.nvgpu.cpasync.make_tiled_tma_atom(
                op, fw_big, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
            )
            tma_fs, tfs = cute.nvgpu.cpasync.make_tiled_tma_atom(
                op, fw_small, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
            )
            tma_bb, tbb = cute.nvgpu.cpasync.make_tiled_tma_atom(
                op, bw_big, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
            )
            tma_bs, tbs = cute.nvgpu.cpasync.make_tiled_tma_atom(
                op, bw_small, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
            )

            b_cosize = cute.cosize(b_layout_staged)

            @cute.struct
            class SharedStorage:
                # 1024-aligned weight ring first; barriers last (no alignment padding ahead of the ring)
                sB0: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, b_cosize], 1024]
                sB1: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, b_cosize], 1024]
                sA0: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, a_cosize], 128]
                sA1: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, a_cosize], 128]
                sR: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NR * TILE_M * R_PITCH], 16]
                sWig: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * 24], 16]
                sWig45: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * 32], 16]
                sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, GROUPS * CH], 16]
                sGW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * 13], 16]
                sEI: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * 2 * TILE_M], 16]
                sE: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * TILE_M], 16]
                sTile: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * MAXK], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES * 2], 8]
                hbar: cute.struct.MemRange[cutlass.Int64, 2 * NR]
                sbar: cute.struct.MemRange[cutlass.Int64, 1]
                mbar_meta: cute.struct.MemRange[cutlass.Int64, 1]
                mbar_go: cute.struct.MemRange[cutlass.Int64, 1]
                mbar_pf_done: cute.struct.MemRange[cutlass.Int64, 1]
                mbar_m45: cute.struct.MemRange[cutlass.Int64, 1]
                mbar_retire: cute.struct.MemRange[cutlass.Int64, 1]

            self.shared_storage = SharedStorage

            self.kernel(
                tma_fb,
                tfb,
                tma_fs,
                tfs,
                tma_bb,
                tbb,
                tma_bs,
                tbs,
                gm0,
                gm1,
                gm2,
                source,
                mSourceScale,
                bias,
                wigner,
                x_full,
                edge_index,
                grad_x,
                grad_source,
                grad_wigner,
                perm,
                passoff,
                E,
                N,
                P,
                num_tiles,
                grid_n,
                tiled_mma,
                tiled_mma_z,
                b_layout_staged,
            ).launch(
                grid=(grid_n, 1, 1), block=(NUM_THREADS, 1, 1), cluster=(CLUSTER_M, 1, 1), stream=stream
            )

        # ---------------------------------------------------------------- device
        @cute.kernel
        def kernel(
            self,
            tma_fb: cute.CopyAtom,
            tfb: cute.Tensor,
            tma_fs: cute.CopyAtom,
            tfs: cute.Tensor,
            tma_bb: cute.CopyAtom,
            tbb: cute.Tensor,
            tma_bs: cute.CopyAtom,
            tbs: cute.Tensor,
            gm0: cute.Tensor,
            gm1: cute.Tensor,
            gm2: cute.Tensor,
            source: cute.Tensor,
            mSourceScale,
            bias: cute.Tensor,
            wigner: cute.Tensor,
            x_full: cute.Tensor,
            edge_index: cute.Tensor,
            grad_x: cute.Tensor,
            grad_source: cute.Tensor,
            grad_wigner: cute.Tensor,
            perm: cute.Tensor,
            passoff: cute.Tensor,
            E: cutlass.Int32,
            N: cutlass.Int32,
            P: cutlass.Int32,
            num_tiles: cutlass.Int32,
            grid_n: cutlass.Int32,
            tiled_mma: cute.TiledMma,
            tiled_mma_z: cute.TiledMma,
            b_layout_staged: cute.ComposedLayout,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_fb)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_fs)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_bb)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_bs)

            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            wg = cute.arch.make_warp_uniform(tidx // 128)
            use_perm = self.use_perm

            # Every cluster member consumes the same weight stream length. Extra
            # round-robin slots have sel_cnt=0 and therefore produce no outputs.
            ntl = (num_tiles + grid_n - 1) // grid_n

            smem = SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            if cutlass.const_expr(self.scale_grad_radial):
                sGradAmax = smem.allocate_tensor(
                    self.f32, cute.make_layout((NR, TILE_M), stride=(TILE_M, 1)), byte_alignment=16
                )
            else:
                sGradAmax = None

            cta_layout_mnk = cute.make_layout((CLUSTER_M, 1, 1))
            cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank)
            b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
            b_layout_1 = cute.slice_(b_layout_staged, (None, None, 0))
            tx_bytes = 2 * cute.size_in_bytes(self.fp16, b_layout_1)
            mainloop = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar.data_ptr(),
                num_stages=STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 4),
                tx_count=tx_bytes,
                cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
                enable_multicast_signaling=True,
                defer_sync=True,
            )
            hbar = storage.hbar.data_ptr()
            sbar = storage.sbar.data_ptr()
            meta_bar = storage.mbar_meta.data_ptr()
            go_bar = storage.mbar_go.data_ptr()
            pf_done_bar = storage.mbar_pf_done.data_ptr()
            m45_bar = storage.mbar_m45.data_ptr()
            retire_bar = storage.mbar_retire.data_ptr()
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(NR):
                        cute.arch.mbarrier_init(hbar + i, 128)
                        cute.arch.mbarrier_init(hbar + NR + i, NWIG)
                    cute.arch.mbarrier_init(sbar, 128)
                    cute.arch.mbarrier_init(meta_bar, 64)
                    cute.arch.mbarrier_init(go_bar, 128)
                    cute.arch.mbarrier_init(pf_done_bar, 32)
                    cute.arch.mbarrier_init(m45_bar, 64)
                    cute.arch.mbarrier_init(retire_bar, NWIG)
            pipeline.pipeline_init_arrive(cluster_shape_mn=(CLUSTER_M, 1), is_relaxed=True)

            sB0 = storage.sB0.get_tensor(b_layout_staged.outer, swizzle=b_layout_staged.inner)
            sB1 = storage.sB1.get_tensor(b_layout_staged.outer, swizzle=b_layout_staged.inner)

            b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
            b_cta_crd = cluster_coord_mnk[0]
            gfb = cute.local_tile(tfb, (CH, KB), (None, None))
            gfs = cute.local_tile(tfs, (CH, KB), (None, None))
            gbb = cute.local_tile(tbb, (CH, KB), (None, None))
            gbs = cute.local_tile(tbs, (CH, KB), (None, None))
            tBsB0, tBgFB = cute.nvgpu.cpasync.tma_partition(
                tma_fb,
                b_cta_crd,
                b_cta_layout,
                cute.group_modes(sB0, 0, 2),
                cute.group_modes(gfb, 0, 2),
            )
            tBsB1, tBgFS = cute.nvgpu.cpasync.tma_partition(
                tma_fs,
                b_cta_crd,
                b_cta_layout,
                cute.group_modes(sB1, 0, 2),
                cute.group_modes(gfs, 0, 2),
            )
            _u0, tBgBB = cute.nvgpu.cpasync.tma_partition(
                tma_bb,
                b_cta_crd,
                b_cta_layout,
                cute.group_modes(sB0, 0, 2),
                cute.group_modes(gbb, 0, 2),
            )
            _u1, tBgBS = cute.nvgpu.cpasync.tma_partition(
                tma_bs,
                b_cta_crd,
                b_cta_layout,
                cute.group_modes(sB1, 0, 2),
                cute.group_modes(gbs, 0, 2),
            )
            pipeline.pipeline_init_wait(cluster_shape_mn=(CLUSTER_M, 1))

            # ---- double-buffered per-tile metadata: edge ids (sE2), endpoint ids (sEI2), wigner coefficient slots (single buffer, 3-phase restaging)
            sE2 = cute.make_tensor(
                storage.sE.data_ptr(), cute.make_layout((2, TILE_M), stride=(TILE_M, 1))
            )
            sEI2 = cute.make_tensor(
                storage.sEI.data_ptr(), cute.make_layout((2, 2, TILE_M), stride=(2 * TILE_M, TILE_M, 1))
            )
            sWig03 = cute.make_tensor(
                storage.sWig.data_ptr(), cute.make_layout((TILE_M, 24), stride=(24, 1))
            )
            sWig45 = cute.make_tensor(
                storage.sWig45.data_ptr(),
                cute.make_layout((1, TILE_M, 32), stride=(TILE_M * 32, 32, 1)),
            )
            wig_v = cute.make_tensor(wigner.iterator, cute.make_layout((E, WW), stride=(WW, 1)))
            ei_v = cute.make_tensor(
                edge_index.iterator, cute.make_layout((2, E), stride=(cutlass.Int64(E), 1))
            )
            src16 = cute.make_tensor(
                source.iterator, cute.make_layout((E, (16, 8)), stride=(CH, (1, 16)))
            )
            # Canonical K_INTER: addr(m,k)=8*m+(k%8)+512*(k//8).
            a_ss_layout = cute.tile_to_shape(
                warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_INTER, self.fp16),
                (TILE_M, CH),
                order=(0, 1),
            )
            a16_layout = cute.make_layout(
                (TILE_M, ((8, 2), 8)), stride=(8, ((1, TILE_M * 8), TILE_M * 16))
            )
            sA0w = cute.make_tensor(storage.sA0.data_ptr(), a16_layout)
            sA1w = cute.make_tensor(storage.sA1.data_ptr(), a16_layout)
            p0f = cute.make_rmem_tensor((16,), self.fp16)
            p1f = cute.make_rmem_tensor((16,), self.fp16)
            # Shape-only aliases: each original 16-value copy becomes two contiguous eight-value blocks.
            p0w = cute.make_tensor(p0f.iterator, cute.make_layout((8, 2)))
            p1w = cute.make_tensor(p1f.iterator, cute.make_layout((8, 2)))

            # ---- tile table of this CTA: slot k -> (sel_base, sel_cnt) of tile bidx + k * grid_n (cnt 0: none / phantom)
            sTile = cute.make_tensor(
                storage.sTile.data_ptr(), cute.make_layout((MAXK, 2), stride=(2, 1))
            )
            if tidx < MAXK:
                tk = bidx + tidx * grid_n
                tb = cutlass.Int32(0)
                tc = cutlass.Int32(0)
                if tk < num_tiles:
                    if cutlass.const_expr(use_perm):
                        cum = cutlass.Int32(0)
                        for pp_ in cutlass.range(P):
                            off0 = passoff[pp_]
                            off1 = passoff[pp_ + 1]
                            pcnt = off1 - off0
                            ptiles = (pcnt + TILE_M - 1) // TILE_M
                            tl = tk - cum
                            if tl >= 0 and tl < ptiles:
                                tb = off0 + TILE_M * tl
                                tc = cutlass.min(pcnt - TILE_M * tl, TILE_M)
                            cum = cum + ptiles
                    else:
                        tb = tk * TILE_M
                        tc = cutlass.min(E - tb, TILE_M)
                        if tc <= 0:
                            tb = cutlass.Int32(0)
                            tc = cutlass.Int32(0)
                sTile[(tidx, 0)] = tb
                sTile[(tidx, 1)] = tc
            cute.arch.barrier()
            # tile slots 0 and 1 of this CTA -> edge ids
            if tidx < TILE_M:
                _stage_edge_ids(sE2, 0, sTile[(0, 0)], sTile[(0, 1)], perm, tidx, use_perm)
            elif tidx < 2 * TILE_M:
                _stage_edge_ids(sE2, 1, sTile[(1, 0)], sTile[(1, 1)], perm, tidx - TILE_M, use_perm)
            cute.arch.barrier()

            # ---- prologue: stage tile slot 0: fp32 source rows -> two scaled FP16 pieces (swizzled), coefficients, endpoint ids; bias
            prow = tidx // 8
            pseg = tidx % 8
            e_p = sE2[(0, prow)]
            frag16 = cute.make_rmem_tensor((16,), self.f32)
            cute.autovec_copy(src16[(cutlass.Int64(e_p), (None, pseg))], frag16)
            source_scale = self.f32(256.0)
            if cutlass.const_expr(self.scale_source):
                source_scale = mSourceScale[cutlass.Int64(e_p)]
            for i in cutlass.range_constexpr(16):
                v = frag16[i]
                q0, q1 = split_scaled_fp16(v, source_scale)
                p0f[i] = q0
                p1f[i] = q1
            cute.autovec_copy(p0w, sA0w[(prow, (None, pseg))])
            cute.autovec_copy(p1w, sA1w[(prow, (None, pseg))])
            cute.arch.fence_proxy("async.shared", space="cta")

            # coefficient slots of tile slot 0 (pairs 0..3 -> sWig03, pairs 4..5 -> sWig45[0]); pad zeros are written for
            # both pair-4/5 buffers here and never touched again (later staging copies only the valid values)
            for pp in cutlass.range_constexpr(6):
                for tt in cutlass.range_constexpr(len(PAIR_SPECS[pp]["terms"])):
                    sidx = sum(len(PAIR_SPECS[qq]["terms"]) for qq in range(pp)) + tt
                    if pseg == sidx % 8:
                        dd = PAIR_SPECS[pp]["d"]
                        kk_ = PAIR_SPECS[pp]["terms"][tt][2]
                        base_col = PAIR_SPECS[pp]["ws"] + kk_ * dd
                        for jx in cutlass.range_constexpr(8 if dd == 5 else 4):
                            if cutlass.const_expr(pp < 4):
                                if cutlass.const_expr(jx < dd):
                                    sWig03[(prow, WIG_SLOTS[pp][tt] + jx)] = wig_v[
                                        (cutlass.Int64(e_p), base_col + jx)
                                    ]
                                else:
                                    sWig03[(prow, WIG_SLOTS[pp][tt] + jx)] = self.f32(0.0)
                            else:
                                if cutlass.const_expr(jx < dd):
                                    sWig45[(0, prow, WIG_SLOTS[pp][tt] - 24 + jx)] = wig_v[
                                        (cutlass.Int64(e_p), base_col + jx)
                                    ]
                                else:
                                    sWig45[(0, prow, WIG_SLOTS[pp][tt] - 24 + jx)] = self.f32(0.0)
            if tidx < 2 * TILE_M:
                side_p = tidx // TILE_M
                r_p = tidx % TILE_M
                e_i = sE2[(0, r_p)]
                sEI2[(0, side_p, r_p)] = ei_v[(side_p, cutlass.Int64(e_i))].to(cutlass.Int32)

            sBias_flat = cute.make_tensor(
                storage.sBias.data_ptr(), cute.make_layout((GROUPS * CH,), stride=(1,))
            )
            for k in cutlass.range_constexpr(3):
                sBias_flat[tidx + 512 * k] = bias[tidx + 512 * k]
            cute.arch.barrier()

            if wg == 0:
                # ============================ TMA producer warpgroup ============================
                cute.arch.setmaxregister_decrease(PRODUCER_REGS)
                if warp_idx == 0:
                    pstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
                    started = cutlass.Int32(0)
                    # one flat loop over (tile slot, group): weights of fwd(g) then bwd of the previous group in the stream
                    # one flat loop over (tile slot, group) plus one trailing iteration for the last tile's bwd(11):
                    # every pipeline-state mutation stays inside this single dynamic loop
                    for Gi in cutlass.range(ntl * GROUPS + LAG):
                        k = Gi // GROUPS
                        g = Gi % GROUPS
                        cnt = cutlass.Int32(0)
                        if Gi < ntl * GROUPS:
                            cnt = cutlass.Int32(1)
                        if cnt > 0:
                            for s in cutlass.range_constexpr(CH // KB):
                                mainloop.producer_acquire(pstate)
                                bar = mainloop.producer_get_barrier(pstate)
                                cute.copy(
                                    tma_fb,
                                    tBgFB[(None, g, s)],
                                    tBsB0[(None, pstate.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                                cute.copy(
                                    tma_fs,
                                    tBgFS[(None, g, s)],
                                    tBsB1[(None, pstate.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                                mainloop.producer_commit(pstate)
                                pstate.advance()
                        # backward weights of stream group Gi - LAG (the last tile's groups 10, 11 in the trailing iterations)
                        if Gi >= LAG:
                            gd = (Gi - LAG) % GROUPS
                            for s in cutlass.range_constexpr(CH // KB):
                                mainloop.producer_acquire(pstate)
                                bar = mainloop.producer_get_barrier(pstate)
                                cute.copy(
                                    tma_bb,
                                    tBgBB[(None, gd, s)],
                                    tBsB0[(None, pstate.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                                cute.copy(
                                    tma_bs,
                                    tBgBS[(None, gd, s)],
                                    tBsB1[(None, pstate.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=b_mcast_mask,
                                )
                                mainloop.producer_commit(pstate)
                                pstate.advance()
                        if cnt > 0:
                            if g == GROUPS - 1:
                                started = cutlass.Int32(1)
                    mainloop.producer_tail(pstate)
                if cutlass.const_expr(GM_L2_PF_WARP):
                    if warp_idx == 1:
                        # gm L2 prefetch warp, limited to tile transitions: once radial(11) of tile k is staged, the next
                        # tile's group-0 gm rows are pulled into L2 (the Wigner warps' first loads of a tile have no
                        # in-register lookahead). Steady-state groups rely on the Wigner warps' two-row load lookahead,
                        # keeping streamed gm lines out of L2 until their evict_first demand loads.
                        plane = tidx % 32
                        pgm0 = cute.make_tensor(
                            gm0.iterator,
                            cute.make_layout((E, 3, 2, (4, 8, 4)), stride=(768, 256, 128, (1, 4, 32))),
                        )
                        pgm1 = cute.make_tensor(
                            gm1.iterator,
                            cute.make_layout((E, 4, 2, (4, 8, 4)), stride=(1024, 256, 128, (1, 4, 32))),
                        )
                        pgm2 = cute.make_tensor(
                            gm2.iterator,
                            cute.make_layout((E, 2, 2, (4, 8, 4)), stride=(512, 256, 128, (1, 4, 32))),
                        )
                        pels0 = [sE2[(0, plane)], sE2[(0, plane + 32)]]
                        _prefetch_gm_group(pgm0, pgm1, pgm2, pels0, 0)
                        # Ack once per tile: MMA cannot recycle go_bar twice before
                        # this observer consumes its next phase.
                        cute.arch.mbarrier_arrive(pf_done_bar)
                        # one wait per tile transition on go_bar (the MMA arrives once per transition after staging
                        # radial(10); tile k+1's edge ids were staged at tile k's g == LAG - 1, before that)
                        for k in cutlass.range(ntl - 1):
                            cute.arch.mbarrier_wait(go_bar, k % 2)
                            nslot = (k + 1) % 2
                            pels = [sE2[(nslot, plane)], sE2[(nslot, plane + 32)]]
                            _prefetch_gm_group(pgm0, pgm1, pgm2, pels, 0)
                            cute.arch.mbarrier_arrive(pf_done_bar)
                if warp_idx >= 2:
                    # metadata stager warps (64 threads): at radial(10) of tile k every Wigner warp is past group 7 (the
                    # forward runs LAG groups ahead), so the pairs-0..3 slots and the other sEI buffer are dead; stage tile
                    # k+1 there and publish through meta_bar (the MMA waits on it before releasing radial(0) of tile k+1).
                    # The single pairs-4..5 buffer is restaged after tile k's group 11 and published through m45_bar.
                    ts = tidx - 64  # 0..63: one tile row per thread
                    gph = cutlass.Int32(0)
                    for k in cutlass.range(ntl):
                        cnt = cutlass.Int32(1)
                        if cnt > 0:
                            if k + 1 < ntl:
                                cntn = cutlass.Int32(1)
                                if cntn > 0:
                                    slot = k % 2
                                    # the MMA signals go_bar once per tile transition right after staging radial(10)
                                    cute.arch.mbarrier_wait(go_bar, gph)
                                    gph = gph ^ 1
                                    e_n = sE2[(1 - slot, ts)]
                                    sEI2[(1 - slot, 0, ts)] = ei_v[(0, cutlass.Int64(e_n))].to(
                                        cutlass.Int32
                                    )
                                    sEI2[(1 - slot, 1, ts)] = ei_v[(1, cutlass.Int64(e_n))].to(
                                        cutlass.Int32
                                    )
                                    for pp in cutlass.range_constexpr(6):
                                        for tt in cutlass.range_constexpr(len(PAIR_SPECS[pp]["terms"])):
                                            dd = PAIR_SPECS[pp]["d"]
                                            kk_ = PAIR_SPECS[pp]["terms"][tt][2]
                                            base_col = PAIR_SPECS[pp]["ws"] + kk_ * dd
                                            for jx in cutlass.range_constexpr(dd):
                                                if cutlass.const_expr(pp < 4):
                                                    sWig03[(ts, WIG_SLOTS[pp][tt] + jx)] = wig_v[
                                                        (cutlass.Int64(e_n), base_col + jx)
                                                    ]
                                    cute.arch.mbarrier_arrive(meta_bar)
                                    # single pairs-4..5 buffer: restage once every Wigner warp has retired tile k's
                                    # group 11 (its final, deferred arrival); tile k+1 reads it from group 8 on
                                    # Dedicated retirement cannot be overtaken: the next tile needs this m45
                                    # publication before reaching its own retirement event.
                                    cute.arch.mbarrier_wait(retire_bar, k % 2)
                                    for pp in cutlass.range_constexpr(4, 6):
                                        for tt in cutlass.range_constexpr(len(PAIR_SPECS[pp]["terms"])):
                                            dd = PAIR_SPECS[pp]["d"]
                                            kk_ = PAIR_SPECS[pp]["terms"][tt][2]
                                            base_col = PAIR_SPECS[pp]["ws"] + kk_ * dd
                                            for jx in cutlass.range_constexpr(dd):
                                                sWig45[(0, ts, WIG_SLOTS[pp][tt] - 24 + jx)] = wig_v[
                                                    (cutlass.Int64(e_n), base_col + jx)
                                                ]
                                    cute.arch.mbarrier_arrive(m45_bar)
            elif wg == 1:
                # ============================ MMA warpgroup ============================
                cute.arch.setmaxregister_increase(MMA_REGS)
                tiled_mma_z.set(warpgroup.Field.ACCUMULATE, False)
                tid_wg = tidx % 128
                warp_in_wg = tid_wg // 32
                lane = tid_wg % 32
                q = lane % 4
                kk = lane // 4

                thr = tiled_mma.get_slice(tid_wg)
                tRrB0 = tiled_mma.make_fragment_B(thr.partition_B(sB0))
                tRrB1 = tiled_mma.make_fragment_B(thr.partition_B(sB1))
                # Only radial recompute reads A through SS descriptors; dX remains RS.
                radial_mma = sm90_utils.make_trivial_tiled_mma(
                    self.fp16,
                    self.fp16,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                    self.f32,
                    (1, 1, 1),
                    (TILE_M, CH),
                    warpgroup.OperandSource.SMEM,
                )
                radial_mma.set(warpgroup.Field.ACCUMULATE, tiled_mma.get(warpgroup.Field.ACCUMULATE))
                radial_mma_z = sm90_utils.make_trivial_tiled_mma(
                    self.fp16,
                    self.fp16,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                    self.f32,
                    (1, 1, 1),
                    (TILE_M, CH),
                    warpgroup.OperandSource.SMEM,
                )
                radial_mma_z.set(warpgroup.Field.ACCUMULATE, False)
                radial_thr = radial_mma.get_slice(tid_wg)
                sA0s = storage.sA0.get_tensor(a_ss_layout.outer, swizzle=a_ss_layout.inner)
                sA1s = storage.sA1.get_tensor(a_ss_layout.outer, swizzle=a_ss_layout.inner)
                tAr0 = radial_mma.make_fragment_A(radial_thr.partition_A(sA0s))
                tAr1 = radial_mma.make_fragment_A(radial_thr.partition_A(sA1s))

                acc_shape = thr.partition_shape_C((TILE_M, CH))
                acc_r = cute.make_rmem_tensor(acc_shape, self.f32)
                acc_g = cute.make_rmem_tensor(acc_shape, self.f32)
                fA_layout = cute.make_layout(((2, 2, 2), 1, 2), stride=((1, 2, 4), 0, 8))
                fA0 = cute.make_rmem_tensor_like(fA_layout, self.fp16)
                fA1 = cute.make_rmem_tensor_like(fA_layout, self.fp16)
                fr16 = cute.make_rmem_tensor((16,), self.f32)

                rowl0 = warp_in_wg * 16 + kk
                rowl1 = rowl0 + 8

                sR_acc = cute.make_tensor(
                    storage.sR.data_ptr(),
                    cute.make_layout(
                        (NR, TILE_M, (2, 4, 16)), stride=(TILE_M * R_PITCH, R_PITCH, (1, 2, 8))
                    ),
                )
                sBias_acc = cute.make_tensor(
                    storage.sBias.data_ptr(),
                    cute.make_layout((GROUPS, (2, 4, 16)), stride=(CH, (1, 2, 8))),
                )
                gs_v = cute.make_tensor(
                    grad_source.iterator, cute.make_layout((E, (2, 4, 16)), stride=(CH, (1, 2, 8)))
                )

                acc_g.fill(0.0)

                rstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
                lstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)

                sph = cutlass.Int32(0)  # phase of the warpgroup staging mbarrier
                mph = cutlass.Int32(0)  # phase of the metadata mbarrier
                Gm = cutlass.Int32(0)  # running group counter (radial staging buffers / handoff phases)
                started = cutlass.Int32(0)
                # previous tile's epilogue state (rows / validity of the tile whose dX(11) is still pending)
                e0p = cutlass.Int32(0)
                e1p = cutlass.Int32(0)
                cntp = cutlass.Int32(0)
                source_factor0 = self.f32(PRODUCT_UNSCALE)
                source_factor1 = self.f32(PRODUCT_UNSCALE)
                for Gi in cutlass.range(ntl * GROUPS + LAG):
                    k = Gi // GROUPS
                    g = Gi % GROUPS
                    cnt = cutlass.Int32(0)
                    act = cutlass.Int32(0)
                    if Gi < ntl * GROUPS:
                        cnt = sTile[(k, 1)]
                        act = cutlass.Int32(1)
                    slot = k % 2
                    if act > 0:
                        if cutlass.const_expr(self.scale_source):
                            if g == 0:
                                source_edge0 = sTile[(k, 0)] + cutlass.max(
                                    cutlass.min(rowl0, cnt - 1), 0
                                )
                                source_edge1 = sTile[(k, 0)] + cutlass.max(
                                    cutlass.min(rowl1, cnt - 1), 0
                                )
                                if cutlass.const_expr(use_perm):
                                    source_edge0 = perm[cutlass.Int64(source_edge0)]
                                    source_edge1 = perm[cutlass.Int64(source_edge1)]
                                source_scale0 = mSourceScale[cutlass.Int64(source_edge0)]
                                source_scale1 = mSourceScale[cutlass.Int64(source_edge1)]
                                source_factor0 = row_unscale_factor(source_scale0)
                                source_factor1 = row_unscale_factor(source_scale1)
                        # The dX of the stream group NR back retired before this
                        # iteration; this radial slot is now owned by the MMA warpgroup.
                        buf = Gm % NR
                        # ================= forward radial GEMM of group g: acc_r = scaled_source @ W_fwd[g]
                        # SS mode reads the same pre-split FP16 source values directly from canonical SMEM.
                        # BK32 RN order and every original pipeline wait/release remain unchanged.
                        acc_total = cute.make_rmem_tensor(acc_shape, self.f32)
                        acc_total.fill(0.0)
                        for kp in cutlass.range_constexpr(4):
                            kb = 2 * kp
                            kk2 = kb % KPS
                            if cutlass.const_expr(kk2 == 0):
                                mainloop.consumer_wait(rstate)
                            st = rstate.index
                            warpgroup.fence()
                            _three_products_ss(
                                radial_mma,
                                radial_mma_z,
                                acc_r,
                                kb,
                                st,
                                kk2,
                                tAr0,
                                tAr1,
                                tRrB0,
                                tRrB1,
                                kb % 2 == 0,
                            )
                            _three_products_ss(
                                radial_mma,
                                radial_mma_z,
                                acc_r,
                                kb + 1,
                                st,
                                kk2 + 1,
                                tAr0,
                                tAr1,
                                tRrB0,
                                tRrB1,
                                False,
                            )
                            warpgroup.commit_group()
                            warpgroup.wait_group(0)
                            add_partial(acc_total, acc_r)
                            if cutlass.const_expr(kk2 + 1 == KPS - 1):
                                rstate.advance()
                                mainloop.consumer_release(lstate)
                                lstate.advance()
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(self.scale_source):
                            rescale_rows(acc_total, source_factor0, source_factor1)
                        else:
                            acc_total.store(acc_total.load() * self.f32(PRODUCT_UNSCALE))
                        _store_radial(sR_acc, sBias_acc, acc_total, buf, g, rowl0, rowl1, q)
                        if g == 0:
                            if started == 1:
                                # tile k's metadata (staged by the producer stager warps) must be visible before radial(0)
                                cute.arch.mbarrier_wait(meta_bar, mph)
                                mph = mph ^ 1
                        cute.arch.mbarrier_arrive(hbar + buf)
                        if g == GROUPS - 2:
                            # every Wigner warp is past group 7 once radial(10) is staged: let the stagers prepare tile k+1
                            if k + 1 < ntl:
                                cntn2 = cutlass.Int32(1)
                                if cntn2 > 0:
                                    if cutlass.const_expr(GM_L2_PF_WARP):
                                        cute.arch.mbarrier_wait(pf_done_bar, k % 2)
                                    cute.arch.mbarrier_arrive(go_bar)
                        if g == GROUPS - 1:
                            # ---- stage the next tile's source pieces into sA (all WGMMA reads of sA have retired);
                            #      the edge id is derived from the tile table, so no cross-thread SMEM dependency
                            if k + 1 < ntl:
                                cntn = sTile[(k + 1, 1)]
                                if k + 1 < ntl:
                                    srow = tid_wg // 2
                                    shalf = tid_wg % 2
                                    basen = sTile[(k + 1, 0)]
                                    e_n = basen + cutlass.max(cutlass.min(srow, cntn - 1), 0)
                                    if cutlass.const_expr(use_perm):
                                        e_n = perm[cutlass.Int64(e_n)]
                                    next_source_scale = self.f32(256.0)
                                    if cutlass.const_expr(self.scale_source):
                                        next_source_scale = mSourceScale[cutlass.Int64(e_n)]
                                    for c4 in cutlass.range_constexpr(4):
                                        pseg2 = 4 * shalf + c4
                                        cute.autovec_copy(
                                            src16[(cutlass.Int64(e_n), (None, pseg2))], fr16
                                        )
                                        for i in cutlass.range_constexpr(16):
                                            v = fr16[i]
                                            q0, q1 = split_scaled_fp16(v, next_source_scale)
                                            p0f[i] = q0
                                            p1f[i] = q1
                                        cute.autovec_copy(p0w, sA0w[(srow, (None, pseg2))])
                                        cute.autovec_copy(p1w, sA1w[(srow, (None, pseg2))])
                                    cute.arch.fence_proxy("async.shared", space="cta")
                    # ================= radial dX GEMM of stream group Gi - LAG (fwd ran LAG groups ahead into the
                    #   third radial buffer; the trailing iterations run dX(10), dX(11) of the last tile)
                    if Gi >= LAG:
                        Gd = Gi - LAG
                        bufd = Gd % NR
                        phd = (Gd // NR) % 2
                        cute.arch.mbarrier_wait(hbar + NR + bufd, phd)
                        sRd = sR_acc[(bufd, None, None)]
                        grad_row_scales = None
                        if cutlass.const_expr(self.scale_grad_radial):
                            # Derive each S once after the existing gradient-ready wait.
                            # All K16 splits in this group reuse the same two scalars.
                            grad_scale0, grad_scale1 = _load_grad_row_scale_pair(
                                sGradAmax,
                                bufd,
                                warp_in_wg,
                                lane,
                                kk,
                            )
                            grad_factor0 = row_unscale_factor(grad_scale0)
                            grad_factor1 = row_unscale_factor(grad_scale1)
                            grad_row_scales = (grad_scale0, grad_scale1)
                        for k16 in cutlass.range_constexpr(KPS):
                            kb = 0 * KPS + k16
                            kk2 = k16
                            if cutlass.const_expr(k16 == 0):
                                mainloop.consumer_wait(rstate)
                            par = k16 % 2
                            st = rstate.index
                            if cutlass.const_expr(k16 % 2 == 0):
                                # Prepare both K16 operands without changing issue boundaries.
                                for rp in cutlass.range_constexpr(2):
                                    _split_kblock(
                                        sRd,
                                        rowl0,
                                        rowl1,
                                        q,
                                        kb + rp,
                                        rp,
                                        fA0,
                                        fA1,
                                        self.f32,
                                        grad_row_scales,
                                    )
                                warpgroup.fence()
                            _three_products(
                                tiled_mma,
                                tiled_mma_z,
                                acc_r,
                                par,
                                st,
                                kk2,
                                fA0,
                                fA1,
                                tRrB0,
                                tRrB1,
                                k16 % 2 == 0,
                            )
                            warpgroup.commit_group()
                            if cutlass.const_expr(k16 == KPS - 1):
                                rstate.advance()
                            if cutlass.const_expr(k16 % 2 == 1):
                                warpgroup.wait_group(0)
                                if cutlass.const_expr(self.scale_grad_radial):
                                    add_scaled_partial(acc_g, acc_r, grad_factor0, grad_factor1)
                                else:
                                    add_partial(acc_g, acc_r)
                        for bk_stage in cutlass.range(1, CH // KB, unroll=1):
                            for k16 in cutlass.range_constexpr(KPS):
                                kb = bk_stage * KPS + k16
                                kk2 = k16
                                if cutlass.const_expr(k16 == 0):
                                    mainloop.consumer_wait(rstate)
                                par = k16 % 2
                                st = rstate.index
                                if cutlass.const_expr(k16 % 2 == 0):
                                    # Prepare both K16 operands without changing issue boundaries.
                                    for rp in cutlass.range_constexpr(2):
                                        _split_kblock(
                                            sRd,
                                            rowl0,
                                            rowl1,
                                            q,
                                            kb + rp,
                                            rp,
                                            fA0,
                                            fA1,
                                            self.f32,
                                            grad_row_scales,
                                        )
                                    warpgroup.fence()
                                _three_products(
                                    tiled_mma,
                                    tiled_mma_z,
                                    acc_r,
                                    par,
                                    st,
                                    kk2,
                                    fA0,
                                    fA1,
                                    tRrB0,
                                    tRrB1,
                                    k16 % 2 == 0,
                                )
                                warpgroup.commit_group()
                                if cutlass.const_expr(k16 == KPS - 1):
                                    rstate.advance()
                                if cutlass.const_expr(k16 % 2 == 1):
                                    warpgroup.wait_group(0)
                                    if cutlass.const_expr(self.scale_grad_radial):
                                        add_scaled_partial(acc_g, acc_r, grad_factor0, grad_factor1)
                                    else:
                                        add_partial(acc_g, acc_r)
                                else:
                                    warpgroup.wait_group(1)
                                    if cutlass.const_expr(k16 == 0):
                                        mainloop.consumer_release(lstate)
                                        lstate.advance()
                        warpgroup.wait_group(0)
                        mainloop.consumer_release(lstate)
                        lstate.advance()
                        if g == LAG - 1:
                            # ---- epilogue of the previous tile: grad_source rows, reset accumulator,
                            #      and stage the edge ids of tile slot k+1 (buffer slot of the previous tile is free)
                            if cutlass.const_expr(not self.scale_grad_radial):
                                acc_g.store(acc_g.load() * self.f32(PRODUCT_UNSCALE))
                            for j in cutlass.range_constexpr(16):
                                if rowl0 < cntp:
                                    cute.autovec_copy(
                                        acc_g[((None, 0, j), 0, 0)],
                                        gs_v[(cutlass.Int64(e0p), (None, q, j))],
                                    )
                                if rowl1 < cntp:
                                    cute.autovec_copy(
                                        acc_g[((None, 1, j), 0, 0)],
                                        gs_v[(cutlass.Int64(e1p), (None, q, j))],
                                    )
                            acc_g.fill(0.0)
                            if act > 0:
                                if k + 1 < ntl:
                                    if tid_wg < TILE_M:
                                        _stage_edge_ids(
                                            sE2,
                                            1 - slot,
                                            sTile[(k + 1, 0)],
                                            sTile[(k + 1, 1)],
                                            perm,
                                            tid_wg,
                                            use_perm,
                                        )
                    if act > 0:
                        if g == GROUPS - 1:
                            # this tile's epilogue rows (its dX(11) runs at the next tile's g == 0 or in the trailing iteration)
                            e0p = sE2[(slot, rowl0)]
                            e1p = sE2[(slot, rowl1)]
                            cntp = cnt
                            started = cutlass.Int32(1)
                            # Publish next-tile sA and retire this tile's sE reads
                            # together. All MMA warps must save their endpoint rows
                            # before any warp can recycle that sE slot at next g=0.
                            cute.arch.mbarrier_arrive(sbar)
                            cute.arch.mbarrier_wait(sbar, sph)
                            sph = sph ^ 1
                        Gm = Gm + 1
            else:
                # ============================ Wigner adjoint warpgroups ============================
                cute.arch.setmaxregister_increase(WIG_REGS)
                tw = tidx - 256  # 0..255
                w8 = cute.arch.make_warp_uniform(tw // 32)  # warp 0..7 : owns rows 8*w8 .. 8*w8+7
                lane = tw % 32  # owns channels 4*lane .. 4*lane+3

                gm0_r = cute.make_tensor(
                    gm0.iterator, cute.make_layout((E, 3, 2, (4, 32)), stride=(768, 256, 128, (1, 4)))
                )
                gm1_r = cute.make_tensor(
                    gm1.iterator, cute.make_layout((E, 4, 2, (4, 32)), stride=(1024, 256, 128, (1, 4)))
                )
                gm2_r = cute.make_tensor(
                    gm2.iterator, cute.make_layout((E, 2, 2, (4, 32)), stride=(512, 256, 128, (1, 4)))
                )
                x_r = cute.make_tensor(
                    x_full.iterator,
                    cute.make_layout((N, FULL_ROWS, (4, 32)), stride=(FULL_ROWS * CH, CH, (1, 4))),
                )
                gx_r = cute.make_tensor(
                    grad_x.iterator,
                    cute.make_layout((N, FULL_ROWS, (4, 32)), stride=(FULL_ROWS * CH, CH, (1, 4))),
                )
                gw_v = cute.make_tensor(grad_wigner.iterator, cute.make_layout((E, WW), stride=(WW, 1)))
                sR_row = cute.make_tensor(
                    storage.sR.data_ptr(),
                    cute.make_layout((NR, TILE_M, (4, 32)), stride=(TILE_M * R_PITCH, R_PITCH, (1, 4))),
                )
                # An alias of the same allocation, with the ring and row axes flattened.
                sR_flat = cute.make_tensor(
                    storage.sR.data_ptr(),
                    cute.make_layout((NR * TILE_M, (4, 32)), stride=(R_PITCH, (1, 4))),
                )
                sWig03_t = cute.make_tensor(
                    storage.sWig.data_ptr(), cute.make_layout((TILE_M, (4, 6)), stride=(24, (1, 4)))
                )
                sWig45_t = cute.make_tensor(
                    storage.sWig45.data_ptr(),
                    cute.make_layout((1, TILE_M, (4, 8)), stride=(TILE_M * 32, 32, (1, 4))),
                )
                sGW = cute.make_tensor(
                    storage.sGW.data_ptr(), cute.make_layout((TILE_M, 10), stride=(13, 1))
                )
                sBias_w = cute.make_tensor(
                    storage.sBias.data_ptr(), cute.make_layout((GROUPS, (4, 32)), stride=(CH, (1, 4)))
                )
                bias4 = cute.make_rmem_tensor((4,), self.f32)
                # Native policies retain the L2 eviction priorities.
                pol_red = None
                if cutlass.const_expr(RED_EVICT_LAST):
                    pol_red = make_l2_policy("evict_last")
                pol_gm = None
                if cutlass.const_expr(GM_CG):
                    pol_gm = make_l2_policy("evict_first")
                row0 = 8 * w8
                xA = []
                xB = []
                for jx in cutlass.range_constexpr(XMAX):
                    xA.append(cute.make_rmem_tensor((4,), self.f32))
                    xB.append(cute.make_rmem_tensor((4,), self.f32))
                dxacc = []
                for jx in cutlass.range_constexpr(XMAX):
                    dxacc.append(cute.make_rmem_tensor((4,), self.f32))  # noqa: PERF401 - Preserve qualified constexpr register-tensor construction.
                gmA = [cute.make_rmem_tensor((4,), self.f32), cute.make_rmem_tensor((4,), self.f32)]
                gmB = [cute.make_rmem_tensor((4,), self.f32), cute.make_rmem_tensor((4,), self.f32)]
                rf = cute.make_rmem_tensor((4,), self.f32)
                grf = cute.make_rmem_tensor((4,), self.f32)
                if cutlass.const_expr(self.scale_grad_radial):
                    # Two scalars, reused for every constexpr hh=0/1 pair.
                    grad_amax_pair = cute.make_rmem_tensor((2,), self.f32)
                    grad_amax_pairs = cute.make_tensor(
                        sGradAmax.iterator,
                        cute.make_layout((NR, (2, TILE_M // 2)), stride=(TILE_M, (1, 2))),
                    )
                runst = cute.make_rmem_tensor((2,), cutlass.Int32)  # [run node, run valid]
                # node id of the row each register slot currently holds, carried from the prefetch so the
                # row start needs no sEI/sE re-read + warp-uniform shuffle on its critical path
                nx_node = cute.make_rmem_tensor((2,), cutlass.Int32)

                Gw = cutlass.Int32(0)
                for k in cutlass.range(ntl):
                    sel_cnt = sTile[(k, 1)]
                    if k < ntl:
                        # Acquire current-tile metadata before endpoint preloads.
                        cute.arch.mbarrier_wait(hbar + (Gw % NR), (Gw // NR) % 2)
                        slot = k % 2
                        sE_t = sE2[(slot, None)]
                        sEI_t = sEI2[(slot, None, None)]
                        sWig45_s = sWig45_t[(0, None, None)]  # single buffer, restaged after tile k-1
                        # gm and x of the tile's first two rows (pair 0, source side) -> both register slots
                        spec0 = PAIR_SPECS[0]
                        gv0 = _gm_view(gm0_r, gm1_r, gm2_r, spec0["terms"][0][0])
                        _gm_load(gv0, spec0["terms"], sE_t[row0], 0, lane, gmA, pol_gm)
                        _gm_load(gv0, spec0["terms"], sE_t[row0 + 1], 0, lane, gmB, pol_gm)
                        node_first = cute.arch.make_warp_uniform(sEI_t[(0, row0)])
                        nx_node[0] = node_first
                        # A tile starts in band 0; the preceding tile ended in band 4.
                        _x_load(x_r, node_first, spec0["x0"], spec0["d"], lane, xA)
                        node_second = cute.arch.make_warp_uniform(sEI_t[(0, row0 + 1)])
                        nx_node[1] = node_second
                        _x_load(x_r, node_second, spec0["x0"], spec0["d"], lane, xB)

                        for p in cutlass.range_constexpr(6):
                            if cutlass.const_expr(p == 4):
                                if k > 0:
                                    cute.arch.mbarrier_wait(m45_bar, (k - 1) % 2)
                            spec = PAIR_SPECS[p]
                            d = spec["d"]
                            x0 = spec["x0"]
                            ws = spec["ws"]
                            terms = spec["terms"]
                            nterms = len(terms)
                            nv = nterms * d
                            order = sorted(range(nterms), key=lambda tq: terms[tq][2])
                            owners2 = _red_owner(2 * nv)
                            owner_mask2 = 0
                            for _v, _l in owners2.items():  # noqa: PERF102 - Preserve qualified trace-time ownership traversal.
                                owner_mask2 |= 1 << _l
                            rplan2 = _red_plan(2 * nv)
                            gv = _gm_view(gm0_r, gm1_r, gm2_r, terms[0][0])
                            spec_n = PAIR_SPECS[p + 1] if p < 5 else PAIR_SPECS[p]
                            gv_n = _gm_view(gm0_r, gm1_r, gm2_r, spec_n["terms"][0][0])
                            wsel = cute.make_rmem_tensor((nterms, (4, 2 if d == 5 else 1)), self.f32)
                            gwpA = cute.make_rmem_tensor((nterms, d), self.f32)
                            gwpB = cute.make_rmem_tensor((nterms, d), self.f32)
                            if cutlass.const_expr(nterms == 1):
                                gwp4 = [cute.make_rmem_tensor((nterms, d), self.f32) for _r in range(4)]
                                owners4 = _red_owner(4 * nv)
                                owner_mask4 = 0
                                for _v, _l in owners4.items():  # noqa: PERF102
                                    owner_mask4 |= 1 << _l
                                rplan4 = _red_plan(4 * nv)

                            for side in cutlass.range(2):
                                g = 2 * p + side
                                Gc = Gw + g
                                buf = Gc % NR
                                ph = (Gc // NR) % 2
                                runst[1] = cutlass.Int32(0)
                                cute.autovec_copy(
                                    sBias_w[(g, (None, lane))], bias4
                                )  # fused bias of group g (this lane's 4 channels)
                                cute.arch.mbarrier_wait(hbar + buf, ph)
                                if cutlass.const_expr(nterms == 1):
                                    for iq in cutlass.range(2):
                                        for ii2 in cutlass.range_constexpr(2):
                                            ii = 2 * iq + ii2
                                            for hh in cutlass.range_constexpr(2):
                                                gwp_cur = gwp4[2 * ii2 + hh]
                                                if cutlass.const_expr(hh == 0):
                                                    xcur = xA
                                                    gm_cur = gmA
                                                else:
                                                    xcur = xB
                                                    gm_cur = gmB
                                                i = 2 * ii + hh
                                                rl = row0 + i
                                                valid = rl < sel_cnt
                                                node = nx_node[hh]
                                                in_side = ii < 3
                                                # endpoint / edge ids of row i+2 (or the next side's first rows): issued before
                                                # this row's math so the shared-memory latency is off the next-load critical path
                                                rl2 = (rl + 2) if in_side else (row0 + hh)
                                                nside2 = side if in_side else (1 - side)
                                                node2 = cute.arch.make_warp_uniform(
                                                    sEI_t[(nside2, rl2)]
                                                )
                                                el2 = sE_t[rl2]

                                                for tt in cutlass.range_constexpr(nterms):
                                                    for q4 in cutlass.range_constexpr(
                                                        2 if d == 5 else 1
                                                    ):
                                                        if cutlass.const_expr(p < 4):
                                                            cute.autovec_copy(
                                                                sWig03_t[
                                                                    (
                                                                        rl,
                                                                        (
                                                                            None,
                                                                            WIG_SLOTS[p][tt] // 4 + q4,
                                                                        ),
                                                                    )
                                                                ],
                                                                wsel[(tt, (None, q4))],
                                                            )
                                                        else:
                                                            cute.autovec_copy(
                                                                sWig45_s[
                                                                    (
                                                                        rl,
                                                                        (
                                                                            None,
                                                                            (WIG_SLOTS[p][tt] - 24) // 4
                                                                            + q4,
                                                                        ),
                                                                    )
                                                                ],
                                                                wsel[(tt, (None, q4))],
                                                            )
                                                cute.autovec_copy(
                                                    _wigner_radial_row(
                                                        sR_row, sR_flat, buf, rl, lane, p
                                                    ),
                                                    rf,
                                                )
                                                for b4 in cutlass.range_constexpr(4):
                                                    rf[b4] = (
                                                        rf[b4] + bias4[b4]
                                                    )  # radial = accumulator + bias (identical fp32 add)
                                                same = (
                                                    runst[1] if runst[0] == node else cutlass.Int32(0)
                                                )
                                                same = same if valid else cutlass.Int32(0)
                                                if same == 0:
                                                    if runst[1] == 1:
                                                        _deposit(
                                                            gx_r, runst[0], x0, d, lane, dxacc, pol_red
                                                        )
                                                _wig_row_dynamic(
                                                    rf,
                                                    tuple(gm_cur),
                                                    tuple(xcur),
                                                    wsel,
                                                    gwp_cur,
                                                    grf,
                                                    tuple(dxacc),
                                                    tuple(terms),
                                                    tuple(order),
                                                    d,
                                                    same == 1,
                                                )
                                                # Publish this row before unrelated next-row input loads. On the final row,
                                                # all of this warp's grad_radial writes are complete, so dX may proceed
                                                # while Wigner prefetches the next group and finishes its reductions.
                                                if cutlass.const_expr(self.scale_grad_radial):
                                                    _publish_grad_amax_pair(
                                                        grf,
                                                        grad_amax_pair,
                                                        grad_amax_pairs,
                                                        buf,
                                                        4 * w8 + ii,
                                                        lane,
                                                        hh,
                                                    )
                                                cute.autovec_copy(
                                                    grf,
                                                    _wigner_radial_row(
                                                        sR_row, sR_flat, buf, rl, lane, p
                                                    ),
                                                )
                                                if cutlass.const_expr(hh == 1):
                                                    if ii == 3:
                                                        # Keep g11's existing arrival until all
                                                        # old-tile edge-ID reads have retired.
                                                        if g != GROUPS - 1:
                                                            cute.arch.mbarrier_arrive(hbar + NR + buf)
                                                # ---- loads for row i+2 into the slots this row's math just consumed
                                                if in_side:
                                                    if node2 != node:
                                                        _x_load(x_r, node2, x0, d, lane, xcur)
                                                    _gm_load(gv, terms, el2, side, lane, gm_cur, pol_gm)
                                                else:
                                                    if side == 0:
                                                        if node2 != node:
                                                            _x_load(x_r, node2, x0, d, lane, xcur)
                                                        _gm_load(
                                                            gv, terms, el2, 1, lane, gm_cur, pol_gm
                                                        )
                                                    else:
                                                        if cutlass.const_expr(p < 5):
                                                            # Only p4 -> p5 retains the same feature band.
                                                            if cutlass.const_expr(spec_n["x0"] != x0):
                                                                _x_load(
                                                                    x_r,
                                                                    node2,
                                                                    spec_n["x0"],
                                                                    spec_n["d"],
                                                                    lane,
                                                                    xcur,
                                                                )
                                                            else:
                                                                if node2 != node:
                                                                    _x_load(
                                                                        x_r,
                                                                        node2,
                                                                        spec_n["x0"],
                                                                        spec_n["d"],
                                                                        lane,
                                                                        xcur,
                                                                    )
                                                            _gm_load(
                                                                gv_n,
                                                                spec_n["terms"],
                                                                el2,
                                                                0,
                                                                lane,
                                                                gm_cur,
                                                                pol_gm,
                                                            )
                                                nx_node[hh] = node2

                                                runst[0] = node
                                                runst[1] = (
                                                    cutlass.Int32(1) if valid else cutlass.Int32(0)
                                                )

                                        # ---- joint grad_wigner reduction of rows 4iq .. 4iq+3: one lane-halving tree over 4*nv values
                                        rlA = row0 + 4 * iq
                                        cur = []
                                        for rr in cutlass.range_constexpr(4):
                                            for jx in cutlass.range_constexpr(d):
                                                cur.append(gwp4[rr][(0, jx)])  # noqa: PERF401
                                        for rsi in cutlass.range_constexpr(5):
                                            ro, rn, rh = rplan4[rsi]
                                            if cutlass.const_expr(rn == 1):
                                                rv0 = cur[0]
                                                cur = [rv0 + cute.arch.shuffle_sync_bfly(rv0, ro)]
                                            else:
                                                rbit = (lane & ro) != 0
                                                nxt = []
                                                for rk in cutlass.range_constexpr(rh):
                                                    rlo = _pad_get(cur, rk, self.f32)
                                                    rhi = _pad_get(cur, rh + rk, self.f32)
                                                    rsend = rlo if rbit else rhi
                                                    rkeep = rhi if rbit else rlo
                                                    rrecv = cute.arch.shuffle_sync_bfly(rsend, ro)
                                                    nxt.append(rkeep + rrecv)
                                                cur = nxt
                                        tot = cur[0]
                                        is_owner = ((cutlass.Int32(owner_mask4) >> lane) & 1) == 1
                                        # The first two butterfly splits select one of four rows.
                                        rsel = (lane >> 3) & 3
                                        if cutlass.const_expr(d == 1):
                                            lidx = cutlass.Int32(0)
                                        elif cutlass.const_expr(d == 3):
                                            lidx = (lane >> 1) & 3
                                        else:
                                            lidx = (lane & 7) - ((lane >> 2) & 1)
                                        rl_o = rlA + rsel
                                        gcol = ws + terms[0][2] * d + lidx
                                        if is_owner:
                                            if rl_o < sel_cnt:
                                                if side == 0:
                                                    sGW[(rl_o, lidx)] = tot
                                                else:
                                                    gw_v[(cutlass.Int64(sE_t[rl_o]), gcol)] = (
                                                        sGW[(rl_o, lidx)] + tot
                                                    )
                                else:
                                    for ii in cutlass.range(4):
                                        for hh in cutlass.range_constexpr(2):
                                            if cutlass.const_expr(hh == 0):
                                                xcur = xA
                                                gwp_cur = gwpA
                                                gm_cur = gmA
                                            else:
                                                xcur = xB
                                                gwp_cur = gwpB
                                                gm_cur = gmB
                                            i = 2 * ii + hh
                                            rl = row0 + i
                                            valid = rl < sel_cnt
                                            node = nx_node[hh]
                                            in_side = ii < 3
                                            # endpoint / edge ids of row i+2 (or the next side's first rows): issued before
                                            # this row's math so the shared-memory latency is off the next-load critical path
                                            rl2 = (rl + 2) if in_side else (row0 + hh)
                                            nside2 = side if in_side else (1 - side)
                                            node2 = cute.arch.make_warp_uniform(sEI_t[(nside2, rl2)])
                                            el2 = sE_t[rl2]

                                            for tt in cutlass.range_constexpr(nterms):
                                                for q4 in cutlass.range_constexpr(2 if d == 5 else 1):
                                                    if cutlass.const_expr(p < 4):
                                                        cute.autovec_copy(
                                                            sWig03_t[
                                                                (rl, (None, WIG_SLOTS[p][tt] // 4 + q4))
                                                            ],
                                                            wsel[(tt, (None, q4))],
                                                        )
                                                    else:
                                                        cute.autovec_copy(
                                                            sWig45_s[
                                                                (
                                                                    rl,
                                                                    (
                                                                        None,
                                                                        (WIG_SLOTS[p][tt] - 24) // 4
                                                                        + q4,
                                                                    ),
                                                                )
                                                            ],
                                                            wsel[(tt, (None, q4))],
                                                        )
                                            cute.autovec_copy(
                                                _wigner_radial_row(sR_row, sR_flat, buf, rl, lane, p),
                                                rf,
                                            )
                                            for b4 in cutlass.range_constexpr(4):
                                                rf[b4] = (
                                                    rf[b4] + bias4[b4]
                                                )  # radial = accumulator + bias (identical fp32 add)
                                            same = runst[1] if runst[0] == node else cutlass.Int32(0)
                                            same = same if valid else cutlass.Int32(0)
                                            if same == 0:
                                                if runst[1] == 1:
                                                    _deposit(
                                                        gx_r, runst[0], x0, d, lane, dxacc, pol_red
                                                    )
                                            _wig_row_dynamic(
                                                rf,
                                                tuple(gm_cur),
                                                tuple(xcur),
                                                wsel,
                                                gwp_cur,
                                                grf,
                                                tuple(dxacc),
                                                tuple(terms),
                                                tuple(order),
                                                d,
                                                same == 1,
                                            )
                                            # Publish this row before unrelated next-row input loads. On the final row,
                                            # all of this warp's grad_radial writes are complete, so dX may proceed
                                            # while Wigner prefetches the next group and finishes its reductions.
                                            if cutlass.const_expr(self.scale_grad_radial):
                                                _publish_grad_amax_pair(
                                                    grf,
                                                    grad_amax_pair,
                                                    grad_amax_pairs,
                                                    buf,
                                                    4 * w8 + ii,
                                                    lane,
                                                    hh,
                                                )
                                            cute.autovec_copy(
                                                grf,
                                                _wigner_radial_row(sR_row, sR_flat, buf, rl, lane, p),
                                            )
                                            if cutlass.const_expr(hh == 1):
                                                if ii == 3:
                                                    # Keep g11's existing arrival until all
                                                    # old-tile edge-ID reads have retired.
                                                    if g != GROUPS - 1:
                                                        cute.arch.mbarrier_arrive(hbar + NR + buf)
                                            # ---- loads for row i+2 into the slots this row's math just consumed
                                            if in_side:
                                                if node2 != node:
                                                    _x_load(x_r, node2, x0, d, lane, xcur)
                                                _gm_load(gv, terms, el2, side, lane, gm_cur, pol_gm)
                                            else:
                                                if side == 0:
                                                    if node2 != node:
                                                        _x_load(x_r, node2, x0, d, lane, xcur)
                                                    _gm_load(gv, terms, el2, 1, lane, gm_cur, pol_gm)
                                                else:
                                                    if cutlass.const_expr(p < 5):
                                                        # Only p4 -> p5 retains the same feature band.
                                                        if cutlass.const_expr(spec_n["x0"] != x0):
                                                            _x_load(
                                                                x_r,
                                                                node2,
                                                                spec_n["x0"],
                                                                spec_n["d"],
                                                                lane,
                                                                xcur,
                                                            )
                                                        else:
                                                            if node2 != node:
                                                                _x_load(
                                                                    x_r,
                                                                    node2,
                                                                    spec_n["x0"],
                                                                    spec_n["d"],
                                                                    lane,
                                                                    xcur,
                                                                )
                                                        _gm_load(
                                                            gv_n,
                                                            spec_n["terms"],
                                                            el2,
                                                            0,
                                                            lane,
                                                            gm_cur,
                                                            pol_gm,
                                                        )
                                            nx_node[hh] = node2

                                            runst[0] = node
                                            runst[1] = cutlass.Int32(1) if valid else cutlass.Int32(0)

                                        # ---- joint grad_wigner reduction of rows 2ii (gwpA) and 2ii+1 (gwpB): one lane-halving
                                        #      tree over 2*nv values per row pair (both rows' loads are already in flight)
                                        rlA = row0 + 2 * ii
                                        okA = rlA < sel_cnt
                                        okB = (rlA + 1) < sel_cnt
                                        elA = sE_t[rlA]
                                        elB = sE_t[rlA + 1]
                                        cur = []
                                        for tt in cutlass.range_constexpr(nterms):
                                            for jx in cutlass.range_constexpr(d):
                                                cur.append(gwpA[(tt, jx)])  # noqa: PERF401 - Preserve qualified constexpr flattening and register reads.
                                        for tt in cutlass.range_constexpr(nterms):
                                            for jx in cutlass.range_constexpr(d):
                                                cur.append(gwpB[(tt, jx)])  # noqa: PERF401 - Preserve qualified constexpr flattening and register reads.
                                        for rsi in cutlass.range_constexpr(5):
                                            ro, rn, rh = rplan2[rsi]
                                            if cutlass.const_expr(rn == 1):
                                                rv0 = cur[0]
                                                cur = [rv0 + cute.arch.shuffle_sync_bfly(rv0, ro)]
                                            else:
                                                rbit = (lane & ro) != 0
                                                nxt = []
                                                for rk in cutlass.range_constexpr(rh):
                                                    rlo = _pad_get(cur, rk, self.f32)
                                                    rhi = _pad_get(cur, rh + rk, self.f32)
                                                    rsend = rlo if rbit else rhi
                                                    rkeep = rhi if rbit else rlo
                                                    rrecv = cute.arch.shuffle_sync_bfly(rsend, ro)
                                                    nxt.append(rkeep + rrecv)
                                                cur = nxt
                                        tot = cur[0]
                                        is_owner = ((cutlass.Int32(owner_mask2) >> lane) & 1) == 1
                                        # Row and term are the first two butterfly split bits.
                                        isB = (lane & 16) != 0
                                        term = (lane >> 3) & 1
                                        if cutlass.const_expr(d == 3):
                                            jidx = (lane >> 1) & 3
                                        else:
                                            jidx = (lane & 7) - ((lane >> 2) & 1)
                                        lidx = term * d + jidx
                                        rl_o = (rlA + 1) if isB else rlA
                                        el_o = elB if isB else elA
                                        ok_o = okB if isB else okA
                                        gcol = (
                                            ws
                                            + terms[0][2] * d
                                            + jidx
                                            + term * ((terms[1][2] - terms[0][2]) * d)
                                        )
                                        if is_owner:
                                            if ok_o:
                                                if side == 0:
                                                    sGW[(rl_o, lidx)] = tot
                                                else:
                                                    gw_v[(cutlass.Int64(el_o), gcol)] = (
                                                        sGW[(rl_o, lidx)] + tot
                                                    )
                                if runst[1] == 1:
                                    _deposit(gx_r, runst[0], x0, d, lane, dxacc, pol_red)
                            # The next pair can assign these sGW slots to different
                            # lanes. Retire all target-side reads before that reuse.
                            cute.arch.sync_warp()
                            if cutlass.const_expr(p == 5):
                                # Exactly one deferred g11 arrival per Wigner thread:
                                # MMA may recycle sE only after this final epilogue.
                                final_buf = (Gw + GROUPS - 1) % NR
                                cute.arch.mbarrier_arrive(hbar + NR + final_buf)
                                cute.arch.mbarrier_arrive(retire_bar)
                        Gw = Gw + GROUPS

            # No CTA may free its SMEM while a peer can still release a weight stage.
            if cutlass.const_expr(CLUSTER_M > 1):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
    # %% nvalchemi-models module: runtime  (nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/runtime.py)
    # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
    # SPDX-License-Identifier: Apache-2.0

    """SM90 launch/runtime layer for the matched fused radial–Wigner pair.

    The public UMA wrapper owns validation, autograd, and output allocation. This
    module owns only CuTe compilation, current-device streams, and the small
    backward partition workspace; no full radial/grad-radial arena is allocated.
    """



    import threading
    from typing import Any

    import torch
    from torch import Tensor

    from ._compilation import compile_kernel

    _PATH = 128
    _RADIAL_WIDTH = 1536
    _ALIGNMENT = 16
    _NODE_BYTES = 9 * _PATH * 4
    _BUCKET_BYTES = 8 << 20


    def _device_index(device: torch.device) -> int:
        if device.type != "cuda":
            raise ValueError("fused radial–Wigner requires CUDA tensors")
        return int(device.index if device.index is not None else torch.cuda.current_device())


    def _architecture(device: torch.device) -> tuple[int, int]:
        properties = torch.cuda.get_device_properties(_device_index(device))
        architecture = (int(properties.major), int(properties.minor))
        if architecture != (9, 0):
            raise ValueError("the SM90 fused radial–Wigner schedule requires SM90")
        return architecture


    class _Runtime:
        """Per-device compilation and current-stream launches for the SM90 schedules."""

        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._forward: dict[tuple[int, tuple[int, int], str, bool], Any] = {}
            self._split: dict[tuple[int, tuple[int, int], int, bool], Any] = {}
            self._backward: dict[tuple[int, tuple[int, int], bool], Any] = {}
            self._partitions: dict[tuple[int, tuple[int, int], int], tuple[Any, Any]] = {}
            self._sm_counts: dict[int, int] = {}
            self._clusters: dict[tuple[int, int], int] = {}

        def _key(self, device: torch.device) -> tuple[int, tuple[int, int]]:
            return _device_index(device), _architecture(device)

        def _sm_count(self, device: torch.device) -> int:
            index = _device_index(device)
            with self._lock:
                count = self._sm_counts.get(index)
                if count is None:
                    count = int(torch.cuda.get_device_properties(index).multi_processor_count)
                    self._sm_counts[index] = count
                return count

        def _cluster_ctas(self, device: torch.device, cluster: int) -> int:
            """Co-resident CTAs for one-CTA-per-SM clusters (immutable hardware metadata)."""
            index = _device_index(device)
            key = (index, cluster)
            with self._lock:
                count = self._clusters.get(key)
                if count is None:
                    if cluster == 1:
                        count = self._sm_count(device)
                    else:
                        from cutlass.utils import HardwareInfo

                        count = cluster * int(HardwareInfo(index).get_max_active_clusters(cluster))
                        count = max(cluster, min(count, self._sm_count(device)))
                    self._clusters[key] = count
                return count

        @staticmethod
        def _dyn(tensor: Tensor, leading_dim: int, alignment: int = _ALIGNMENT):
            from cutlass.cute.runtime import from_dlpack

            return from_dlpack(
                tensor.detach(),
                assumed_align=alignment,
                enable_tvm_ffi=True,
            ).mark_layout_dynamic(leading_dim=leading_dim)

        @staticmethod
        def _stat(tensor: Tensor):
            from cutlass.cute.runtime import from_dlpack

            return from_dlpack(
                tensor.detach(),
                assumed_align=_ALIGNMENT,
                enable_tvm_ffi=True,
            )

        def run_forward(
            self,
            source: Tensor,
            forward_big: Tensor,
            forward_small: Tensor,
            bias: Tensor,
            x_full: Tensor,
            edge_index: Tensor,
            wigner: Tensor,
            m0: Tensor,
            m1: Tensor,
            m2: Tensor,
            row_scale: Tensor | None = None,
            source_row_scale: Tensor | None = None,
        ) -> None:
            from cutlass.runtime import make_fake_stream

            from . import split as split_leaf

            key = self._key(source.device)
            index = key[0]
            edges = int(source.shape[0])
            nodes = int(x_full.shape[0])
            # Shape-only choice: visit edges in source-node ranges whose feature
            # rows (about 8 MiB each) stay warm in L2 while their edges run.
            buckets = min(split_leaf.MAX_BUCKETS, -(-(nodes * _NODE_BYTES) // _BUCKET_BYTES))
            use_perm = buckets > 1
            # A general working-set specialization, independent of edge count,
            # topology and numerical values. The existing8MiB bucket threshold
            # separates the two measured memory/compute schedules.
            if not use_perm:
                from . import forward_small as leaf

                schedule = "register_high_three_stage"
            else:
                from . import forward as leaf

                schedule = "register_high_peer16_packed_three_stage"
            with torch.cuda.device(index):
                n_sm = self._sm_count(source.device)
                if use_perm:
                    perm = torch.empty(edges, dtype=torch.int32, device=source.device)
                    chunks = (edges + split_leaf.SPLIT_CHUNK - 1) // split_leaf.SPLIT_CHUNK
                    # Bound each scatter CTA's redundant histogram scan to32KiB.
                    # Every count entry is written; no zero/memset launch is needed.
                    fused_prefix = chunks <= 1024
                    counts = torch.empty((buckets, chunks), dtype=torch.int32, device=source.device)
                    skey = (*key, buckets, fused_prefix)
                    kernels = self._split.get(skey)
                    if kernels is None:
                        with self._lock:
                            kernels = self._split.get(skey)
                            if kernels is None:
                                operation = split_leaf.EdgeBuckets(buckets, fused_prefix)
                                fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                                count_kernel = compile_kernel(
                                    split_leaf.cute.compile,
                                    operation.count,
                                    self._dyn(edge_index, 1),
                                    self._dyn(counts, 1, 4),
                                    split_leaf.cutlass.Int32(nodes),
                                    fake_stream,
                                    options="--enable-tvm-ffi",
                                )
                                prefix_kernel = None
                                if not fused_prefix:
                                    prefix_kernel = compile_kernel(
                                        split_leaf.cute.compile,
                                        operation.prefix,
                                        self._dyn(counts, 1, 4),
                                        fake_stream,
                                        options="--enable-tvm-ffi",
                                    )
                                scatter_kernel = compile_kernel(
                                    split_leaf.cute.compile,
                                    operation.scatter,
                                    self._dyn(edge_index, 1),
                                    self._dyn(perm, 0, 4),
                                    self._dyn(counts, 1, 4),
                                    split_leaf.cutlass.Int32(nodes),
                                    fake_stream,
                                    options="--enable-tvm-ffi",
                                )
                                kernels = (count_kernel, prefix_kernel, scatter_kernel)
                                self._split[skey] = kernels
                    kernels[0](edge_index, counts, nodes)
                    if not fused_prefix:
                        kernels[1](counts)
                    kernels[2](edge_index, perm, counts, nodes)
                else:
                    # Unused by the identity-order kernel; any int32 vector will do.
                    perm = edge_index[0]
                arguments = (
                    source,
                    forward_big.view(_RADIAL_WIDTH, _PATH),
                    forward_small.view(_RADIAL_WIDTH, _PATH),
                    bias,
                    x_full,
                    edge_index,
                    wigner,
                    perm,
                    m0,
                    m1,
                    m2,
                )
                fkey = (*key, schedule, use_perm, row_scale is not None, source_row_scale is not None)
                compiled = self._forward.get(fkey)
                if compiled is None:
                    with self._lock:
                        compiled = self._forward.get(fkey)
                        if compiled is None:
                            # Only compilation needs DLPack descriptors; TVM-FFI takes
                            # the live tensors on each current-stream call.
                            views = (
                                self._dyn(arguments[0], 1),
                                *(self._stat(tensor) for tensor in arguments[1:4]),
                                self._dyn(arguments[4], 2),
                                self._dyn(arguments[5], 1),
                                self._dyn(arguments[6], 1),
                                self._dyn(arguments[7], 0, 4),
                                *(self._dyn(tensor, 1) for tensor in arguments[8:]),
                            )
                            compiled = compile_kernel(
                                leaf.cute.compile,
                                leaf.RadialWignerFused(
                                    use_perm,
                                    emit_row_scale=row_scale is not None,
                                    scale_source=source_row_scale is not None,
                                ),
                                *views,
                                leaf.cutlass.Int32(n_sm),
                                make_fake_stream(use_tvm_ffi_env_stream=True),
                                mRowScale=self._dyn(row_scale, 0) if row_scale is not None else None,
                                mSourceScale=self._dyn(source_row_scale, 0)
                                if source_row_scale is not None
                                else None,
                                options="--enable-tvm-ffi",
                            )
                            self._forward[fkey] = compiled
                # CuTe keeps optional Python argument slots, including a leading None.
                if source_row_scale is not None:
                    scales = (row_scale, source_row_scale)
                else:
                    scales = () if row_scale is None else (row_scale,)
                compiled(*arguments, n_sm, *scales)

        def _partition_kernels(
            self,
            passes: int,
            edge_index: Tensor,
            counts: Tensor,
            permutation: Tensor,
            pass_offsets: Tensor,
        ) -> tuple[Any, Any]:
            from cutlass.runtime import make_fake_stream

            from . import backward as leaf

            device_key = self._key(edge_index.device)
            key = (*device_key, passes)
            compiled = self._partitions.get(key)
            if compiled is not None:
                return compiled
            with self._lock:
                compiled = self._partitions.get(key)
                if compiled is None:
                    operation = leaf.EdgePartition(passes)
                    options = "--enable-tvm-ffi"
                    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
                    count_kernel = compile_kernel(
                        leaf.cute.compile,
                        operation.count,
                        self._dyn(edge_index, 1),
                        self._dyn(counts, 1, 4),
                        leaf.cutlass.Int32(8),
                        leaf.cutlass.Int32(1),
                        leaf.cutlass.Int32(1),
                        fake_stream,
                        options=options,
                    )
                    scatter_kernel = compile_kernel(
                        leaf.cute.compile,
                        operation.scatter,
                        self._dyn(edge_index, 1),
                        self._dyn(counts, 1, 4),
                        self._dyn(permutation, 0, 4),
                        self._dyn(pass_offsets, 0, 4),
                        leaf.cutlass.Int32(8),
                        leaf.cutlass.Int32(1),
                        leaf.cutlass.Int32(1),
                        fake_stream,
                        options=options,
                    )
                    compiled = (count_kernel, scatter_kernel)
                    self._partitions[key] = compiled
            return compiled

        def run_backward(
            self,
            gm0: Tensor,
            gm1: Tensor,
            gm2: Tensor,
            source: Tensor,
            forward_big: Tensor,
            forward_small: Tensor,
            bias: Tensor,
            backward_big: Tensor,
            backward_small: Tensor,
            wigner: Tensor,
            x_full: Tensor,
            edge_index: Tensor,
            grad_x: Tensor,
            grad_source: Tensor,
            grad_wigner: Tensor,
            workspace: Tensor,
            source_row_scale: Tensor | None = None,
        ) -> None:
            from cutlass.runtime import make_fake_stream

            from . import backward as leaf

            edges = int(source.shape[0])
            nodes = int(x_full.shape[0])
            passes = max(
                1,
                min(
                    leaf.MAX_PASSES,
                    -(-(nodes * leaf.NODE_BYTES) // leaf.PASS_BYTES),
                ),
            )
            use_permutation = passes > 1
            base_tiles = (edges + leaf.TILE_M - 1) // leaf.TILE_M
            index, architecture = self._key(source.device)

            with torch.cuda.device(index):
                current_stream = torch.cuda.current_stream(index)
                if use_permutation:
                    partition_blocks = (edges + leaf.PART_CHUNK - 1) // leaf.PART_CHUNK
                    permutation = workspace[:edges]
                    count_end = edges + partition_blocks * passes
                    counts = workspace[edges:count_end].view(partition_blocks, passes)
                    pass_offsets = workspace[count_end : count_end + passes + 1]
                    count_kernel, scatter_kernel = self._partition_kernels(
                        passes,
                        edge_index,
                        counts,
                        permutation,
                        pass_offsets,
                    )
                    edge_view = self._dyn(edge_index, 1)
                    with torch.cuda.stream(current_stream):
                        count_kernel(
                            edge_view,
                            self._dyn(counts, 1, 4),
                            edges,
                            nodes,
                            partition_blocks,
                        )
                        scatter_kernel(
                            edge_view,
                            self._dyn(counts, 1, 4),
                            self._dyn(permutation, 0, 4),
                            self._dyn(pass_offsets, 0, 4),
                            edges,
                            nodes,
                            partition_blocks,
                        )
                    num_tiles = base_tiles + passes
                else:
                    permutation = workspace[:8]
                    pass_offsets = workspace[8:10]
                    num_tiles = base_tiles

                # clusters of CLUSTER_M CTAs share the multicast weight stream; keep every cluster co-resident
                grid = min(num_tiles, self._cluster_ctas(source.device, leaf.CLUSTER_M))
                grid = max(grid, -(-num_tiles // leaf.MAXK))
                grid = -(-grid // leaf.CLUSTER_M) * leaf.CLUSTER_M
                arguments = (
                    gm0,
                    gm1,
                    gm2,
                    source,
                    forward_big.view(_RADIAL_WIDTH, _PATH),
                    forward_small.view(_RADIAL_WIDTH, _PATH),
                    bias,
                    backward_big.view(_RADIAL_WIDTH, _PATH),
                    backward_small.view(_RADIAL_WIDTH, _PATH),
                    wigner,
                    x_full,
                    edge_index,
                    grad_x,
                    grad_source,
                    grad_wigner,
                    permutation,
                    pass_offsets,
                )
                arguments = tuple(tensor.detach() for tensor in arguments)
                key = (index, architecture, use_permutation, source_row_scale is not None)
                compiled = self._backward.get(key)
                if compiled is None:
                    with self._lock:
                        compiled = self._backward.get(key)
                        if compiled is None:
                            operation = leaf.FusedRadialWigner(
                                use_permutation,
                                scale_source=source_row_scale is not None,
                                scale_grad_radial=source_row_scale is not None,
                            )
                            compiled = compile_kernel(
                                leaf.cute.compile,
                                operation,
                                *(self._dyn(tensor, 1) for tensor in arguments[:4]),
                                *(self._stat(tensor) for tensor in arguments[4:9]),
                                self._dyn(arguments[9], 1, 4),
                                self._dyn(arguments[10], 2),
                                self._dyn(arguments[11], 1),
                                self._dyn(arguments[12], 2),
                                self._dyn(arguments[13], 1),
                                self._dyn(arguments[14], 1, 4),
                                self._dyn(arguments[15], 0, 4),
                                self._dyn(arguments[16], 0, 4),
                                leaf.cutlass.Int32(edges),
                                leaf.cutlass.Int32(nodes),
                                leaf.cutlass.Int32(passes),
                                leaf.cutlass.Int32(num_tiles),
                                leaf.cutlass.Int32(grid),
                                make_fake_stream(use_tvm_ffi_env_stream=True),
                                mSourceScale=self._dyn(source_row_scale, 0)
                                if source_row_scale is not None
                                else None,
                                options="--enable-tvm-ffi",
                            )
                            self._backward[key] = compiled
                with torch.cuda.stream(current_stream):
                    compiled(
                        *arguments,
                        edges,
                        nodes,
                        passes,
                        num_tiles,
                        grid,
                        *((source_row_scale,) if source_row_scale is not None else ()),
                    )


    _RUNTIME = _Runtime()
    # %% nvalchemi-models end
