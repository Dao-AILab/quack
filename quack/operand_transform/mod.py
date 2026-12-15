# Copyright (c) 2026, Tri Dao.
"""The ``transform_a=`` handle protocol: what every A-operand transform mod
(a value fn, a packed decode format, dropout) provides to the generic host
layers. Sits below both the fn frontend and the decode formats, which
subclass it; imports only the identity leaf, the rest lazily."""

from typing import NamedTuple

from quack.gemm_runtime.identity import GemmMod

__all__ = ["ResolvedOperands", "TransformModBase"]


def w4_padded_n(blob) -> int:
    """A repacked blob's first dimension counts 64-row weight blocks."""
    return blob.shape[0] * 64


class ResolvedOperands(NamedTuple):
    """EpiMod._gemm's slot resolution — ONE statement of the transform call
    contract: what crosses in the kernel's mA/mB slots at launch, the plain
    activations tensor for metadata/validation, the runtime-operand view
    (its metadata is a plan-key slot), the resolved tile_K, and the padded
    weight N for layout-owning transforms (None: derive N from B as
    usual)."""

    a_slot: object
    b_slot: object
    A: object
    arg_sf: object = None
    tile_k: object = None
    n_gemm: object = None


class TransformModBase(GemmMod):
    """Shared ``transform_a=`` handle protocol. The generic layers
    (gemm_runtime.host, EpiMod._gemm/__call__/plan, gemm_runtime.torch_op)
    never enumerate
    transform flavours: they normalize any handle to a mod
    (:func:`quack.operand_transform.host.as_transform_mod`) and call these
    methods — the layout-owning vs value branch below is its single
    statement."""

    args = ()
    consts = None
    regs = None

    @property
    def owned_fmt(self):
        """DecodeFormat when this transform owns A's layout (packed
        weights); None for value transforms (A stays a plain (M, K)
        operand)."""
        return None

    @property
    def needs_operands(self):
        """True when calls must carry runtime operand tensors (``args``)."""
        return bool(self.args)

    def plan_key(self):
        """Cheap plan-cache identity (the digest is precomputed)."""
        return ("mod", self.semantic_digest)

    def target_occupancy(self, arch_major: int, tile_m: int, tile_n: int) -> int:
        """Target CTAs/SM configured by this transform (1 unless overridden).

        Shared by ``TransformAW4.configure`` (kernel-side occupancy + register
        budget) and ``gemm_runtime.host`` (split-K one-wave resident CTA cap).
        Excludes 3-WG SM90 tiles (``tile_m == 192``, 512 threads/CTA) whose
        register budget cannot fit 2 resident CTAs/SM.
        """
        if (
            self.owned_fmt is not None
            and arch_major in (9, 12)
            and tile_n <= 32
            and not (arch_major == 9 and tile_m == 192)
        ):
            return 2
        return 1

    def config_ok(self, cfg, device_capacity=None):
        """Cheap autotune prune and legality check: can this GemmConfig run
        this transform on ``device_capacity``?"""
        if device_capacity is not None and device_capacity not in (9, 12):
            return False  # A-operand transforms are SM90/SM120 only
        if cfg.swap_ab:
            return False  # transform_a + swap_ab is rejected at the call
        fmt = self.owned_fmt
        if fmt is None:
            return True
        if device_capacity == 12 and getattr(fmt, "promote", False):
            return False  # SM120 does not implement the W4A8 promote seam (int4sm)
        return (
            not cfg.pingpong
            and cfg.cluster_m == 1
            and cfg.tile_m % 64 == 0
            and cfg.tile_k in (None, fmt.tile_k)
        )

    def default_config(self, A, B, m_act=None):
        """Transform-specific default GemmConfig, or None for the caller's
        per-arch default. Layout-owning formats get the measured W4
        coverage rule (including ``split_k``)."""
        fmt = self.owned_fmt
        if fmt is None:
            return None
        from quack.cute_dsl_utils import get_device_capacity
        from quack.gemm_config import GemmConfig
        from quack.operand_transform.host import pick_w4_cfg, pick_w4a8_cfg

        m_val = A.shape[-2] if m_act is None else m_act
        cap = get_device_capacity(A.device)[0]
        # Both W4A8 variants prefer 64-row tiles at decode. Folded W4A8
        # has no promote accumulator and uses W4A16 coverage for prefill.
        if fmt.promote or (fmt.mma_dtype.width == 8 and m_val <= 128):
            tm, tn, sk = pick_w4a8_cfg(m_val, self.padded_n(B))
        else:
            # W4 runs atom_n == 1 on every arch (SM120's (4,1,1)/(8,1,1)
            # decode layouts included): tile_n floor is the 16-wide warp span
            tm, tn, sk = pick_w4_cfg(
                m_val,
                self.padded_n(B),
                A.shape[-1] // fmt.tile_k,
                sm120=cap == 12,
                device=A.device,
            )
        return GemmConfig(
            tile_m=tm,
            tile_n=tn,
            cluster_m=1,
            cluster_n=1,
            split_k=sk,
            pingpong=False,
            is_dynamic_persistent=False,
            device_capacity=cap,
        )

    def padded_n(self, B):
        """Padded weight N when B is this transform's repacked blob; None
        when B is a plain operand."""
        return None if self.owned_fmt is None else w4_padded_n(B)

    def resolve_operands(self, A, B, transform_sf, tile_m, tile_k) -> ResolvedOperands:
        fmt = self.owned_fmt
        if fmt is None:
            if transform_sf is not None:
                raise ValueError("transform_sf without a layout-owning transform_a")
            if not self.args:
                return ResolvedOperands(A, B, A, tile_k=tile_k)
            from quack.operand_transform.transform import TransformAOperand

            if not isinstance(A, TransformAOperand):
                raise ValueError(
                    "transform_a with runtime operands: pass A as "
                    "transform_a_operand(mod, A, values, tile_M, tile_K)"
                )
            # blob = plain (m, k) A for keys/validation, sf = the operand
            # view (must have been built with THIS call's tile_M/tile_K; a
            # mismatch fails at trace against the kind's fake).
            return ResolvedOperands(A, B, A.blob, arg_sf=A.sf, tile_k=tile_k)
        # Layout-owning: caller A = activations, caller B = the repacked blob.
        from quack.operand_transform.host import check_w4_matrix, w4_operand_views

        check_w4_matrix("A", A)
        if tile_k is not None and tile_k != fmt.tile_k:
            raise ValueError(f"format {fmt.name!r} requires tile_K={fmt.tile_k}")
        if B.shape[1] * fmt.tile_k != A.shape[-1]:
            raise ValueError(
                f"K mismatch: activations K={A.shape[-1]}, blob K={B.shape[1] * fmt.tile_k}"
            )
        n_full = self.padded_n(B)
        if n_full % tile_m:
            raise ValueError(
                f"padded N ({n_full}) must be divisible by tile_M ({tile_m}): the blob's"
                " gmem view tiles kernel-M in whole CTA tiles"
            )
        bundle = w4_operand_views(fmt, B, transform_sf)
        return ResolvedOperands(bundle, A, A, tile_k=fmt.tile_k, n_gemm=n_full)

    def bundle(self, A, operand_values, tile_m, tile_k):
        """TransformAOperand from RAW operand tensors (the __call__/plan
        convention; ``tile_k`` None resolves to the 16-bit kernel
        default)."""
        from quack.operand_transform.host import transform_a_operand

        return transform_a_operand(
            self, A, operand_values, tile_m, 64 if tile_k is None else tile_k
        )

    def fake_bundle(self, mA_fake, a_dtype, tile_m, tile_k):
        """Trace-time twin of :meth:`bundle` (same tile_k fallback; the
        kind's smem box shape is derived from the real tile_K, so a
        mismatch fails at trace)."""
        from quack.operand_transform.host import transform_a_fake_operand

        return transform_a_fake_operand(
            self, mA_fake, a_dtype, tile_m, 64 if tile_k is None else tile_k
        )

    def compile_dims(self, bundle):
        """Static problem + raw-tensor layout key from a layout-owning bundle;
        None for value transforms (their dims are symbolic)."""
        fmt = self.owned_fmt
        if fmt is None:
            return None
        from quack.cute_dsl_utils import torch2cute_dtype_map

        blob, sf = bundle.blob, bundle.sf
        n_full = w4_padded_n(blob)
        k = blob.shape[1] * fmt.tile_k
        blob_spec = (torch2cute_dtype_map[blob.dtype], tuple(blob.shape), tuple(blob.stride()))
        sf_spec = (
            None
            if sf is None
            else (torch2cute_dtype_map[sf.dtype], tuple(sf.shape), tuple(sf.stride()))
        )
        return (n_full, k, blob_spec, sf_spec)

    def fake_operands(self, compile_dims, tile_m=None):
        """Trace-time fake bundle for a layout-owning transform."""
        from quack.operand_transform.host import w4_fake_operands

        n_full, k, blob_spec, sf_spec = compile_dims
        return w4_fake_operands(self.owned_fmt, n_full, k, blob_spec, sf_spec)
