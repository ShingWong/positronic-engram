# =====================================================================
# Project Positronic — Polytemporal Cognitive Engram Memory Substrate
# Copyright (C) 2026 Shing Wong. All Rights Reserved.
# =====================================================================
# This program is DUAL-LICENSED. You may redistribute and/or modify it 
# under the terms of the GNU Affero General Public License as published by the 
# Free Software Foundation, either version 3 of the License, or (at your 
# option) any later version.
#
# Alternatively, commercial entities, multi-tenant instances, and Managed 
# Service Providers (MSPs) may utilize this program under a separate, 
# proprietary Commercial License Waiver issued directly by the copyright 
# holder, completely exempt from the network-use copyleft restrictions of 
# the AGPLv3 Section 13.
#
# This program is distributed in the hope that it will be useful, but 
# WITHOUT ANY WARRANTY; without even the implied warranty of 
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU 
# Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License 
# along with this program. If not, see <https://gnu.org>.
# =====================================================================

"""Fuzzy retrieval channels: flat vector index, RRF fusion.

FlatVectorIndex: exact L2-normalized cosine similarity over float32 vectors
using numpy BLAS (normalized matrix cached until dirty).
Swap targets when scale demands: sqlite-vec, pgvector, paper-2 engine.
"""
from __future__ import annotations


class FlatVectorIndex:
    def __init__(self) -> None:
        self._vecs: dict[str, list[float]] = {}
        self._ids: list[str] = []
        self._mat = None
        self._dirty = True

    def add(self, eid: str, vec: list[float]) -> None:
        vec = [float(x) for x in vec]
        if self._vecs and len(vec) != len(next(iter(self._vecs.values()))):
            raise ValueError(
                f"dimension mismatch: {len(vec)} != "
                f"{len(next(iter(self._vecs.values())))}")
        self._vecs[eid] = vec
        self._dirty = True

    def remove(self, eid: str) -> None:
        if eid in self._vecs:
            del self._vecs[eid]
            self._dirty = True

    def __len__(self) -> int:
        return len(self._vecs)

    def _rebuild(self) -> None:
        """Rebuild L2-normalized matrix only when dirty; clear flag immediately."""
        self._ids = list(self._vecs.keys())
        try:
            import numpy as np
            if self._vecs:
                mat = np.asarray(
                    [self._vecs[i] for i in self._ids], dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms = np.where(norms > 0, norms, 1.0)
                self._mat = mat / norms
            else:
                self._mat = None
        except ImportError:
            self._mat = None
        self._dirty = False

    def search(self, qvec, k: int = 8,
               candidates=None) -> list[tuple[str, float]]:
        if not self._vecs or k <= 0:
            return []
        if self._dirty or self._mat is None:
            self._rebuild()
        if self._mat is None:
            return []
        import numpy as np
        q = np.asarray([float(x) for x in qvec], dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self._mat.shape[1]:
            return []                   # incompatible cue dimension
        qn = float(np.linalg.norm(q))
        if qn == 0.0:
            return []
        sims = self._mat @ (q / qn)
        if candidates is not None:
            cand_set = set(candidates)
            if not cand_set:
                return []
            order = np.argsort(-sims)
            out: list[tuple[str, float]] = []
            for i in order:
                eid = self._ids[int(i)]
                if eid in cand_set:
                    out.append((eid, float(sims[int(i)])))
                    if len(out) >= k:
                        break
            return out
        idx = np.argsort(-sims)[:k]
        return [(self._ids[int(i)], float(sims[int(i)])) for i in idx]


def rrf_fuse(channels: list[list[str]], k: int = 8,
             weights: list[float] | None = None) -> list[str]:
    """Reciprocal-rank fusion: consumes RANKS, not scores — robust across
    heterogeneous channels without unit calibration."""
    w = weights or [1.0] * len(channels)
    fused: dict[str, float] = {}
    for ch, weight in zip(channels, w):
        for rank, eid in enumerate(ch):
            fused[eid] = fused.get(eid, 0.0) + weight / (60.0 + rank + 1)
    ranked = sorted(fused.items(), key=lambda kv: -kv[1])
    return [eid for eid, _ in ranked[:k]]
