"""CLI model inspection script printing the full CompatibilityReport for any FBX/GLB/glTF/OBJ model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facial_mocap.model import ModelLoader, MorphTargetAnimator


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "metaHumanHead_52shapekeys_01.fbx"
    asset = ModelLoader.load(target)
    print(asset.report.to_text())
    print("\nUnique Morph Targets:")
    for idx, name in enumerate(asset.unique_morph_target_names, 1):
        print(f"  {idx:2d}. {name}")

    # Verify real deformation on jawOpen if present
    if "jawOpen" in asset.unique_morph_target_names:
        animator = MorphTargetAnimator(asset)
        eval_ms = animator.apply_pose({"jawOpen": 1.0})
        max_disp = max(
            float(
                ((st.vertices - st.mesh.base_vertices) ** 2).sum(axis=1).__pow__(0.5).max()
            )
            for st in animator.states
        )
        print(f"\nMorph Target Verification ('jawOpen' = 1.0): max vertex displacement = {max_disp:.4f} world units (eval {eval_ms:.2f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
