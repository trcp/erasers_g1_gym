#!/usr/bin/env python3
"""
Preprocess Unitree R1 URDF to resolve ROS 2 package:// macros.
"""

import re
from pathlib import Path


def resolve_urdf(
    urdf_path: Path | str,
    output_path: Path | str | None = None,
    package_name: str = "unitree_r1_description",
    mesh_rel_dir: str = "../meshes",
) -> Path:
    """
    Resolve 'package://<package_name>/meshes' paths to relative or specified mesh path.
    """
    urdf_path = Path(urdf_path).resolve()
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    content = urdf_path.read_text(encoding="utf-8")

    # Replace package://<package_name>/meshes with mesh_rel_dir
    pattern = rf"package://{re.escape(package_name)}/meshes"
    resolved_content = re.sub(pattern, mesh_rel_dir, content)

    if output_path is None:
        output_path = urdf_path.parent / f"{urdf_path.stem}_resolved{urdf_path.suffix}"
    else:
        output_path = Path(output_path).resolve()

    output_path.write_text(resolved_content, encoding="utf-8")
    print(f"Resolved URDF written to: {output_path}")

    # Also ensure a directory symlink exists for fallback compatibility:
    # <urdf_dir>/<package_name> -> <package_root>
    package_root = urdf_path.parent.parent
    symlink_path = urdf_path.parent / package_name
    if not symlink_path.exists() and not symlink_path.is_symlink():
        try:
            symlink_path.symlink_to(package_root.resolve())
            print(f"Created fallback symlink: {symlink_path} -> {package_root}")
        except OSError as e:
            print(f"Symlink creation skipped or failed: {e}")

    return output_path


def main():
    root = Path(__file__).resolve().parent.parent
    urdf_path = root / "assets" / "robots" / "unitree_r1_description" / "urdf" / "r1.urdf"
    if urdf_path.exists():
        resolve_urdf(urdf_path)
    else:
        print(f"Warning: Default URDF not found at {urdf_path}")


if __name__ == "__main__":
    main()
