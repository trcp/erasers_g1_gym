"""Resolve ROS package URIs in robot description files."""

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def urdf_path_solver(path: str) -> str:
    """URDF 内の ROS パッケージ URI を絶対パスに置換する．

    Parameters
    ----------
    path : str
        読み込む URDF ファイルのパス．

    Returns
    -------
    str
        ``package://`` URI を参照先ファイルの絶対パスに置換した URDF XML 文字列．

    Raises
    ------
    FileNotFoundError
        URDF ファイル，ROS パッケージ，またはパッケージ内の参照ファイルが見つからない場合．
    RuntimeError
        ``PIXI_PROJECT_ROOT`` が設定されていない場合．

    Notes
    -----
    ``PIXI_PROJECT_ROOT`` 配下の ``package.xml`` を検索し，ROS パッケージ名と
    パッケージルートの対応から ``package://<package>/<resource>`` を解決する．
    標準出力への出力は行わない．
    """
    source_path = Path(path).expanduser().resolve()
    urdf_data = source_path.read_text(encoding="utf-8")
    project_root_value = os.environ.get("PIXI_PROJECT_ROOT")
    if not project_root_value:
        raise RuntimeError("PIXI_PROJECT_ROOT is not set")
    project_root = Path(project_root_value).expanduser().resolve()

    package_roots = {}
    for package_file in project_root.rglob("package.xml"):
        try:
            package_name = ET.parse(package_file).getroot().findtext("name")
        except (ET.ParseError, OSError):
            continue
        if package_name:
            package_roots[package_name] = package_file.parent.resolve()

    package_uri = re.compile(r"package://([^/\s\"']+)/([^\s\"']+)")

    def replace_uri(match: re.Match[str]) -> str:
        package_name, relative_path = match.groups()
        if package_name not in package_roots:
            raise FileNotFoundError(f"ROS package not found: {package_name}")
        resolved_path = (package_roots[package_name] / relative_path).resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"Package resource not found: {resolved_path}")
        return str(resolved_path)

    return package_uri.sub(replace_uri, urdf_data)
