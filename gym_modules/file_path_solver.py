"""Resolve ROS package URIs and MJCF asset paths in robot description files."""

import hashlib
import os
import re
import tempfile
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


def mjcf_path_solver(path: str) -> str:
    """MJCF ファイル内の meshdir 相対パス解決および浮遊ダミーボディの動的除去を行う．

    Parameters
    ----------
    path : str
        解決対象の MJCF (.mjcf / .xml) ファイルパス．

    Returns
    -------
    str
        メッシュパス解決済みの一時 .xml ファイルパス．

    Notes
    -----
    ``<worldbody>`` 直下で ``name != "pelvis"`` の浮遊ダミーボディ（例: ``g1_23dof.xml`` の
    ``waist_roll``，``waist_pitch``，``left/right_wrist_pitch``，``left/right_wrist_yaw``）とその配下関節を
    動的検出し，実際に除去された関節名を参照する ``<actuator>`` / ``<sensor>`` のみを削除する．
    ``g1_29dof.xml`` では該当ダミーボディが 0 個となるため全 29 関節が保持される．
    サブモジュール側の元ファイルは一切変更しない．
    """
    source_path = Path(path).resolve()
    tree = ET.parse(source_path)
    root = tree.getroot()

    # <compiler meshdir="..."> を絶対パスへ解決
    compiler = root.find("compiler")
    if compiler is not None:
        meshdir = compiler.get("meshdir", ".")
        resolved_meshdir = (source_path.parent / meshdir).resolve()
        compiler.set("meshdir", str(resolved_meshdir))

    # worldbody 直下の浮遊ダミーボディ除去，pelvis オフセット正規化，および free joint の物理的整合
    removed_joints: set[str] = set()
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in list(worldbody.findall("body")):
            if body.get("name") == "pelvis":
                # gs.morphs.MJCF(pos=...) とベース高さが二重加算されないよう XML 側の初期 z オフセットをゼロ化
                body.set("pos", "0 0 0")
            else:
                for dummy_joint in body.iter("joint"):
                    jname = dummy_joint.get("name")
                    if jname:
                        removed_joints.add(jname)
                worldbody.remove(body)
        for joint in worldbody.iter("joint"):
            if joint.get("name") == "floating_base_joint" or joint.get("type") == "free":
                # <default><joint damping=.../> の継承を上書きして free joint の非物理減衰を根絶
                joint.set("damping", "0")
                joint.set("armature", "0")
                joint.set("frictionloss", "0")

    # 実際に除去されたダミー関節を参照するアクチュエータ・センサのみを除去
    if removed_joints:
        for section_name in ("actuator", "sensor"):
            section = root.find(section_name)
            if section is not None:
                for elem in list(section):
                    if elem.get("joint") in removed_joints:
                        section.remove(elem)

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    digest = hashlib.sha1(f"{source_path}:{len(xml_bytes)}".encode("utf-8") + xml_bytes).hexdigest()[:12]
    out_path = Path(tempfile.gettempdir()) / f"erasers_g1_gym_{source_path.stem}_{digest}.xml"
    out_path.write_bytes(xml_bytes)
    return str(out_path)
