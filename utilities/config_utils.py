from pathlib import Path


def load_yaml(path):
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_alg_config_path(repo_root, alg_config_name):
    config_path = Path(alg_config_name)
    if config_path.suffix == ".yaml" or any(sep in alg_config_name for sep in ("/", "\\")):
        if not config_path.is_absolute():
            config_path = (repo_root / config_path).resolve()
        else:
            config_path = config_path.resolve()
    else:
        config_path = (repo_root / "args" / "alg_args" / f"{alg_config_name}.yaml").resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Could not find algorithm config: {config_path}")
    return config_path


def load_alg_config(repo_root, alg_name, alg_config_name=None):
    base_path = (repo_root / "args" / "alg_args" / f"{alg_name}.yaml").resolve()
    base_payload = load_yaml(base_path)
    base_alg = base_payload.get("alg", alg_name)
    if base_alg != alg_name:
        raise ValueError(f"Base config {base_path} declares alg={base_alg}, expected {alg_name}.")

    alg_args = dict(base_payload["alg_args"])
    loaded_paths = [str(base_path)]

    if alg_config_name is None:
        return alg_args, loaded_paths

    overlay_path = resolve_alg_config_path(repo_root, alg_config_name)
    overlay_payload = load_yaml(overlay_path)
    overlay_alg = overlay_payload.get("alg", alg_name)
    if overlay_alg != alg_name:
        raise ValueError(f"Overlay config {overlay_path} declares alg={overlay_alg}, expected {alg_name}.")

    alg_args.update(overlay_payload.get("alg_args", {}))
    loaded_paths.append(str(overlay_path))
    return alg_args, loaded_paths
