"""The files of a model that names no checkpoint URL, as its family handler downloads them.

A model such as chatterbox lists "URLs": [] in its definition; its family
handler's query_model_files names the files of a Hugging Face repository, and
wgp.load_models downloads them with download_models("", ...). Upstream's
pre-download in Settings never made that call, and its readiness check counted
only checkpoint URLs, so such a model never showed as downloaded and its
pre-download ended with «the checkpoint could not be located».
bin/upstream-patch.py has the pre-download make the call of load_models and the
readiness check ask `family_files_present`.
"""
import os

_reported = set()


def _file_name(filename):
    # the computeList of wgp.download_models: the file name of a URL
    return [] if filename is None else [filename[filename.rfind("/") + 1:]]


def family_file_sets(wgp, model_type):
    """(target folder, source folder, files) of every repository the family handler names, as download_models asks."""
    base_model_type = wgp.get_base_model_type(model_type)
    model_def = (getattr(wgp, "get_runtime_model_def", None) or wgp.get_model_def)(model_type)
    repositories = wgp.model_types_handlers[base_model_type].query_model_files(_file_name, base_model_type, model_def)
    if not repositories:
        return []
    sets = []
    for repository in repositories if isinstance(repositories, list) else [repositories]:
        sources = repository.get("sourceFolderList") or []
        targets = repository.get("targetFolderList") or [None] * len(sources)
        for target, source, files in zip(targets, sources, repository.get("fileList") or []):
            sets.append((target or None, source or "", list(files)))
    return sets


def _set_present(fl, target, source, files):
    # the checks of wgp.process_files_def: True where it would download nothing
    if not files:
        return fl.locate_folder(source if target is None else os.path.join(target, source), error_if_none=False) is not None
    parts = [part for part in (target, source) if part]
    if not parts:
        return all(fl.locate_file(name, error_if_none=False) is not None for name in files)
    keys = [os.path.join(*parts, name) for name in files]
    complete = any(all(os.path.isfile(os.path.join(root, key)) for key in keys) for root in fl.get_checkpoints_paths())
    target_root = fl.get_smart_download_root(target if target is not None else (source or None))
    partial = os.path.isdir(os.path.join(target_root, *parts)) and not all(
        os.path.isfile(os.path.join(target_root, key)) for key in keys)
    return complete and not partial


def family_files_present(wgp, model_type):
    """True when the family handler names files and the download of every one of them has nothing left to fetch."""
    try:
        sets = family_file_sets(wgp, model_type)
        return bool(sets) and all(_set_present(wgp.fl, *one_set) for one_set in sets)
    except Exception as error:
        if model_type not in _reported:
            _reported.add(model_type)
            print(f"[Models] Cannot list the files of {model_type}: {error}")
        return False
