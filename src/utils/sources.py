from pathlib import PureWindowsPath


def source_filename(metadata: dict | None) -> str | None:
    """
    Return the file name a chunk belongs to.

    Chunks store it in the "source" metadata. Older chunks stored a relative
    path such as "data\\uploads\\file.pdf", so only the final component is kept.
    PureWindowsPath handles both "/" and "\\" separators on every platform.
    """
    source = (metadata or {}).get("source")
    return PureWindowsPath(source).name if source else None
