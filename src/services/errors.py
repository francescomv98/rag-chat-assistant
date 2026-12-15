class DocumentError(Exception):
    """
    Base class for errors caused by the document a client sent or asked for.
    """


class InvalidDocumentError(DocumentError):
    """
    The file is not a usable PDF (wrong type, corrupted, no text, bad name).
    """


class DocumentTooLargeError(DocumentError):
    """
    The file exceeds the configured upload size limit.
    """


class DocumentConflictError(DocumentError):
    """
    A document with the same name in different letter case already exists.
    """


class DocumentNotFoundError(DocumentError):
    """
    No uploaded file or indexed chunk exists for the requested name.
    """
