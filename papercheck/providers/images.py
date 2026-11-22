"""Page images sent to vision-capable models (used for figure inspection during falsification).

Cache keys and audit records use metadata() (ids, page and SHA-256), never the binary contents.
"""

import base64
import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PageImage:
    """One rendered page of an uploaded PDF, identified by document hash and page number."""

    image_id: str
    document_id: str
    page: int
    content: bytes
    mime_type: str = "image/png"

    def metadata(self):
        """Return a JSON-safe description of the image (with a content hash) for cache keys and audits."""
        return {
            "image_id": self.image_id,
            "document_id": self.document_id,
            "page": self.page,
            "sha256": hashlib.sha256(self.content).hexdigest(),
            "mime_type": self.mime_type,
        }

    def encoded(self):
        """Return the image bytes as base64 text, the form the provider APIs expect."""
        return base64.b64encode(self.content).decode("ascii")
