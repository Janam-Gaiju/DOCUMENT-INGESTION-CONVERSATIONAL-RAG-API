"""Import models so ``Base.metadata`` knows about every table."""

from app.models.booking import Booking
from app.models.document import Document, DocumentStatus

__all__ = ["Booking", "Document", "DocumentStatus"]
