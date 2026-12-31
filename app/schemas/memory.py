from typing import Annotated

from pydantic import BaseModel, Field


class UserFacts(BaseModel):
    """Lasting facts the user states about themselves in a message."""

    facts: Annotated[
        list[str], Field(description="Short facts such as 'The user's name is Asha', empty if there are none")
    ]
