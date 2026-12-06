"""Sample module for AST contract auditing."""

# def fake_comment_fn(): pass

TEXT = "def fake_literal(): pass"


async def fetch_item(item_id: int) -> str:
    return str(item_id)
