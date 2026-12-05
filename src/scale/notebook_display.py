"""Rich output helpers for the presentation notebooks."""

from IPython.display import Code
from pygments import highlight
from pygments.formatters import HtmlFormatter


class InlineCode(Code):
    """Keep syntax highlighting local to the snippet in notebook HTML views."""

    def _repr_html_(self):
        formatter = HtmlFormatter(
            noclasses=True,
            prestyles="color: #24292f; background-color: #f8f8f8; overflow-x: auto",
        )
        return highlight(self.data, self._get_lexer(), formatter)
