"""Every check of the guard, in the order it makes them."""

from .elsewhere import Elsewhere
from .markdown import excerpt
from .new_section import NewSection
from .old_results import OldResults


class Check(OldResults, NewSection, Elsewhere):
    """The old README against the new text, every check: `problems` once run (Base says what it reads, and what a test
    may give it of its own)."""

    def run(self) -> None:
        for name, text in self.own:
            if any(char.isdigit() for char in text):
                self.problem(f"NEW_RESULTS_LINES holds a number ({name}: {excerpt(text)!r}): it may not")
        self.corrections()
        self.section_place()
        self.results_page()
        self.results_lines()
        self.results_order()
        self.results_tables()
        self.summary_tables()
        self.new_summary_tables()
        self.claims_hold()
        self.comparisons()
        self.rows()
        self.copies()
        self.numbers()
