from .calculator import calculator
from .extra import define, python, search, unit_convert, word_count
from .lookup import lookup
from .retriever import retrieve

TOOL_FUNCTIONS = {"calculator": calculator, "retrieve": retrieve, "lookup": lookup, "python": python,
                  "search": search, "define": define, "word_count": word_count, "unit_convert": unit_convert}
