# ============================================================
#  tools.py — your own tools that Gemini can use
#
#  A "tool" is just a normal Python function. Gemini reads its
#  NAME, DOCSTRING (the text in triple quotes) and TYPE HINTS
#  (like `expression: str`) to decide when to call it and what
#  to pass in. So write the docstring as instructions for the AI.
#
#  To add a new tool: write a function below, then add it to
#  the TOOLS list at the bottom.
# ============================================================

import ast
import math
import operator
import rag      # our knowledge base code (rag.py), used by the document tools

# The app sets this to the ChromaDB collection when it starts:
#   tools.KNOWLEDGE_BASE = kb
KNOWLEDGE_BASE = None

# Every time a tool runs, we note it here so the app can show
# "🧮 Used calculator: ..." under the answer.
CALL_LOG = []


# ------------------------------------------------------------
#  Tool 1: Calculator
# ------------------------------------------------------------
# Allowed operators: + - * / // % ** and negative numbers
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Allowed functions and constants
_FUNCTIONS = {
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "radians": math.radians, "degrees": math.degrees,
    "log": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "factorial": math.factorial, "min": min, "max": max,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _evaluate(node):
    """Walk through the parsed expression and compute it, one piece at a time.

    We never use Python's eval(): it would run ANY code someone types.
    Instead we only allow numbers, the operators above and the listed functions.
    """
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]

    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        # Stop huge powers like 9**9**9 that would freeze the computer
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large (limit is 1000).")
        return _OPERATORS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        args = [_evaluate(arg) for arg in node.args]
        if node.func.id == "factorial" and args and args[0] > 1000:
            raise ValueError("factorial input too large (limit is 1000).")
        return _FUNCTIONS[node.func.id](*args)

    raise ValueError("Unsupported expression. Use numbers, + - * / // % ** ( ) and math functions.")


def calculator(expression: str) -> str:
    """Calculate a math expression exactly. Always use this tool for arithmetic
    instead of calculating in your head, including percentages, averages,
    unit maths and money.

    The expression uses Python math syntax, for example:
      "1234 * 5678", "(450 + 320) / 7", "2 ** 10", "15 / 100 * 2400" (15% of 2400),
      "sqrt(144) + 3", "sin(radians(30))", "log10(1000)", "factorial(10)".
    Available functions: sqrt, cbrt, sin, cos, tan, asin, acos, atan, radians,
    degrees, log, log10, log2, exp, abs, round, floor, ceil, factorial, min, max.
    Constants: pi, e. Write powers as ** (not ^) and don't include commas in numbers.

    Returns the result as text, or an error message starting with "Error".
    """
    expression = expression.replace("^", "**").replace(",", "")
    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate(tree)
        if isinstance(result, float):
            result = round(result, 10)              # hide float noise like 0.30000000000000004
            if result.is_integer():
                result = int(result)
        answer = str(result)
    except ZeroDivisionError:
        answer = "Error: division by zero."
    except Exception as error:
        answer = f"Error: {error}"

    CALL_LOG.append({"tool": "calculator", "input": expression, "output": answer})
    return answer


# ------------------------------------------------------------
#  Tools 2 + 3: Agentic RAG — let Gemini search your documents itself
#
#  In classic RAG, the app ALWAYS searches before every question.
#  In agentic RAG, searching is a tool: Gemini decides IF it needs
#  to search, WHAT words to search for, and whether to search AGAIN.
# ------------------------------------------------------------
def search_documents(query: str) -> str:
    """Search the user's own documents (their knowledge base of PDFs, Word
    and text files) and return the most relevant excerpts with their source.

    Use this whenever the question might be answered by the user's documents,
    for example questions about their notes, policies, reports or files.
    Write `query` as a short, complete search phrase about one topic, e.g.
    "annual leave days per year" rather than "what about that?".
    If the first search doesn't find the answer, search again with different
    words or a narrower topic. For questions with several parts, search for
    each part separately.

    Returns excerpts labelled like "[Source 1: report.pdf, page 4]", or a
    message saying nothing relevant was found.
    """
    if KNOWLEDGE_BASE is None or KNOWLEDGE_BASE.count() == 0:
        answer = "The knowledge base is empty. The user hasn't added any documents yet."
        CALL_LOG.append({"tool": "search_documents", "input": query, "output": answer, "hits": []})
        return answer

    hits = rag.search(KNOWLEDGE_BASE, query)
    if hits:
        blocks = [f"[Source {i}: {rag.label(h)}]\n{h['text']}" for i, h in enumerate(hits, 1)]
        answer = "\n\n".join(blocks)
    else:
        answer = "No relevant excerpts found."

    CALL_LOG.append({"tool": "search_documents", "input": query, "output": answer, "hits": hits})
    return answer


def list_documents() -> str:
    """List the names of all documents in the user's knowledge base.

    Use this when the user asks what documents or files you have access to,
    or before searching if you need to know which documents exist.
    """
    if KNOWLEDGE_BASE is None:
        names = {}
    else:
        names = rag.list_documents(KNOWLEDGE_BASE)
    answer = (
        "Documents: " + ", ".join(f"{n} ({c} chunks)" for n, c in names.items())
        if names else "The knowledge base is empty."
    )
    CALL_LOG.append({"tool": "list_documents", "input": "", "output": answer})
    return answer


# ------------------------------------------------------------
#  The lists of tools the chatbot can use. Add new ones here!
# ------------------------------------------------------------
CALCULATOR_TOOLS = [calculator]
DOCUMENT_TOOLS = [search_documents, list_documents]   # used in "Agentic RAG" mode
TOOLS = CALCULATOR_TOOLS                               # kept for tool_test.py