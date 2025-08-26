import json

from .tool import tool


@tool
def calculate(expression: str) -> str:
    """
    Evaluate a basic mathematical expression safely.

    Args:
        expression (str): Mathematical expression to evaluate (e.g., '2 + 3 * 4', '15 / 3')

    Returns:
        str: JSON string containing the result or error message
    """
    allowed_chars = set('0123456789+-*/^. ()')
    for c in expression:
        if c not in allowed_chars:
            raise SyntaxError(f"Invalid character: {c}")
    try:
        result = eval(expression)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return json.dumps({
            "result": result
        })

    except ZeroDivisionError:
        return json.dumps({
            "error": "Division by zero is not allowed"
        })
    except SyntaxError as e:
        return json.dumps({
            "error": f"Invalid mathematical expression syntax. {str(e)}"
        })
    except Exception as e:
        return json.dumps({
            "error": f"Calculation error: {str(e)}"
        })
