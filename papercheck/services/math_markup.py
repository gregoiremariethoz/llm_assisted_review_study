"""Render common presentation MathML as plain-text formulas with explicit grouping.

Used by targeted.py when extracting passages from publisher HTML pages; unsupported elements are
marked as unavailable rather than guessed.
"""


def math_text(tag, children, attrs=None):
    """Return the plain-text form of one MathML element given its already-rendered children.

    Called bottom-up while walking the XML tree. Brackets are added so that fractions, powers and
    subscripts keep their grouping; an unknown tag or wrong child count yields a visible placeholder.
    """
    attrs = attrs or {}
    if tag == "mfenced":
        separators = attrs.get("separators", ",").replace(" ", "") or " "
        joined = "".join(
            value + (separators[min(i, len(separators) - 1)] if i < len(children) - 1 else "")
            for i, value in enumerate(children)
        )
        return attrs.get("open", "(") + joined + attrs.get("close", ")")
    if tag == "mphantom":
        return ""
    if tag == "mtable":
        return "[" + "; ".join(children) + "]"
    if tag in {"mtr", "mlabeledtr"}:
        return "[" + ", ".join(children) + "]"
    # Annotations duplicate the formula in another encoding (often TeX); drop them to avoid repetition.
    if tag in {"annotation", "annotation-xml"}:
        return ""
    if tag in {"math", "mstyle", "semantics", "mtd", "mpadded"}:
        return "".join(children)
    if tag in {"mi", "mn", "mo", "mtext", "ms"}:
        return "".join(children)
    if tag == "mrow":
        return "(" + "".join(children) + ")" if children else ""
    if tag == "mspace":
        return " "
    if tag == "msqrt":
        return "sqrt(" + "".join(children) + ")"
    if tag == "mfrac" and len(children) == 2:
        return "(" + children[0] + ")/(" + children[1] + ")"
    if tag == "msup" and len(children) == 2:
        return "(" + children[0] + ")^(" + children[1] + ")"
    if tag == "msub" and len(children) == 2:
        return children[0] + "_(" + children[1] + ")"
    if tag == "msubsup" and len(children) == 3:
        return children[0] + "_(" + children[1] + ")^(" + children[2] + ")"
    if tag == "munder" and len(children) == 2:
        return children[0] + "_(" + children[1] + ")"
    if tag == "mover" and len(children) == 2:
        return "over(" + children[0] + "," + children[1] + ")"
    if tag == "munderover" and len(children) == 3:
        return children[0] + "_(" + children[1] + ")^(" + children[2] + ")"
    if tag == "mroot" and len(children) == 2:
        return "root(" + children[0] + "," + children[1] + ")"
    return "[Equation notation unavailable: " + tag + "]"
