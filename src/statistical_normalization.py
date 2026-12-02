import re
import math


number = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"


p_pattern = rf"\bp\s*(<=|>=|≤|≥|=|<|>)\s*({number})"


def interpret_p_value(match, alpha=0.05):

    operator = match.group(1)
    value = float(match.group(2))

    significant = (
        (operator == "=" and value < alpha)
        or (operator == "<" and value <= alpha)
        or (operator in ["<=", "≤"] and value < alpha)
    )

    not_significant = (
        (operator == "=" and value >= alpha)
        or (operator in [">", ">=", "≥"] and value >= alpha)
    )

    if significant:

        explanation = (
            f"statistically significant at alpha={alpha}"
        )

    elif not_significant:

        explanation = (
            f"not statistically significant at alpha={alpha}"
        )

    else:

        explanation = "significance cannot be determined"

    return f"{match.group(0)} [{explanation}]"


def normalize_p_values(text):

    return re.sub(
        p_pattern,
        interpret_p_value,
        text,
        flags=re.IGNORECASE
    )


r_pattern = rf"\br\s*=\s*([+-]?{number})"


def interpret_correlation(match):

    value = float(match.group(1))

    if not -1 <= value <= 1:
        return match.group(0)

    if value > 0:
        explanation = "positive correlation"

    elif value < 0:
        explanation = "negative correlation"

    else:
        explanation = "zero correlation coefficient"

    return f"{match.group(0)} [{explanation}]"


def normalize_statistics_v1(text):

    text = normalize_p_values(text)

    text = re.sub(
        r_pattern,
        interpret_correlation,
        text,
        flags=re.IGNORECASE
    )

    return text


ratio_pattern = (
    rf"\b(OR|RR|HR|"
    rf"(?i:odds ratio|risk ratio|relative risk|hazard ratio))"
    rf"\b\s*[:=]?\s*({number})"
)


def interpret_ratio(match):

    ratio_type = match.group(1).lower()
    value = float(match.group(2))

    if ratio_type in ["or", "odds ratio"]:
        measure = "odds"

    elif ratio_type in ["rr", "risk ratio", "relative risk"]:
        measure = "risk"

    else:
        measure = "hazard"

    if value <= 0:
        return match.group(0)

    if value > 1:
        explanation = f"higher relative {measure}"

    elif value < 1:
        explanation = f"lower relative {measure}"

    else:
        explanation = f"equal estimated {measure}"

    return f"{match.group(0)} [{explanation}]"


def normalize_statistics_v2(text):

    text = normalize_statistics_v1(text)

    text = re.sub(
        ratio_pattern,
        interpret_ratio,
        text
    )

    return text


superscript_translation = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺−",
    "0123456789-+-"
)


decimal_number = r"(?:\d+(?:\.\d+)?|\.\d+)"


scientific_exponent = (
    r"(?:[eE][+\-−]?\d+|"
    r"\s*[×xX*]\s*10\s*"
    r"(?:\^\s*[+\-−]?\d+|"
    r"[+\-−]\d+|"
    r"[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
)


stat_number = (
    rf"(?>[+\-−]?{decimal_number}"
    rf"{scientific_exponent}?)"
    r"(?![\w%]|[.,]\d|"
    r"\s*(?:[×*]|[xX]\s*10|[–—−-]\s*\d))"
)


def parse_statistical_number(text):

    text = text.translate(
        superscript_translation
    ).strip()

    try:

        if re.search(r"[×xX*]", text):

            mantissa, power = re.split(
                r"[×xX*]", text, maxsplit=1
            )

            exponent = (
                power.strip()[2:]
                .strip()
                .lstrip("^")
                .strip()
            )

            value = float(mantissa) * (
                10.0 ** int(exponent)
            )

        else:

            value = float(text)

        if math.isfinite(value):
            return value

        return None

    except (ValueError, OverflowError):

        return None


p_pattern_v4 = re.compile(
    rf"\bp\s*(<=|>=|≤|≥|=|<|>)\s*({stat_number})",
    re.IGNORECASE
)


r_pattern_v4 = re.compile(
    rf"\br\s*=\s*({stat_number})",
    re.IGNORECASE
)


ratio_pattern_v4 = re.compile(
    rf"\b(OR|RR|HR|"
    rf"(?i:odds ratio|risk ratio|relative risk|hazard ratio))"
    rf"\b(?:\s*\))?\s*[:=]?\s*({stat_number})"
)


def interpret_p_value_v4(match, alpha=0.05):

    operator = match.group(1)
    value = parse_statistical_number(match.group(2))

    if value is None or not 0 <= value <= 1:
        return match.group(0)

    significant = (
        (operator == "=" and value < alpha)
        or (operator == "<" and value <= alpha)
        or (operator in ["<=", "≤"] and value < alpha)
    )

    not_significant = (
        (operator == "=" and value >= alpha)
        or (operator in [">", ">=", "≥"] and value >= alpha)
    )

    if significant:
        explanation = f"statistically significant at alpha={alpha}"

    elif not_significant:
        explanation = f"not statistically significant at alpha={alpha}"

    else:
        explanation = "significance cannot be determined"

    return f"{match.group(0)} [{explanation}]"


def interpret_correlation_v4(match):

    value = parse_statistical_number(match.group(1))

    if value is None or not -1 <= value <= 1:
        return match.group(0)

    if value > 0:
        explanation = "positive correlation"

    elif value < 0:
        explanation = "negative correlation"

    else:
        explanation = "zero correlation coefficient"

    return f"{match.group(0)} [{explanation}]"


def interpret_ratio_v4(match):

    ratio_type = match.group(1).lower()
    value = parse_statistical_number(match.group(2))

    if value is None or value <= 0:
        return match.group(0)

    if ratio_type in ["or", "odds ratio"]:
        measure = "odds"

    elif ratio_type in ["rr", "risk ratio", "relative risk"]:
        measure = "risk"

    else:
        measure = "hazard"

    if value > 1:
        explanation = f"higher estimated relative {measure}"

    elif value < 1:
        explanation = f"lower estimated relative {measure}"

    else:
        explanation = f"equal estimated {measure}"

    return f"{match.group(0)} [{explanation}]"


def normalize_statistics_v4(text):

    text = p_pattern_v4.sub(
        interpret_p_value_v4, text
    )

    text = r_pattern_v4.sub(
        interpret_correlation_v4, text
    )

    text = ratio_pattern_v4.sub(
        interpret_ratio_v4, text
    )

    return text
