def extraction_prompt(text: str) -> str:
    return f"Извлеки только подтверждённые факты о товаре из текста:\n{text}"


def generation_prompt(
    facts: str,
    current_card: dict | None = None,
    comments: list[str] | None = None,
) -> str:
    prompt = (
        "Собери черновик карточки только по фактам. "
        "Верни только один JSON-объект без markdown, комментариев и пояснений.\n"
        f"Факты:\n{facts}"
    )
    if current_card is not None:
        prompt += (
            f"\nТекущий черновик: {current_card}\nИсправь замечания: {comments or []}"
        )
    return prompt


def review_prompt(facts: str, card: dict) -> str:
    return (
        "Проверь, что черновик соответствует фактам и не содержит выдумок. "
        "Верни только один JSON-объект без markdown и пояснений. "
        'Формат: {"decision":"approved","comments":[]} или '
        '{"decision":"rework","comments":["замечание"]}.\n'
        f"Факты:\n{facts}\nЧерновик: {card}"
    )
