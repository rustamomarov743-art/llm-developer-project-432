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


def card_repair_prompt(
    facts: str,
    current_card: dict | None,
    response: str,
    error: str,
) -> str:
    return (
        "Исправь ответ модели по указанной ошибке. "
        "Верни только один JSON-объект без markdown и пояснений.\n"
        f"Факты:\n{facts}\n"
        f"Текущий черновик: {current_card}\n"
        f"Некорректный ответ:\n{response}\n"
        f"Ошибка разбора или валидации: {error}"
    )


def field_repair_prompt(
    facts: str,
    current_card: dict,
    field_path: tuple[str | int, ...],
    error: str,
) -> str:
    field = ".".join(str(part) for part in field_path)
    return (
        f"Исправь только поле {field} в текущем черновике. "
        'Верни JSON-объект вида {"value": новое значение} без других полей. '
        "Не изменяй остальные поля.\n"
        f"Факты:\n{facts}\n"
        f"Текущий черновик: {current_card}\n"
        f"Ошибка поля {field}: {error}"
    )


def review_prompt(facts: str, card: dict) -> str:
    return (
        "Проверь, что черновик соответствует фактам и не содержит выдумок. "
        "Верни только один JSON-объект без markdown и пояснений. "
        'Формат: {"decision":"approved","comments":[]} или '
        '{"decision":"rework","comments":["замечание"]}.\n'
        f"Факты:\n{facts}\nЧерновик: {card}"
    )
