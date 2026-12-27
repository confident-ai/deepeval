from typing import List, Tuple


class DROPTemplate:

    # Most of this template was taken from MMLU Github Repo
    # The output confinement is a novel addition, since the original code
    # outputted log_probabilities for each answer choice

    @staticmethod
    def generate_output(input: str, train_set: object, n_shots: int):
        prompt = "Answer the following question based on the passage.\n\n"
        # Examples
        if n_shots > 0:
            prompt += "Below are some examples:\n\n"
        for i in range(n_shots):
            prompt += (
                DROPTemplate.format_question(train_set[i], include_answer=True)
                + "\n"
            )
        # define output confinement
        prompt += input
        return prompt

    @staticmethod
    def format_question(data: dict, include_answer: bool = False):
        prompt = "Passage: " + data["passage"] + "\n"
        prompt += "Question: " + data["question"] + "\n"
        prompt += "Answer: "
        if include_answer:
            _, parts = DROPTemplate.parse_answers(data)[0]
            prompt += ", ".join(parts) + "\n"
        return prompt

    @staticmethod
    def parse_answers(data: dict) -> List[Tuple[str, List[str]]]:
        """Return the accepted answers as (type, parts) pairs, one for each
        annotator. An answer only has several parts if it is made of spans."""
        validated = data["validated_answers"]
        answers = [
            DROPTemplate._parse_answer(number, date, spans)
            for number, date, spans in zip(
                validated["number"], validated["date"], validated["spans"]
            )
        ]
        answers = [(type_, parts) for type_, parts in answers if parts]

        # The main answer is not always among the validated ones. Training
        # questions have no validated answers at all.
        answer = data["answer"]
        main_answer = DROPTemplate._parse_answer(
            answer["number"], answer["date"], answer["spans"]
        )
        if not answers or (main_answer[1] and main_answer not in answers):
            answers.append(main_answer)
        return answers

    @staticmethod
    def _parse_answer(
        number: str, date: dict, spans: List[str]
    ) -> Tuple[str, List[str]]:
        if number:
            return "number", [number]
        date_parts = [date[key] for key in ("day", "month", "year")]
        if any(date_parts):
            return "date", [" ".join(part for part in date_parts if part)]
        return "span", list(spans)

    @staticmethod
    def parse_list_to_str(input_list: List, DELIMITER: str) -> str:
        if len(input_list) == 1:
            return input_list[0]
        else:
            return DELIMITER.join(tuple(input_list))

    @staticmethod
    def parse_str_to_list(input_str: str, DELIMITER: str) -> List[str]:
        return input_str.split(DELIMITER)
