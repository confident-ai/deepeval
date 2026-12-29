"""Hindi judge prompts for text-only RAG answers in LLM mode.

Use the default unlimited truth extraction. To run with a configured judge:
    python examples/rag_evaluation/hindi_faithfulness.py --model MODEL_NAME
"""

import argparse
import json

from deepeval.metrics import FaithfulnessMetric
from deepeval.metrics.faithfulness import FaithfulnessTemplate
from deepeval.test_case import LLMTestCase


class HindiFaithfulnessTemplate(FaithfulnessTemplate):
    """Keep the JSON keys and verdict labels expected by DeepEval."""

    @staticmethod
    def generate_truths(retrieval_context: str) -> str:
        return f"""स्रोत में दिए गए सभी तथ्यों को अलग-अलग वाक्यों में लिखें।
नाम, संख्याएँ, शर्तें और निषेध जस के तस रखें। अपनी जानकारी से कुछ न जोड़ें।
केवल इस रूप में JSON दें: {{"truths": ["पहला तथ्य", "दूसरा तथ्य"]}}

स्रोत:
{retrieval_context}"""

    @staticmethod
    def generate_claims(actual_output: str) -> str:
        return f"""उत्तर में किए गए हर जाँचने योग्य दावे को अलग वाक्य में लिखें।
गलत लगने वाले दावों को भी शामिल करें। संदर्भ और शर्तें बनाए रखें।
कोई दावा न हो तो खाली सूची दें।
केवल इस रूप में JSON दें: {{"claims": ["पहला दावा", "दूसरा दावा"]}}

उत्तर:
{actual_output}"""

    @staticmethod
    def generate_verdicts(claims: list[str], retrieval_context: str) -> str:
        return f"""केवल दिए गए तथ्यों के आधार पर हर दावे का एक निर्णय दें।
दावों का क्रम बनाए रखें। अर्थ की तुलना करें, भले ही भाषा या अंक अलग हों।
"yes": तथ्य दावे की पुष्टि करते हैं।
"no": तथ्य सीधे दावे का खंडन करते हैं।
"borderline": दावे की पुष्टि या उसका खंडन करने के लिए जानकारी अपर्याप्त है।
सिर्फ़ "no" और "borderline" के लिए "reason" में छोटा कारण हिंदी में लिखें।
केवल JSON दें। दो दावों के लिए उदाहरण:
{{"verdicts": [{{"verdict": "yes"}}, {{"verdict": "no", "reason": "स्रोत में समय अलग है।"}}]}}

तथ्य:
{retrieval_context}

दावे:
{json.dumps(claims, ensure_ascii=False)}"""

    @staticmethod
    def generate_reason(score: str, contradictions: list[str]) -> str:
        return f"""दिए गए स्कोर और कारणों के आधार पर हिंदी में संक्षिप्त स्पष्टीकरण दें।
अधिक स्कोर का मतलब है कि उत्तर स्रोत से ज़्यादा मेल खाता है।
कारणों की सूची खाली हो तो सिर्फ़ इतना कहें कि कोई विरोधाभास नहीं मिला।
केवल इस रूप में JSON दें: {{"reason": "स्पष्टीकरण"}}

स्कोर: {score}
कारण: {json.dumps(contradictions, ensure_ascii=False)}"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Configured judge model")
    args = parser.parse_args()
    case = LLMTestCase(
        input="पुस्तकालय कब खुलता है और किस दिन बंद रहता है?",
        retrieval_context=[
            "पुस्तकालय केवल सोमवार को बंद रहता है। बाकी दिनों में यह सुबह ९ बजे खुलता है।"
        ],
        actual_output="पुस्तकालय के खुलने का समय सुबह 9 बजे है। यह मंगलवार को बंद रहता है।",
    )
    metric = FaithfulnessMetric(
        model=args.model,
        eval_mode="llm",
        evaluation_template=HindiFaithfulnessTemplate,
    )
    metric.measure(case)
    print(metric.score, metric.reason)


if __name__ == "__main__":
    main()
