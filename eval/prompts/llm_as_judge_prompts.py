SYSTEM_PROMPT = "You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs.\nYour task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:\n------\n##INSTRUCTIONS:\n- Focus on the meaningful match between the predicted answer and the correct answer.\n- Consider synonyms or paraphrases as valid matches.\n- Evaluate the correctness of the prediction compared to the answer."


QUERY_PROMPT = """
I will give you a question and the following text as inputs:

1. **Question**: {question}
2. **Ground Truth Answer**: {ground_truth}
3. **Model Predicted Answer**: {prediction}

Your task is to evaluate the model's predicted answer against the ground truth answer, based on the context provided by the question. Consider the following criteria for evaluation:
- **Relevance**: Does the predicted answer directly address the question posed, considering the information provided by the given question?
- **Accuracy**: Compare the predicted answer to the ground truth answer. You need to evaluate from the following two perspectives:
(1) If the ground truth answer is open-ended, consider whether the prediction accurately reflects the information given in the ground truth without introducing factual inaccuracies. If it does, the prediction should be considered correct.
(2) If the ground truth answer is a definitive answer, strictly compare the model's prediction to the actual answer. Pay attention to unit conversions such as length and angle, etc. As long as the results are consistent, the model's prediction should be deemed correct.

**Output Format**:
Your response should include an integer score indicating the correctness of the prediction: 1 for correct and 0 for incorrect. Note that 1 means the model's prediction strictly aligns with the ground truth, while 0 means it does not.

Respond using exactly the following structure:
Score: 1 or Score: 0
Explanation: <the explanation for the score>"""


# ---------------------------------------------------------------------------
# VDR-Bench / Vision-DeepResearch canonical judge prompt.
# Verbatim from Osilly/Vision-DeepResearch rllm/eval/eval_runner.py and
# OpenSearch-VL opensearch_vl/eval_with_gpt4o.py. Treats the agent's final
# response as a "deep research report" and asks whether the correct answer
# appears anywhere in it. Used when extra_info["judge_protocol"] == "vdr".
# ---------------------------------------------------------------------------

VDR_SYSTEM_PROMPT = "You are a helpful assistant."

VDR_QUERY_PROMPT = """You are a impartial judge evaluating whether a deep research report contains the correct answer.

[Question]
{question}

[Correct Answer]
{ground_truth}

[Deep Research Report]
{prediction}

Task: Determine if the deep research report contains the correct answer anywhere in its content.

Instructions:
1. Read through the entire research report carefully
2. Look for the correct answer anywhere in the report (it may be embedded in paragraphs, tables, or sections)
3. Check if the information in the report is consistent with the correct answer
4. The answer does NOT need to be in a specific format or labeled as "final answer"
5. Provide your reasoning
6. Answer with "yes" if the report contains the correct answer, "no" if it doesn't or contradicts it

Output format:
correct: [yes/no]
reasoning: [your explanation]"""
