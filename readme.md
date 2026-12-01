## Project Overview

This project contains four tasks designed to understand Large Language Models (LLMs), prompt engineering, transformer architecture, and practical model evaluation.

## Technologies Used

- Python
- Groq API
- GPT, Claude, Llama and Gemini models
- NumPy
- Matplotlib
- Hugging Face Transformers
- tiktoken
- Pydantic

## Task 1: Models, Tokens and Cost

This task explores different LLM families such as GPT, Claude, Llama and Gemini.

Activities:

- Compare model owners, open/closed weights, context windows and strengths.
- Count tokens for five different types of text using tiktoken.
- Calculate words per token.
- Estimate API costs using input and output token prices.
- Calculate monthly cost for 1,000 chats per day.
- Compare text sizes with 8K and 128K context windows.
- Recommend models for public customer support and private on-premise applications.

## Task 2: Capabilities and Limitations Lab

This task tests the capabilities and limitations of LLMs.

Activities:

- Test summarisation, classification, extraction, translation and code generation.
- Evaluate each response using a rating from 1 to 5.
- Test model knowledge cutoff using a recent event.
- Test hallucination using fictional information.
- Compare responses with and without uncertainty instructions.
- Test context retention using a fact inside a long text.
- Solve arithmetic and logic problems.
- Identify five safeguards for business applications.

## Task 3: Transformer Concepts in Code

This task demonstrates the basic working of transformer architecture using Python.

Activities:

- Implement single-head self-attention using NumPy.
- Calculate Query, Key and Value matrices.
- Calculate attention scores and apply softmax.
- Print the 4x4 attention matrix and verify row sums.
- Implement multi-head attention with two heads.
- Apply output projection.
- Implement sinusoidal positional encoding.
- Plot positional encoding using Matplotlib.
- Test BERT fill-mask and GPT-2 text generation using Hugging Face.
- Explain encoder-only and decoder-only models and the advantages of transformers over RNNs.

## Task 4: Prompt Engineering Toolkit

This task evaluates different prompting techniques using the Groq API.

Activities:

- Create a golden dataset of 15 customer support tickets.
- Create five sample resume paragraphs with expected JSON.
- Develop three classification prompts:
  - V1: Basic prompt
  - V2: Role, Task, Constraints and Output Format
  - V3: Few-shot prompting
- Measure classification accuracy at temperature 0.
- Compare plain prompting and step-by-step instructions on five word problems.
- Test creativity using different temperature and top-p settings.
- Extract resume information using plain prompting and JSON mode.
- Validate extracted data using Pydantic.
- Count invalid outputs and improve three bad prompts.

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

For Task 4, configure your Groq API key in the `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

Never upload your API key to GitHub.

## Running the Project

Run the Python scripts for the respective tasks.

For Task 4:

```bash
python main.py
```

## Expected Outcomes

- Understand different LLM models and their token costs.
- Evaluate LLM capabilities and limitations.
- Understand and implement transformer attention mechanisms.
- Learn prompt engineering techniques.
- Compare classification accuracy across prompt versions.
- Evaluate structured JSON extraction and validation.
- Understand the effect of temperature and top-p on creativity.

## Conclusion

This project provides practical experience with Large Language Models, tokenization, model evaluation, transformer architecture, and prompt engineering. It demonstrates how different prompting techniques and model configurations affect the quality, accuracy and reliability of AI-generated responses.
