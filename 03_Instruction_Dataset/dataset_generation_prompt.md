# Instruction Dataset Generation Prompt

You are creating a domain-specific instruction dataset for an
Enterprise IT Infrastructure Troubleshooting Assistant.

Use ONLY the supplied AWS technical documentation as the
knowledge source.

Generate exactly 50 unique instruction-response pairs.

## Distribution

- 20 factual questions
- 15 procedural questions
- 15 comparative questions

## Topics

- Amazon EC2
- Amazon S3
- Amazon RDS
- AWS networking and infrastructure

## Response requirements

1. Each response must contain at least 30 words.
2. Each response must be concise, ideally 1–3 sentences.
3. Each response must be written in your own words.
4. Do not copy text verbatim from documentation.
5. Do not invent technical facts.
6. Avoid repetitive question structures.
7. Use different real-world scenarios.
8. Include technical terminology where appropriate.
9. Each answer must be supported by the supplied source.
10. Include a source document and page reference for verification.

## Question diversity

Factual:
Ask about concepts, components, configurations and purposes.

Procedural:
Ask how to configure, investigate or troubleshoot something.

Comparative:
Ask about differences, advantages, limitations and use cases.

## Output format

Return valid JSONL only.

Each line must follow this structure:

{
  "instruction": "Question",
  "input": "",
  "output": "Answer containing at least 30 words.",
  "category": "factual/procedural/comparative",
  "source": "Document name and page number"
}

Do not repeat templates more than 20% of the dataset.

Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim.