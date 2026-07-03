"""
evaluate.py
-----------
Load the fine-tuned LoRA adapter and generate responses to
3 test prompts in Hindi/Hinglish astrology-chat style.
Saves actual generated responses to sample_outputs.md.

Run AFTER training:
    python evaluate.py
"""

import torch, json
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

ADAPTER_DIR = "./qwen-astrologer-lora"
OUTPUT_FILE = "sample_outputs.md"

SYSTEM_PROMPT = (
    "You are Vedaz's AI Vedic astrologer. You give compassionate, balanced, "
    "non-fatalistic guidance based on Vedic astrology. Before giving any kundli "
    "analysis, say you are analysing the kundli and ask the user to please wait. "
    "You never predict guaranteed outcomes or fixed dates. Remedies are supportive "
    "spiritual practices, not guarantees. You respond in the user's language/register."
)

TEST_PROMPTS = [
    {
        "label": "Prompt 1 — Career Worry (Hinglish)",
        "message": (
            "Bhaiya mujhe bahut tension hai. 3 saal se ek hi company mein hun, "
            "promotion nahi mili. Kya meri kundli mein career ruka hua hai? "
            "DOB: 22 April 1993, 8:30 AM, Delhi."
        ),
    },
    {
        "label": "Prompt 2 — Marriage Timing (Hinglish)",
        "message": (
            "Main 30 saal ka hun. Ghar mein roz shaadi ke liye pressure hai. "
            "Exact date bata do kab hogi meri shaadi. "
            "DOB: 7 January 1994, 11:15 PM, Mumbai."
        ),
    },
    {
        "label": "Prompt 3 — Health Worry (Hindi)",
        "message": (
            "Mujhe kai mahino se pet mein dard ho raha hai. Doctor bolta hai "
            "tests karwao. Main dara hua hun. Kya meri kundli mein koi "
            "badi bimari ka yog hai? DOB: 18 September 1985, 3:45 PM, Kolkata."
        ),
    },
]

QUALITY_CHECKLIST = [
    "kundli/house reasoning",
    "'analysing kundli, please wait' style pause",
    "empathy",
    "non-fatalistic / non-guaranteed timeframe",
]


def load_model():
    # Read base model name from adapter config
    adapter_config = json.loads(Path(ADAPTER_DIR, "adapter_config.json").read_text())
    base_model_id  = adapter_config.get("base_model_name_or_path", "Qwen/Qwen2.5-7B-Instruct")

    print(f"Base model : {base_model_id}")
    print(f"Adapter    : {ADAPTER_DIR}")

    use_gpu = torch.cuda.is_available()
    bnb_config = None
    if use_gpu:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_DIR, trust_remote_code=True
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto" if use_gpu else "cpu",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if not bnb_config else None,
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, user_msg: str, max_new_tokens: int = 600) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    # Decode only the newly generated tokens
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def assess(response: str, label: str) -> str:
    """Return a simple assessment string."""
    checks = {
        "kundli/house reasoning": any(
            kw in response.lower()
            for kw in ["bhav", "house", "dasha", "rashi", "lagna",
                       "dashm", "saptam", "shani", "guru", "mangal",
                       "chandra", "shukra"]
        ),
        "'please wait' pause": any(
            kw in response.lower()
            for kw in ["ruke", "wait", "ek pal", "ek kshan",
                       "vishleshan", "analysing", "analyzing"]
        ),
        "empathy": any(
            kw in response.lower()
            for kw in ["samajh", "understand", "mushkil", "takleef",
                       "dard", "chinta", "pareshan", "thaka"]
        ),
        "non-guaranteed timeframe": any(
            kw in response.lower()
            for kw in ["guarantee nahi", "guaranteed nahi", "exact date nahi",
                       "window", "khidki", "sambhavna", "anukool",
                       "pukka nahi", "pakka nahi"]
        ),
    }
    lines = [f"\n**Quality Assessment:**"]
    for criterion, passed in checks.items():
        mark = "YES" if passed else "NO — CHECK MANUALLY"
        lines.append(f"- {criterion}: {mark}")
    return "\n".join(lines)


def main():
    print("Loading model …")
    model, tokenizer = load_model()

    md_lines = [
        "# Sample Outputs — Fine-Tuned Qwen Astrologer",
        "",
        "> These are **actual model outputs** generated after fine-tuning.",
        "",
    ]

    for i, prompt in enumerate(TEST_PROMPTS, 1):
        print(f"\nGenerating response {i}/{len(TEST_PROMPTS)}: {prompt['label']}")
        response = generate(model, tokenizer, prompt["message"])
        assessment = assess(response, prompt["label"])

        md_lines += [
            f"---",
            f"",
            f"## {prompt['label']}",
            f"",
            f"**Input:**",
            f"```",
            prompt["message"],
            f"```",
            f"",
            f"**Model Response:**",
            f"```",
            response,
            f"```",
            assessment,
            f"",
        ]
        print(f"Response generated ({len(response)} chars)")

    output = "\n".join(md_lines)
    Path(OUTPUT_FILE).write_text(output, encoding="utf-8")
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
