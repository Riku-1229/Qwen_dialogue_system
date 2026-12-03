from typing import Any, Dict, List, Union
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class QwenLocalClient:
    """GPU 0 上で Qwen3-4B（4bit）を動かし、決定論的に応答を生成するクライアント。"""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-8B",
        load_in_4bit: bool = True,
        system_prompt: str = "あなたは音声対話アシスタントです。必ず日本語で簡潔に応答してください。",
        max_new_tokens: int = 128,
        gpu_index: int = 0,
    ) -> None:
        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.gpu_index = gpu_index

        print(f"[ロード開始] {model_name} (4bit量子化: {load_in_4bit}, GPU:{gpu_index})...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_config = None
        if load_in_4bit and torch.cuda.is_available():
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        dtype = torch.float32
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        device_map = {"": self.gpu_index} if torch.cuda.is_available() else "cpu"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map=device_map,
            dtype=dtype,
            trust_remote_code=True,
        )
        self.model.eval()
        print(f"[ロード完了] {model_name} を GPU:{self.gpu_index} に配置しました。")

    def _format_single_prompt(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_response(self, prompts: Union[str, List[str]]) -> Union[str, List[str]]:
        """各プロンプトを独立して処理し、決定論的に応答を生成する。"""
        is_single = isinstance(prompts, str)
        prompt_list = [prompts] if is_single else list(prompts)
        if not prompt_list:
            return "" if is_single else []

        formatted_prompts = [self._format_single_prompt(p) for p in prompt_list]

        model_inputs = self.tokenizer(
            formatted_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device)

        batch_input_len = model_inputs.input_ids.shape[1]

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        responses: List[str] = []
        for output_ids in generated_ids:
            gen_tokens = output_ids[batch_input_len:]
            response = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
            responses.append(response.strip())

        return responses[0] if is_single else responses

    def generate_incremental_responses(
        self, incremental_prefixes: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """部分発話リストに対してバッチで応答を生成する。"""
        prefixes = [item["prefix_text"] for item in incremental_prefixes]
        raw_responses = self.generate_response(prefixes)
        responses = [raw_responses] if isinstance(raw_responses, str) else raw_responses

        results: List[Dict[str, Any]] = []
        for item, resp in zip(incremental_prefixes, responses):
            res_dict = dict(item)
            res_dict["response"] = resp
            results.append(res_dict)

        return results