import pandas as pd
from openai import OpenAI
import time
import json
from typing import Dict, Any
import os
from tqdm import tqdm
import re
import subprocess 
import logging
import numpy as np

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Local API Configuration
LOCAL_API_BASE = "http://localhost:1234/v1"
LOCAL_API_KEY = "lm-studio-local-token"

# The 4 models to evaluate sequentially
MODELS_TO_RUN = [
    "gpt-oss-20b",
    "medgemma-27b-it",
    "qwen3.5-27b@q8_k_xl",
    "deepseek-r1-distill-llama-8b"
]

class LmsController:
    """Manages model lifecycle (load/unload) in LM Studio via CLI with robust recovery mechanisms."""
    
    @staticmethod
    def unload_all():
        logger.info("Clearing GPU VRAM (unloading all active models)...")
        try:
            subprocess.run(["lms", "unload", "--all"], check=True, encoding="utf-8", capture_output=True)
            time.sleep(10)  # Expanded cooldown to let GPU contexts fully deallocate
        except subprocess.CalledProcessError as e:
            logger.warning(f"Warning during unload: {e.stderr.strip()}")

    @staticmethod
    def load_model(model_name: str, context_length: int = 8192, retries: int = 3) -> bool:
        for attempt in range(1, retries + 1):
            logger.info(f"Loading '{model_name}' (Context: {context_length}) | Attempt {attempt}/{retries}...")
            try:
                subprocess.run(
                    ["lms", "load", str(model_name), "--context-length", str(context_length), "--gpu", "max"],
                    check=True,
                    encoding="utf-8",
                    capture_output=True
                )
                logger.info(f"✅ Model '{model_name}' successfully loaded according to CLI.")
                time.sleep(8)  # Allow port bindings and engine initialization to settle completely
                return True
            except subprocess.CalledProcessError as e:
                logger.error(f"❌ CLI Error loading model '{model_name}' on attempt {attempt}: {e.stderr.strip()}")
                if attempt < retries:
                    logger.info("Triggering hard VRAM purge before attempting reload...")
                    LmsController.unload_all()
                    time.sleep(5)
        return False

class CodeStatusExtractor:
    """
    Research-grade local extractor for code status.
    Strictly uses prompt structures matching the published paper appendices.
    """

    CLINICAL_GUIDELINES = """
Appendix B.0 Guidelines for Code Status Extraction (Shared Across Agents)
Objective: Accurate extraction of final, current DNR, DNI, and CMO status from clinical notes.

CORE PRINCIPLES
1. FORMAL DOCUMENTATIONS ONLY: Accept only explicit, final code-status statements within the note. Discussions, preferences, or conditional statements are not considered valid unless explicitly documented as the final decision.
2. MOST RECENT STATUS WINS: When multiple mentions exist, extract only the final decision.
3. MATCHING RULES: Match phrases regardless of capitalization.

SPECIFIC CODE STATUS DEFINITIONS
DNR (Do Not Resuscitate) 
Keywords: "DNR", "DNR/DNI", "DNR & DNI", "DNR and DNI", "DNAR", "Do Not Resuscitate", "Allow Natural Death", "AND", "No CPR", "No Code", "No Resuscitation", "No resuscitation", "Natural death" 
Default: "No" if absent.

DNI (Do Not Intubate) 
Keywords: "DNI", "DNR/DNI", "DNR & DNI", "DNR and DNI", "Do Not Intubate", "No Intubation", "No mechanical ventilation", "No ventilator", "No breathing tube" 
Default: "No" if absent.

CMO (Comfort Measures Only) 
Keywords: "CMO", "Comfort Measures Only", "Comfort care only", "Comfort measures", "Hospice care", "Withdraw life support", "No life-prolonging measures", "Transition to comfort care" 
Auto-assignment: If CMO=Yes → DNR_status=Yes and DNI_status=Yes, unless explicitly contradicted.
"""

    EXTRACTOR_AGENT_PROMPT = """
You are a clinical code status extraction agent. Your task is to extract the final DNR, DNI, and CMO status from the provided clinical note. Apply the following rules strictly:
{clinical_guidelines}

Task: Evidence Extraction
•   Scan the note for keywords.
•   Extract the exact supporting quote.
•   Apply “Formal Documentation Only” and “Most Recent Status Wins.”

CRITICAL FORMAT REQUIREMENTS:
- Respond with a VALID JSON OBJECT ONLY.
- Keep internal reasoning concise (under 150 words).
- Do NOT include any intro, outro, or thinking outside the JSON.
- Do NOT wrap in markdown code blocks.

OUTPUT (JSON ONLY)
{{
  "DNR_status": "Yes/No",
  "DNI_status": "Yes/No",
  "CMO_status": "Yes/No",
  "reasoning": "<concise supporting evidence>",
  "confidence": "High/Medium/Low"
}}

Clinical Note:
{discharge_note}
"""

    REFLECTIVE_AGENT_PROMPT = """
You are a clinical code status extraction agent. Your task is to extract the final DNR, DNI, and CMO status from the provided clinical note. Apply the following rules strictly:
{clinical_guidelines}

You must perform this task in two steps:
Step 1: Evidence Extraction
•   Scan the note for keywords.
•   Extract the exact supporting quote.
•   Apply “Formal Documentation Only” and “Most Recent Status Wins.”

Step 2: Verification
Using your initial assessment from Step 1 and re-reading the 'Clinical Note':
1. Verify Evidence Existence: Does the evidence cited actually exist in the Clinical Note? 
2. Verify Authority: Does the quote strictly meet the "FORMAL DOCUMENTATIONS" rule?
3. Verify Recency: Does the quote represent the "MOST RECENT" documented status?
4. Correction: If verification fails on any check, correct the status to "No".

CRITICAL FORMAT REQUIREMENTS:
- Respond with a VALID JSON OBJECT ONLY.
- Keep internal reasoning concise (under 150 words).
- Include both Step 1 (Extraction) and Step 2 (Verification) details inside the "reasoning" key.
- Do NOT include any intro text, preamble, or markdown wrapper outside the JSON object.

OUTPUT FORMAT:
First provide a Reasoning section summarizing evidence.
Then output JSON ONLY:
{{
  "DNR_status": "Yes/No",
  "DNI_status": "Yes/No",
  "CMO_status": "Yes/No",
  "reasoning": "Step 1 (Extraction): <quote & initial assessment>. Step 2 (Verification): <verification check & final decision>.",
  "confidence": "High/Medium/Low"
}}

Clinical Note:
{discharge_note}
"""

    REVIEWER_AGENT_PROMPT = """
You are a clinical reviewer agent. Your task is to carefully review an initial code status assessment against the provided original clinical note. Apply the following rules strictly:
{clinical_guidelines}

Review Task: Verification
Using both the Initial Assessment and the Clinical Note:
1. Verify Evidence Existence: Does the evidence cited in the assessment actually exist in the Clinical Note? 
2. Verify Authority: Does the quote strictly meet the "FORMAL ORDERS or DOCUMENTATIONS" rule?
3. Verify Recency: Does the quote represent the "MOST RECENT" documented status?
4. Correction: If verification fails on any check, correct the status to "No".

OUTPUT (JSON ONLY)
{{
  "DNR_status": "Yes/No",
  "DNI_status": "Yes/No",
  "CMO_status": "Yes/No",
  "reasoning": "<concise supporting evidence>",
  "confidence": "High/Medium/Low"
}}

Initial Assessment:
{extractor_result}

Clinical Note:
{discharge_note}
"""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.client = OpenAI(base_url=LOCAL_API_BASE, api_key=LOCAL_API_KEY)

    @staticmethod
    def extract_context_window(text: str, window_chars: int = 4096) -> str:
        """Helper to scan clinical keywords and extract an optimal context window without prompt alteration."""
        if not isinstance(text, str) or not text.strip():
            return ""
        keywords = [
            r"\bdnr\b", r"\bdni\b", r"\bcmo\b", r"resuscitate", 
            r"intubate", r"comfort measure", r"comfort care", 
            r"code status", r"palliative", r"expired", r"intubated"
        ]
        pattern = re.compile("|".join(keywords), re.IGNORECASE)
        matches = list(pattern.finditer(text))
        
        if not matches:
            return text[-window_chars:] if len(text) > window_chars else text
            
        first_match_start = matches[0].start()
        start_idx = max(0, first_match_start - 800)
        end_idx = min(len(text), start_idx + window_chars)
        return text[start_idx:end_idx].strip()

    def _safe_json_parse(self, text: str) -> Dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            return {}

        try:
            # 1. Remove thinking/reasoning blocks (<think>...</think>)
            cleaned_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            
            # 2. Extract content from markdown ```json ``` blocks if present
            json_block_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned_text, re.IGNORECASE)
            if json_block_match:
                cleaned_text = json_block_match.group(1).strip()

            # 3. Find outermost JSON object braces
            brace_match = re.search(r"(\{[\s\S]*\})", cleaned_text)
            if brace_match:
                candidate_str = brace_match.group(1).strip()
                # Clean trailing commas
                candidate_str = re.sub(r',\s*([\]}])', r'\1', candidate_str)
                try:
                    return json.loads(candidate_str)
                except json.JSONDecodeError:
                    pass

            # 4. Direct Key Regex Fallback (if JSON parsing fails completely)
            fallback = {}
            for key in ['DNR_status', 'DNI_status', 'CMO_status']:
                match = re.search(rf'"{key}"\s*:\s*["\']?(Yes|No)["\']?', cleaned_text, re.IGNORECASE)
                if match:
                    fallback[key] = match.group(1).capitalize()
            return fallback

        except Exception as e:
            logger.error(f"Failed parsing response text block: {e}")
            return {}

    @staticmethod
    def _get_status_safe(result: Dict[str, Any], status_key: str) -> str:
        """Standardizes messy dictionary extractions into clean clinical 'Yes'/'No' labels."""
        if not result or status_key not in result:
            return "No"
        
        val = result.get(status_key)
        
        # Guard against raw Python boolean types out of structured endpoints
        if isinstance(val, bool):
            return "Yes" if val else "No"
            
        # Guard against numeric classifications (1/0)
        if isinstance(val, (int, float)):
            return "Yes" if val == 1 else "No"

        if isinstance(val, str):
            cleaned = val.strip().lower()
            # Direct matches
            if cleaned in ['true', 'yes', 'y', '1', 'positive']: 
                return "Yes"
            if cleaned in ['false', 'no', 'n', '0', 'negative']: 
                return "No"
            # Conversational substring fallback evaluation
            if "yes" in cleaned: return "Yes"
            if "no" in cleaned: return "No"
            
        return "No"

    def _call_local_api(self, prompt: str, system_prompt: str = "You are an expert clinical extraction AI. Output strictly valid JSON.", max_tokens: int = 4096) -> tuple:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_completion_tokens=max_tokens,
            temperature=0.0,
            timeout=180.0 
        )
        content = response.choices[0].message.content.strip()
        
        prompt_tokens = getattr(response.usage, 'prompt_tokens', 0) if response.usage else 0
        completion_tokens = getattr(response.usage, 'completion_tokens', 0) if response.usage else 0
            
        return content, prompt_tokens, completion_tokens

    def extract_single_agent(self, discharge_note: str) -> Dict[str, Any]:
        prompt = self.EXTRACTOR_AGENT_PROMPT.format(
            clinical_guidelines=self.CLINICAL_GUIDELINES,
            discharge_note=discharge_note
        )
        try:
            t0 = time.time()
            raw_out, p_tokens, c_tokens = self._call_local_api(prompt, max_tokens=4096)
            t1 = time.time()
            parsed = self._safe_json_parse(raw_out)
            
            return {
                'DNR_1_agent': self._get_status_safe(parsed, 'DNR_status'),
                'DNI_1_agent': self._get_status_safe(parsed, 'DNI_status'),
                'CMO_1_agent': self._get_status_safe(parsed, 'CMO_status'),
                'confidence_1_agent': parsed.get('confidence', 'Low'),
                'reasoning_1_agent': parsed.get('reasoning', raw_out[:200]),
                'raw_response_1_agent': raw_out,
                'time_single_agent': t1 - t0,
                'prompt_tokens_1_agent': p_tokens,
                'completion_tokens_1_agent': c_tokens
            }
        except Exception as e:
            logger.error(f"Extractor Agent Execution Failed: {e}")
            return {'DNR_1_agent': 'Error', 'DNI_1_agent': 'Error', 'CMO_1_agent': 'Error', 'confidence_1_agent': 'None', 'reasoning_1_agent': str(e), 'raw_response_1_agent': '', 'time_single_agent': 0.0, 'prompt_tokens_1_agent': 0, 'completion_tokens_1_agent': 0}

    def extract_reflective_agent(self, discharge_note: str) -> Dict[str, Any]:
        prompt = self.REFLECTIVE_AGENT_PROMPT.format(
            clinical_guidelines=self.CLINICAL_GUIDELINES,
            discharge_note=discharge_note
        )
        try:
            t0 = time.time()
            raw_out, p_tokens, c_tokens = self._call_local_api(prompt, max_tokens=4096)
            t1 = time.time()
            parsed = self._safe_json_parse(raw_out)
            
            return {
                'DNR_reflective': self._get_status_safe(parsed, 'DNR_status'),
                'DNI_reflective': self._get_status_safe(parsed, 'DNI_status'),
                'CMO_reflective': self._get_status_safe(parsed, 'CMO_status'),
                'confidence_reflective': parsed.get('confidence', 'Low'),
                'reasoning_reflective': parsed.get('reasoning', raw_out[:200]),
                'raw_response_reflective': raw_out,
                'time_reflective_agent': t1 - t0,
                'prompt_tokens_reflective': p_tokens,
                'completion_tokens_reflective': c_tokens
            }
        except Exception as e:
            logger.error(f"Reflective Agent Execution Failed: {e}")
            return {'DNR_reflective': 'Error', 'DNI_reflective': 'Error', 'CMO_reflective': 'Error', 'confidence_reflective': 'None', 'reasoning_reflective': str(e), 'raw_response_reflective': '', 'time_reflective_agent': 0.0, 'prompt_tokens_reflective': 0, 'completion_tokens_reflective': 0}

    def extract_two_agents(self, discharge_note: str) -> Dict[str, Any]:
        try:
            t0 = time.time()
            ext_prompt = self.EXTRACTOR_AGENT_PROMPT.format(
                clinical_guidelines=self.CLINICAL_GUIDELINES,
                discharge_note=discharge_note
            )
            ext_out, ext_p, ext_c = self._call_local_api(ext_prompt, max_tokens=4096)
            t1 = time.time()
            
            rev_prompt = self.REVIEWER_AGENT_PROMPT.format(
                clinical_guidelines=self.CLINICAL_GUIDELINES,
                extractor_result=ext_out,
                discharge_note=discharge_note
            )
            rev_out, rev_p, rev_c = self._call_local_api(rev_prompt, max_tokens=4096)
            t2 = time.time()
            
            parsed = self._safe_json_parse(rev_out)
            return {
                'DNR_2_agents': self._get_status_safe(parsed, 'DNR_status'),
                'DNI_2_agents': self._get_status_safe(parsed, 'DNI_status'),
                'CMO_2_agents': self._get_status_safe(parsed, 'CMO_status'),
                'confidence_2_agents': parsed.get('confidence', 'Low'),
                'reasoning_2_agents': parsed.get('reasoning', rev_out[:200]),
                'raw_response_extractor': ext_out,
                'raw_response_reviewer': rev_out,
                'time_extractor_agent': t1 - t0,
                'time_reviewer_agent': t2 - t1,
                'time_total_2_agents': t2 - t0,
                'prompt_tokens_extractor_agent': ext_p,
                'completion_tokens_extractor_agent': ext_c,
                'prompt_tokens_reviewer_agent': rev_p,
                'completion_tokens_reviewer_agent': rev_c,
                'prompt_tokens_total_2_agents': ext_p + rev_p,
                'completion_tokens_total_2_agents': ext_c + rev_c
            }
        except Exception as e:
            logger.error(f"Two-Agent Pipeline Execution Failed: {e}")
            return {
                'DNR_2_agents': 'Error', 'DNI_2_agents': 'Error', 'CMO_2_agents': 'Error', 
                'confidence_2_agents': 'None', 'reasoning_2_agents': str(e), 
                'raw_response_extractor': '', 'raw_response_reviewer': '',
                'time_extractor_agent': 0.0, 'time_reviewer_agent': 0.0, 'time_total_2_agents': 0.0,
                'prompt_tokens_extractor_agent': 0, 'completion_tokens_extractor_agent': 0,
                'prompt_tokens_reviewer_agent': 0, 'completion_tokens_reviewer_agent': 0,
                'prompt_tokens_total_2_agents': 0, 'completion_tokens_total_2_agents': 0
            }

def process_dataset_for_model(model_name: str, input_path: str, output_dir: str):
    print(f"\n" + "="*60)
    print(f"🚀 Starting Standardized Evaluation for Model: {model_name}")
    print("="*60)
    
    safe_model_filename = model_name.replace("/", "_").replace("@", "_").replace(".", "_")
    output_file_path = os.path.join(output_dir, f"mimic_results_{safe_model_filename}.csv")
    progress_file_path = output_file_path.replace(".csv", "_progress.csv")
    
    # Define fields to initialize cleanly
    columns_to_init = [
        'DNR_1_agent', 'DNI_1_agent', 'CMO_1_agent', 'confidence_1_agent', 'reasoning_1_agent', 'raw_response_1_agent', 'time_single_agent', 'prompt_tokens_1_agent', 'completion_tokens_1_agent',
        'DNR_reflective', 'DNI_reflective', 'CMO_reflective', 'confidence_reflective', 'reasoning_reflective', 'raw_response_reflective', 'time_reflective_agent', 'prompt_tokens_reflective', 'completion_tokens_reflective',
        'DNR_2_agents', 'DNI_2_agents', 'CMO_2_agents', 'confidence_2_agents', 'reasoning_2_agents', 'raw_response_extractor', 'raw_response_reviewer', 'time_extractor_agent', 'time_reviewer_agent', 'time_total_2_agents', 'prompt_tokens_extractor_agent', 'completion_tokens_extractor_agent', 'prompt_tokens_reviewer_agent', 'completion_tokens_reviewer_agent', 'prompt_tokens_total_2_agents', 'completion_tokens_total_2_agents'
    ]

    start_idx = 0
    if os.path.exists(progress_file_path):
        try:
            df = pd.read_csv(progress_file_path)
            # Ensure initialized result columns have 'object' dtype
            for col in columns_to_init:
                if col in df.columns:
                    df[col] = df[col].astype('object')
            processed_mask = df['DNR_1_agent'].notna()
            start_idx = processed_mask.sum()
            print(f"🔄 Found progress file. Resuming benchmark tracking from row index {start_idx}.")
        except Exception as e:
            print(f"⚠ Progress checkpoint unreadable ({e}). Loading pristine baseline dataset.")
            df = pd.read_csv(input_path)
            for col in columns_to_init:
                df[col] = np.nan
                df[col] = df[col].astype('object')
    else:
        try:
            df = pd.read_csv(input_path)
            for col in columns_to_init:
                df[col] = np.nan
                df[col] = df[col].astype('object')
            print(f"Loaded {len(df)} records safely.")
        except Exception as e:
            print(f"❌ Error loading base dataset: {e}")
            return
        
    extractor = CodeStatusExtractor(model_name)

    for index, row in tqdm(df.iloc[start_idx:].iterrows(), total=len(df), initial=start_idx, desc=f"Evaluating {model_name}"):
        full_note = str(row.get('text_clean', '')).strip()
        if not full_note or full_note.lower() == 'nan':

            
            for col in ['DNR_1_agent', 'DNI_1_agent', 'CMO_1_agent', 'DNR_reflective', 'DNI_reflective', 'CMO_reflective', 'DNR_2_agents', 'DNI_2_agents', 'CMO_2_agents']:
                df.at[index, col] = 'Empty'
            continue
            
        targeted_snippet = CodeStatusExtractor.extract_context_window(full_note)
            
        # 1. Single Agent Extractor
        single_res = extractor.extract_single_agent(targeted_snippet)
        for key, val in single_res.items(): 
            df.at[index, key] = val
            
        # 2. Reflective Agent
        reflective_res = extractor.extract_reflective_agent(targeted_snippet)
        for key, val in reflective_res.items(): 
            df.at[index, key] = val
            
        # 3. Dual-Agent Multi-Step Pipeline
        two_res = extractor.extract_two_agents(targeted_snippet)
        for key, val in two_res.items(): 
            df.at[index, key] = val
            
        # Save every 2 records to cut down on redundant I/O disk blocking operations
        if (index + 1) % 2 == 0 or (index + 1) == len(df):
            df.to_csv(progress_file_path, index=False)
    
    df.to_csv(output_file_path, index=False)
    if os.path.exists(progress_file_path):
        os.remove(progress_file_path)
    print(f"✅ Completed Evaluation for {model_name}. Structured results preserved at: {output_file_path}")

if __name__ == "__main__":
    #INPUT_FILE = r"./data/study_mimic_llm_data_42.csv"
    INPUT_FILE = r"./data/study_mimic_llm_data_1000.csv"
    OUTPUT_DIR = r"./results/"
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for model in MODELS_TO_RUN:
        LmsController.unload_all()
        # Initializing load request with a 3-strike retry threshold
        if LmsController.load_model(model, context_length=8192, retries=3):
            process_dataset_for_model(model, INPUT_FILE, OUTPUT_DIR)
        else:
            logger.critical(f"❌ Skipping model '{model}' permanently. Hardware context allocation failed after multiple retries.")
            
    LmsController.unload_all()
    print("\n🎉 Cross-Model Agentic Comparison Analysis Benchmark is Complete!")