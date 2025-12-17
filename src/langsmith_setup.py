from __future__ import annotations

import os
import re
import json
from typing import Optional, Dict, Any, List, Tuple

from langsmith import Client, traceable
from langsmith.anonymizer import create_anonymizer # rule-based masking

# Optional: LlamaIndex core import Settings
from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# --- LangSmith Tracing Manager ---

class LangSmithTracingManager:
    """Manages LangSmith tracing with PII masking and prompt management."""
    '''
    def __init__(
        self,
        maskers: Dict[str, re.Pattern] = None,
        hide_inputs: bool = False,
        hide_outputs: bool = False,
    ):
        self.client = None
        self.maskers = maskers or {}
        self.hide_inputs = hide_inputs
        self.hide_outputs = hide_outputs
        
        print(f"[DEBUG] LangSmithTracingManager.__init__ - received {len(self.maskers)} maskers: {list(self.maskers.keys())}")
        
        # Build an anonymizer function from regex patterns
        def anonymizer_fn(value, path):
            # Log every call so we can trace anonymizer activity
            if isinstance(value, str):
                original_value = value
                masked_labels = []
                for label, regex in self.maskers.items():
                    new_value = regex.sub(f"<{label.upper()}_REDACTED>", value)
                    if new_value != value:
                        masked_labels.append(label)
                        value = new_value

                if masked_labels:
                    print(f"[Anonymizer] Path={path} masked={masked_labels} before={original_value!r} after={value!r}")
                else:
                    print(f"[Anonymizer] Path={path} no_mask before={original_value!r}")

            else:
                # Non-string values are not processed but still logged for visibility
                print(f"[Anonymizer] Path={path} non-string value type={type(value).__name__}")

            return value
        
        '''
    def __init__(
        self,
        #maskers: Dict[str, re.Pattern] = None, # Kept for signature compatibility
        hide_inputs: bool = False,
        hide_outputs: bool = False,
    ):
        self.hide_inputs = hide_inputs
        self.hide_outputs = hide_outputs
        
        # --- 2. NEW: Initialize Presidio Engines ---
        self.analyzer = AnalyzerEngine()
        self.anonymizer_engine = AnonymizerEngine()
        
        # Define granular operators for different PII types
        self.operators = {
            "PERSON": OperatorConfig("replace", {"new_value": "<NAME>"}),
            "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "<EMAIL>"}),
            "PHONE_NUMBER": OperatorConfig("replace", {"new_value": "<PHONE>"}),
            "LOCATION": OperatorConfig("replace", {"new_value": "<LOCATION>"}),
            "DEFAULT": OperatorConfig("replace", {"new_value": "<REDACTED>"}),
        }

        # --- 3. NEW: Automatic Anonymizer Function ---
        def presidio_anonymizer_fn(value: Any, path: str) -> Any:
            """Callback used by LangSmith to mask data automatically."""
            if not isinstance(value, str) or not value.strip():
                return value
            
            # Analyze text for PII entities
            results = self.analyzer.analyze(text=value, language="en")
            
            if not results:
                return value

            # Redact PII using defined operators
            anonymized_result = self.anonymizer_engine.anonymize(
                text=value,
                analyzer_results=results,
                operators=self.operators
            )
            
            # Debug log to verify masking is happening in the trace
            print(f"[Automatic Masking] Path: {path} | Detected: {[r.entity_type for r in results]}")
            return anonymized_result.text

        # 4. Create the LangSmith Anonymizer with the Presidio callable
        self.ls_anonymizer = create_anonymizer(presidio_anonymizer_fn, max_depth=10)

        # 5. Construct Client with the Automatic Anonymizer
        self.client = Client(
            anonymizer=self.ls_anonymizer,
            hide_inputs=lambda inputs: hide_inputs if hide_inputs else None,
            hide_outputs=lambda outputs: hide_outputs if hide_outputs else None,
        )

            
        #def anonymizer_fn(value, path):
         #   # ... (your logging and regex substitution logic) ...
            
            # The function returns the masked value
          #  return value
        #self.anonymizer = create_anonymizer(anonymizer_fn, max_depth=10)


        # Construct LangSmith Client
        #self.client = Client(
         #   anonymizer=self.anonymizer, # Pass the anonymizer as intended
          #  hide_inputs=lambda inputs: hide_inputs if hide_inputs else None,
           # hide_outputs=lambda outputs: hide_outputs if hide_outputs else None,
        #)

        '''   
        # Create anonymizer with the callable
        self.anonymizer = create_anonymizer(anonymizer_fn, max_depth=10)

        # Construct LangSmith Client with masking options
        # Note: hide_inputs/outputs fully suppress; anonymizer applies rule-based redaction
        # The project is determined by LANGCHAIN_PROJECT environment variable
        self.client = Client(
            anonymizer=self.anonymizer,
            hide_inputs=lambda inputs: hide_inputs if hide_inputs else None,
            hide_outputs=lambda outputs: hide_outputs if hide_outputs else None,
        )
        '''

    # --- PII Masking Ops ---
    '''
    def _mask_text(self, text: str) -> Optional[str]:
        if not text or not self.maskers:
            return text
        
        masked = text
        for label, regex in self.maskers.items():
            masked = regex.sub(f"<{label.upper()}_REDACTED>", masked)
        return masked
    '''

    # --- Prompt Ops ---

    def sync_prompts_to_langsmith(self, prompts: Dict[str, Any]) -> None:
        """Create/update prompts in LangSmith Prompt Hub.
        
        If list -> treat as chat-format messages/JSON, else -> plain template string.
        """
        from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

        for prompt_key, prompt_content in prompts.items():
            try:
                # Convert structured messages to a ChatPromptTemplate
                if isinstance(prompt_content, list): 
                    # Expecting list of dicts like [{"role": "system", "content": ...}]
                    msgs = []
                    for m in prompt_content:
                        role = m.get("role", "user")
                        content = m.get("content", "")
                        if role == "system":
                            from langchain_core.messages import SystemMessage
                            msgs.append(SystemMessage(content=content))
                        elif role == "user":
                            from langchain_core.messages import HumanMessage
                            msgs.append(HumanMessage(content=content))
                        elif role == "assistant":
                            from langchain_core.messages import AIMessage
                            msgs.append(AIMessage(content=content))
                    
                    prompt_obj = ChatPromptTemplate.from_messages(msgs)
                
                # Convert simple string to a PromptTemplate
                else:
                    prompt_obj = PromptTemplate.from_template(prompt_content)
                
                # Push the prompt to LangSmith
                url = self.client.push_prompt(prompt_key, object=prompt_obj)
                print(f"[LangSmith] Synced prompt '{prompt_key}' to: {url}")
            except Exception as e:
                print(f"WARN: Could not sync prompt '{prompt_key}' to LangSmith: {e}")

    def get_prompt_from_langsmith(self, prompt_key: str, tag: Optional[str] = None) -> Optional[Any]:
        """Pull LangChain template by name or by tag (e.g., tag='production')."""
        try:
            identifier = prompt_key
            if tag:
                identifier = f"{prompt_key}:{tag}"
            
            prompt_obj = self.client.pull_prompt(identifier)
            return prompt_obj
        except Exception as e:
            print(f"WARN: Could not fetch prompt '{prompt_key}' from LangSmith: {e}")
            return None

    def get_all_prompts_from_langsmith(self) -> Dict[str, Any]:
        """Fetch a standard set of RAG/Chat prompts by name."""
        names = ["baseline", "concise", "verbose", "compliance", "reasoning", "extraction", "chat"]
        out = {}
        for name in names:
            p = self.get_prompt_from_langsmith(name)
            if p:
                out[name] = p
        return out

# --- Utilities ---

def load_maskers() -> Dict[str, re.Pattern]:
    """Load PII masking patterns from environment: MASK_REGEXES='LABEL1:REGEX1;LABEL2:REGEX2'"""
    maskers: Dict[str, re.Pattern] = {}
    patterns_env = os.getenv("MASK_REGEXES", "")
    
    print(f"[DEBUG] load_maskers() - MASK_REGEXES env var: {patterns_env}")
    
    if patterns_env:
        for part in patterns_env.split(";"):
            if ":" in part:
                try:
                    label, pattern = part.split(":", 1)
                    maskers[label.strip()] = re.compile(pattern.strip())
                    print(f"[DEBUG] Loaded masker: {label.strip()}")
                except re.error as e:
                    print(f"WARN: Invalid regex pattern in MASK_REGEXES for '{label}': {e}")
                    continue
    print(f"[DEBUG] load_maskers() returned {len(maskers)} maskers: {list(maskers.keys())}")
    return maskers