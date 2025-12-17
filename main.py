"""KYC RAG System with LangSmith Observability

Simple chat interface - just run and interact
"""
import os
import sys
from typing import Dict, Any, List

from langsmith import tracing_context
from src.langsmith_setup import LangSmithTracingManager


# Load config FIRST, before anything else
from src.config import load_config, get_prompts
load_config()

# Set LANGCHAIN environment variables (required for @traceable decorators)
# These must be set BEFORE importing modules with @traceable decorators
langchain_api_key = os.getenv("LANGCHAIN_API_KEY")
langchain_project = os.getenv("LANGCHAIN_PROJECT")
langchain_endpoint = os.getenv("LANGCHAIN_ENDPOINT")
langchain_tracing = os.getenv("LANGCHAIN_TRACING_V2")

if langchain_api_key:
    os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
if langchain_project:
    os.environ["LANGCHAIN_PROJECT"] = langchain_project
else:
    os.environ["LANGCHAIN_PROJECT"] = "default"
if langchain_endpoint:
    os.environ["LANGCHAIN_ENDPOINT"] = langchain_endpoint
if langchain_tracing:
    os.environ["LANGCHAIN_TRACING_V2"] = langchain_tracing
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"  # Enable by default

print(f"[Setup] LANGCHAIN_TRACING_V2={os.getenv('LANGCHAIN_TRACING_V2')}")
print(f"[Setup] LANGCHAIN_PROJECT={os.getenv('LANGCHAIN_PROJECT')}")
print(f"[Setup] LANGCHAIN_API_KEY={'***' if os.getenv('LANGCHAIN_API_KEY') else 'NOT SET'}")


#_tracing_manager = LangSmithTracingManager()
#set_tracing_client(_tracing_manager.client)

# Import RAGSystem AFTER setting all environment variables
from langsmith import Client # for the health probe
from src.rag_system import RAGSystem

def check_langsmith_connection() -> None:
    """Lightweight probe to validate LangSmith connectivity & auth.

    - Attempts a small read call (list_projects) to verify network & TLS.
    - Raises on failure so we fail fast (you can change to just warn).
    """
    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    project = os.getenv("LANGCHAIN_PROJECT", "Rag-demo")  # Use LANGCHAIN_PROJECT for tracing
    api_key = os.getenv("LANGCHAIN_API_KEY")
    
    print(f"[LangSmith] Endpoint: {endpoint}")
    print(f"[LangSmith] Project (for tracing): {project}")
    print(f"[LangSmith] API key present: {'yes' if api_key else 'no'}")

    try:
        # Minimal read to confirm connectivity & auth
        client = Client(api_url=endpoint) 
        _ = client.list_projects()
        print("[LangSmith] Connection OK.")
    except Exception as e:
        print(f"[LangSmith] Connection/auth failed: {e}")
        print("Hints:")
        print("• If you're on a corporate network with SSL inspection, set REQUESTS_CA_BUNDLE to your corporate CA PEM.")
        print("• Ensure LANGSMITH_ENDPOINT is correct (US: https://api.smith.langchain.com, EU: https://eu.api.smith.langchain.com).")
        print("• Confirm LANGCHAIN_API_KEY is set in .env and loaded by load_config().")
        print("• If behind a proxy, set HTTPS_PROXY/HTTP_PROXY env vars.")
        # Fail fast so you know before indexing/LLM work begins.
        raise


def main():
    # Initialize tracing manager (Presidio masking is inside this)
    
    print(">>> ENTERED main() <<<")

    tracing_manager = LangSmithTracingManager()

    # 🔐 IMPORTANT: Bind anonymized client to ALL @traceable runs
    with tracing_context(client=tracing_manager.client):

        # Optional connectivity check
        #try:
        #    check_langsmith_connection()
        #except Exception:
        #    print("[WARN] LangSmith health check failed, continuing anyway.")

            
            

        print("\n=== KYC RAG Assistant (LangSmith) ===")
        print("Initializing...")

        # Initialize RAG system
        try:
            rag = RAGSystem()
            rag.initialize()
        except Exception as e:
            print(f"\nInitialization failed: {e}")
            sys.exit(1)

         # Select prompt
        prompts: Dict[str, Any] = rag.pulled_prompts or get_prompts()
        prompt_key = "chat" if "chat" in prompts else list(prompts.keys())[0]

        print(f"\nUsing prompt: {prompt_key}")
        print("Ready!\n")

        # Start interactive chat
        rag.start_chat(top_k=3, prompt_key=prompt_key)    

'''
def main():
    """Main entry point."""
    tracing_manager = LangSmithTracingManager()

    with tracing_context(client=tracing_manager.client):


    # Run the health probe before heavy work (indexing, LLM calls, etc.)
    try:
        check_langsmith_connection()
    except Exception:
        # Exit early if connection/auth fails; comment this out if you want to continue anyway.
        sys.exit(1) 

    print("\n=== KYC RAG Assistant (LangSmith) ===")
    print("Initializing...")
    
    # Initialize RAG (this will sync/pull prompts to/from LangSmith)
    try:
        rag = RAGSystem()
        rag.initialize()
    except Exception as e:
        print(f"\nInitialization failed: {e}\n")
        print("Tips:")
        print("• Verify OLLAMA_HOST (default http://localhost:11434) is reachable: curl http://localhost:11434/api/tags")
        print("• Confirm your PDF path exists (from src.config.PDF_PATH()).")
        print("• Check Chroma DB directory and permissions (CHROMA_DB_DIR).")
        print("• Re-run the LangSmith health probe or adjust CA/proxy settings.")
        sys.exit(1)

    # Show available prompts (from LangSmith/main, fallback to local)
    prompts: Dict[str, Any] = rag.pulled_prompts or get_prompts()
    
    if not prompts:
        print("(None fetched) - using local defaults from config")
        prompt_key = "chat" # Default to 'chat'
    else:
        keys = list(prompts.keys())
        print("Available prompts:")
        for i, key in enumerate(keys):
            print(f"{i + 1}. {key}")

        # Select prompt with safe defaults
        if not keys:
            prompt_key = "chat"
            print("\nNo prompts found; defaulting to 'chat'")
        else:
            while True:
                choice = input(f"Select prompt (1-{len(keys)}): ").strip()
                if not choice:
                    prompt_key = "chat" if "chat" in prompts else keys[0]
                    break
                try:
                    idx = int(choice) - 1
                    prompt_key = keys[idx]
                    break
                except (ValueError, IndexError):
                    print("Invalid choice, try again.")

    print(f"\nUsing prompt: {prompt_key}")
    print("Ready!\n")

    # Start chat
    #rag.chat(prompt_key=prompt_key)
    rag.start_chat(top_k=3, prompt_key=prompt_key)
'''
if __name__ == "__main__":
    main()
   